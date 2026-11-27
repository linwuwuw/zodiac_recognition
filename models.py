# -*- coding: utf-8 -*-
"""经典 CNN 模型构建与网络结构调整（分类头改造 + SE-Block）。

所有模型统一：输入 [B, 3, 224, 224]，输出 [B, 12] 的 logits，
训练损失使用 CrossEntropyLoss（内部自动完成 Softmax + NLLLoss）。

模型结构说明（答辩时可直接对照讲解）：

1. VGG16
   - 卷积层：13 个 3x3 卷积（通道数 64/128/256/512/512），每层后接 ReLU；
   - 池化层：5 个 2x2 最大池化，每个 stage 后特征图空间尺寸减半；
   - 原始分类器：Linear(25088->4096)->ReLU->Dropout->Linear(4096->4096)->ReLU
     ->Dropout->Linear(4096->1000)；
   - 本项目改造：替换为 Linear(25088->width)->BatchNorm1d->激活->Dropout
     ->Linear(width->12)，输出 12 个神经元。

2. ResNet18
   - 卷积层：1 个 7x7 stem 卷积 + 16 个 3x3 卷积（8 个 BasicBlock，每块 2 层）；
   - 激活函数：每个卷积后接 BatchNorm + ReLU；残差连接缓解深层梯度消失；
   - 池化层：stem 后 3x3 MaxPool + 末端全局平均池化；
   - 分类器：原 Linear(512->1000) 替换为自定义分类头；
   - 输出层：12 个神经元。

3. ResNet50
   - 卷积层：1 个 7x7 stem + 16 个 Bottleneck（每个含 1x1、3x3、1x1 卷积）；
   - 池化层：3x3 MaxPool + 全局平均池化；
   - 分类器：原 Linear(2048->1000) 替换为自定义分类头，输出 12 个神经元。

4. MobileNetV2
   - 卷积层：1 个 3x3 标准卷积 + 17 个倒残差块（深度可分离 3x3 卷积 + 1x1
     线性瓶颈），激活函数 ReLU6；
   - 池化层：全局平均池化；
   - 分类器：原 Linear(1280->1000) 替换为自定义分类头，输出 12 个神经元。

结构微调（对应实验 E09~E12）：
   - 分类头：Linear -> BatchNorm1d -> ReLU/GELU/LeakyReLU -> Dropout -> Linear(12)；
   - SE-Block：在 ResNet 末端 layer4 输出后做通道注意力重加权（Squeeze-and-
     Excitation），再全局平均池化，让模型自适应强调判别性更强的通道。
"""

import torch.nn as nn
from torchvision import models

import config

# 各骨干网络全局池化前的特征维度（分类头输入维度）
FEATURE_DIMS = {
    "vgg16": 512 * 7 * 7,   # VGG16 末端特征图 7x7x512，展平后 25088
    "resnet18": 512,
    "resnet50": 2048,
    "mobilenet_v2": 1280,
}

# 各骨干网络对应的 ImageNet 预训练权重名称
PRETRAINED_WEIGHTS = {
    "vgg16": "IMAGENET1K_V1",
    "resnet18": "IMAGENET1K_V1",
    "resnet50": "IMAGENET1K_V2",
    "mobilenet_v2": "IMAGENET1K_V2",
}


def make_activation(name: str) -> nn.Module:
    """按名称创建激活函数模块（对比实验维度之一）。"""
    name = name.lower()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "gelu":
        return nn.GELU()                      # GELU 无可用的 inplace 参数
    if name == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.1, inplace=True)
    raise ValueError(f"不支持的激活函数：{name}")


class SEBlock(nn.Module):
    """SE-Block 通道注意力（Squeeze-and-Excitation）。

    输入 [B, C, H, W] -> 全局平均池化(Squeeze) -> 两层全连接学习通道权重
    (Excitation, Sigmoid 归一化到 0~1) -> 逐通道相乘重加权，输出形状不变。
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 8)   # 中间层通道数，避免过小
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # [B,C,H,W] -> [B,C,1,1]
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),                        # 每个通道得到一个 0~1 的权重
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        weights = self.avg_pool(x).view(b, c)    # Squeeze：[B,C]
        weights = self.fc(weights).view(b, c, 1, 1)  # Excitation：[B,C,1,1]
        return x * weights                       # 广播相乘，形状仍为 [B,C,H,W]


class ResNetWithSE(nn.Module):
    """在 ResNet 的 layer4 输出后插入 SE-Block，再接全局平均池化与分类头。"""

    def __init__(self, backbone: nn.Module, channels: int, head: nn.Module):
        super().__init__()
        # ResNet.children() 顺序：conv1,bn1,relu,maxpool,layer1~4,avgpool,fc
        # 去掉末尾 avgpool 与 fc，保留到 layer4；SE 加在 layer4 之后
        self.features = nn.Sequential(*list(backbone.children())[:-2])
        self.se = SEBlock(channels)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = head

    def forward(self, x):
        x = self.features(x)        # [B,3,224,224] -> [B,512,7,7]
        x = self.se(x)              # 通道注意力重加权，形状不变
        x = self.pool(x)            # [B,512,1,1]
        x = x.flatten(1)            # [B,512]
        return self.fc(x)           # [B,12]


def build_head(in_features: int, num_classes: int = config.NUM_CLASSES,
               width: int = 512, dropout: float = 0.5,
               activation: str = "relu") -> nn.Sequential:
    """构建统一的自定义分类头。

    Linear(in_features -> width) -> BatchNorm1d(width) -> 激活
    -> Dropout(dropout) -> Linear(width -> num_classes)
    其中 BatchNorm1d 加速收敛并稳定训练，Dropout 抑制过拟合。
    """
    return nn.Sequential(
        nn.Linear(in_features, width),        # 降维/升维到隐层宽度
        nn.BatchNorm1d(width),                # 对 [B,width] 做批归一化
        make_activation(activation),
        nn.Dropout(p=dropout),                # 训练时随机置零，防止过拟合
        nn.Linear(width, num_classes),        # 输出层：num_classes=12
    )


def _create_backbone(model_name: str, pretrained: bool) -> nn.Module:
    """创建 torchvision 骨干网络；预训练权重下载失败时自动回退随机初始化。"""
    factories = {
        "vgg16": models.vgg16,
        "resnet18": models.resnet18,
        "resnet50": models.resnet50,
        "mobilenet_v2": models.mobilenet_v2,
    }
    factory = factories[model_name]
    if not pretrained:
        return factory(weights=None)
    try:
        return factory(weights=PRETRAINED_WEIGHTS[model_name])
    except TypeError:
        # 兼容旧版 torchvision 的 pretrained=True 接口
        return factory(pretrained=True)
    except Exception as exc:
        print(f"[警告] {model_name} 预训练权重加载失败（可能无法联网），"
              f"将使用随机初始化：{exc}")
        return factory(weights=None)


def _freeze_backbone(model: nn.Module, head_attr: str) -> None:
    """冻结骨干全部参数，仅保留分类头可训练（迁移学习对比实验）。"""
    for param in model.parameters():
        param.requires_grad = False
    for param in getattr(model, head_attr).parameters():
        param.requires_grad = True


def build_model(model_name: str,
                num_classes: int = config.NUM_CLASSES,
                head_width: int = 512,
                dropout: float = 0.5,
                activation: str = "relu",
                se_block: bool = False,
                pretrained: bool = config.PRETRAINED,
                freeze_backbone: bool = False) -> nn.Module:
    """构建模型：加载预训练骨干 + 替换分类头 + 可选 SE-Block / 冻结主干。

    Args:
        model_name: vgg16 / resnet18 / resnet50 / mobilenet_v2
        num_classes: 输出类别数，生肖任务固定 12
        head_width: 分类头隐层宽度（256/512，对应 E11 宽度对比）
        dropout: 分类头 Dropout 比例（0.2/0.5，对应 E10）
        activation: 分类头激活函数（relu/gelu，对应 E09）
        se_block: 是否在 ResNet 末端加入 SE-Block（对应 E12）
        pretrained: 是否加载 ImageNet 预训练权重
        freeze_backbone: 是否冻结骨干，仅训练分类头（对应 E13）
    """
    model_name = model_name.lower()
    if model_name not in FEATURE_DIMS:
        raise ValueError(f"不支持的模型：{model_name}，"
                         f"可选：{list(FEATURE_DIMS)}")
    if se_block and model_name not in ("resnet18", "resnet50"):
        raise ValueError("SE-Block 当前仅支持 ResNet18 / ResNet50 骨干。")

    backbone = _create_backbone(model_name, pretrained)
    in_features = FEATURE_DIMS[model_name]
    head = build_head(in_features, num_classes, head_width, dropout, activation)

    if model_name == "vgg16":
        # 原 classifier 为 25088->4096->4096->1000，整体替换为自定义分类头
        backbone.classifier = head
        model, head_attr = backbone, "classifier"
    elif model_name in ("resnet18", "resnet50"):
        if se_block:
            # SE 版本：丢弃原 avgpool/fc，将分类头挂到包装器上
            model = ResNetWithSE(backbone, in_features, head)
            head_attr = "fc"
        else:
            # 原 fc 为 Linear(512/2048 -> 1000)，替换为自定义分类头
            backbone.fc = head
            model, head_attr = backbone, "fc"
    else:  # mobilenet_v2
        # 原 classifier 为 Dropout + Linear(1280->1000)，整体替换
        backbone.classifier = head
        model, head_attr = backbone, "classifier"

    if freeze_backbone:
        _freeze_backbone(model, head_attr)
    return model


def count_parameters(model: nn.Module):
    """返回（总参数量, 可训练参数量），用于控制台展示与实验报告。"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
