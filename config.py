# -*- coding: utf-8 -*-
# =============================================================================
# 项目名称：基于深度学习的「12 生肖图像识别」
#
# 核心思路：
#   1) 以 ImageNet 预训练 CNN 为骨干（迁移学习），解决自建数据集规模有限的问题；
#   2) 统一改造分类头（Linear -> BatchNorm1d -> 激活 -> Dropout -> Linear(12)），
#      并在 ResNet 末端加入 SE-Block 通道注意力，完成「网络结构修改」实验；
#   3) 设计 14 组控制变量实验（模型 / 优化器 / 学习率 / 调度器 / 激活函数 /
#      Dropout / 全连接层宽度 / 冻结主干 / 注意力结构），自动记录到 Excel 对比表。
#
# 数据集来源：Kaggle「Chinese Zodiac Signs」(elderyouth/chinese-zodiac-signs)
# 当前规模：8504 张（训练 7194 / 验证 650 / 测试 660），满足 >= 1500 张的硬性要求
# 划分方式：直接沿用 Kaggle 原始 train/valid/test 划分（valid 映射为 val），
#           未重新划分；实际比例约 84.6% / 7.6% / 7.8%。
#           如需严格 70/15/15，可将原始图片放入 data/raw 后运行
#           `python dataset.py --force` 重新划分（会覆盖当前 data/split）。
#
# 12 个类别（类别顺序即标签编号 0~11，训练与预测必须保持一致）：
#   编号  中文  英文       读法（供答辩口述）
#   00    鼠    rat        /ræt/
#   01    牛    ox         /ɒks/
#   02    虎    tiger      /ˈtaɪɡər/
#   03    兔    rabbit     /ˈræbɪt/
#   04    龙    dragon     /ˈdræɡən/
#   05    蛇    snake      /sneɪk/
#   06    马    horse      /hɔːrs/
#   07    羊    goat       /ɡoʊt/
#   08    猴    monkey     /ˈmʌŋki/
#   09    鸡    rooster    /ˈruːstər/
#   10    狗    dog        /dɔːɡ/
#   11    猪    pig        /pɪɡ/
#
# 类别样本量统计（已按本地 data/split 实际文件统计；已剔除 3 张损坏 JPG
# 和 1 个 HTML 文件，明细同时保存在 data/split/dataset_stats.csv）：
#   序号  类别(中文)  类别(英文)  训练集   验证集   测试集   合计
#   01    鼠          rat         600      54       55       709
#   02    牛          ox          600      54       55       709
#   03    虎          tiger       600      54       55       709
#   04    兔          rabbit      599      55       55       709
#   05    龙          dragon      600      54       55       709
#   06    蛇          snake       599      54       55       708
#   07    马          horse       600      54       55       709
#   08    羊          goat        598      55       55       708
#   09    猴          monkey      599      54       55       708
#   10    鸡          rooster     600      54       55       709
#   11    狗          dog         600      54       55       709
#   12    猪          pig         599      54       55       708
#   合计  -           -           7194     650      660      8504
#
# 尝试的模型：VGG16 / ResNet18 / ResNet50 / MobileNetV2（均为 ImageNet 预训练）
# 结构微调：统一分类头 + ResNet 末端 SE-Block；并对比 ReLU/GELU、Dropout、
#           全连接层宽度、冻结主干 vs 全量微调。
# 损失函数：CrossEntropyLoss（多分类交叉熵，内部含 Softmax）
#
# 最终最优模型结论：E08 ResNet18（Adam，lr=1e-4，20 Epochs）
#   测试集 Accuracy = 93.18%，Macro-Precision = 93.35%，
#   Macro-Recall = 93.18%，Macro-F1 = 93.20%
#   权重文件：checkpoints/E08_resnet18.pth
#   次优：E04 MobileNetV2 92.73%，E06 ResNet18+SGD(lr=1e-3) 92.58%，
#         E14 VGG16+Adam(lr=1e-4) 92.12%。
# 学习率敏感性结论：E01 VGG16 在 Adam lr=1e-3 下仅 57.27%（训练/验证曲线
#   仍上升，属未收敛负面对照）；E14 仅把学习率降到 1e-4，测试准确率提升到
#   92.12%（+34.85 个百分点），说明 VGG16（无 BatchNorm）对学习率高度敏感。
# =============================================================================

"""全局超参数、路径、类别映射与实验矩阵配置。"""

from pathlib import Path
import re

# -----------------------------------------------------------------------------
# 一、路径配置（全部基于本文件所在目录，避免不同机器/工作目录下路径失效）
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent          # 项目根目录 zodiac_recognition/
DATA_DIR = BASE_DIR / "data"                        # 数据集根目录
RAW_DIR = DATA_DIR / "raw"                          # 原始数据：data/raw/<类别名>/*
SPLIT_DIR = DATA_DIR / "split"                      # 划分后数据：split/{train,val,test}/<类别名>/*
CHECKPOINT_DIR = BASE_DIR / "checkpoints"           # 模型权重
RESULTS_DIR = BASE_DIR / "results"                  # 实验结果
FIGURE_DIR = RESULTS_DIR / "figures"                # 可视化图表
HISTORY_DIR = RESULTS_DIR / "history"               # 每个实验的逐 Epoch 训练记录（JSON）
METRICS_DIR = RESULTS_DIR / "metrics"               # 每个实验的测试集指标与混淆矩阵（JSON）
EXPERIMENT_RESULTS_XLSX = RESULTS_DIR / "experiment_results.xlsx"  # 实验汇总表
SPLIT_STATS_CSV = SPLIT_DIR / "dataset_stats.csv"   # 数据集划分统计表

# 首次导入配置时自动创建所有输出目录，保证脚本可在空项目下直接运行
for _dir in (RAW_DIR, SPLIT_DIR, CHECKPOINT_DIR, RESULTS_DIR, FIGURE_DIR, HISTORY_DIR, METRICS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# 二、类别映射（目录名兼容中文 / 英文 / 带编号前缀等多种命名方式）
# -----------------------------------------------------------------------------
# 文件夹规范名统一使用英文小写，避免跨系统编码问题；中文仅用于展示
CLASS_NAMES_EN = [
    "rat", "ox", "tiger", "rabbit", "dragon", "snake",
    "horse", "goat", "monkey", "rooster", "dog", "pig",
]
CLASS_NAMES_CN = ["鼠", "牛", "虎", "兔", "龙", "蛇", "马", "羊", "猴", "鸡", "狗", "猪"]
# 展示名，例如 "鼠(Rat)"，用于图表坐标轴与控制台输出
CLASS_DISPLAY = [f"{cn}({en.capitalize()})" for cn, en in zip(CLASS_NAMES_CN, CLASS_NAMES_EN)]
NUM_CLASSES = len(CLASS_NAMES_EN)

# 每个类别允许的目录别名（全部小写）。用户下载的数据集目录可能是英文、中文或常见同义词
CLASS_ALIASES = {
    "rat": ["rat", "ratt", "mouse", "鼠", "老鼠", "子鼠"],
    "ox": ["ox", "cow", "bull", "牛", "丑牛"],
    "tiger": ["tiger", "虎", "老虎", "寅虎"],
    "rabbit": ["rabbit", "hare", "bunny", "兔", "兔子", "卯兔"],
    "dragon": ["dragon", "龙", "辰龙"],
    "snake": ["snake", "serpent", "蛇", "巳蛇"],
    "horse": ["horse", "马", "午马"],
    "goat": ["goat", "sheep", "ram", "羊", "山羊", "绵羊", "未羊"],
    "monkey": ["monkey", "猴", "猴子", "申猴"],
    "rooster": ["rooster", "chicken", "hen", "cock", "鸡", "公鸡", "酉鸡"],
    "dog": ["dog", "狗", "犬", "戌狗"],
    "pig": ["pig", "boar", "hog", "猪", "亥猪"],
}


def resolve_class_index(folder_name: str):
    """把任意命名的类别文件夹解析为 0~11 的标签编号。

    支持完全匹配（rat / 鼠），也支持带编号或修饰的命名（01_rat、鼠(rat)、
    rat_01），解析失败返回 None（由 dataset.py 打印警告并跳过）。
    """
    name = folder_name.strip().lower()
    # 按非字母/数字/汉字字符切分成 token，例如 "鼠(rat)" -> ["鼠", "rat"]
    tokens = [t for t in re.split(r"[^0-9a-zA-Z\u4e00-\u9fff]+", name) if t]
    if not tokens:
        return None
    for idx, en in enumerate(CLASS_NAMES_EN):
        for alias in CLASS_ALIASES[en]:
            if alias.lower() in tokens:
                return idx
    return None


# -----------------------------------------------------------------------------
# 三、数据划分与预处理超参数
# -----------------------------------------------------------------------------
# 注意：当前 data/split 来自 Kaggle 原始划分，未使用本比例；仅在 data/raw 上
# 运行 dataset.py 重新划分时才会生效（会覆盖当前 data/split）。
SPLIT_RATIO = (0.70, 0.15, 0.15)     # (train, val, test)，按类别分层后逐类切分
SEED = 42                            # 全局随机种子（划分、初始化、打乱、增强）
IMG_SIZE = 224                       # 网络输入分辨率，与 ImageNet 预训练一致
IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ImageNet 均值与标准差：预训练模型要求输入按此标准化（RGB 三通道）
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# 训练集增强参数（验证/测试集不做随机增强，保证评估可复现）
RRC_SCALE = (0.7, 1.0)               # RandomResizedCrop 面积采样范围
RRC_RATIO = (3.0 / 4.0, 4.0 / 3.0)   # RandomResizedCrop 宽高比采样范围
ROTATION_DEGREES = 15                # RandomRotation 最大角度（±15°）
COLOR_JITTER = dict(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)

# -----------------------------------------------------------------------------
# 四、训练默认超参数
# -----------------------------------------------------------------------------
BATCH_SIZE = 32                      # 默认批大小（实验矩阵可单独覆盖）
EPOCHS = 20                          # 默认训练轮数（实验矩阵可单独覆盖）
NUM_WORKERS = 0                      # Windows 下建议 0，避免多进程 DataLoader 启动问题
PRETRAINED = True                    # 是否加载 ImageNet 预训练骨干
DEVICE = "auto"                      # "auto" / "cuda" / "cpu"
WEIGHT_DECAY = 1e-4                  # 默认 L2 正则系数（AdamW 实验单独设为 1e-2）
LR_STEP_SIZE = 5                     # StepLR：每 5 个 Epoch 衰减一次
LR_STEP_GAMMA = 0.1                  # StepLR：衰减倍率
TOP_K = 3                            # 演示脚本展示的候选类别数
NUM_CLASSES_OUTPUT = 12              # 输出层神经元数（与生肖类别数一致）

# -----------------------------------------------------------------------------
# 五、模型与实验维度显示名
# -----------------------------------------------------------------------------
MODEL_DISPLAY = {
    "vgg16": "VGG16",
    "resnet18": "ResNet18",
    "resnet50": "ResNet50",
    "mobilenet_v2": "MobileNetV2",
}
OPTIMIZER_DISPLAY = {
    "sgd": "SGD(Momentum=0.9)",
    "adam": "Adam",
    "adamw": "AdamW",
}
ACTIVATION_DISPLAY = {
    "relu": "ReLU",
    "gelu": "GELU",
    "leaky_relu": "LeakyReLU",
}
SCHEDULER_DISPLAY = {
    "step": "StepLR",
    "cosine": "CosineAnnealingLR",
}


def describe_modification(exp: dict) -> str:
    """生成「是否修改结构及方式」字段的文字描述，写入 Excel 汇总表。"""
    act = ACTIVATION_DISPLAY[exp["activation"]]
    parts = [
        f"分类头改为 Linear->BatchNorm1d->{act}->Dropout({exp['dropout']})"
        f"->Linear({NUM_CLASSES_OUTPUT})，隐层宽度 {exp['head_width']}"
    ]
    if exp["se_block"]:
        parts.append("ResNet 末端引入 SE-Block 通道注意力")
    if exp["freeze_backbone"]:
        parts.append("冻结主干网络，仅训练分类头")
    else:
        parts.append("全量微调")
    return "；".join(parts)


# -----------------------------------------------------------------------------
# 六、实验矩阵（14 组，覆盖模型/优化器/学习率/调度器/激活函数/Dropout/
#     分类头宽度/SE 注意力/冻结主干等维度，满足「>=10 次有效尝试」要求）
#     E01 为 VGG16 在高学习率 Adam 1e-3 下的负面对照；
#     E14 为同一 VGG16 改用低学习率 Adam 1e-4 的调参对照，用于验证学习率敏感性。
#     每个字段含义：
#       model           骨干网络名称
#       optimizer       sgd / adam / adamw
#       lr              初始学习率
#       scheduler       step / cosine
#       activation      分类头激活函数 relu / gelu / leaky_relu
#       dropout         分类头 Dropout 比例
#       head_width      分类头隐层宽度（全连接层神经元数）
#       se_block        是否在 ResNet 末端加入 SE-Block
#       freeze_backbone 是否冻结骨干，仅微调分类头
#       weight_decay    L2 正则系数
# -----------------------------------------------------------------------------
EXPERIMENTS = [
    {
        "id": "E01",
        "desc": "VGG16 基线（Adam + CosineAnnealingLR）",
        "model": "vgg16", "optimizer": "adam", "lr": 1e-3,
        "batch_size": BATCH_SIZE, "epochs": EPOCHS, "scheduler": "cosine",
        "activation": "relu", "dropout": 0.5, "head_width": 512,
        "se_block": False, "freeze_backbone": False, "weight_decay": WEIGHT_DECAY,
    },
    {
        "id": "E02",
        "desc": "ResNet18 基线（Adam + CosineAnnealingLR）",
        "model": "resnet18", "optimizer": "adam", "lr": 1e-3,
        "batch_size": BATCH_SIZE, "epochs": EPOCHS, "scheduler": "cosine",
        "activation": "relu", "dropout": 0.5, "head_width": 512,
        "se_block": False, "freeze_backbone": False, "weight_decay": WEIGHT_DECAY,
    },
    {
        "id": "E03",
        "desc": "ResNet50 深层残差网络对比",
        "model": "resnet50", "optimizer": "adam", "lr": 1e-3,
        "batch_size": BATCH_SIZE, "epochs": EPOCHS, "scheduler": "cosine",
        "activation": "relu", "dropout": 0.5, "head_width": 512,
        "se_block": False, "freeze_backbone": False, "weight_decay": WEIGHT_DECAY,
    },
    {
        "id": "E04",
        "desc": "MobileNetV2 轻量化网络对比",
        "model": "mobilenet_v2", "optimizer": "adam", "lr": 1e-3,
        "batch_size": BATCH_SIZE, "epochs": EPOCHS, "scheduler": "cosine",
        "activation": "relu", "dropout": 0.5, "head_width": 512,
        "se_block": False, "freeze_backbone": False, "weight_decay": WEIGHT_DECAY,
    },
    {
        "id": "E05",
        "desc": "ResNet18 + SGD 高学习率 1e-2（StepLR）",
        "model": "resnet18", "optimizer": "sgd", "lr": 1e-2,
        "batch_size": BATCH_SIZE, "epochs": EPOCHS, "scheduler": "step",
        "activation": "relu", "dropout": 0.5, "head_width": 512,
        "se_block": False, "freeze_backbone": False, "weight_decay": WEIGHT_DECAY,
    },
    {
        "id": "E06",
        "desc": "ResNet18 + SGD 学习率 1e-3（StepLR，与 E05 对比学习率）",
        "model": "resnet18", "optimizer": "sgd", "lr": 1e-3,
        "batch_size": BATCH_SIZE, "epochs": EPOCHS, "scheduler": "step",
        "activation": "relu", "dropout": 0.5, "head_width": 512,
        "se_block": False, "freeze_backbone": False, "weight_decay": WEIGHT_DECAY,
    },
    {
        "id": "E07",
        "desc": "ResNet18 + AdamW（weight_decay=1e-2）",
        "model": "resnet18", "optimizer": "adamw", "lr": 1e-3,
        "batch_size": BATCH_SIZE, "epochs": EPOCHS, "scheduler": "cosine",
        "activation": "relu", "dropout": 0.5, "head_width": 512,
        "se_block": False, "freeze_backbone": False, "weight_decay": 1e-2,
    },
    {
        "id": "E08",
        "desc": "ResNet18 + Adam 低学习率 1e-4",
        "model": "resnet18", "optimizer": "adam", "lr": 1e-4,
        "batch_size": BATCH_SIZE, "epochs": EPOCHS, "scheduler": "cosine",
        "activation": "relu", "dropout": 0.5, "head_width": 512,
        "se_block": False, "freeze_backbone": False, "weight_decay": WEIGHT_DECAY,
    },
    {
        "id": "E09",
        "desc": "ResNet18 + GELU 激活函数（对比 ReLU）",
        "model": "resnet18", "optimizer": "adam", "lr": 1e-3,
        "batch_size": BATCH_SIZE, "epochs": EPOCHS, "scheduler": "cosine",
        "activation": "gelu", "dropout": 0.5, "head_width": 512,
        "se_block": False, "freeze_backbone": False, "weight_decay": WEIGHT_DECAY,
    },
    {
        "id": "E10",
        "desc": "ResNet18 + Dropout 0.2（对比 0.5）",
        "model": "resnet18", "optimizer": "adam", "lr": 1e-3,
        "batch_size": BATCH_SIZE, "epochs": EPOCHS, "scheduler": "cosine",
        "activation": "relu", "dropout": 0.2, "head_width": 512,
        "se_block": False, "freeze_backbone": False, "weight_decay": WEIGHT_DECAY,
    },
    {
        "id": "E11",
        "desc": "ResNet18 + 分类头宽度 256（对比 512）",
        "model": "resnet18", "optimizer": "adam", "lr": 1e-3,
        "batch_size": BATCH_SIZE, "epochs": EPOCHS, "scheduler": "cosine",
        "activation": "relu", "dropout": 0.5, "head_width": 256,
        "se_block": False, "freeze_backbone": False, "weight_decay": WEIGHT_DECAY,
    },
    {
        "id": "E12",
        "desc": "ResNet18 + SE-Block 通道注意力（结构修改实验）",
        "model": "resnet18", "optimizer": "adam", "lr": 1e-3,
        "batch_size": BATCH_SIZE, "epochs": EPOCHS, "scheduler": "cosine",
        "activation": "relu", "dropout": 0.5, "head_width": 512,
        "se_block": True, "freeze_backbone": False, "weight_decay": WEIGHT_DECAY,
    },
    {
        "id": "E13",
        "desc": "ResNet18 + 冻结主干仅训练分类头（迁移学习对比）",
        "model": "resnet18", "optimizer": "adam", "lr": 1e-3,
        "batch_size": BATCH_SIZE, "epochs": EPOCHS, "scheduler": "cosine",
        "activation": "relu", "dropout": 0.5, "head_width": 512,
        "se_block": False, "freeze_backbone": True, "weight_decay": WEIGHT_DECAY,
    },
    {
        "id": "E14",
        "desc": "VGG16 + Adam 低学习率 1e-4（E01 调参对照）",
        "model": "vgg16", "optimizer": "adam", "lr": 1e-4,
        "batch_size": BATCH_SIZE, "epochs": EPOCHS, "scheduler": "cosine",
        "activation": "relu", "dropout": 0.5, "head_width": 512,
        "se_block": False, "freeze_backbone": False, "weight_decay": WEIGHT_DECAY,
    },
]

# Excel 汇总表列名（顺序与答辩要求一致，train_and_eval.py 严格按此写表）
EXCEL_COLUMNS = [
    "实验编号", "模型名称", "是否修改结构及方式", "优化器", "初始学习率",
    "Batch Size", "Epochs", "激活函数", "损失函数", "训练时长(s)",
    "测试集 Accuracy", "Macro-Precision", "Macro-Recall", "Macro-F1", "权重文件路径",
]
