# 12 生肖图像识别（PyTorch）

基于 ImageNet 迁移学习与分类头结构微调的 12 类生肖图像分类项目，包含 **14 组控制变量实验**、完整的训练/评估/可视化流程，以及离线单图预测演示。

## 实验结果

测试集共 660 张（每类 55 张），完整记录见 [`results/experiment_results.xlsx`](results/experiment_results.xlsx)。

| 实验 | 模型 | 优化器 | 学习率 | Accuracy | Macro-F1 |
|---|---|---|---|---|---|
| E01 | VGG16 | Adam | 1e-3 | 57.27% | 57.17% |
| E02 | ResNet18 | Adam | 1e-3 | 88.64% | 88.68% |
| E03 | ResNet50 | Adam | 1e-3 | 91.67% | 91.72% |
| E04 | MobileNetV2 | Adam | 1e-3 | 92.73% | 92.76% |
| E05 | ResNet18 | SGD(Momentum=0.9) | 1e-2 | 91.52% | 91.55% |
| E06 | ResNet18 | SGD(Momentum=0.9) | 1e-3 | 92.58% | 92.62% |
| E07 | ResNet18 | AdamW | 1e-3 | 88.79% | 88.82% |
| **E08** | **ResNet18** | **Adam** | **1e-4** | **93.18%** | **93.20%** |
| E09 | ResNet18 + GELU | Adam | 1e-3 | 88.94% | 89.05% |
| E10 | ResNet18 + Dropout 0.2 | Adam | 1e-3 | 88.48% | 88.57% |
| E11 | ResNet18 + 分类头宽度 256 | Adam | 1e-3 | 88.64% | 88.71% |
| E12 | ResNet18 + SE-Block | Adam | 1e-3 | 89.39% | 89.41% |
| E13 | ResNet18 + 冻结主干 | Adam | 1e-3 | 91.36% | 91.38% |
| E14 | VGG16 | Adam | 1e-4 | 92.12% | 92.12% |

核心结论：

- 最优模型：**E08 ResNet18 + Adam 1e-4**，测试集准确率 **93.18%**，权重见 `checkpoints/E08_resnet18.pth`
- 部署性价比：**E04 MobileNetV2** 达到 92.73%，参数量仅 2.89M
- 学习率是最敏感因素；SE-Block、GELU、Dropout 在该数据规模下收益有限
- E01（VGG16 + Adam 1e-3）是未收敛负面对照；E14 仅把学习率降到 1e-4，准确率提升到 92.12%，说明 VGG16 对学习率高度敏感

## 项目结构

```text
zodiac_recognition/
├── config.py               # 超参数、类别映射、14 组实验矩阵
├── dataset.py              # 数据划分、ZodiacDataset、数据增强
├── models.py               # VGG16 / ResNet18 / ResNet50 / MobileNetV2 + SE-Block
├── train_and_eval.py       # 训练、验证、测试、Excel 自动记录
├── visualize.py            # 训练曲线、混淆矩阵、单类指标、多实验对比
├── predict_demo.py         # 单张图片离线预测演示
├── data/                   # 数据集（体积原因未提交）
├── checkpoints/            # 14 个模型权重（Git LFS）
└── results/                # Excel、图表、history/metrics
```

## 环境

- Python 3.12
- PyTorch 2.6 + CUDA（CPU 也可运行，但训练会明显变慢）
- 依赖安装：

```bash
pip install -r requirements.txt
```

## 数据集

数据来源：[Kaggle - Chinese Zodiac Signs (elderyouth)](https://www.kaggle.com/datasets/elderyouth/chinese-zodiac-signs)

- 共 8504 张，12 个类别
- 沿用数据集原始划分：train 7194 / val 650 / test 660
- 原始目录中的 `valid` 映射为 `val`，`ratt` 映射为 `rat`
- 由于体积与授权原因，本仓库不包含 `data/`；请下载后按以下结构准备：

```text
data/raw/
├── rat/  ox/  tiger/  rabbit/  dragon/  snake/
├── horse/  goat/  monkey/  rooster/  dog/  pig/
```

如果希望按 70% / 15% / 15% 重新划分：

```bash
python dataset.py --force
```

> 注意：重新划分会覆盖当前 `data/split`，需要重新训练才能保持实验可比性。

## 使用

克隆仓库并拉取 LFS 权重：

```bash
git lfs install
git clone https://github.com/linwuwuw/zodiac_recognition.git
cd zodiac_recognition
git lfs pull
```

单张图片预测（自动加载 E08 最优权重）：

```bash
python predict_demo.py
python predict_demo.py path/to/image.jpg
python predict_demo.py --dialog
```

训练与实验：

```bash
python train_and_eval.py --list-experiments
python train_and_eval.py --exp E08
python train_and_eval.py --exp all
```

生成图表：

```bash
python visualize.py
python visualize.py --exp E14
```

## 说明

- `checkpoints/` 中的 `.pth` 通过 Git LFS 管理；未安装 LFS 时克隆后需要 `git lfs pull`
- 数据集未随仓库分发，Kaggle 页面标注的许可证为 Unknown，公开发布或再分发前请自行确认授权
- 代码仅用于课程学习与研究
