# -*- coding: utf-8 -*-
"""数据集划分脚本、自定义 Dataset 与数据增强。

数据集目录准备方式（把图片放入 data/raw 下的一级类别文件夹）：
    data/raw/
    ├── rat/        # 也可以是 中文名「鼠」或带编号的 01_rat
    ├── ox/
    ├── tiger/
    ├── rabbit/
    ├── dragon/
    ├── snake/
    ├── horse/
    ├── goat/
    ├── monkey/
    ├── rooster/
    ├── dog/
    └── pig/
要求：12 个类别齐全，每个类别建议 150~200 张；支持 jpg/jpeg/png/bmp/webp。
划分比例固定为 70% / 15% / 15%，按类别分层，随机种子 seed=42。

运行方式：
    python dataset.py                 # 使用默认路径 data/raw -> data/split
    python dataset.py --force         # 覆盖已有的 data/split 重新划分
"""

import argparse
import random
import shutil
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms

import config

# 网络图集偶有少量字节截断；开启 PIL 容错，避免答辩演示时因单张坏图中断。
# 已损坏到无法解码的文件在数据清洗阶段单独剔除（见 is_valid_image）。
ImageFile.LOAD_TRUNCATED_IMAGES = True


def _ensure_utf8_stdout() -> None:
    """Windows 终端下尽量以 UTF-8 输出中文，避免 GBK 编码报错。"""
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass


def is_valid_image(path: Path) -> bool:
    """用 Pillow 完整解码图片，提前剔除损坏/截断文件，避免训练中途崩溃。

    注意：Image.verify() 只检查文件头，无法发现「少几个字节」的截断图，
    因此这里直接 convert("RGB") + load() 做完整像素解码。
    """
    previous = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = False   # 校验阶段严格模式，不掩盖截断
    try:
        with Image.open(path) as img:
            img.convert("RGB").load()
        return True
    except Exception:
        return False
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = previous


def scan_raw_dataset(raw_dir: Path):
    """扫描原始数据集，返回 {类别编号: [图片路径, ...]}。

    一个类别允许对应多个同义文件夹（例如同时存在 rat/ 与 鼠/），会自动合并。
    """
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"原始数据目录不存在：{raw_dir}\n"
            "请先按 data/raw/<类别名>/ 的结构放入 12 个生肖类别的图片。"
        )

    class_dirs = {idx: [] for idx in range(config.NUM_CLASSES)}
    unknown_dirs = []
    for entry in sorted(raw_dir.iterdir()):
        if not entry.is_dir():
            continue
        idx = config.resolve_class_index(entry.name)
        if idx is None:
            unknown_dirs.append(entry.name)
            continue
        class_dirs[idx].append(entry)

    if unknown_dirs:
        print(f"[警告] 以下文件夹无法匹配到 12 生肖类别，已跳过：{unknown_dirs}")

    missing = [config.CLASS_DISPLAY[i] for i, dirs in class_dirs.items() if not dirs]
    if missing:
        raise ValueError(
            f"缺少以下类别的文件夹：{missing}\n"
            "请在 data/raw 下为每个类别建立文件夹（英文名或中文名均可）。"
        )

    images = {}
    corrupted = []
    for idx, dirs in class_dirs.items():
        files = []
        for d in dirs:
            for p in sorted(d.rglob("*")):
                if not p.is_file() or p.suffix.lower() not in config.IMG_EXTENSIONS:
                    continue
                if is_valid_image(p):
                    files.append(p)
                else:
                    corrupted.append(p)
        if not files:
            raise ValueError(f"类别 {config.CLASS_DISPLAY[idx]} 没有可用图片。")
        if len(files) < 3:
            raise ValueError(
                f"类别 {config.CLASS_DISPLAY[idx]} 仅 {len(files)} 张图片，"
                "不足以划分训练/验证/测试集（每类至少 3 张）。"
            )
        images[idx] = files

    if corrupted:
        preview = "\n  ".join(str(p) for p in corrupted[:10])
        print(f"[警告] 发现 {len(corrupted)} 张损坏/无法读取的图片，已跳过，例如：\n  {preview}")
    return images


def _calc_split_counts(n: int, ratio):
    """按比例四舍五入计算单类别的 train/val/test 数量，三者都至少 1 张。"""
    n_train = int(n * ratio[0] + 0.5)
    n_val = int(n * ratio[1] + 0.5)
    n_test = n - n_train - n_val
    if n_val < 1:
        n_val, n_train = 1, n_train - 1
    if n_test < 1:
        n_test, n_train = 1, n_train - 1
    if n_train < 1:
        raise ValueError(f"类别样本数 n={n} 过少，无法完成分层划分。")
    return n_train, n_val, n_test


def _copy_with_unique_name(src: Path, dst_dir: Path) -> Path:
    """复制图片到目标目录；若同名文件已存在则自动追加序号，避免覆盖。"""
    dst = dst_dir / src.name
    counter = 1
    while dst.exists():
        dst = dst_dir / f"{src.stem}_{counter}{src.suffix}"
        counter += 1
    shutil.copy2(src, dst)
    return dst


def split_dataset(raw_dir: Path = config.RAW_DIR,
                  out_dir: Path = config.SPLIT_DIR,
                  seed: int = config.SEED,
                  ratio=config.SPLIT_RATIO,
                  force: bool = False) -> pd.DataFrame:
    """分层划分原始数据集并复制到 out_dir/{train,val,test}，返回统计表。"""
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    print("=" * 72)
    print("开始扫描原始数据集：", raw_dir)
    images = scan_raw_dataset(raw_dir)

    # 若目标目录已有划分结果，默认拒绝覆盖，防止误删已有实验数据
    existing = []
    for split in ("train", "val", "test"):
        d = out_dir / split
        if d.exists() and any(d.iterdir()):
            existing.append(str(d))
    if existing and not force:
        raise FileExistsError(
            f"以下目录已有数据：{existing}\n"
            "如需重新划分，请加 --force 参数（会先清空 data/split）。"
        )
    if force and out_dir.exists():
        shutil.rmtree(out_dir)

    for split in ("train", "val", "test"):
        (out_dir / split).mkdir(parents=True, exist_ok=True)

    rows = []
    for idx in range(config.NUM_CLASSES):
        files = list(images[idx])
        random.Random(seed + idx).shuffle(files)   # 每个类别独立随机种子，保证可复现
        n_train, n_val, _ = _calc_split_counts(len(files), ratio)
        split_files = {
            "train": files[:n_train],
            "val": files[n_train:n_train + n_val],
            "test": files[n_train + n_val:],
        }
        for split, split_list in split_files.items():
            class_out = out_dir / split / config.CLASS_NAMES_EN[idx]
            class_out.mkdir(parents=True, exist_ok=True)
            for src in split_list:
                _copy_with_unique_name(src, class_out)

        rows.append({
            "序号": idx + 1,
            "类别(中文)": config.CLASS_NAMES_CN[idx],
            "类别(英文)": config.CLASS_NAMES_EN[idx],
            "训练集": len(split_files["train"]),
            "验证集": len(split_files["val"]),
            "测试集": len(split_files["test"]),
            "合计": len(files),
        })

    stats_path = out_dir / "dataset_stats.csv"
    stats = pd.DataFrame(rows)
    stats.loc[len(stats)] = {
        "序号": "合计",
        "类别(中文)": "12 类",
        "类别(英文)": "-",
        "训练集": int(stats["训练集"].sum()),
        "验证集": int(stats["验证集"].sum()),
        "测试集": int(stats["测试集"].sum()),
        "合计": int(stats["合计"].sum()),
    }
    stats.to_csv(stats_path, index=False, encoding="utf-8-sig")

    total = int(stats.iloc[-1]["合计"])
    n_train = int(stats.iloc[-1]["训练集"])
    n_val = int(stats.iloc[-1]["验证集"])
    n_test = int(stats.iloc[-1]["测试集"])
    print("=" * 72)
    print("数据集划分完成（按类别分层抽样，seed=%d）" % seed)
    print(f"总样本数：{total} 张  "
          f"（训练 {n_train} / 验证 {n_val} / 测试 {n_test}，"
          f"约 {n_train / total:.0%} / {n_val / total:.0%} / {n_test / total:.0%}）")
    print("-" * 72)
    print(stats.to_string(index=False))
    print("-" * 72)
    print(f"划分结果目录：{out_dir}")
    print(f"统计表已保存：{stats_path}")
    if total < 1500:
        print(f"[警告] 当前总样本数 {total} < 1500，未达到课程硬性指标，请补充数据！")
    print("=" * 72)
    return stats


def get_transforms(train: bool):
    """构建训练 / 验证测试的数据预处理流水线。

    返回值用于 PIL.Image -> Tensor[3, 224, 224] 的转换：
      - 训练集：随机裁剪、翻转、旋转、颜色抖动，提升泛化能力；
      - 验证/测试集：只做确定性的缩放与中心裁剪，保证评估可复现。
    最后统一按 ImageNet 均值方差标准化，与预训练骨干的输入分布对齐。
    """
    if train:
        return transforms.Compose([
            # 随机面积/宽高比裁剪后再缩放为 224x224，模拟拍摄距离与构图变化
            transforms.RandomResizedCrop(
                config.IMG_SIZE, scale=config.RRC_SCALE, ratio=config.RRC_RATIO
            ),
            transforms.RandomHorizontalFlip(p=0.5),          # 水平翻转，概率 0.5
            transforms.RandomRotation(degrees=config.ROTATION_DEGREES),  # ±15° 旋转
            transforms.ColorJitter(**config.COLOR_JITTER),   # 亮度/对比度/饱和度/色调扰动
            transforms.ToTensor(),                          # PIL[0,255] -> Tensor[0,1]，形状 [3,224,224]
            transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(256),                             # 短边缩放到 256
        transforms.CenterCrop(config.IMG_SIZE),             # 中心裁剪 224x224
        transforms.ToTensor(),                              # 形状 [3,224,224]
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])


class ZodiacDataset(Dataset):
    """12 生肖数据集：读取 data/split/<split>/<类别英文名>/ 下的图片。

    __getitem__ 返回：
        image: 经 transform 处理后的 FloatTensor，形状 [3, 224, 224]
        label: int，0~11，顺序与 config.CLASS_NAMES_EN 一致
    """

    def __init__(self, split_dir: Path = config.SPLIT_DIR,
                 split: str = "train", transform=None):
        if split not in ("train", "val", "test"):
            raise ValueError(f"split 必须是 train/val/test，收到：{split}")
        self.split = split
        self.transform = transform
        self.class_names = config.CLASS_NAMES_EN
        self.split_root = Path(split_dir) / split
        self.samples = []              # [(图片路径, 标签编号), ...]

        if not self.split_root.exists():
            raise FileNotFoundError(
                f"数据目录不存在：{self.split_root}\n"
                "请先运行 `python dataset.py` 完成数据集划分。"
            )

        for idx, en in enumerate(self.class_names):
            class_dir = self.split_root / en
            if not class_dir.exists():
                print(f"[警告] {split} 集缺少类别文件夹：{class_dir}")
                continue
            for p in sorted(class_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in config.IMG_EXTENSIONS:
                    self.samples.append((p, idx))

        if not self.samples:
            raise FileNotFoundError(
                f"{self.split_root} 下没有找到任何图片，请检查数据集划分结果。"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        try:
            with Image.open(path) as img:
                image = img.convert("RGB")   # 统一 3 通道：兼容 RGBA 透明图与灰度图
        except Exception as exc:
            raise RuntimeError(f"读取图片失败：{path}") from exc
        if self.transform is not None:
            image = self.transform(image)    # 输出 [3, 224, 224]
        return image, label


def main():
    _ensure_utf8_stdout()
    parser = argparse.ArgumentParser(description="12 生肖数据集分层划分")
    parser.add_argument("--raw", type=Path, default=config.RAW_DIR,
                        help="原始数据目录（默认 data/raw）")
    parser.add_argument("--out", type=Path, default=config.SPLIT_DIR,
                        help="划分输出目录（默认 data/split）")
    parser.add_argument("--seed", type=int, default=config.SEED,
                        help="随机种子（默认 42）")
    parser.add_argument("--force", action="store_true",
                        help="覆盖已有划分结果（会先清空输出目录）")
    args = parser.parse_args()
    try:
        split_dataset(args.raw, args.out, args.seed, config.SPLIT_RATIO, args.force)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"[错误] {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
