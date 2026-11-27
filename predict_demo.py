# -*- coding: utf-8 -*-
"""终极答辩演示脚本：输入任意单张图片，输出预测生肖与置信度。

使用方式（三种任选其一）：
    python predict_demo.py 图片路径.jpg         # 命令行直接指定
    python predict_demo.py                      # 不传路径，自动弹出文件选择框
    python predict_demo.py --dialog             # 强制弹窗选择图片
    （也可把图片直接拖拽到脚本图标上，路径会作为命令行参数传入）

可选参数：
    --weights checkpoints/E02_resnet18.pth      # 指定权重；默认自动选择 Excel 中最优
    --no-show                                   # 只输出控制台结果，不弹 Matplotlib 窗口
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

import config
from dataset import get_transforms
from models import build_model


def _ensure_utf8_stdout() -> None:
    """Windows 终端下尽量以 UTF-8 输出中文与条形字符。"""
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass


def setup_style() -> None:
    """图表白底黑字、大字号，保证投影仪可读。"""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                            "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
        "text.color": "black",
        "axes.labelcolor": "black",
        "axes.edgecolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "font.size": 15,
        "axes.labelsize": 17,
        "axes.titlesize": 20,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
    })


def resolve_device(preference: str) -> torch.device:
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preference)


def choose_image(cli_path: str):
    """确定待预测图片：优先命令行路径，否则弹出 tkinter 文件选择框。"""
    if cli_path:
        path = Path(cli_path)
        if not path.exists():
            raise FileNotFoundError(f"图片不存在：{path}")
        return path

    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception as exc:
        raise RuntimeError(
            f"无法导入 tkinter 文件选择框（{exc}），请改用命令行传入图片路径。"
        ) from exc

    root = tk.Tk()
    root.withdraw()                      # 隐藏主窗口，只显示选择框
    selected = filedialog.askopenfilename(
        title="请选择一张生肖图片",
        filetypes=[
            ("图片文件", "*.jpg *.jpeg *.png *.bmp *.webp"),
            ("所有文件", "*.*"),
        ],
    )
    root.destroy()
    if not selected:
        print("未选择图片，演示结束。")
        sys.exit(0)
    return Path(selected)


def resolve_weights(cli_weights: str):
    """确定权重文件：命令行 > Excel 中最优实验 > checkpoints 下最新文件。"""
    if cli_weights:
        path = Path(cli_weights)
        if not path.exists():
            alt = config.BASE_DIR / path
            if alt.exists():
                path = alt
            else:
                raise FileNotFoundError(f"权重文件不存在：{cli_weights}")
        return path

    if config.EXPERIMENT_RESULTS_XLSX.exists():
        try:
            df = pd.read_excel(config.EXPERIMENT_RESULTS_XLSX)
            df["测试集 Accuracy"] = pd.to_numeric(
                df["测试集 Accuracy"], errors="coerce"
            )
            df = df.dropna(subset=["测试集 Accuracy"])
            if not df.empty:
                best_row = df.loc[df["测试集 Accuracy"].idxmax()]
                rel_path = Path(str(best_row["权重文件路径"]))
                candidate = rel_path if rel_path.is_absolute() else config.BASE_DIR / rel_path
                if candidate.exists():
                    print(f"自动选择最优实验 {best_row['实验编号']} 的权重"
                          f"（测试集 Accuracy {best_row['测试集 Accuracy']:.2f}%）")
                    return candidate
                print(f"[警告] Excel 记录的权重不存在：{candidate}")
        except Exception as exc:
            print(f"[警告] 读取实验汇总表失败：{exc}")

    checkpoints = sorted(config.CHECKPOINT_DIR.glob("*.pth"),
                         key=lambda p: p.stat().st_mtime, reverse=True)
    if checkpoints:
        print(f"[提示] 使用 checkpoints 下最新的权重：{checkpoints[0].name}")
        return checkpoints[0]
    raise FileNotFoundError(
        "未找到任何模型权重，请先运行 `python train_and_eval.py --exp E02` 完成训练。"
    )


def load_model(weights_path: Path, device: torch.device):
    """根据权重文件中保存的实验元数据重建网络，并加载参数。"""
    try:
        # PyTorch 2.6 起 torch.load 默认 weights_only=True；显式指定以兼容不同版本
        checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(weights_path, map_location=device)

    exp = checkpoint.get("experiment", {})
    model_name = checkpoint.get("model_name", exp.get("model", "resnet18"))
    model = build_model(
        model_name,
        num_classes=checkpoint.get("num_classes", config.NUM_CLASSES),
        head_width=exp.get("head_width", 512),
        dropout=exp.get("dropout", 0.5),
        activation=exp.get("activation", "relu"),
        se_block=exp.get("se_block", False),
        pretrained=False,          # 演示阶段直接加载本地权重，不下载预训练模型
        freeze_backbone=False,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint


def predict(model, image: Image.Image, device: torch.device, topk: int):
    """单张图片推理，返回（Top-K 标签编号, Top-K 概率）。"""
    transform = get_transforms(train=False)
    tensor = transform(image).unsqueeze(0).to(device)   # [1,3,224,224]
    with torch.no_grad():
        logits = model(tensor)                          # [1,12]
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()  # [12]
    order = np.argsort(probs)[::-1][:topk]
    return order, probs[order]


def print_console_result(image_path: Path, weights_path: Path,
                         checkpoint: dict, top_indices, top_probs) -> None:
    """控制台大排版输出：预测结果、置信度、Top-K 候选分布。"""
    display_all = checkpoint.get("class_names_display", config.CLASS_DISPLAY)
    exp_id = checkpoint.get("exp_id", "-")
    model_name = config.MODEL_DISPLAY.get(
        checkpoint.get("model_name", ""), checkpoint.get("model_name", "-")
    )
    top1_name = display_all[int(top_indices[0])]
    top1_prob = float(top_probs[0])

    line = "=" * 64
    print("\n" + line)
    print("            12 生肖图像识别 · 离线预测结果")
    print(line)
    print(f"图片路径 : {image_path}")
    print(f"模型权重 : {weights_path.name}  ({exp_id} · {model_name})")
    print("-" * 64)
    print(f"最终预测 : {top1_name}")
    print(f"置信度   : {top1_prob * 100:.2f}%")
    print("-" * 64)
    print("Top-%d 候选类别：" % len(top_indices))
    for rank, (idx, prob) in enumerate(zip(top_indices, top_probs), 1):
        bar = "█" * int(round(float(prob) * 30))
        print(f"  {rank}. {display_all[int(idx)]:<16s} {float(prob) * 100:6.2f}%  {bar}")
    print(line + "\n")


def show_figure(image: Image.Image, top_indices, top_probs, checkpoint: dict) -> None:
    """Matplotlib 弹窗：左侧原图，右侧 Top-K 置信度横向条形图。"""
    display_all = checkpoint.get("class_names_display", config.CLASS_DISPLAY)
    names = [display_all[int(i)] for i in top_indices]
    probs = [float(p) for p in top_probs]
    colors = ["#D62728" if rank == 0 else "#4C78A8" for rank in range(len(names))]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    axes[0].imshow(image)
    axes[0].axis("off")
    axes[0].set_title("输入图像")

    y_pos = np.arange(len(names))[::-1]     # 让 Top-1 显示在最上方
    bars = axes[1].barh(y_pos, probs, color=colors, height=0.55)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(names)
    axes[1].set_xlim(0, 1.15)
    axes[1].set_xlabel("置信度")
    axes[1].set_title(f"Top-{len(names)} 候选置信度")
    axes[1].grid(axis="x", alpha=0.3)
    for bar, prob in zip(bars, probs):
        axes[1].text(prob + 0.015, bar.get_y() + bar.get_height() / 2,
                     f"{prob * 100:.2f}%", va="center", fontsize=16,
                     fontweight="bold")

    fig.suptitle(f"预测结果：{names[0]}    置信度：{probs[0] * 100:.2f}%",
                 fontsize=24, fontweight="bold", color="black")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def main():
    _ensure_utf8_stdout()
    parser = argparse.ArgumentParser(
        description="12 生肖图像识别离线演示：单张图片预测生肖与置信度"
    )
    parser.add_argument("image", nargs="?", type=str, default=None,
                        help="待预测图片路径（支持 jpg/jpeg/png/bmp/webp）")
    parser.add_argument("--weights", type=str, default=None,
                        help="模型权重路径；默认自动选择最优实验权重")
    parser.add_argument("--dialog", action="store_true",
                        help="强制弹出文件选择框")
    parser.add_argument("--device", type=str, default=config.DEVICE,
                        choices=["auto", "cuda", "cpu"], help="运行设备")
    parser.add_argument("--topk", type=int, default=config.TOP_K,
                        help="展示前 K 个候选类别（默认 3）")
    parser.add_argument("--no-show", action="store_true",
                        help="不弹出 Matplotlib 窗口（仅控制台输出）")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("当前环境未检测到 CUDA，请改用 --device cpu 或 auto。")

    try:
        image_path = choose_image(None if args.dialog else args.image)
        weights_path = resolve_weights(args.weights)
        device = resolve_device(args.device)
        model, checkpoint = load_model(weights_path, device)

        with Image.open(image_path) as img:
            image = img.convert("RGB")      # 自动处理 RGBA 透明通道 / 灰度图
            image.load()
    except Exception as exc:
        print(f"[错误] {exc}")
        sys.exit(1)

    top_indices, top_probs = predict(model, image, device, args.topk)
    print_console_result(image_path, weights_path, checkpoint,
                         top_indices, top_probs)

    setup_style()
    fig = show_figure(image, top_indices, top_probs, checkpoint)
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
