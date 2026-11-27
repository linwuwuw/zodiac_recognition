# -*- coding: utf-8 -*-
"""自动化生成实验图表：训练曲线、混淆矩阵、单类别指标、多模型横向对比。

所有图表统一：白底黑字、300 DPI、大字号（标题 >= 20pt，坐标轴 >= 14pt），
用于课程报告与现场答辩投影展示。

运行方式：
    python visualize.py                  # 自动选择 Excel 中测试准确率最高的实验
    python visualize.py --exp E02        # 指定单个/多个实验（逗号分隔）
    python visualize.py --exp all        # 为所有已完成的实验生成图表
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import config


def setup_style() -> None:
    """统一图表风格：白底黑字、大字号、中文字体优先级。"""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                            "DejaVu Sans"],
        "axes.unicode_minus": False,       # 负号正常显示
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
        "text.color": "black",
        "axes.labelcolor": "black",
        "axes.edgecolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "font.size": 14,
        "axes.titlesize": 20,
        "axes.labelsize": 16,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
        "figure.dpi": 120,
    })


def _load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _set_epoch_ticks(ax, epochs) -> None:
    """Epoch 轴固定使用整数刻度，避免极短训练时自动刻度出现小数。"""
    max_epoch = max(epochs)
    if max_epoch <= 10:
        ticks = list(range(1, max_epoch + 1))
    else:
        step = max(1, int(round(max_epoch / 8)))
        ticks = list(range(0, max_epoch + 1, step))
        if ticks[-1] != max_epoch:
            ticks.append(max_epoch)
    pad = max(0.2, max_epoch * 0.02)
    ax.set_xticks(ticks)
    ax.set_xlim(1 - pad, max_epoch + pad)


def get_best_exp_id():
    """从 Excel 汇总表中选出「测试集 Accuracy」最高的实验编号。"""
    if not config.EXPERIMENT_RESULTS_XLSX.exists():
        return None
    try:
        df = pd.read_excel(config.EXPERIMENT_RESULTS_XLSX)
    except Exception:
        return None
    if df.empty or "测试集 Accuracy" not in df.columns:
        return None
    values = pd.to_numeric(df["测试集 Accuracy"], errors="coerce")
    if values.notna().sum() == 0:
        return None
    return str(df.loc[values.idxmax(), "实验编号"])


def get_all_exp_ids():
    """列出 results/history 与 results/metrics 中都有记录的实验编号。"""
    histories = {p.stem for p in config.HISTORY_DIR.glob("*.json")}
    metrics = {p.stem for p in config.METRICS_DIR.glob("*.json")}
    return sorted(histories & metrics)


def plot_curves(exp_id: str) -> Path:
    """图 1：训练/验证 Loss 与 Accuracy 随 Epoch 变化（双子图）。"""
    history = _load_json(config.HISTORY_DIR / f"{exp_id}.json")
    if history is None:
        raise FileNotFoundError(f"缺少训练记录：{config.HISTORY_DIR / (exp_id + '.json')}")

    records = history["epochs"]
    epochs = [r["epoch"] for r in records]
    train_loss = [r["train_loss"] for r in records]
    val_loss = [r["val_loss"] for r in records]
    train_acc = [r["train_acc"] * 100 for r in records]
    val_acc = [r["val_acc"] * 100 for r in records]
    best_epoch = history.get("best_epoch", 0)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    ax = axes[0]
    ax.plot(epochs, train_loss, marker="o", linewidth=2.2, label="训练集 Loss")
    ax.plot(epochs, val_loss, marker="s", linewidth=2.2, label="验证集 Loss")
    if best_epoch:
        ax.axvline(best_epoch, color="gray", linestyle="--", alpha=0.8,
                   label=f"最佳验证轮次 (Epoch {best_epoch})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("损失曲线")
    _set_epoch_ticks(ax, epochs)
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1]
    ax.plot(epochs, train_acc, marker="o", linewidth=2.2, label="训练集 Accuracy")
    ax.plot(epochs, val_acc, marker="s", linewidth=2.2, label="验证集 Accuracy")
    if best_epoch:
        ax.axvline(best_epoch, color="gray", linestyle="--", alpha=0.8,
                   label=f"最佳验证轮次 (Epoch {best_epoch})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 102)
    ax.set_title("准确率曲线")
    _set_epoch_ticks(ax, epochs)
    ax.grid(alpha=0.3)
    ax.legend()

    exp = history.get("experiment", {})
    model_name = config.MODEL_DISPLAY.get(exp.get("model", ""), exp.get("model", ""))
    fig.suptitle(f"训练过程曲线（{exp_id} · {model_name}）",
                 fontsize=22, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = config.FIGURE_DIR / f"{exp_id}_training_curves.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_confusion(exp_id: str) -> Path:
    """图 2：12x12 混淆矩阵热力图（按真实类别行归一化为百分比）。"""
    metrics = _load_json(config.METRICS_DIR / f"{exp_id}.json")
    if metrics is None:
        raise FileNotFoundError(f"缺少测试指标：{config.METRICS_DIR / (exp_id + '.json')}")

    cm = np.asarray(metrics["confusion_matrix"], dtype=np.float64)
    row_sums = cm.sum(axis=1, keepdims=True).clip(min=1)
    cm_percent = cm / row_sums * 100

    labels = config.CLASS_DISPLAY
    fig, ax = plt.subplots(figsize=(15, 13))
    sns.heatmap(
        cm_percent, annot=True, fmt=".0f", cmap="Blues", vmin=0, vmax=100,
        xticklabels=labels, yticklabels=labels, square=True,
        linewidths=0.6, linecolor="white",
        annot_kws={"fontsize": 11},
        cbar_kws={"label": "按真实类别归一化的比例 (%)"},
        ax=ax,
    )
    ax.set_xlabel("预测类别", fontsize=16)
    ax.set_ylabel("真实类别", fontsize=16)
    ax.set_title(f"混淆矩阵 · 测试集（{exp_id}，颜色 = 行归一化百分比）",
                 fontsize=20, pad=16)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=14)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=14)
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=13)
    cbar.set_label("按真实类别归一化的比例 (%)", fontsize=14)

    fig.tight_layout()
    path = config.FIGURE_DIR / f"{exp_id}_confusion_matrix.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"[{exp_id}] 最容易混淆的前 5 对类别：")
    for rank, pair in enumerate(metrics.get("top_confused_pairs", []), 1):
        print(f"  {rank}. 真实 {pair['真实类别']} -> 预测 {pair['预测类别']}："
              f"{pair['占该真实类别比例'] * 100:.2f}% ({pair['样本数']} 张)")
    return path


def plot_class_metrics(exp_id: str) -> Path:
    """图 3：12 个生肖各自的 Precision / Recall / F1 分组柱状图。"""
    metrics = _load_json(config.METRICS_DIR / f"{exp_id}.json")
    if metrics is None:
        raise FileNotFoundError(f"缺少测试指标：{config.METRICS_DIR / (exp_id + '.json')}")

    per_class = metrics["per_class"]
    names = [p["类别"] for p in per_class]
    precision = [p["precision"] * 100 for p in per_class]
    recall = [p["recall"] * 100 for p in per_class]
    f1 = [p["f1"] * 100 for p in per_class]

    x = np.arange(len(names))
    width = 0.26
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.bar(x - width, precision, width, label="Precision", color="#4C78A8")
    ax.bar(x, recall, width, label="Recall", color="#F58518")
    ax.bar(x + width, f1, width, label="F1-Score", color="#54A24B")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=14)
    ax.set_ylabel("百分比 (%)")
    ax.set_ylim(0, 108)
    ax.set_title(f"各类别 Precision / Recall / F1（{exp_id} · 测试集）",
                 fontsize=20)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    path = config.FIGURE_DIR / f"{exp_id}_class_metrics.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_comparison() -> Path:
    """图 4：基于 experiment_results.xlsx 的多实验 Accuracy 与训练时长对比。"""
    if not config.EXPERIMENT_RESULTS_XLSX.exists():
        raise FileNotFoundError(
            f"实验汇总表不存在：{config.EXPERIMENT_RESULTS_XLSX}\n"
            "请先运行 train_and_eval.py 完成至少一组实验。"
        )
    df = pd.read_excel(config.EXPERIMENT_RESULTS_XLSX)
    if df.empty:
        raise ValueError("实验汇总表为空，请先完成训练实验。")

    df = df.copy()
    df["测试集 Accuracy"] = pd.to_numeric(df["测试集 Accuracy"], errors="coerce")
    df["训练时长(s)"] = pd.to_numeric(df["训练时长(s)"], errors="coerce")
    df = df.dropna(subset=["测试集 Accuracy"]).sort_values("实验编号")

    def _short_optimizer(name: str) -> str:
        return str(name).replace("(Momentum=0.9)", "")

    labels = [
        f"{row['实验编号']}\n{row['模型名称']}\n{_short_optimizer(row['优化器'])}"
        for _, row in df.iterrows()
    ]
    acc = df["测试集 Accuracy"].tolist()
    times = df["训练时长(s)"].fillna(0).tolist()
    best_acc = max(acc) if acc else 0
    colors = ["#2CA02C" if v == best_acc else "#4C78A8" for v in acc]

    fig, axes = plt.subplots(2, 1, figsize=(18, 13))
    bars = axes[0].bar(labels, acc, color=colors, width=0.6)
    axes[0].bar_label(bars, fmt="%.2f", padding=3, fontsize=14)
    axes[0].set_ylabel("测试集 Accuracy (%)")
    axes[0].set_ylim(0, 108)
    axes[0].set_title("多模型 / 多优化器 / 多超参数测试准确率对比"
                      "（绿色柱为当前最优）", fontsize=20)
    axes[0].tick_params(axis="x", labelsize=14)
    axes[0].grid(axis="y", alpha=0.3)

    bars = axes[1].bar(labels, times, color="#F58518", width=0.6)
    axes[1].bar_label(bars, fmt="%.1f", padding=3, fontsize=14)
    axes[1].set_ylabel("训练时长 (s)")
    axes[1].set_title("各实验训练耗时对比", fontsize=20)
    axes[1].tick_params(axis="x", labelsize=14)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    path = config.FIGURE_DIR / "model_comparison.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def main():
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="生成 12 生肖实验可视化图表")
    parser.add_argument("--exp", type=str, default="best",
                        help="best（默认）/ all / 单个或多个实验编号（逗号分隔）")
    parser.add_argument("--skip-comparison", action="store_true",
                        help="不生成多模型横向对比图")
    args = parser.parse_args()

    setup_style()
    arg = args.exp.strip().lower()
    if arg == "all":
        exp_ids = get_all_exp_ids()
        if not exp_ids:
            parser.error("results/history 下没有实验记录，请先运行 train_and_eval.py。")
    elif arg == "best":
        best = get_best_exp_id()
        if best is None:
            parser.error("无法从 experiment_results.xlsx 读取最优实验，"
                         "请先完成训练实验或改用 --exp <实验编号>。")
        exp_ids = [best]
        print(f"自动选择测试集最优实验：{best}")
    else:
        exp_ids = [token.strip().upper() for token in args.exp.split(",")
                   if token.strip()]
        if not exp_ids:
            parser.error("未指定任何实验编号。")

    for exp_id in exp_ids:
        print(f"\n===== 生成实验 {exp_id} 的图表 =====")
        try:
            print("训练曲线：", plot_curves(exp_id))
        except Exception as exc:
            print(f"[跳过] 训练曲线生成失败：{exc}")
        try:
            print("混淆矩阵：", plot_confusion(exp_id))
        except Exception as exc:
            print(f"[跳过] 混淆矩阵生成失败：{exc}")
        try:
            print("单类别指标：", plot_class_metrics(exp_id))
        except Exception as exc:
            print(f"[跳过] 单类别指标生成失败：{exc}")

    if not args.skip_comparison:
        print("\n===== 生成多模型横向对比图 =====")
        try:
            print("横向对比：", plot_comparison())
        except Exception as exc:
            print(f"[跳过] 横向对比图生成失败：{exc}")

    print(f"\n所有图表已输出到：{config.FIGURE_DIR}")


if __name__ == "__main__":
    main()
