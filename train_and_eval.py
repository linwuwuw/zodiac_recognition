# -*- coding: utf-8 -*-
"""训练、验证、测试主循环，并自动记录实验数据到 Excel。

运行方式（实验编号见 config.EXPERIMENTS，共 14 组）：
    python train_and_eval.py --list-experiments      # 查看实验矩阵
    python train_and_eval.py --exp E02               # 只跑指定实验
    python train_and_eval.py --exp E01,E02,E03       # 顺序跑多个实验
    python train_and_eval.py --exp all               # 跑完整实验矩阵
可选参数：
    --epochs 30 --batch-size 16 --device cuda --no-pretrained --split-dir ...
"""

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

import config
from dataset import ZodiacDataset, get_transforms
from models import build_model, count_parameters


def _ensure_utf8_stdout() -> None:
    """Windows 终端/重定向输出时尽量使用 UTF-8，避免中文乱码。"""
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass


def set_seed(seed: int) -> None:
    """固定所有随机源，保证同一实验配置可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True   # 固定输入尺寸下可加速卷积


def resolve_device(preference: str) -> torch.device:
    """解析运行设备："auto" 优先 CUDA，否则 CPU。"""
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preference)


def build_loaders(split_dir, exp: dict, num_workers: int = config.NUM_WORKERS):
    """构建训练/验证/测试 DataLoader。

    注意：分类头含 BatchNorm1d，若最后一个 batch 恰好只有 1 张图会报错，
    因此当「样本数 % batch_size == 1」时丢弃该 batch（丢失 1 张影响可忽略）。
    """
    train_ds = ZodiacDataset(split_dir, "train", get_transforms(train=True))
    val_ds = ZodiacDataset(split_dir, "val", get_transforms(train=False))
    test_ds = ZodiacDataset(split_dir, "test", get_transforms(train=False))

    batch_size = exp["batch_size"]
    remainder = len(train_ds) % batch_size
    drop_last = len(train_ds) > batch_size and remainder == 1
    pin_memory = torch.cuda.is_available()

    # 训练集增强较重，使用多进程预取；并保持 worker 常驻，省去每个 Epoch 的启动开销。
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=drop_last,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    # 验证/测试只做 Resize+CenterCrop，单进程足够，也避免 Windows 下重复派生子进程卡死
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=pin_memory)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=0, pin_memory=pin_memory)
    print(f"数据规模：训练 {len(train_ds)} | 验证 {len(val_ds)} | 测试 {len(test_ds)}")
    return train_loader, val_loader, test_loader


def build_optimizer(model: nn.Module, exp: dict):
    """按实验配置构建优化器，仅传入 requires_grad=True 的参数（支持冻结主干）。"""
    params = filter(lambda p: p.requires_grad, model.parameters())
    name = exp["optimizer"].lower()
    if name == "sgd":
        # 经典 SGD + Momentum=0.9，配合 StepLR 常用于 CNN 训练
        return torch.optim.SGD(params, lr=exp["lr"], momentum=0.9,
                               weight_decay=exp["weight_decay"])
    if name == "adam":
        return torch.optim.Adam(params, lr=exp["lr"],
                                weight_decay=exp["weight_decay"])
    if name == "adamw":
        # AdamW 将权重衰减与梯度更新解耦，正则效果更稳定
        return torch.optim.AdamW(params, lr=exp["lr"],
                                 weight_decay=exp["weight_decay"])
    raise ValueError(f"不支持的优化器：{exp['optimizer']}")


def build_scheduler(optimizer, exp: dict):
    """构建学习率调度器：StepLR 阶梯衰减或 CosineAnnealingLR 余弦退火。"""
    name = exp["scheduler"].lower()
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=config.LR_STEP_SIZE, gamma=config.LR_STEP_GAMMA
        )
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=exp["epochs"]
        )
    if name == "none":
        return None
    raise ValueError(f"不支持的调度器：{exp['scheduler']}")


def train_one_epoch(model, loader, criterion, optimizer, device):
    """训练一个 Epoch，返回（平均损失, 准确率）。"""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        # images: [B,3,224,224] FloatTensor；labels: [B] LongTensor
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)   # 清空上一步梯度，节省显存
        logits = model(images)                  # [B,3,224,224] -> [B,12]
        loss = criterion(logits, labels)        # 交叉熵损失（标量）
        loss.backward()                         # 反向传播计算梯度
        optimizer.step()                        # 更新参数

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)            # 取概率最大的类别
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device, collect_outputs: bool = False):
    """验证/测试：返回（平均损失, 准确率[, 真实标签, 预测标签, 概率矩阵]）。"""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_labels, all_preds, all_probs = [], [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)                  # [B,12]
        loss = criterion(logits, labels)
        probs = torch.softmax(logits, dim=1)    # 转成各类别概率
        preds = probs.argmax(dim=1)

        total_loss += loss.item() * labels.size(0)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        if collect_outputs:
            all_labels.append(labels.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    if collect_outputs:
        return (total_loss / total, correct / total,
                np.concatenate(all_labels), np.concatenate(all_preds),
                np.concatenate(all_probs))
    return total_loss / total, correct / total


def compute_test_metrics(y_true, y_pred):
    """计算测试集指标、混淆矩阵、每类 P/R/F1，以及最易混淆的前 5 对类别。"""
    labels = list(range(config.NUM_CLASSES))
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true, y_pred, labels=labels,
        target_names=config.CLASS_DISPLAY, digits=4, zero_division=0
    )

    # 行归一化混淆矩阵：每一行表示「真实类别」的样本被预测成各类的比例
    row_sums = cm.sum(axis=1, keepdims=True).clip(min=1)
    cm_norm = cm.astype(np.float64) / row_sums
    off_diag = cm_norm.copy()
    np.fill_diagonal(off_diag, 0.0)
    top_pairs = []
    for flat in np.argsort(off_diag, axis=None)[::-1][:5]:
        i, j = np.unravel_index(flat, off_diag.shape)
        if cm[i, j] == 0:
            continue
        top_pairs.append({
            "真实类别": config.CLASS_DISPLAY[i],
            "预测类别": config.CLASS_DISPLAY[j],
            "占该真实类别比例": round(float(cm_norm[i, j]), 4),
            "样本数": int(cm[i, j]),
        })

    per_class = [
        {
            "类别": config.CLASS_DISPLAY[i],
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
        }
        for i in range(config.NUM_CLASSES)
    ]
    return {
        "accuracy": float(acc),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "top_confused_pairs": top_pairs,
        "classification_report": report,
    }


def _format_excel(path: Path) -> None:
    """美化 Excel：表头加粗居中、按列设置宽度、冻结首行。失败不影响实验结果。"""
    try:
        from openpyxl import load_workbook
        from openpyxl.styles import Alignment, Font, PatternFill

        wb = load_workbook(path)
        ws = wb.active
        widths = {"A": 10, "B": 14, "C": 62, "D": 20, "E": 12,
                  "F": 11, "G": 9, "H": 11, "I": 18, "J": 13,
                  "K": 16, "L": 16, "M": 15, "N": 12, "O": 38}
        for col, width in widths.items():
            ws.column_dimensions[col].width = width
        header_fill = PatternFill("solid", fgColor="305496")
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center",
                                       wrap_text=True)
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(horizontal="center", vertical="center",
                                           wrap_text=True)
        ws.freeze_panes = "A2"
        wb.save(path)
    except Exception as exc:
        print(f"[警告] Excel 格式化失败（不影响结果数据）：{exc}")


def append_experiment_record(record: dict) -> None:
    """把一次实验的汇总结果写入 results/experiment_results.xlsx。

    若已存在同一「实验编号」的行，则替换该行，重复运行不会产生重复记录。
    """
    path = config.EXPERIMENT_RESULTS_XLSX
    if path.exists():
        try:
            df = pd.read_excel(path)
        except Exception:
            df = pd.DataFrame(columns=config.EXCEL_COLUMNS)
        if "实验编号" in df.columns:
            df = df[df["实验编号"].astype(str) != str(record["实验编号"])]
    else:
        df = pd.DataFrame(columns=config.EXCEL_COLUMNS)

    if df.empty:
        df = pd.DataFrame([record])
    else:
        df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
    df = df.reindex(columns=config.EXCEL_COLUMNS)
    # 按实验编号（E01、E02 ...）排序，便于答辩时顺序查阅
    exp_num = df["实验编号"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    df = df.assign(_exp_num=exp_num).sort_values("_exp_num").drop(columns="_exp_num")
    df.to_excel(path, index=False, engine="openpyxl")
    _format_excel(path)


def run_experiment(exp: dict, args, device: torch.device) -> dict:
    """完整执行一组实验：训练 -> 选最佳权重 -> 测试 -> 保存记录。"""
    exp = copy.deepcopy(exp)
    if args.epochs is not None:
        exp["epochs"] = args.epochs
    if args.batch_size is not None:
        exp["batch_size"] = args.batch_size
    eid = exp["id"]

    print("\n" + "=" * 80)
    print(f"实验 {eid} | {exp['desc']}")
    print(f"模型={config.MODEL_DISPLAY[exp['model']]} | "
          f"优化器={config.OPTIMIZER_DISPLAY[exp['optimizer']]} | lr={exp['lr']} | "
          f"batch={exp['batch_size']} | epochs={exp['epochs']} | "
          f"调度器={config.SCHEDULER_DISPLAY[exp['scheduler']]}")
    print(f"分类头：width={exp['head_width']} dropout={exp['dropout']} "
          f"激活={config.ACTIVATION_DISPLAY[exp['activation']]} | "
          f"SE={exp['se_block']} | 冻结主干={exp['freeze_backbone']}")
    print("=" * 80)

    set_seed(config.SEED)
    # 先构建数据集，尽早暴露「未划分数据 / 路径错误」等问题，避免无谓的权重下载
    train_loader, val_loader, test_loader = build_loaders(
        args.split_dir, exp, args.num_workers
    )

    pretrained = config.PRETRAINED and not args.no_pretrained
    model = build_model(
        exp["model"],
        num_classes=config.NUM_CLASSES,
        head_width=exp["head_width"],
        dropout=exp["dropout"],
        activation=exp["activation"],
        se_block=exp["se_block"],
        pretrained=pretrained,
        freeze_backbone=exp["freeze_backbone"],
    ).to(device)
    total_params, trainable_params = count_parameters(model)
    print(f"设备：{device} | 预训练：{pretrained} | "
          f"参数量：{total_params / 1e6:.2f}M "
          f"(可训练 {trainable_params / 1e6:.2f}M)")

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, exp)
    scheduler = build_scheduler(optimizer, exp)

    suffix = "_se" if exp["se_block"] else ""
    ckpt_path = config.CHECKPOINT_DIR / f"{eid}_{exp['model']}{suffix}.pth"
    history_path = config.HISTORY_DIR / f"{eid}.json"
    metrics_path = config.METRICS_DIR / f"{eid}.json"

    history = {
        "exp_id": eid,
        "experiment": exp,
        "class_names": config.CLASS_DISPLAY,
        "best_epoch": 0,
        "best_val_acc": -1.0,
        "epochs": [],
    }
    best_state = None
    best_val_acc, best_epoch = -1.0, 0
    train_start = time.time()

    for epoch in range(1, exp["epochs"] + 1):
        epoch_start = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        if scheduler is not None:
            scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
            # 保存 CPU 副本，避免占用额外显存；验证集准确率提升才覆盖
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            torch.save({
                "exp_id": eid,
                "experiment": exp,
                "model_name": exp["model"],
                "class_names_en": config.CLASS_NAMES_EN,
                "class_names_cn": config.CLASS_NAMES_CN,
                "class_names_display": config.CLASS_DISPLAY,
                "num_classes": config.NUM_CLASSES,
                "img_size": config.IMG_SIZE,
                "imagenet_mean": list(config.IMAGENET_MEAN),
                "imagenet_std": list(config.IMAGENET_STD),
                "val_acc": float(val_acc),
                "state_dict": model.state_dict(),
            }, ckpt_path)

        elapsed = time.time() - epoch_start
        history["epochs"].append({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "val_loss": float(val_loss),
            "val_acc": float(val_acc),
            "lr": float(current_lr),
            "elapsed": round(elapsed, 2),
        })
        history["best_epoch"] = best_epoch
        history["best_val_acc"] = float(best_val_acc)
        history_path.write_text(
            json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Epoch {epoch:02d}/{exp['epochs']:02d} | "
              f"train loss {train_loss:.4f} acc {train_acc * 100:6.2f}% | "
              f"val loss {val_loss:.4f} acc {val_acc * 100:6.2f}% | "
              f"lr {current_lr:.6f} | {elapsed:5.1f}s"
              + ("  <- 最佳验证准确率" if epoch == best_epoch else ""))

    train_seconds = time.time() - train_start

    # 加载验证集表现最好的权重，在测试集上只评估一次，避免信息泄露
    model.load_state_dict(best_state)
    model.eval()
    test_loss, test_acc, y_true, y_pred, y_prob = evaluate(
        model, test_loader, criterion, device, collect_outputs=True
    )
    metrics = compute_test_metrics(y_true, y_pred)
    metrics.update({
        "exp_id": eid,
        "experiment": exp,
        "best_epoch": best_epoch,
        "best_val_acc": float(best_val_acc),
        "test_loss": float(test_loss),
        "checkpoint": str(ckpt_path.relative_to(config.BASE_DIR).as_posix()),
    })
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("-" * 80)
    print(f"测试集结果：Accuracy={metrics['accuracy'] * 100:.2f}% | "
          f"Macro-P={metrics['macro_precision'] * 100:.2f}% | "
          f"Macro-R={metrics['macro_recall'] * 100:.2f}% | "
          f"Macro-F1={metrics['macro_f1'] * 100:.2f}%")
    print(f"最佳验证准确率 {best_val_acc * 100:.2f}% (Epoch {best_epoch}) | "
          f"训练耗时 {train_seconds:.1f}s | 权重：{ckpt_path}")
    print("\n分类报告（测试集）：")
    print(metrics["classification_report"])
    if metrics["top_confused_pairs"]:
        print("最易混淆的 5 对类别：")
        for rank, pair in enumerate(metrics["top_confused_pairs"], 1):
            print(f"  {rank}. 真实 {pair['真实类别']} -> 预测 {pair['预测类别']}："
                  f"{pair['占该真实类别比例'] * 100:.2f}% "
                  f"({pair['样本数']} 张)")

    record = {
        "实验编号": eid,
        "模型名称": config.MODEL_DISPLAY[exp["model"]],
        "是否修改结构及方式": config.describe_modification(exp),
        "优化器": config.OPTIMIZER_DISPLAY[exp["optimizer"]],
        "初始学习率": exp["lr"],
        "Batch Size": exp["batch_size"],
        "Epochs": exp["epochs"],
        "激活函数": config.ACTIVATION_DISPLAY[exp["activation"]],
        "损失函数": "CrossEntropyLoss",
        "训练时长(s)": round(train_seconds, 1),
        "测试集 Accuracy": round(metrics["accuracy"] * 100, 2),
        "Macro-Precision": round(metrics["macro_precision"] * 100, 2),
        "Macro-Recall": round(metrics["macro_recall"] * 100, 2),
        "Macro-F1": round(metrics["macro_f1"] * 100, 2),
        "权重文件路径": ckpt_path.relative_to(config.BASE_DIR).as_posix(),
    }
    try:
        append_experiment_record(record)
        print(f"实验记录已写入：{config.EXPERIMENT_RESULTS_XLSX}")
    except Exception as exc:
        # Excel 被占用等写入失败不应导致整个实验白跑，权重与 JSON 已落盘
        print(f"[警告] Excel 汇总表写入失败：{exc}")

    del model, optimizer, best_state
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return record


def select_experiments(arg: str):
    """解析 --exp 参数："all"、单个编号或逗号分隔的多个编号。"""
    if arg.strip().lower() == "all":
        return config.EXPERIMENTS
    mapping = {e["id"].upper(): e for e in config.EXPERIMENTS}
    selected = []
    for token in arg.split(","):
        key = token.strip().upper()
        if not key:
            continue
        if key not in mapping:
            raise ValueError(f"未知实验编号：{key}，可选：{', '.join(mapping)} 或 all")
        selected.append(mapping[key])
    if not selected:
        raise ValueError("未选择任何实验。")
    return selected


def list_experiments() -> None:
    """以表格形式打印实验矩阵，便于现场答辩说明实验设计。"""
    rows = []
    for e in config.EXPERIMENTS:
        rows.append({
            "编号": e["id"],
            "模型": config.MODEL_DISPLAY[e["model"]],
            "优化器": config.OPTIMIZER_DISPLAY[e["optimizer"]],
            "lr": e["lr"],
            "调度器": config.SCHEDULER_DISPLAY[e["scheduler"]],
            "Batch": e["batch_size"],
            "Epochs": e["epochs"],
            "激活": config.ACTIVATION_DISPLAY[e["activation"]],
            "Dropout": e["dropout"],
            "头宽度": e["head_width"],
            "SE": e["se_block"],
            "冻结": e["freeze_backbone"],
            "说明": e["desc"],
        })
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    _ensure_utf8_stdout()
    parser = argparse.ArgumentParser(description="12 生肖图像识别：训练与评估")
    parser.add_argument("--exp", type=str, default="E02",
                        help="实验编号（如 E02）、逗号分隔多个，或 all；默认 E02")
    parser.add_argument("--list-experiments", action="store_true",
                        help="打印 14 组实验矩阵后退出")
    parser.add_argument("--epochs", type=int, default=None,
                        help="覆盖实验矩阵中的训练轮数（调试用）")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="覆盖实验矩阵中的批大小（调试用）")
    parser.add_argument("--device", type=str, default=config.DEVICE,
                        choices=["auto", "cuda", "cpu"], help="运行设备")
    parser.add_argument("--split-dir", type=Path, default=config.SPLIT_DIR,
                        help="划分后数据集目录（默认 data/split）")
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS,
                        help="DataLoader 工作进程数")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="不加载 ImageNet 预训练权重（离线调试用）")
    args = parser.parse_args()

    if args.list_experiments:
        list_experiments()
        return

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("当前环境未检测到 CUDA，请改用 --device cpu 或 --device auto。")

    try:
        experiments = select_experiments(args.exp)
    except ValueError as exc:
        parser.error(str(exc))

    device = resolve_device(args.device)
    print(f"运行设备：{device} | 共 {len(experiments)} 组实验")
    start = time.time()
    for exp in experiments:
        try:
            run_experiment(exp, args, device)
        except FileNotFoundError as exc:
            print(f"[错误] {exc}")
            sys.exit(1)
    print("\n" + "=" * 80)
    print(f"全部 {len(experiments)} 组实验完成，总耗时 {time.time() - start:.1f}s")
    print(f"实验汇总表：{config.EXPERIMENT_RESULTS_XLSX}")
    print("下一步：运行 python visualize.py 生成实验图表。")
    print("=" * 80)


if __name__ == "__main__":
    main()
