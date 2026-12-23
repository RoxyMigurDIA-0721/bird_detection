"""
鸟类识别检测系统 - 模型训练脚本
功能:使用 YOLOv8 训练 16 类鸟类目标检测模型

用法:
    python train.py
    python train.py --epochs 100 --batch 16 --imgsz 640
    python train.py --model yolov8s.pt --device 0
"""

import argparse
import os
from datetime import datetime
from pathlib import Path

import torch
from ultralytics import YOLO

# ==================== 默认训练配置 ====================
PROJECT_ROOT = Path(__file__).parent
DATA_YAML = PROJECT_ROOT / "data" / "bird.yaml"
DEFAULT_MODEL = "yolov8n.pt"   # Nano 版本,轻量且检测速度快

USE_CUDA = torch.cuda.is_available()
DEVICE = 0 if USE_CUDA else "cpu"
DEVICE_NAME = torch.cuda.get_device_name(0) if USE_CUDA else "CPU"

EPOCHS = 100          # 训练轮次
BATCH_SIZE = 16 if USE_CUDA else 8
IMG_SIZE = 640        # 输入图像尺寸
LEARNING_RATE = 0.01  # 初始学习率
PATIENCE = 20         # 连续 N 轮无提升则早停
WORKERS = 4 if USE_CUDA else 0  # Windows 下 GPU 训练用 4 个数据加载线程
SAVE_DIR = PROJECT_ROOT / "runs"


def check_dataset():
    """检查数据集配置和图片是否就绪。"""
    if not DATA_YAML.exists():
        print(f"错误:数据集配置文件不存在 -> {DATA_YAML}")
        print("请先运行: python download_dataset.py")
        return False

    train_imgs = PROJECT_ROOT / "data" / "images" / "train"
    val_imgs = PROJECT_ROOT / "data" / "images" / "val"
    train_count = len(list(train_imgs.glob("*"))) if train_imgs.exists() else 0
    val_count = len(list(val_imgs.glob("*"))) if val_imgs.exists() else 0

    if train_count == 0:
        print("错误:训练集为空,请先运行 python download_dataset.py")
        return False

    print(f"\n数据集检查通过:训练集 {train_count} 张,验证集 {val_count} 张")
    return True


def write_metrics(best_model, metrics, train_config, run_dir):
    """把训练配置和评估指标写入文本文件,便于写报告/复盘。"""
    metrics_path = Path(run_dir) / "metrics.txt"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "鸟类检测模型训练结果",
        "=" * 50,
        f"训练时间:   {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"设备:       {DEVICE_NAME}",
        f"基础模型:   {train_config['model']}",
        f"训练轮次:   {train_config['epochs']}",
        f"批次大小:   {train_config['batch']}",
        f"图像尺寸:   {train_config['imgsz']}",
        f"最佳权重:   {best_model}",
        "",
        "验证集指标:",
        f"  mAP@50:     {metrics.box.map50:.4f}",
        f"  mAP@50-95:  {metrics.box.map:.4f}",
        f"  Precision:  {metrics.box.mp:.4f}",
        f"  Recall:     {metrics.box.mr:.4f}",
    ]

    # 各类别 mAP@50-95
    try:
        names = metrics.names
        maps = metrics.box.maps
        lines += ["", "各类别 mAP@50-95:"]
        for idx, map_value in enumerate(maps):
            lines.append(f"  [{idx:2d}] {names.get(idx, idx)}: {map_value:.4f}")
    except Exception:
        pass

    metrics_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return metrics_path


def train(args):
    """执行模型训练。"""
    print("=" * 60)
    print("    基于 YOLOv8 的鸟类识别检测系统 - 模型训练")
    print("=" * 60)

    if not check_dataset():
        return None

    batch = args.batch or BATCH_SIZE
    workers = args.workers if args.workers is not None else WORKERS
    device = args.device if args.device is not None else DEVICE

    print(f"\n运行设备: {DEVICE_NAME} (device={device})")
    if not USE_CUDA:
        print("提示:未检测到可用 CUDA,将使用 CPU 训练,速度会明显更慢。")

    print("\n训练配置:")
    print(f"  基础模型:   {args.model}")
    print(f"  数据集配置: {DATA_YAML}")
    print(f"  训练轮次:   {args.epochs}")
    print(f"  批次大小:   {batch}")
    print(f"  图像尺寸:   {args.imgsz}")
    print(f"  学习率:     {args.lr}")
    print(f"  早停耐心值: {args.patience}")
    print(f"  数据线程:   {workers}")
    print(f"  保存目录:   {SAVE_DIR / args.name}")

    print(f"\n正在加载基础模型 {args.model}...")
    model = YOLO(args.model)

    print("\n开始训练...\n")
    model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        batch=batch,
        imgsz=args.imgsz,
        lr0=args.lr,
        patience=args.patience,
        workers=workers,
        device=device,
        project=str(SAVE_DIR),
        name=args.name,
        exist_ok=True,
        amp=USE_CUDA,
        cache=True,
        plots=True,
        # 数据增强参数
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        verbose=True,
    )

    run_dir = SAVE_DIR / args.name
    best_model = run_dir / "weights" / "best.pt"
    last_model = run_dir / "weights" / "last.pt"

    print("\n" + "=" * 60)
    print("    训练完成")
    print("=" * 60)
    print(f"  最佳模型: {best_model}")
    print(f"  最终模型: {last_model}")

    if not best_model.exists():
        print("警告:未找到 best.pt,训练可能异常结束。")
        return None

    print("\n正在使用最佳权重验证模型性能...")
    best = YOLO(str(best_model))
    metrics = best.val(
        data=str(DATA_YAML),
        imgsz=args.imgsz,
        batch=batch,
        device=device,
        workers=workers,
        plots=True,
    )

    metrics_path = write_metrics(
        best_model,
        metrics,
        {
            "model": args.model,
            "epochs": args.epochs,
            "batch": batch,
            "imgsz": args.imgsz,
        },
        run_dir,
    )

    print("\n验证结果:")
    print(f"  mAP@50:     {metrics.box.map50:.4f}")
    print(f"  mAP@50-95:  {metrics.box.map:.4f}")
    print(f"  Precision:  {metrics.box.mp:.4f}")
    print(f"  Recall:     {metrics.box.mr:.4f}")
    print(f"\n指标已保存: {metrics_path}")
    return best_model


def parse_args():
    parser = argparse.ArgumentParser(description="训练 YOLOv8 鸟类检测模型")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="基础模型,如 yolov8n.pt / yolov8s.pt")
    parser.add_argument(
        "--name",
        default="bird_detect",
        help="训练输出子目录名(默认 bird_detect,对比实验可另起名称避免覆盖)",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch", type=int, default=None, help="默认 GPU 16 / CPU 8")
    parser.add_argument("--imgsz", type=int, default=IMG_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--device",
        default=None,
        help="训练设备,0 表示第一块 GPU,cpu 表示 CPU(默认自动选择)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    best_model_path = train(parse_args())
    if best_model_path:
        print("\n训练结束,可运行:")
        print(f"  python detect.py --source <图片路径> --weights {best_model_path}")
        print("  python main.py")
