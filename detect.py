"""
鸟类识别检测系统 - 命令行检测脚本
功能:使用训练好的 YOLOv8 模型对图片/文件夹/视频/摄像头进行鸟类检测

用法:
    # 检测单张图片
    python detect.py --source image.jpg

    # 检测整个文件夹
    python detect.py --source images/

    # 检测视频
    python detect.py --source video.mp4

    # 摄像头实时检测(编号 0 为默认摄像头,按 q 退出)
    python detect.py --source 0

    # 指定权重、置信度和设备
    python detect.py --source image.jpg --weights runs/bird_detect/weights/best.pt --conf 0.5 --device 0
"""

import argparse
import os
import time
from pathlib import Path

import torch
from ultralytics import YOLO

from bird_classes import format_label, to_cn

PROJECT_ROOT = Path(__file__).parent
DEFAULT_WEIGHTS = PROJECT_ROOT / "runs" / "bird_detect" / "weights" / "best.pt"


def default_device():
    return 0 if torch.cuda.is_available() else "cpu"


def detect(source, weights, conf_threshold=0.25,
           save_dir=str(PROJECT_ROOT / "detect_results"), device=None, imgsz=640):
    """执行目标检测并输出统计信息。"""
    print("=" * 60)
    print("    基于 YOLOv8 的鸟类识别检测系统 - 目标检测")
    print("=" * 60)

    if not os.path.exists(weights):
        print(f"错误:模型权重文件不存在 -> {weights}")
        print("请先运行: python train.py")
        return None

    # 摄像头编号转换:"0" -> 0
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    device = default_device() if device is None else device

    print(f"\n正在加载模型: {weights}")
    model = YOLO(str(weights))

    names = getattr(model, "names", {}) or {}
    print("模型类别:")
    for idx, name in sorted(names.items()):
        print(f"  [{idx:2d}] {format_label(name)}")

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    print(f"\n输入源:   {source}")
    print(f"置信度:   {conf_threshold}")
    print(f"设备:     {device}")
    print(f"图像尺寸: {imgsz}")
    print(f"输出目录: {save_path / 'result'}\n")

    started = time.time()
    results = model.predict(
        source=source,
        conf=conf_threshold,
        imgsz=imgsz,
        device=device,
        save=True,
        save_txt=True,
        project=str(save_path),
        name="result",
        exist_ok=True,
        verbose=True,
    )
    elapsed = time.time() - started

    # ==================== 统计 ====================
    print("\n" + "=" * 60)
    print("    检测结果统计")
    print("=" * 60)

    total_objects = 0
    class_counts = {}
    image_count = 0

    for result in results:
        image_count += 1
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            continue
        for box in boxes:
            cls_id = int(box.cls)
            cls_name = names.get(cls_id, str(cls_id))
            cn_name = to_cn(cls_name)
            conf = float(box.conf)

            info = class_counts.setdefault(cn_name, {"count": 0, "conf": 0.0})
            info["count"] += 1
            info["conf"] += conf
            total_objects += 1

    if total_objects:
        print(f"\n共处理 {image_count} 个输入,检测到 {total_objects} 个目标:")
        for name, info in sorted(class_counts.items(), key=lambda kv: -kv[1]["count"]):
            avg_conf = info["conf"] / info["count"]
            print(f"  {name}: {info['count']} 个 (平均置信度 {avg_conf:.2f})")
    else:
        print(f"\n共处理 {image_count} 个输入,未检测到鸟类目标。")

    print(f"\n总用时: {elapsed:.2f} 秒")
    print(f"结果已保存至: {save_path / 'result'}")

    return results


def parse_args():
    parser = argparse.ArgumentParser(description="基于 YOLOv8 的鸟类识别检测系统")
    parser.add_argument(
        "--source",
        required=True,
        help="输入源:图片路径、文件夹、视频路径或摄像头编号(0)",
    )
    parser.add_argument(
        "--weights",
        default=str(DEFAULT_WEIGHTS),
        help=f"模型权重路径 (默认: {DEFAULT_WEIGHTS})",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值 (默认: 0.25)")
    parser.add_argument("--imgsz", type=int, default=640, help="推理图像尺寸 (默认: 640)")
    parser.add_argument("--device", default=None, help="推理设备,如 0 或 cpu (默认自动)")
    parser.add_argument(
        "--save-dir",
        default=str(PROJECT_ROOT / "detect_results"),
        help="结果保存目录 (默认: detect_results)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    detect(
        source=args.source,
        weights=args.weights,
        conf_threshold=args.conf,
        save_dir=args.save_dir,
        device=args.device,
        imgsz=args.imgsz,
    )
