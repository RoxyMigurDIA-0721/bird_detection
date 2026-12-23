"""
下载并处理 Caltech-UCSD Birds-200-2011 (CUB-200-2011) 数据集。

从 CUB-200-2011 中挑选 16 种常见、外观较易区分的鸟类,使用数据集自带的
边界框标注转换为标准 YOLOv8 目标检测格式:

    data/
    |-- images/train, images/val
    |-- labels/train, labels/val
    |-- bird.yaml
    |-- dataset_stats.txt

数据集主页: https://www.vision.caltech.edu/datasets/cub_200_2011/
下载地址:   https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz

用法:
    python download_dataset.py            # 下载(支持断点续传) + 解压 + 转换
    python download_dataset.py --reuse    # 复用已解压数据,只重新转换
"""

import argparse
import re
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml
from PIL import Image

from bird_classes import CANDIDATES, TARGET_CLASS_COUNT

PROJECT_ROOT = Path(__file__).parent
RAW_DIR = PROJECT_ROOT / "raw_data"
DATA_DIR = PROJECT_ROOT / "data"
TGZ_PATH = RAW_DIR / "CUB_200_2011.tgz"
CUB_ROOT = RAW_DIR / "CUB_200_2011"

# 官方源较慢,按速度优先排列镜像;文件内容相同,可跨镜像断点续传
CUB_URLS = [
    "https://media.githubusercontent.com/media/vignagajan/CUB-200-2011/main/CUB_200_2011.tgz",
    "https://vrl.sys.wakayama-u.ac.jp/class/pytorch_tutorial/datasets/CUB_200_2011.tgz",
    "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1",
]
EXPECTED_MIN_SIZE = 1_000_000_000  # 完整压缩包约 1.1 GB


def _norm(text):
    """归一化名称:仅保留小写字母和数字。"""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def _species_name(cub_class_name):
    """去掉 CUB 类别名的数字前缀,如 '017.Cardinal' -> 'Cardinal'。"""
    return re.sub(r"^\d+\.", "", cub_class_name)


def _download_from(url):
    """从单个镜像下载(支持断点续传),返回最终文件大小。"""
    existing = TGZ_PATH.stat().st_size if TGZ_PATH.exists() else 0
    if existing:
        print(f"发现未完成文件({existing / 1024**2:.1f} MB),从断点续传...")

    headers = {"User-Agent": "Mozilla/5.0"}
    if existing:
        headers["Range"] = f"bytes={existing}-"

    request = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code == 416:
            print("服务器提示文件已完整。")
            return TGZ_PATH.stat().st_size
        raise

    with response:
        if response.status == 206 and existing:
            mode = "ab"
            total = existing + int(response.headers.get("Content-Length", 0))
            downloaded = existing
        else:
            mode = "wb"
            total = int(response.headers.get("Content-Length", 0))
            downloaded = 0

        last_percent = -1
        started = time.time()
        with open(TGZ_PATH, mode) as fh:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)

                if total > 0:
                    percent = int(downloaded * 100 / total)
                    # 每 2% 打印一次,避免刷屏
                    if percent >= last_percent + 2 or percent == 100:
                        last_percent = percent
                        speed = downloaded / 1024**2 / max(time.time() - started, 1e-6)
                        print(
                            f"  下载进度: {percent:3d}%  "
                            f"{downloaded / 1024**2:7.1f} / {total / 1024**2:.1f} MB  "
                            f"({speed:.1f} MB/s)",
                            flush=True,
                        )

    return TGZ_PATH.stat().st_size if TGZ_PATH.exists() else 0


def download_cub():
    """下载数据集压缩包;已完整时跳过,依次尝试多个镜像。"""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if TGZ_PATH.exists() and TGZ_PATH.stat().st_size >= EXPECTED_MIN_SIZE:
        size_gb = TGZ_PATH.stat().st_size / 1024**3
        print(f"已存在完整压缩包({size_gb:.2f} GB),跳过下载: {TGZ_PATH}")
        return

    print("开始下载 CUB-200-2011 数据集(约 1.1 GB)...")
    errors = []
    for url in CUB_URLS:
        print(f"\n尝试镜像: {url}")
        try:
            final_size = _download_from(url)
        except Exception as exc:
            print(f"  镜像失败: {exc}")
            errors.append(f"{url} -> {exc}")
            continue

        if final_size >= EXPECTED_MIN_SIZE:
            print(
                f"\n下载完成: {TGZ_PATH} ({final_size / 1024**3:.2f} GB),"
                "正在校验压缩包..."
            )
            _validate_archive()
            return
        print(f"  文件仍不完整({final_size / 1024**2:.1f} MB),继续尝试下一个镜像。")

    raise RuntimeError(
        "所有镜像均下载失败。可在终端设置代理后重试,例如:\n"
        "  Windows CMD:  set HTTPS_PROXY=http://127.0.0.1:16729\n"
        "  PowerShell:   $env:HTTPS_PROXY='http://127.0.0.1:16729'\n"
        "错误详情:\n  " + "\n  ".join(errors)
    )


def _validate_archive():
    """快速校验 gzip/tar 结构,避免使用损坏的压缩包。"""
    try:
        with tarfile.open(TGZ_PATH, "r:gz") as tar:
            names = tar.getnames()
            if not any(name.endswith("images.txt") for name in names):
                raise RuntimeError("压缩包内容不完整,缺少 CUB 标注文件。")
    except (tarfile.TarError, OSError) as exc:
        raise RuntimeError(f"压缩包校验失败: {exc}") from exc
    print("压缩包校验通过。")


def extract_cub():
    """解压数据集,已解压时跳过。"""
    if (CUB_ROOT / "images.txt").exists():
        print(f"已存在解压后的数据集,跳过解压: {CUB_ROOT}")
        return CUB_ROOT

    if not TGZ_PATH.exists():
        raise FileNotFoundError(f"压缩包不存在: {TGZ_PATH}")

    print("正在解压数据集(约 1.1 GB,可能需要几分钟)...")
    started = time.time()
    with tarfile.open(TGZ_PATH, "r:gz") as tar:
        try:
            tar.extractall(path=RAW_DIR, filter="data")
        except TypeError:  # Python < 3.12 没有 filter 参数
            tar.extractall(path=RAW_DIR)
    print(f"解压完成,用时 {time.time() - started:.1f} 秒。")
    return CUB_ROOT


def _read_pairs(path):
    """读取 'id value' 形式的文本映射。"""
    mapping = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) >= 2:
                mapping[int(parts[0])] = parts[1]
    return mapping


def _read_bounding_boxes(path):
    """读取 CUB bounding_boxes.txt: id x y width height。"""
    boxes = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) >= 5:
                boxes[int(parts[0])] = tuple(float(v) for v in parts[1:5])
    return boxes


def select_classes(classes_map):
    """按 CANDIDATES 优先级匹配 CUB 类别,返回前 TARGET_CLASS_COUNT 个。"""
    exact_index = {}
    for cid, cname in classes_map.items():
        exact_index.setdefault(_norm(_species_name(cname)), []).append(cid)

    selected = []          # [(orig_cid, candidate)]
    selected_en = set()
    used_cids = set()

    # 第一轮:类别名精确匹配(忽略大小写、下划线等)
    for item in CANDIDATES:
        if len(selected) >= TARGET_CLASS_COUNT:
            break
        if item["en"] in selected_en:
            continue
        matches = [
            cid for cid in exact_index.get(_norm(item["cub"]), []) if cid not in used_cids
        ]
        if matches:
            cid = sorted(matches)[0]
            selected.append((cid, item))
            selected_en.add(item["en"])
            used_cids.add(cid)

    # 第二轮:精确匹配不足时,用包含匹配补齐
    if len(selected) < TARGET_CLASS_COUNT:
        print("部分类别未精确匹配,尝试模糊匹配补齐...")
        for item in CANDIDATES:
            if len(selected) >= TARGET_CLASS_COUNT:
                break
            if item["en"] in selected_en:
                continue
            key = _norm(item["cub"])
            for cid, cname in sorted(classes_map.items()):
                if cid in used_cids:
                    continue
                if key and key in _norm(_species_name(cname)):
                    selected.append((cid, item))
                    selected_en.add(item["en"])
                    used_cids.add(cid)
                    break

    return selected


def convert_to_yolo(cub_root: Path):
    """把选中的 CUB 类别转换为 YOLO 检测数据集。"""
    classes_map = {}
    with open(cub_root / "classes.txt", "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                classes_map[int(parts[0])] = parts[1]

    image_classes = {
        int(k): int(v) for k, v in _read_pairs(cub_root / "image_class_labels.txt").items()
    }
    image_paths = _read_pairs(cub_root / "images.txt")
    image_boxes = _read_bounding_boxes(cub_root / "bounding_boxes.txt")
    image_split = {
        int(k): ("train" if v == "1" else "val")
        for k, v in _read_pairs(cub_root / "train_test_split.txt").items()
    }

    selected = select_classes(classes_map)
    if not selected:
        raise RuntimeError("没有匹配到任何目标鸟类类别,请检查 bird_classes.py。")

    print(f"\n成功匹配 {len(selected)}/{TARGET_CLASS_COUNT} 个目标类别:")
    orig_to_new = {}
    names = {}
    for new_id, (orig_cid, item) in enumerate(selected):
        orig_to_new[orig_cid] = new_id
        names[new_id] = item["en"]
        print(
            f"  [{new_id:2d}] {item['cn']:<10s} <- "
            f"CUB {classes_map[orig_cid]} (id={orig_cid})"
        )

    matched_en = {item["en"] for _, item in selected}
    missing = [item for item in CANDIDATES[:TARGET_CLASS_COUNT] if item["en"] not in matched_en]
    if missing:
        print("\n以下首选类别未匹配到(已跳过):")
        for item in missing:
            print(f"  - {item['cn']} ({item['cub']})")

    # 重建输出目录,保证结果可复现
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        target = DATA_DIR / sub
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0}
    class_counts = {
        split: {new_id: 0 for new_id in names} for split in ("train", "val")
    }
    skipped = 0

    for img_id, orig_cid in image_classes.items():
        if orig_cid not in orig_to_new:
            continue

        rel_path = image_paths.get(img_id)
        box = image_boxes.get(img_id)
        if rel_path is None or box is None:
            skipped += 1
            continue

        src_img = cub_root / "images" / rel_path
        if not src_img.exists():
            skipped += 1
            continue

        split = image_split.get(img_id, "train")
        new_id = orig_to_new[orig_cid]
        x, y, bw, bh = box

        with Image.open(src_img) as im:
            img_w, img_h = im.size

        # 裁剪到图像范围内
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(img_w), x + bw), min(float(img_h), y + bh)
        if x2 <= x1 or y2 <= y1:
            skipped += 1
            continue

        xc = (x1 + (x2 - x1) / 2.0) / img_w
        yc = (y1 + (y2 - y1) / 2.0) / img_h
        nw = (x2 - x1) / img_w
        nh = (y2 - y1) / img_h

        out_stem = f"{names[new_id]}_{img_id}"
        dst_img = DATA_DIR / "images" / split / f"{out_stem}{src_img.suffix.lower()}"
        dst_lbl = DATA_DIR / "labels" / split / f"{out_stem}.txt"

        shutil.copy2(src_img, dst_img)
        with open(dst_lbl, "w", encoding="utf-8") as fh:
            fh.write(f"{new_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}\n")

        counts[split] += 1
        class_counts[split][new_id] += 1

    config = {
        "path": str(DATA_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(names),
        "names": names,
    }
    with open(DATA_DIR / "bird.yaml", "w", encoding="utf-8") as fh:
        yaml.dump(config, fh, default_flow_style=False, allow_unicode=True, sort_keys=False)

    _write_stats(names, counts, class_counts, skipped)
    _print_stats(names, counts, class_counts, skipped)


def _write_stats(names, counts, class_counts, skipped):
    lines = [
        "CUB-200-2011 鸟类检测数据集统计",
        "=" * 50,
        f"训练集图片: {counts['train']}",
        f"验证集图片: {counts['val']}",
        f"类别数:    {len(names)}",
        f"跳过图片:  {skipped}",
        "",
        "各类别图片数量:",
    ]
    for new_id, en in names.items():
        lines.append(
            f"  [{new_id:2d}] {en:<38s} "
            f"train={class_counts['train'][new_id]:4d}  "
            f"val={class_counts['val'][new_id]:3d}"
        )
    lines.append("=" * 50)
    (DATA_DIR / "dataset_stats.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _print_stats(names, counts, class_counts, skipped):
    print("\n" + "=" * 60)
    print("数据集转换完成")
    print("=" * 60)
    print(f"  训练集: {counts['train']} 张")
    print(f"  验证集: {counts['val']} 张")
    print(f"  类别数: {len(names)}")
    if skipped:
        print(f"  跳过:   {skipped} 张(缺少标注或文件)")
    print("\n  各类别数量:")
    for new_id, en in names.items():
        print(
            f"    [{new_id:2d}] {en:<38s} "
            f"train={class_counts['train'][new_id]:4d}  "
            f"val={class_counts['val'][new_id]:3d}"
        )
    print(f"\n  配置文件: {DATA_DIR / 'bird.yaml'}")
    print(f"  统计文件: {DATA_DIR / 'dataset_stats.txt'}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="准备 CUB-200-2011 鸟类检测数据集")
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="跳过下载和解压,直接复用 raw_data/CUB_200_2011 重新转换",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("    基于 YOLOv8 的鸟类识别检测系统 - 数据集准备")
    print("=" * 60)

    try:
        if args.reuse:
            if not (CUB_ROOT / "images.txt").exists():
                raise FileNotFoundError(
                    f"未找到已解压数据集: {CUB_ROOT},请先不带 --reuse 运行一次。"
                )
            cub_root = CUB_ROOT
        else:
            download_cub()
            cub_root = extract_cub()
        convert_to_yolo(cub_root)
    except KeyboardInterrupt:
        print("\n用户中断。已下载部分保留,可重新运行继续下载。")
        sys.exit(1)
    except Exception as exc:
        print(f"\n数据集准备失败: {exc}")
        sys.exit(1)

    print("\n下一步: python train.py")


if __name__ == "__main__":
    main()
