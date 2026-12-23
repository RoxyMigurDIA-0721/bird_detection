# 基于 YOLOv8 的鸟类识别检测系统

使用 Ultralytics YOLOv8 训练一个 16 类鸟类目标检测模型,并提供命令行和
Tkinter 图形界面两种检测方式,支持图片、文件夹、视频和摄像头输入。

## 项目结构

```
bird_detection/
├── data/                       # 数据集(由脚本生成)
│   ├── images/train, val
│   ├── labels/train, val
│   ├── bird.yaml               # YOLO 数据集配置
│   └── dataset_stats.txt       # 数据集统计
├── raw_data/                   # CUB-200-2011 原始数据与压缩包
├── runs/bird_detect/           # 训练输出,含 weights/best.pt
├── detect_results/             # 检测结果输出
├── samples/                    # 演示图片和视频
├── bird_classes.py             # 中英文类别映射(共用)
├── download_dataset.py         # 下载/转换 CUB-200-2011
├── prepare_dataset.py          # 兼容入口,转发到 download_dataset.py
├── train.py                    # 模型训练
├── detect.py                   # 命令行检测
├── main.py                     # 图形界面
└── requirements.txt
```

## 1. 环境配置

推荐使用 Python 3.10+,并安装与显卡匹配的 PyTorch。

NVIDIA GPU(CUDA 12.8 版本,适用于 RTX 50 系列 / Blackwell):

```bash
python -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install ultralytics opencv-python Pillow PyYAML matplotlib
```

纯 CPU 环境:

```bash
python -m pip install ultralytics opencv-python Pillow PyYAML matplotlib
```

验证 GPU 是否可用:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 2. 准备数据集

```bash
python download_dataset.py
```

脚本会:

1. 从镜像下载 CUB-200-2011(约 1.1 GB,支持断点续传,官方源慢时自动切换镜像);
2. 解压到 `raw_data/CUB_200_2011`;
3. 选取 16 种鸟类,把数据集自带的边界框转换为 YOLO 格式;
4. 按官方划分生成训练集/验证集,并写出 `data/bird.yaml` 与统计文件。

如已解压过,只想重新转换:

```bash
python download_dataset.py --reuse
```

> 类别候选与中文名在 `bird_classes.py` 中维护。如果某个类别在 CUB 中
> 名称不匹配,脚本会打印缺失项,并用备用类别补齐。

当前 16 类:美洲乌鸦、家麻雀、蓝松鸦、北美红雀、带鱼狗(翠鸟)、
三趾啄木鸟、红翅黑鹂、暗眼灯草鹀、靛蓝彩鹀、紫朱雀、北扑翅䴕、
红胸秋沙鸭、绿头鸭、红喉蜂鸟、家燕、北美金翅雀。

## 3. 训练模型

```bash
python train.py
```

默认使用 `yolov8n.pt`、100 epochs、imgsz=640,自动选择 CUDA。
训练结果保存在 `runs/bird_detect/`,其中:

- `weights/best.pt`:最佳权重,检测时使用;
- `metrics.txt`:mAP、Precision、Recall 等指标;
- `results.png`、`confusion_matrix.png` 等训练曲线。

常用参数:

```bash
# 使用更大的模型
python train.py --model yolov8s.pt

# 自定义轮次和批次
python train.py --epochs 150 --batch 32

# 强制用 CPU
python train.py --device cpu

# 对比实验:训练 YOLOv8s,输出到 runs/bird_detect_s,不覆盖主模型
python train.py --model yolov8s.pt --name bird_detect_s
```

### 当前训练结果

使用 `yolov8n.pt`、100 epochs、imgsz=640,在 RTX 5070 Ti Laptop 上训练:

| 指标 | 数值 |
| --- | --- |
| 训练集 / 验证集 | 480 / 467 张 |
| 类别数 | 16 |
| mAP@50 | 0.968 |
| mAP@50-95 | 0.734 |
| Precision | 0.938 |
| Recall | 0.925 |

权重位于 `runs/bird_detect/weights/best.pt`,详细指标见
`runs/bird_detect/metrics.txt`,训练曲线见 `runs/bird_detect/results.png`。

## 4. 命令行检测

```bash
# 单张图片
python detect.py --source path/to/image.jpg

# 整个文件夹
python detect.py --source path/to/images/

# 视频
python detect.py --source path/to/video.mp4

# 摄像头(按 q 退出)
python detect.py --source 0

# 调整置信度
python detect.py --source image.jpg --conf 0.5

# 使用项目自带的演示数据
python detect.py --source samples/images
python detect.py --source samples/demo_birds.mp4
```

结果保存在 `detect_results/result/`,包含标注图片和 YOLO 格式的 txt。

## 5. 图形界面

```bash
python main.py
```

功能:

- 选择并加载 `.pt` 权重(默认 `runs/bird_detect/weights/best.pt`);
- 调节置信度阈值;
- 图片检测、视频检测、摄像头实时检测;
- 停止视频/摄像头检测;
- 保存当前检测画面、清空画面;
- 右侧面板显示中文类别、置信度、位置和类别统计。

## 6. 常见问题

**Q:提示“模型权重文件不存在”?**
先运行 `python train.py`,或点击“选择模型”加载其他 `.pt` 文件。

**Q:训练很慢?**
确认 `torch.cuda.is_available()` 为 `True`。若为 `False`,说明装的是
CPU 版 PyTorch,需要按上面的 CUDA 命令重装。

**Q:下载中断或很慢?**
重新运行 `python download_dataset.py`,脚本会从断点继续,并自动尝试较快的
镜像。如果本机有代理,可先设置环境变量再运行:

```bash
# CMD
set HTTPS_PROXY=http://127.0.0.1:16729
# PowerShell
$env:HTTPS_PROXY="http://127.0.0.1:16729"
```

**Q:摄像头打不开?**
确认摄像头未被其他程序占用;也可修改 `main.py` 中的摄像头编号
(`_detect_camera` 里的 `0`)。
