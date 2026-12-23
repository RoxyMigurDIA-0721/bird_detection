"""
鸟类识别检测系统 - GUI 图形界面
功能:提供可视化界面进行鸟类检测(图片 / 视频 / 摄像头)

使用方法:
    python main.py
"""

import os
import queue
import threading
import time
from pathlib import Path

import cv2
import torch
import tkinter as tk
from PIL import Image, ImageTk
from tkinter import filedialog, messagebox
from ultralytics import YOLO

from bird_classes import class_summary, format_label, to_cn

# ==================== 配置 ====================
PROJECT_ROOT = Path(__file__).parent
DEFAULT_WEIGHTS = PROJECT_ROOT / "runs" / "bird_detect" / "weights" / "best.pt"
DETECT_RESULTS_DIR = PROJECT_ROOT / "detect_results"
CANVAS_W, CANVAS_H = 760, 560


class BirdDetectionApp:
    """鸟类识别检测系统 GUI 应用"""

    def __init__(self, root):
        self.root = root
        self.root.title("基于YOLOv8的鸟类识别检测系统")
        self.root.geometry("1220x820")
        self.root.minsize(1000, 700)
        self.root.configure(bg="#f0f0f0")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # 模型相关
        self.model = None
        self.model_path = str(DEFAULT_WEIGHTS)
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.imgsz = 640

        # 状态
        self.current_image = None  # 当前显示的 PIL Image
        self.current_result = None
        self.video_running = False
        self.cap = None
        self.stream_label = ""
        self.frame_queue = queue.Queue(maxsize=4)

        # 构建界面
        self._build_ui()

        # 定时从队列取帧,避免子线程直接操作 Tk 控件
        self.root.after(30, self._poll_frames)

        # 尝试加载默认模型
        if DEFAULT_WEIGHTS.exists():
            self._load_model_async()
        else:
            self.status_var.set(
                "未找到默认模型,请先运行 train.py,或在上方选择已训练模型后点击“加载模型”"
            )
            self._log_info("未找到默认模型:")
            self._log_info(str(DEFAULT_WEIGHTS))
            self._log_info("\n请先训练模型,或点击“选择模型”。")

    # ==================== 界面构建 ====================
    def _build_ui(self):
        # 顶部标题栏
        title_frame = tk.Frame(self.root, bg="#2c3e50", height=60)
        title_frame.pack(fill=tk.X)
        title_frame.pack_propagate(False)
        tk.Label(
            title_frame,
            text="🐦 基于YOLOv8的鸟类识别检测系统",
            font=("Microsoft YaHei", 18, "bold"),
            fg="white",
            bg="#2c3e50",
        ).pack(expand=True)

        # 控制面板
        control_frame = tk.Frame(self.root, bg="#ecf0f1", pady=8, padx=10)
        control_frame.pack(fill=tk.X)

        model_frame = tk.Frame(control_frame, bg="#ecf0f1")
        model_frame.pack(fill=tk.X, pady=2)

        tk.Label(
            model_frame, text="模型路径:", bg="#ecf0f1", font=("Microsoft YaHei", 10)
        ).pack(side=tk.LEFT, padx=5)
        self.model_entry = tk.Entry(model_frame, font=("Consolas", 9))
        self.model_entry.insert(0, self.model_path)
        self.model_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)

        tk.Button(
            model_frame,
            text="选择模型",
            command=self._select_model,
            bg="#3498db",
            fg="white",
            font=("Microsoft YaHei", 9),
            relief=tk.FLAT,
            padx=10,
        ).pack(side=tk.LEFT, padx=5)
        tk.Button(
            model_frame,
            text="加载模型",
            command=self._load_model_async,
            bg="#27ae60",
            fg="white",
            font=("Microsoft YaHei", 9),
            relief=tk.FLAT,
            padx=10,
        ).pack(side=tk.LEFT, padx=5)

        conf_frame = tk.Frame(control_frame, bg="#ecf0f1")
        conf_frame.pack(fill=tk.X, pady=2)
        tk.Label(
            conf_frame, text="置信度阈值:", bg="#ecf0f1", font=("Microsoft YaHei", 10)
        ).pack(side=tk.LEFT, padx=5)
        self.conf_scale = tk.Scale(
            conf_frame,
            from_=0.05,
            to=0.95,
            resolution=0.05,
            orient=tk.HORIZONTAL,
            length=300,
            bg="#ecf0f1",
            font=("Microsoft YaHei", 9),
        )
        self.conf_scale.set(0.25)
        self.conf_scale.pack(side=tk.LEFT, padx=5)
        self.device_label = tk.Label(
            conf_frame,
            text=f"设备: {'GPU ' + torch.cuda.get_device_name(0) if self.device == 0 else 'CPU'}",
            bg="#ecf0f1",
            fg="#7f8c8d",
            font=("Microsoft YaHei", 9),
        )
        self.device_label.pack(side=tk.LEFT, padx=20)

        # 功能按钮
        btn_frame = tk.Frame(control_frame, bg="#ecf0f1")
        btn_frame.pack(fill=tk.X, pady=5)

        buttons = [
            ("📷 图片检测", self._detect_image, "#e74c3c"),
            ("🎬 视频检测", self._detect_video, "#9b59b6"),
            ("📹 摄像头检测", self._detect_camera, "#16a085"),
            ("⏹ 停止", self._stop_stream, "#c0392b"),
            ("💾 保存结果", self._save_result, "#f39c12"),
            ("🗑 清空画面", self._clear_canvas, "#95a5a6"),
        ]
        for text, command, color in buttons:
            tk.Button(
                btn_frame,
                text=text,
                command=command,
                bg=color,
                fg="white",
                font=("Microsoft YaHei", 10, "bold"),
                relief=tk.FLAT,
                padx=12,
                pady=5,
            ).pack(side=tk.LEFT, padx=6)

        # 主内容区域
        main_frame = tk.Frame(self.root, bg="#f0f0f0")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        img_frame = tk.LabelFrame(
            main_frame,
            text="检测结果",
            font=("Microsoft YaHei", 11, "bold"),
            bg="#f0f0f0",
            padx=5,
            pady=5,
        )
        img_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(
            img_frame, bg="#2c3e50", width=CANVAS_W, height=CANVAS_H,
            highlightthickness=0,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)

        info_frame = tk.LabelFrame(
            main_frame,
            text="检测信息",
            font=("Microsoft YaHei", 11, "bold"),
            bg="#f0f0f0",
            width=300,
            padx=5,
            pady=5,
        )
        info_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(5, 0))
        info_frame.pack_propagate(False)

        self.info_text = tk.Text(
            info_frame,
            width=34,
            height=30,
            font=("Microsoft YaHei", 9),
            bg="#1a1a2e",
            fg="#00ff88",
            insertbackground="white",
            wrap=tk.WORD,
            state=tk.DISABLED,
        )
        self.info_text.pack(fill=tk.BOTH, expand=True)

        # 底部状态栏
        self.status_var = tk.StringVar(value="就绪 | 请加载模型后开始检测")
        tk.Label(
            self.root,
            textvariable=self.status_var,
            font=("Microsoft YaHei", 9),
            bg="#34495e",
            fg="white",
            anchor=tk.W,
            padx=10,
            pady=3,
        ).pack(fill=tk.X, side=tk.BOTTOM)

    # ==================== 模型管理 ====================
    def _select_model(self):
        path = filedialog.askopenfilename(
            title="选择YOLOv8模型权重文件",
            filetypes=[("PyTorch模型", "*.pt"), ("所有文件", "*.*")],
            initialdir=str(PROJECT_ROOT),
        )
        if path:
            self.model_entry.delete(0, tk.END)
            self.model_entry.insert(0, path)
            self.model_path = path

    def _load_model_async(self):
        if self.video_running:
            messagebox.showinfo("提示", "请先停止正在运行的视频/摄像头检测")
            return
        path = self.model_entry.get().strip()
        if not path:
            self.status_var.set("请先填写模型路径")
            return
        if not os.path.exists(path):
            self.status_var.set(f"模型文件不存在: {path}")
            return
        self.model_path = path
        self.status_var.set("正在加载模型...")
        threading.Thread(target=self._load_model, args=(path,), daemon=True).start()

    def _load_model(self, path):
        try:
            model = YOLO(path)
            self.model = model
            names = getattr(model, "names", {}) or {}
            lines = ["模型加载成功!", f"路径: {path}", "", f"类别数: {len(names)}", ""]
            lines += class_summary(names)
            self._publish(status=f"模型加载成功 | {Path(path).name}", info="\n".join(lines))
        except Exception as exc:
            self._publish(status=f"模型加载失败: {exc}")

    # ==================== 检测入口 ====================
    def _detect_image(self):
        if self._ensure_model_ready():
            return
        if self.video_running:
            messagebox.showinfo("提示", "请先停止正在运行的视频/摄像头检测")
            return
        path = filedialog.askopenfilename(
            title="选择要检测的图片",
            filetypes=[
                ("图片文件", "*.jpg;*.jpeg;*.png;*.bmp;*.webp"),
                ("所有文件", "*.*"),
            ],
        )
        if not path:
            return

        self.status_var.set(f"正在检测: {os.path.basename(path)}...")
        conf = float(self.conf_scale.get())
        threading.Thread(
            target=self._run_image_detection, args=(path, conf), daemon=True
        ).start()

    def _run_image_detection(self, path, conf):
        try:
            results = self.model.predict(
                source=path,
                conf=conf,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
            if not results:
                self._publish(status="检测失败:没有返回结果")
                return
            result = results[0]
            pil_img = self._annotate(result)
            info = self._build_info_text(result, detailed=True)
            self._publish(
                image=pil_img,
                result=result,
                status=f"检测完成 | {os.path.basename(path)} | "
                       f"检测到 {len(result.boxes)} 个目标",
                info=info,
            )
        except Exception as exc:
            self._publish(status=f"检测失败: {exc}")

    def _detect_video(self):
        if self._ensure_model_ready():
            return
        if self.video_running:
            messagebox.showinfo("提示", "当前已有检测在运行,请先点击“停止”")
            return
        path = filedialog.askopenfilename(
            title="选择要检测的视频",
            filetypes=[
                ("视频文件", "*.mp4;*.avi;*.mkv;*.mov;*.wmv"),
                ("所有文件", "*.*"),
            ],
        )
        if not path:
            return
        self._start_stream(path, os.path.basename(path))

    def _detect_camera(self):
        if self._ensure_model_ready():
            return
        if self.video_running:
            messagebox.showinfo("提示", "当前已有检测在运行,请先点击“停止”")
            return
        self._start_stream(0, "摄像头")

    def _ensure_model_ready(self):
        """模型不可用并已提示时返回 True。"""
        if self.model is None:
            messagebox.showwarning("提示", "请先加载模型!")
            return True
        return False

    def _start_stream(self, source, label):
        self.video_running = True
        self.stream_label = label
        self.status_var.set(f"正在启动: {label}...")
        conf = float(self.conf_scale.get())
        threading.Thread(
            target=self._run_stream, args=(source, label, conf), daemon=True
        ).start()

    def _stop_stream(self):
        if self.video_running:
            self.video_running = False
            self.status_var.set("正在停止...")
        else:
            self.status_var.set("当前没有正在运行的视频/摄像头检测")

    def _run_stream(self, source, label, conf):
        """视频/摄像头检测循环(子线程)。"""
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            self._publish(status=f"无法打开输入源: {label}")
            self.video_running = False
            return

        self.cap = cap
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        if not source_fps or source_fps <= 0 or source_fps > 120:
            source_fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_index = 0

        try:
            while self.video_running:
                loop_start = time.time()
                ok, frame = cap.read()
                if not ok:
                    break
                frame_index += 1

                results = self.model.predict(
                    source=frame,
                    conf=conf,
                    imgsz=self.imgsz,
                    device=self.device,
                    verbose=False,
                )
                if not results:
                    continue

                result = results[0]
                pil_img = self._annotate(result)
                elapsed = max(time.time() - loop_start, 1e-6)
                fps = 1.0 / elapsed

                if total_frames > 0:
                    status = (
                        f"{label} | 帧 {frame_index}/{total_frames} | "
                        f"目标 {len(result.boxes)} | {fps:.1f} FPS"
                    )
                else:
                    status = f"{label} | 帧 {frame_index} | 目标 {len(result.boxes)} | {fps:.1f} FPS"

                # 视频信息面板每 10 帧刷新一次,避免文字闪烁
                info = self._build_info_text(result, detailed=False) if frame_index % 10 == 0 else None
                self._publish(image=pil_img, result=result, status=status, info=info)

                # 按源帧率限速,让视频播放速度接近原始速度
                remain = (1.0 / source_fps) - (time.time() - loop_start)
                if remain > 0:
                    time.sleep(remain)

            if self.video_running:
                self._publish(status=f"{label} 检测完成 | 共 {frame_index} 帧")
            else:
                self._publish(status=f"{label} 检测已停止")
        except Exception as exc:
            self._publish(status=f"检测失败: {exc}")
        finally:
            cap.release()
            self.cap = None
            self.video_running = False

    # ==================== 结果显示 ====================
    @staticmethod
    def _annotate(result):
        """把 YOLO 结果绘制为 PIL 图像。"""
        annotated = result.plot()
        annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        return Image.fromarray(annotated)

    def _build_info_text(self, result, detailed=False):
        names = getattr(self.model, "names", {}) or {}
        boxes = getattr(result, "boxes", None)
        lines = ["=" * 28, "  检 测 结 果", "=" * 28, ""]

        if boxes is None or len(boxes) == 0:
            lines.append("未检测到任何鸟类目标")
            return "\n".join(lines)

        lines.append(f"共检测到 {len(boxes)} 个目标:")
        lines.append("")

        stats = {}
        for idx, box in enumerate(boxes, start=1):
            cls_id = int(box.cls)
            en_name = names.get(cls_id, str(cls_id))
            cn_name = to_cn(en_name)
            conf = float(box.conf)
            stats[cn_name] = stats.get(cn_name, 0) + 1

            if detailed:
                coords = box.xyxy[0].tolist()
                lines.append(f"[{idx}] {format_label(en_name)}")
                lines.append(f"    置信度: {conf:.2%}")
                lines.append(
                    "    位置: "
                    f"({coords[0]:.0f},{coords[1]:.0f})-({coords[2]:.0f},{coords[3]:.0f})"
                )
                lines.append("")

        lines.append("-" * 28)
        lines.append("类别统计:")
        for name, count in sorted(stats.items(), key=lambda kv: -kv[1]):
            lines.append(f"  {name}: {count} 个")
        return "\n".join(lines)

    # ==================== 帧队列 / UI 更新 ====================
    def _publish(self, image=None, status=None, info=None, result=None):
        """子线程调用:把待显示内容放入队列。"""
        item = {"image": image, "status": status, "info": info, "result": result}
        if image is None:
            # 状态类消息尽量不丢
            try:
                self.frame_queue.put(item, timeout=1.0)
            except queue.Full:
                pass
            return
        try:
            self.frame_queue.put_nowait(item)
        except queue.Full:
            # 丢弃最旧帧,保证显示的是最新画面
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.frame_queue.put_nowait(item)
            except queue.Full:
                pass

    def _poll_frames(self):
        """主线程定时消费队列。"""
        latest = None
        while True:
            try:
                latest = self.frame_queue.get_nowait()
            except queue.Empty:
                break

        if latest:
            if latest["image"] is not None:
                self.current_image = latest["image"]
                self._display_image(latest["image"])
            if latest["result"] is not None:
                self.current_result = latest["result"]
            if latest["info"] is not None:
                self._set_info_text(latest["info"])
            if latest["status"] is not None:
                self.status_var.set(latest["status"])

        self.root.after(30, self._poll_frames)

    def _display_image(self, pil_img):
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        if canvas_w <= 1 or canvas_h <= 1:
            canvas_w, canvas_h = CANVAS_W, CANVAS_H

        img_w, img_h = pil_img.size
        ratio = min(canvas_w / img_w, canvas_h / img_h)
        new_w, new_h = max(1, int(img_w * ratio)), max(1, int(img_h * ratio))
        resized = pil_img.resize((new_w, new_h), Image.LANCZOS)
        self.tk_image = ImageTk.PhotoImage(resized)

        self.canvas.delete("all")
        self.canvas.create_image(
            (canvas_w - new_w) // 2, (canvas_h - new_h) // 2,
            anchor=tk.NW, image=self.tk_image,
        )

    def _set_info_text(self, text):
        self.info_text.configure(state=tk.NORMAL)
        self.info_text.delete("1.0", tk.END)
        self.info_text.insert(tk.END, text)
        self.info_text.see(tk.END)
        self.info_text.configure(state=tk.DISABLED)

    def _log_info(self, text):
        self.info_text.configure(state=tk.NORMAL)
        self.info_text.insert(tk.END, text + "\n")
        self.info_text.see(tk.END)
        self.info_text.configure(state=tk.DISABLED)

    # ==================== 保存 / 清空 / 关闭 ====================
    def _save_result(self):
        if self.current_image is None:
            messagebox.showinfo("提示", "暂无检测结果可保存")
            return

        DETECT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        save_path = filedialog.asksaveasfilename(
            title="保存检测结果",
            defaultextension=".jpg",
            filetypes=[("JPEG图片", "*.jpg"), ("PNG图片", "*.png")],
            initialdir=str(DETECT_RESULTS_DIR),
            initialfile="detection_result.jpg",
        )
        if save_path:
            self.current_image.save(save_path)
            self.status_var.set(f"结果已保存: {save_path}")
            self._log_info(f"\n结果已保存至:\n{save_path}")

    def _clear_canvas(self):
        if self.video_running:
            self._stop_stream()
        self.canvas.delete("all")
        self._set_info_text("")
        self.current_image = None
        self.current_result = None
        self.status_var.set("画面已清空")

    def _on_close(self):
        self.video_running = False
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        self.root.destroy()


def main():
    root = tk.Tk()
    BirdDetectionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
