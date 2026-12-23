"""
兼容入口:数据集准备逻辑已统一迁移到 download_dataset.py。

保留本文件是为了兼容旧命令 `python prepare_dataset.py`,
运行时会自动转发到 download_dataset.py。
"""

import runpy
from pathlib import Path

if __name__ == "__main__":
    target = Path(__file__).with_name("download_dataset.py")
    print("提示:prepare_dataset.py 已由 download_dataset.py 取代,正在转发...")
    runpy.run_path(str(target), run_name="__main__")
