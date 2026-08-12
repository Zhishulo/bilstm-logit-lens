"""
下载并解压 IMDB Large Movie Review Dataset (aclImdb v1.0)。

用法：
    python scripts/download_data.py

数据集来源：
    https://ai.stanford.edu/~amaas/data/sentiment/
"""

import os
import sys
import tarfile
import urllib.request


DATASET_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
TAR_PATH = os.path.join(DATA_DIR, "aclImdb_v1.tar.gz")
ACLIMDB_DIR = os.path.join(DATA_DIR, "aclImdb")


def dataset_exists():
    """检查数据集是否已完整解压"""
    return os.path.isdir(os.path.join(ACLIMDB_DIR, "train", "pos")) and \
        os.path.isdir(os.path.join(ACLIMDB_DIR, "test", "pos"))


def download():
    """下载 IMDB 数据集并解压到 data/ 目录"""
    os.makedirs(DATA_DIR, exist_ok=True)
    if dataset_exists():
        print(f"[数据] 数据集已存在: {ACLIMDB_DIR}，跳过下载")
        return

    print(f"[数据] 正在下载 IMDB 数据集: {DATASET_URL}")
    try:
        urllib.request.urlretrieve(DATASET_URL, TAR_PATH)
    except Exception as e:
        print(f"[错误] 下载失败: {e}", file=sys.stderr)
        sys.exit(1)

    print("[数据] 下载完成，正在解压...")
    with tarfile.open(TAR_PATH, "r:gz") as tar:
        tar.extractall(DATA_DIR)
    os.remove(TAR_PATH)

    print(f"[数据] 完成！数据集已保存至: {ACLIMDB_DIR}")


if __name__ == "__main__":
    download()
