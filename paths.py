"""
paths.py — 集中管理数据 / 输出根路径，避免脚本内写死相对路径。
"""
from __future__ import annotations

import os

# Code/ 目录（本文件位于 Code/paths.py）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "0Data")
OUTPUT_DIR = os.path.join(BASE_DIR, "2Output")


def data(*parts) -> str:
    """拼接 0Data 下的路径。"""
    return os.path.join(DATA_DIR, *parts)


def output(*parts) -> str:
    """拼接 2Output 下的路径（自动建目录）。"""
    p = os.path.join(OUTPUT_DIR, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p
