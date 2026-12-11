"""
methods/m01_literature/begemann.py — Begemann (1969) 硬边界截断核。
上部 8D，下部 3.5D。
"""
from __future__ import annotations

import numpy as np


def begemann_filter(z_prime):
    """Begemann 截断核（单位归一化空间，未积分归一化）。"""
    z_prime = np.asarray(z_prime, dtype=float)
    w = np.zeros_like(z_prime)
    up = (z_prime >= -8.0) & (z_prime < 0)
    down = (z_prime >= 0) & (z_prime <= 3.5)
    w[up] = 1.0
    w[down] = 1.0
    return w
