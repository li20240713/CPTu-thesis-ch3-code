"""
methods/m01_literature/lcpc.py — LCPC / LPC 法（法国, Bustamante & Gianeselli），桩端代表锥阻 q_ca。

方法
----
窗口 [z_tip − above·D, z_tip + below·D]（默认对称 ±1.5D）内取算术平均，
剔除落在 [lo, hi] × 均值 之外的点后再重算均值。

    默认 lo = 0.7，hi = 1.3；**剔除只做一轮，不迭代**。

变体：below=2.0 对应部分文献使用的「下方 1.5D + 0.5D」。
尺度：窗口以**桩径 D** 为单位。

代码来源：groundhog（snakesonabrain/groundhog，作者 Bruno Stuyts）
`groundhog/deepfoundations/axialcapacity/lcpc.py::LCPCAxcapCalculation
.qca_calculation`（L402-415）。本文件只抽取 q_ca 算法，
接口改为数组式，未引入 groundhog 依赖。

输出为 q_c,avg，**须再乘折减系数 α** 才得桩端阻力。
"""
from __future__ import annotations

import numpy as np

from ..m00_format.utils import sort_xy, nanmean_safe

__all__ = ["lcpc_qcavg", "lcpc_profile"]

# 默认窗口（单位 D）与剔除带
ABOVE_DEFAULT = 1.5
BELOW_DEFAULT = 1.5
LO_DEFAULT = 0.7
HI_DEFAULT = 1.3


def lcpc_qcavg(depth, qc, z_tip, D, above=ABOVE_DEFAULT, below=BELOW_DEFAULT,
               lo=LO_DEFAULT, hi=HI_DEFAULT):
    """LCPC 法在 z_tip 处的桩端代表锥阻 q_ca [MPa]。

    参数
    ----
    depth : 自地表起算的深度（向下为正，m）
    qc    : 锥尖阻力 [MPa]，与 depth 等长
    z_tip : 桩端深度 [m]
    D     : 桩径 [m]
    above, below : 上/下窗口半宽，单位为 D
    lo, hi       : 剔除下/上限，单位为均值倍数

    返回 q_ca [MPa]；数据不足时返回 nan。
    """
    z, q = sort_xy(depth, qc)
    m = (z > z_tip - above * D) & (z < z_tip + below * D)
    if m.sum() < 3:
        return np.nan
    qq = q[m].astype(float).copy()
    mu = nanmean_safe(qq)
    if not np.isfinite(mu) or mu <= 0:
        return np.nan
    qq[(qq < lo * mu) | (qq > hi * mu)] = np.nan
    return nanmean_safe(qq)


def lcpc_profile(depth, qc, D, z_range=None, step=0.05, **kw):
    """沿深度扫描 LCPC q_ca，用于画剖面曲线。

    z_range 默认取 [D, z_max − D]，避开端部窗口不完整处。
    """
    z, q = sort_xy(depth, qc)
    lo_, hi_ = (D, z.max() - D) if z_range is None else z_range
    if not (hi_ > lo_):
        return np.array([]), np.array([])
    targets = np.arange(lo_, hi_ + 1e-9, step)
    out = np.array([lcpc_qcavg(z, q, zt, D, **kw) for zt in targets])
    return targets, out
