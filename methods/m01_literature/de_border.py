"""
methods/m01_literature/de_border.py — de Boorder (2019) §4 Alternative 平均技术（桩径尺度加权平均）。

方法
----
    q_c,avg = Σ q_c,j · w_d,j · w_qc,j / Σ (w_d,j · w_qc,j)

    w_d  = exp(−f·x) · cos(0.5πx)        x = |z_j − z_tip| / L，L 为各自影响区
    w_qc = (q_c,tip / q_c,j)^s           弱土权重更大（与本文核的 k2 同向）

    上方影响区 L = 8.3D，下方 L = 15.5D；两侧总权重经缩放各占 split / (1−split)。

x = 1 处余弦恰为 0，故影响区边界无截断跳变。95% 权重实际集中在
上方约 1.7D、下方约 3.1D（论文 §4.3；本实现复算 1.71D / 3.29D）。

标定方式：16 组标定室 CPT，目标是让 q_c,avg **复现实测剖面**（MSE 最小），
并非对桩载荷试验标定；配套 α_p = 0.50（不含残余荷载）/ 0.74（含残余）。

尺度：窗口以**桩径 D** 为单位。
输出为 q_c,avg，**须再乘折减系数 α** 才得桩端阻力。

代码来源：依 de Boorder (2019) 论文式 4.1–4.3 实现（本仓库先在
.workbuddy/tmp_altkernel 试算验证，95% 跨度与论文吻合后移入 methods/）。
"""
from __future__ import annotations

import numpy as np

from ..m00_format.utils import sort_xy

__all__ = ["de_border_qcavg", "de_border_profile"]

L_ABOVE = 8.3      # 上方影响区，单位 D
L_BELOW = 15.5     # 下方影响区，单位 D
F_DAMP = 13.5      # 阻尼因子 f
S_STIFF = 0.9      # 刚度比指数 s
SPLIT_DEFAULT = 0.5  # 上方权重占比（上/下各半为论文最优）


def de_border_qcavg(depth, qc, z_tip, D, s=S_STIFF, f=F_DAMP,
                    l_above=L_ABOVE, l_below=L_BELOW, split=SPLIT_DEFAULT):
    """de Boorder Alternative 平均技术在 z_tip 处的 q_c,avg [MPa]。

    参数
    ----
    depth : 自地表起算的深度（向下为正，m）
    qc    : 锥尖阻力 [MPa]，与 depth 等长
    z_tip : 桩端深度 [m]
    D     : 桩径 [m]
    s     : 刚度比指数（默认 0.9）
    f     : 距离阻尼因子（默认 13.5）
    l_above, l_below : 上/下影响区，单位为 D
    split : 上方总权重占比（默认 0.5）

    返回 q_c,avg [MPa]；数据不足时返回 nan。
    """
    z, q = sort_xy(depth, qc)
    if z.size < 3 or not (z.min() <= z_tip <= z.max()):
        return np.nan
    q_tip = float(np.interp(z_tip, z, q))

    up = (z <= z_tip) & (z >= z_tip - l_above * D)
    dn = (z > z_tip) & (z <= z_tip + l_below * D)
    if up.sum() < 2 or dn.sum() < 2:
        return np.nan

    x_up = (z_tip - z[up]) / (l_above * D)
    x_dn = (z[dn] - z_tip) / (l_below * D)
    wd_up = np.exp(-f * x_up) * np.cos(0.5 * np.pi * x_up)
    wd_dn = np.exp(-f * x_dn) * np.cos(0.5 * np.pi * x_dn)

    if wd_up.sum() > 0:
        wd_up = wd_up / wd_up.sum() * split
    if wd_dn.sum() > 0:
        wd_dn = wd_dn / wd_dn.sum() * (1.0 - split)

    wq_up = (q_tip / np.maximum(q[up], 1e-6)) ** s
    wq_dn = (q_tip / np.maximum(q[dn], 1e-6)) ** s

    w_up, w_dn = wd_up * wq_up, wd_dn * wq_dn
    den = np.sum(w_up) + np.sum(w_dn)
    if den <= 0:
        return np.nan
    return float((np.sum(q[up] * w_up) + np.sum(q[dn] * w_dn)) / den)


def de_border_profile(depth, qc, D, z_range=None, step=0.05, **kw):
    """沿深度扫描 de Boorder q_c,avg，用于画剖面曲线。

    z_range 默认取 [D, z_max − D]，避开端部窗口不完整处。
    """
    z, q = sort_xy(depth, qc)
    lo_, hi_ = (D, z.max() - D) if z_range is None else z_range
    if not (hi_ > lo_):
        return np.array([]), np.array([])
    targets = np.arange(lo_, hi_ + 1e-9, step)
    out = np.array([de_border_qcavg(z, q, zt, D, **kw) for zt in targets])
    return targets, out
