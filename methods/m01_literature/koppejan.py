"""
methods/m01_literature/koppejan.py — Koppejan 最小路径法（荷兰），桩端代表锥阻 q_c,avg。

方法
----
    q_c,avg = 0.5 · [ 0.5·(q_cI + q_cII) + q_cIII ]

    q_cII  : 窗口 [z_tip, z_tip + s] 的均值，s 在 0.7D–4D 间取 n_window 档，
             取**均值最小**的那一档，记其下界深度 z_II（弱化层影响）。
    q_cI   : 在 [z_tip, z_II] 上自底向上取「不增路径」后求均值。
    q_cIII : 在 [z_tip − 8D, z_tip] 上自底向上取「不增路径」后求均值，
             起点另受 min(q_cI 路径值) 截断。

尺度：窗口以**桩径 D** 为单位（下方 0.7D–4D，上方 8D）。

代码来源：groundhog（snakesonabrain/groundhog，作者 Bruno Stuyts）
`groundhog/deepfoundations/axialcapacity/koppejan.py::KoppejanCalculation
.calculate_base_resistance`（L222-263）。本文件只抽取 q_c,avg 算法，
接口改为数组式，未引入 groundhog 依赖。

输出为 q_c,avg，**须再乘折减系数 α** 才得桩端阻力。
"""
from __future__ import annotations

import numpy as np

from ..m00_format.utils import sort_xy, nanmean_safe

__all__ = ["koppejan_qcavg", "koppejan_profile"]


def koppejan_qcavg(depth, qc, z_tip, D, n_window=50):
    """Koppejan 法在 z_tip 处的桩端代表锥阻 q_c,avg [MPa]。

    参数
    ----
    depth : 自地表起算的深度（向下为正，m）
    qc    : 锥尖阻力 [MPa]，与 depth 等长
    z_tip : 桩端深度 [m]
    D     : 桩径 [m]
    n_window : 0.7D–4D 之间扫描的窗口档数

    返回 q_c,avg [MPa]；数据不足时返回 nan。
    """
    z, q = sort_xy(depth, qc)
    if z.size < 3 or not (z.min() <= z_tip <= z.max()):
        return np.nan

    # --- q_cII：0.7D–4D 中均值最小的窗口 ---
    sizes = np.linspace(0.7 * D, 4.0 * D, n_window)
    vals, zs = [], []
    for s in sizes:
        m = (z >= z_tip) & (z <= z_tip + s)
        if m.sum() >= 2:
            vals.append(nanmean_safe(q[m]))
            zs.append(z_tip + s)
    if not vals:
        return np.nan
    vals, zs = np.array(vals), np.array(zs)
    k = int(np.argmin(vals))
    qcII, z_II = float(vals[k]), float(zs[k])

    # --- q_cI：自底（z_II）向上的不增路径 ---
    mI = (z >= z_tip) & (z <= z_II)
    if mI.sum() < 2:
        return np.nan
    qI = q[mI]                                  # 升序：浅 → 深
    path = np.empty_like(qI)
    path[-1] = qI[-1]                           # 从最深处起步
    for i in range(qI.size - 2, -1, -1):        # 自深向浅
        path[i] = min(qI[i], path[i + 1])       # 向上不允许增大
    qcI = float(path.mean())

    # --- q_cIII：上 8D，同样不增路径，起点受 q_cI 最小值截断 ---
    mIII = (z >= z_tip - 8.0 * D) & (z <= z_tip)
    if mIII.sum() < 2:
        return np.nan
    qIII = q[mIII]
    path3 = np.empty_like(qIII)
    path3[-1] = min(qIII[-1], float(path.min()))   # z_tip 处用 min(q_cI 路径) 截断
    for i in range(qIII.size - 2, -1, -1):
        path3[i] = min(qIII[i], path3[i + 1])
    qcIII = float(path3.mean())

    return 0.5 * (0.5 * (qcI + qcII) + qcIII)


def koppejan_profile(depth, qc, D, z_range=None, step=0.05, **kw):
    """沿深度扫描 Koppejan q_c,avg，用于画剖面曲线。

    z_range 默认取 [D, z_max − D]，避开端部窗口不完整处。
    """
    z, q = sort_xy(depth, qc)
    lo, hi = (D, z.max() - D) if z_range is None else z_range
    if not (hi > lo):
        return np.array([]), np.array([])
    targets = np.arange(lo, hi + 1e-9, step)
    out = np.array([koppejan_qcavg(z, q, zt, D, **kw) for zt in targets])
    return targets, out
