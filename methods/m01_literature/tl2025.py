"""
methods/m01_literature/tl2025.py — Tian & Lehane (2025) 卷积核 + 正/反滤波。

注：反滤波逻辑类比 B&D2018（迭代残差法），dc 默认 0.0357（= DC_STANDARD，特征长度取 1 个锥径，与 Hammer 2022 量级一致）；
具体收敛判据/边界处理请用户在跑通后复核。
"""
from __future__ import annotations

import numpy as np


def tl2025_filter_weights(z_prime, rho, mz=2.0, mq=2.0):
    """T&L2025 连续衰减核（积分归一化 ∑w=1）。"""
    z_prime = np.asarray(z_prime, dtype=float)
    rho_safe = np.clip(rho, 1e-6, 100.0)  # 上限 100 避免 exp/幂溢出（ρ 实际远小于此）

    z50 = 4.0 * np.exp(rho_safe / 2.0) - 2.5 * rho_safe ** 4.0
    z50 = np.maximum(z50, 4.0)

    w1 = (1.0 / (1.0 + (np.abs(z_prime) / z50) ** mz)) ** 2.0
    w2 = np.where(rho_safe >= 1.0,
                  np.sqrt(2.0 / (1.0 + rho_safe ** mq)),
                  1.0 - 2.0 * np.log(rho_safe))
    wc = w1 * w2

    s = np.sum(wc)
    return wc / s if s > 1e-10 else wc


def tl2025_forward_filter(qt, depth, dc=0.0357, n_win=30):
    """正向滤波：由真实 qt 重卷积得到实测 qm。"""
    qt = np.asarray(qt, dtype=float)
    depth = np.asarray(depth, dtype=float)
    N = len(depth)
    qm_est = np.zeros(N)

    for i in range(N):
        z_tip = depth[i]
        z_min, z_max = z_tip - n_win * dc, z_tip + n_win * dc
        idx = np.where((depth >= z_min) & (depth <= z_max))[0]
        if len(idx) == 0:
            qm_est[i] = qt[i]
            continue
        zp = (depth[idx] - z_tip) / dc
        rho = np.clip(qt[idx] / max(qt[i], 1e-6), 1e-6, 1e6)
        wc = tl2025_filter_weights(zp, rho)
        qm_est[i] = np.sum(qt[idx] * wc)
    return qm_est


def tl2025_inverse_filter(qm_measured, depth, dc=0.0357,
                           max_iter=100, tol=6e-6, n_win=30):
    """迭代反滤波：由实测 qm 还原真实 qt。"""
    qt_inv = np.asarray(qm_measured, dtype=float).copy()
    depth = np.asarray(depth, dtype=float)
    N = len(depth)

    for it in range(max_iter):
        qt_new = np.zeros(N)
        for i in range(N):
            z_tip = depth[i]
            z_min, z_max = z_tip - n_win * dc, z_tip + n_win * dc
            idx = np.where((depth >= z_min) & (depth <= z_max))[0]
            if len(idx) == 0:
                qt_new[i] = qt_inv[i]
                continue
            zp = (depth[idx] - z_tip) / dc
            rho = np.clip(qt_inv[idx] / max(qt_inv[i], 1e-6), 1e-6, 1e6)
            wc = tl2025_filter_weights(zp, rho)
            qm_est = np.sum(qt_inv[idx] * wc)
            qt_new[i] = qm_measured[i] + (qt_inv[i] - qm_est)

        err = (np.sum(np.abs(qt_new - qt_inv)) /
               (np.sum(np.abs(qm_measured)) + 1e-10))
        qt_inv = qt_new
        if err < tol:
            print(f"T&L2025 converged in {it + 1} iterations")
            break
    return qt_inv
