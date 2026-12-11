"""
methods/m01_literature/bd2018.py — Boulanger & DeJong (2018) 卷积核 + 正/反滤波。
"""
from __future__ import annotations

import numpy as np


def bd2018_filter_weights(z_prime, rho, z50_ref=4.0, mz=3.0, m50=0.5, mq=2.0):
    """B&D2018 卷积核（积分归一化 ∑w=1）。

    注：z50_ref=4.0 为 B&D2018 论文正文基准值（p.30）；
    开源实现 ngl_tools 取 4.2，两者略有差异，此处以论文为准。
    """
    z_prime = np.asarray(z_prime, dtype=float)

    C1 = np.where(z_prime >= 0, 1.0,
                  np.where(z_prime >= -4.0, 1.0 + z_prime / 8.0, 0.5))
    C2 = np.where(z_prime >= 0, 1.0, 0.8)

    rho_safe = np.clip(rho, 1e-6, 1e6)
    A = 1.0 - 1.0 / (1.0 + rho_safe ** (-m50))
    z50_dynamic = 1.0 + A * (2.0 * z50_ref * C2 - 2.0)
    z50_dynamic = np.maximum(z50_dynamic, 1e-6)

    w1 = C1 / (1.0 + (np.abs(z_prime) / z50_dynamic) ** mz)
    w2 = np.sqrt(2.0 / (1.0 + rho_safe ** mq))
    wc = w1 * w2

    s = np.sum(wc)
    if s < 1e-10:
        wc_norm = np.zeros_like(wc)
        wc_norm[len(wc) // 2] = 1.0
    else:
        wc_norm = wc / s
    return wc_norm


def bd2018_forward_filter(qt, depth, dc=0.0357, n_win=30, z50_ref=4.0):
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
        rho = qt[idx] / max(qt[i], 1e-6)
        rho = np.clip(rho, 0.05, 20.0)
        wc = bd2018_filter_weights(zp, rho, z50_ref=z50_ref)
        qm_est[i] = np.sum(qt[idx] * wc)
    return qm_est


def bd2018_inverse_filter(qm_measured, depth, dc=0.0357,
                          max_iter=100, tol=6e-6, n_win=30, z50_ref=4.0):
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
            rho = qt_inv[idx] / max(qt_inv[i], 1e-6)
            rho = np.clip(rho, 0.05, 20.0)
            wc = bd2018_filter_weights(zp, rho, z50_ref=z50_ref)
            qm_est = np.sum(qt_inv[idx] * wc)
            qt_new[i] = qm_measured[i] + (qt_inv[i] - qm_est)

        err = (np.sum(np.abs(qt_new - qt_inv)) /
               (np.sum(np.abs(qm_measured)) + 1e-10))
        qt_inv = qt_new
        if err < tol:
            print(f"B&D2018 converged in {it + 1} iterations")
            break
    return qt_inv
