"""
methods/m00_format/utils.py — 共享工具：数据平滑、权重分配、qp 预测引擎。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

# numpy>=2.0 将 np.trapz 重命名为 np.trapezoid，这里做向后兼容
trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

from ..m01_literature import bd2018, begemann, tl2025
from ..m02_proposed import prop_kernel

# 归一化深度常数：锥径 d_c ≈ 0.0357 m
# 用于 bd2018 / tl2025 / begemann 的**锥尺度**滤波。
# 注意：本文方法（proposed）自 2026-10-22 起改用**桩径 D 尺度**的 Boussinesq 核，
# 不再使用 dc；dc 仅服务于仍以锥尺度工作的对比方法与历史 λ 分析。
DC_STANDARD = 0.0357


def sort_xy(depth, qc):
    """排序 + 去 NaN，返回 (z, q) 两个升序一维数组（按 depth 升序）。

    供卷积核与桩端平均技术共用：所有 (depth, qc) 输入先过这一层，
    保证后续窗口掩码与积分都在干净、单调的数组上进行。
    """
    z = np.asarray(depth, dtype=float)
    q = np.asarray(qc, dtype=float)
    m = np.isfinite(z) & np.isfinite(q)
    z, q = z[m], q[m]
    order = np.argsort(z)
    return z[order], q[order]


def nanmean_safe(arr):
    """去 NaN/inf 后求均值；空数组返回 nan（而非 RuntimeWarning + nan 混用）。"""
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else np.nan


def smooth_data(data, window_length=15, polyorder=1):
    """线性插值补缺失 + Savitzky-Golay 平滑。"""
    data = np.asarray(data, dtype=float)
    if len(data) < window_length:
        return data
    df = pd.Series(data).interpolate(method="linear").bfill().ffill()
    wl = window_length + 1 if window_length % 2 == 0 else window_length
    return savgol_filter(df.values, wl, polyorder)


def smooth_series(y, window=11, poly=2):
    """仅 Savitzky-Golay 平滑（Lehane 数据 qp 二次平滑用）。
    先做线性插值与首尾填充，避免 NaN/inf 导致 savgol 报错。"""
    y = np.asarray(y, dtype=float)
    if len(y) < window:
        return y
    s = pd.Series(y).interpolate(method="linear").bfill().ffill()
    return savgol_filter(s.values, window, poly)


def get_weights(depth_win, qc_win, z_tip, qc_tip, D, method, dc=DC_STANDARD,
                chi=None, eta=None, xi_max=None):
    """按方法返回卷积权重（已按各自约定归一化）。

    proposed 走 `methods.prop_kernel`（Boussinesq 弹性加权，桩径 D 尺度，物理距离）；
    其余 method 为文献对照（锥径 dc 尺度）。
    chi / eta / xi_max 仅对 proposed 生效。
    """
    depth_win = np.asarray(depth_win, dtype=float)
    qc_win = np.asarray(qc_win, dtype=float)
    dist = depth_win - z_tip
    z_prime = dist / dc
    rho = qc_win / max(qc_tip, 1e-6)

    if method == "begemann":
        w = np.where((dist >= -8.0 * D) & (dist <= 3.5 * D), 1.0, 0.0)
        area = trapz(w, x=depth_win)
        return w / area if area > 0 else w
    if method in ("tl2018", "tl2025"):
        return tl2025.tl2025_filter_weights(z_prime, rho)
    if method == "bd2018":
        return bd2018.bd2018_filter_weights(z_prime, rho)
    if method == "proposed":
        # 本分支（feat/cavity-expansion-window）：本文方法已改为「理论窗口 +
        # 统一权重」制，见 methods/m02_proposed/prop_kernel.py 的 qc_avg_window / weight_s；
        # 旧的 χ/η 参数化 proposed_kernel 已随 prop_prandtl 移除。
        raise NotImplementedError(
            "proposed 权重请改用 prop_kernel.qc_avg_window（窗口制）；"
            "get_weights 仅保留文献对照（bd2018/tl2025/begemann）。")
    return np.zeros_like(dist)


def predict_qp(qc, depths, D, method, z_range=(3.0, 4.9), dc=DC_STANDARD):
    """沿深度扫描预测桩端阻力 qp。"""
    qc = np.asarray(qc, dtype=float)
    depths = np.asarray(depths, dtype=float)
    target_zs = np.arange(z_range[0], z_range[1] + 0.005, 0.01)
    preds = []
    search_limit = 10.0 * D

    for z_t in target_zs:
        mask = (depths >= z_t - search_limit) & (depths <= z_t + search_limit)
        if np.sum(mask) < 5:
            preds.append(np.nan)
            continue
        qc_tip = qc[np.argmin(np.abs(depths - z_t))]
        w = get_weights(depths[mask], qc[mask], z_t, qc_tip, D, method, dc=dc)
        # 输入数据含 NaN 时权重会传播为 NaN，按原 Case1 逻辑回退到 qc_tip
        if not np.all(np.isfinite(w)):
            preds.append(qc_tip)
        else:
            # 统一积分归一：qp = ∫(qc·w)dz / ∫w dz（加权均值），与步距 Δz 无关。
            # 此前 T&L2025 走 else 分支只算 ∫(qc·w)dz（求和归一权重），在 Δz≠1 时差 Δz 因子。
            denom = trapz(w, depths[mask])
            preds.append(trapz(qc[mask] * w, depths[mask]) / denom
                         if denom > 1e-10 else qc_tip)
    return target_zs, np.array(preds)
