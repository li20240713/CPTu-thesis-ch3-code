"""
methods/utils.py — 共享工具：数据平滑、权重分配、qp 预测引擎。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

# numpy>=2.0 将 np.trapz 重命名为 np.trapezoid，这里做向后兼容
trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

from . import bd2018, begemann, proposed, tl2025

# 归一化深度常数：特征长度 = 1 个锥径 d_c ≈ 0.0357 m
# （用户决策：核尺度统一为锥径尺度，与 Hammer 2022 的 d_s/d_d 量级一致；
#  get_weights/predict_qp 与 bd2018/tl2025 正反滤波共用同一 dc，维持全框架单一尺度）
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
                lam=None, lam_shift=0.0):
    """按方法返回卷积权重（已按各自约定归一化）。

    lam / lam_shift 仅对 proposed 生效，用于 λ 敏感性分析：
        lam       : 显式 λ（标量 = 全窗口常数 λ；数组 = 逐点 λ），None 时由逐点 ρ 推导
        lam_shift : 在逐点 λ(ρ) 上整体平移 δ（lam 非 None 时忽略）
    核函数本身仍在 methods/proposed.py 内，此处只做 λ 通道透传。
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
        # 与 B&D2018/T&L2025 一致走求和归一（∑w=1）；锥尖归一仅留给核形状对比图。
        # qp 预测时用 trapz 比值，归一化尺度会抵消，故此处改动不影响 qp。
        lam_eff = lam
        if lam_eff is None and abs(lam_shift) > 0.0:
            lam_eff = proposed.calculate_lambda_from_rho(rho) + lam_shift
        return proposed.proposed_kernel(z_prime, rho, lam=lam_eff, D=D,
                                        normalize="integral")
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


def convolve_profile(depth, qc, method="proposed", dc=DC_STANDARD,
                     half_width_dc=15.0, lam=None, lam_shift=0.0,
                     min_points=5, smooth=None, return_lam=False):
    """沿深度逐点滑动卷积，返回代表值（qm）剖面——qp 预测的通用引擎。

    与 predict_qp 的区别：predict_qp 只在固定深度区间 (z_range) 上扫描、
    窗口按 10·D 取；本函数对**输入剖面的每个采样点**都算一次，
    窗口按「锥径尺度」half_width_dc·d_c 取，供敏感性/消融分析逐深度比对。

    参数
    ----
    half_width_dc : 单边窗口（单位 d_c），默认 15 d_c ≈ 0.54 m
    lam, lam_shift : 见 get_weights（仅 proposed 生效）
    smooth        : 非 None 时先对 qc 做 Savitzky-Golay 平滑（window, poly）
    return_lam   : True 时额外返回每个深度点的代表 λ（窗口内逐点 λ 的均值 + shift）

    返回 (z, qm) 或 (z, qm, lam_repr)
    """
    z, q = sort_xy(depth, qc)
    if smooth is not None:
        q = smooth_series(q, window=int(smooth[0]), poly=int(smooth[1]))

    half = half_width_dc * dc
    qm = np.full(z.shape, np.nan)
    lam_repr = np.full(z.shape, np.nan)

    for i, z_tip in enumerate(z):
        mask = (z >= z_tip - half) & (z <= z_tip + half)
        if int(np.count_nonzero(mask)) < min_points:
            qm[i] = q[i]
            continue
        qc_tip = q[i]
        rho = np.clip(q[mask] / max(qc_tip, 1e-6), 1e-4, None)
        w = get_weights(z[mask], q[mask], z_tip, qc_tip, dc, method, dc=dc,
                        lam=lam, lam_shift=lam_shift)
        if not np.all(np.isfinite(w)):
            qm[i] = qc_tip
            continue
        denom = trapz(w, x=z[mask])
        qm[i] = (trapz(q[mask] * w, x=z[mask]) / denom
                 if denom > 1e-10 else qc_tip)
        if return_lam:
            base = proposed.calculate_lambda_from_rho(rho)
            lam_repr[i] = float(np.mean(base)) + (lam_shift if lam is None else 0.0)

    if return_lam:
        return z, qm, lam_repr
    return z, qm
