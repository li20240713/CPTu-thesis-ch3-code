"""
methods/proposed.py — 本文方法（Proposed Method）卷积核，单一真相源。

所有脚本统一从此处 import，禁止在脚本内重复定义核函数。
λ 统一采用 (ρ−1)³ 形式：calculate_lambda_from_rho。
"""
from __future__ import annotations

import numpy as np

RHO_MIN_CLIP, RHO_MAX_CLIP = 0.05, 20.0


def calculate_z50(rho_interface: float) -> float:
    """特征长度 z50（影响区尺度控制参数）。"""
    rho = np.clip(rho_interface, RHO_MIN_CLIP, RHO_MAX_CLIP)
    return 2.0 + 7.5 * rho / np.sqrt(35.0 + (rho - 4.0) ** 2)


def calculate_k2(rho):
    """强度修正项 k2：强层 ρ≥1 用 2/(1+ρ²)，弱层用 1+2|lnρ|。"""
    rho = np.clip(np.asarray(rho, dtype=float), RHO_MIN_CLIP, RHO_MAX_CLIP)
    k2 = np.zeros_like(rho)
    strong = rho >= 1.0
    weak = ~strong
    k2[strong] = 2.0 / (1.0 + rho[strong] ** 2.0)
    k2[weak] = 1.0 + 2.0 * np.abs(np.log(rho[weak]))
    return k2


def calculate_lambda_from_rho(rho):
    """非对称系数 λ 的统一定义：λ = -2 + 6·exp(-3·(ρ-1)³)。"""
    rho = np.clip(np.asarray(rho, dtype=float), RHO_MIN_CLIP, RHO_MAX_CLIP)
    return -2.0 + 6.0 * np.exp(-3.0 * (rho - 1.0) ** 3)


def _interface_rho(rho_safe, rule: str = "maxmin") -> float:
    """代表强度比。'maxmin'：max(ρ)（若>1）否则 min(ρ）；
    'geomean'：√(min·max)（Case2 分层土用法）。"""
    if rule == "geomean":
        return float(np.sqrt(np.min(rho_safe) * np.max(rho_safe)))
    m = np.max(rho_safe)
    return float(m if m > 1.0 else np.min(rho_safe))


def proposed_kernel(z_prime, rho=1.0, lam=None, D=1.0,
                    rho_interface_rule: str = "maxmin",
                    normalize: str = "tip"):
    """
    本文方法卷积核 w(z')。

    参数
    ----
    z_prime : 归一化深度 (z - z_tip)/D
    rho     : 比强度 ρ = qc/qc_tip（标量或数组）
    lam     : 非对称系数；为 None 时由 ρ 经 calculate_lambda_from_rho 推导
    D       : 桩径（当前核函数内未按 D 缩放影响区，保留接口兼容）
    rho_interface_rule : 'maxmin'（默认）或 'geomean'
    normalize : 'tip'（锥尖=1，默认，用于核形状图）/
                'integral'（∑w=1，用于卷积）/
                'none'（原始 k1·k2，调用处自行归一化）
    """
    z_prime = np.asarray(z_prime, dtype=float)
    rho_safe = np.clip(np.asarray(rho, dtype=float), RHO_MIN_CLIP, RHO_MAX_CLIP)

    if lam is None:
        lam = calculate_lambda_from_rho(np.mean(rho_safe))

    rho_interface = _interface_rho(rho_safe, rho_interface_rule)
    z50 = calculate_z50(rho_interface)

    # ---------- 非对称距离 ----------
    z_abs = np.abs(z_prime)
    z_eff = np.zeros_like(z_prime)
    up, down = z_prime < 0, z_prime >= 0
    z_eff[up] = z_abs[up] * (1.0 + lam)
    z_eff[down] = z_abs[down] / (1.0 + lam)

    # ---------- 几何核 k1 + 强度修正 k2 ----------
    term = (3.5 * z_eff / (z50 + 5.0)) ** 3 + 1.0
    # 非对称项在 lam<-1 且 z'<0 时可使 term<=0，(1/term)**2.5 产生 NaN；
    # 此时对应远离桩尖的点，权重本应趋于 0，故置 0 并抑制告警。
    with np.errstate(invalid="ignore", divide="ignore"):
        k1 = (1.0 / term) ** 2.5
    k1 = np.where(term > 0.0, k1, 0.0)
    k2 = calculate_k2(rho_safe)
    w = k1 * k2

    if normalize == "none":
        return np.maximum(w, 0.0)
    if normalize == "integral":
        s = np.sum(w)
        return w / s if s > 1e-10 else w
    # 默认 'tip'
    idx = np.argmin(np.abs(z_prime))
    return w / w[idx] if w[idx] > 1e-10 else w
