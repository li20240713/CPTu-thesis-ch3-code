"""
methods/proposed.py — 本文方法（Proposed Method）卷积核，单一真相源。

所有脚本统一从此处 import，禁止在脚本内重复定义核函数。
λ 统一采用 (ρ−1)³ 形式：calculate_lambda_from_rho（逐点推导并限幅到 LAM_FLOOR）。
z50 已改为逐点：每个窗口深度点用自己局部 ρ 定特征长度（对齐 B&D2018 的 z50_dyn）。
"""
from __future__ import annotations

import numpy as np

RHO_MIN_CLIP, RHO_MAX_CLIP = 0.05, 20.0
LAM_FLOOR = -0.9  # λ 下限：保证 1+λ > 0，避免非对称因子为负导致核塌缩（P0）


def calculate_z50(rho_interface):
    """特征长度 z50（影响区尺度控制参数），支持标量或逐点数组。"""
    rho = np.clip(np.asarray(rho_interface, dtype=float), RHO_MIN_CLIP, RHO_MAX_CLIP)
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
    rho     : 比强度 ρ = qc/qc_tip（逐点数组；λ 与 z50 均逐点推导）
    lam     : 非对称系数；为 None 时由**逐点** ρ 经 calculate_lambda_from_rho 推导
              （每个窗口深度点各取自己的局部 λ，并限幅到 LAM_FLOOR）；也可显式传入标量/数组
    D       : 桩径（当前核函数内未按 D 缩放影响区，保留接口兼容）
    rho_interface_rule : 仅保留签名兼容（历史用于 z50 的全局 ρ_int 汇总）；
              当前 z50 已逐点，此参数不再影响核，可忽略
    normalize : 'tip'（锥尖=1，默认，用于核形状图）/
                'integral'（∑w=1，用于卷积）/
                'none'（原始 k1·k2，调用处自行归一化）
    """
    z_prime = np.asarray(z_prime, dtype=float)
    rho_safe = np.clip(np.asarray(rho, dtype=float), RHO_MIN_CLIP, RHO_MAX_CLIP)

    # ---------- 非对称系数 λ：逐点 + 限幅 ----------
    if lam is None:
        # 逐点 λ：每个窗口深度点用自己的局部 ρ 推导；
        # 限幅到 LAM_FLOOR(>-1)，保证 1+λ>0，避免非对称因子为负导致核塌缩（P0）
        lam = np.clip(calculate_lambda_from_rho(rho_safe), LAM_FLOOR, None)
    else:
        # 显式传入的 lam（敏感性/对比图）保持用户设定，不做限幅
        lam = np.asarray(lam, dtype=float)

    # z50 逐点：每个窗口深度点用自己局部 ρ 定特征长度
    # （对齐 B&D2018 的 z50_dyn 思路）；rho_interface_rule 仅保留签名兼容，z50 不再依赖全局 ρ_int 汇总
    z50 = calculate_z50(rho_safe)

    # ---------- 非对称距离 z_eff（逐点，lam 随深度变化）----------
    z_abs = np.abs(z_prime)
    z_eff = np.zeros_like(z_prime)
    up, down = z_prime < 0, z_prime >= 0
    if lam.ndim == 0:   # 显式传入标量 lam：整核同值（敏感性/对比图用）
        z_eff[up] = z_abs[up] * (1.0 + lam)
        z_eff[down] = z_abs[down] / (1.0 + lam)
    else:               # 逐点 lam：每个深度点用自己的局部 λ
        asym = 1.0 + lam
        z_eff[up] = z_abs[up] * asym[up]
        z_eff[down] = z_abs[down] / asym[down]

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
