"""
methods/proposed_legacy.py — 【冻结 · 仅供历史分析复现】旧版 λ 驱动卷积核。

⚠ 本模块已于 2026-10-22 被 `methods/proposed.py`（Boussinesq 弹性加权）取代。
   保留原因：`5_parameter_analysis/` 下 λ 敏感性(①②③)、ρ 敏感性、核形状对比图、
   validate_lehane / validate_zhang / case_lehane / case_layered_soil 等脚本
   依赖本模块的 `proposed_kernel` / `calculate_z50` / `calculate_k2` /
   `calculate_lambda_from_rho`，用于复现已发表图件与存档结论。
   **新代码不得再 import 本模块。**

旧版方法本身存在三处已确认缺陷（见 `.workbuddy/memory/2026-10-22.md`）：
  ① 尺度错配：核半宽 ~0.12 D（锥径尺度），而 qp 预测的物理尺度应为桩径 D；
  ② 算子非线性：d_s/d_d/z50/k2 逐点依赖 ρ = qc/qc_tip，w 依赖输入本身；
  ③ 参数冗余：k1 指数 3/2.5、A/B/b、k2 两支、d0 两常数共 7 项，仅 s=bA 与 B 可辨。

以下为原 docstring，保留备查：
------------------------------------------------------------------
命名与 Hammer (2022) 对齐：上/下非对称半窗记为
    d_s（sensing）   —— 桩尖以上，z' < 0
    d_d（developing）—— 桩尖以下，z' ≥ 0
本方法的 d_s / d_d 公式完全由 λ、ρ 驱动（与 Hammer 的 d_s/d_d 量级区间一致：
砂≈对称、黏 d_d > d_s），但为本方法独立定义，非 Hammer 原公式。

非对称系数 λ 重定义为 λ = A·tanh(B·(ρ−1))，满足：
    λ(1) = 0        —— 均匀土（ρ=1）核对称（修旧式 ρ=1 时 λ=4 的硬伤）
    |λ| ≤ A         —— 天然有界，无需 LAM_FLOOR 限幅，几何核恒正无 NaN
z50 仍逐点：每个窗口深度点用自己局部 ρ 定特征长度（对齐 B&D2018 的 z50_dyn）。
------------------------------------------------------------------
"""
from __future__ import annotations

import numpy as np

RHO_MIN_CLIP, RHO_MAX_CLIP = 0.05, 20.0

# ---- 非对称系数 λ = A·tanh(B·(ρ−1)) 超参数 ----
LAM_A = 1.3   # 幅度：|λ| ≤ A
LAM_B = 1.0   # 陡度：ρ∈[0.5, 4] 平滑过渡（ρ=1 处 λ=0，无旧式断崖）

# ---- 非对称半窗 d_s / d_d 幅度系数 ----
# d_s = d0·(1 − b·λ)（上方），d_d = d0·(1 + b·λ)（下方）；λ=0 时 d_s=d_d=d0（对称）。
# 取 b=0.5：A=1.3 时最大 b·λ≈0.65 < 1，半窗恒正、分母安全。
ASYM_B = 0.5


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
    """非对称系数 λ = A·tanh(B·(ρ−1))，满足 λ(1)=0、|λ|≤A（天然有界）。"""
    rho = np.clip(np.asarray(rho, dtype=float), RHO_MIN_CLIP, RHO_MAX_CLIP)
    return LAM_A * np.tanh(LAM_B * (rho - 1.0))


def _interface_rho(rho_safe, rule: str = "maxmin") -> float:
    """代表强度比（仅保留历史签名兼容；当前核已逐点，不再依赖全局 ρ_int 汇总）。"""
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
    z_prime : 归一化深度 (z - z_tip)/DC_STANDARD
    rho     : 比强度 ρ = qc/qc_tip（逐点数组；λ、z50、d_s/d_d 均逐点推导）
    lam     : 非对称系数；为 None 时由**逐点** ρ 经 calculate_lambda_from_rho 推导
              （每个窗口深度点各取自己的局部 λ，满足 λ(1)=0）；也可显式传入标量/数组
              （敏感性/对比图用，覆盖 ρ 推导值）
    D       : 桩径（当前核函数内未按 D 缩放影响区，保留接口兼容）
    rho_interface_rule : 仅保留签名兼容，当前核已逐点，不影响结果
    normalize : 'tip'（锥尖=1，默认，用于核形状图）/
                'integral'（∑w=1，用于卷积）/
                'none'（原始 k1·k2，调用处自行归一化）
    """
    z_prime = np.asarray(z_prime, dtype=float)
    rho_safe = np.clip(np.asarray(rho, dtype=float), RHO_MIN_CLIP, RHO_MAX_CLIP)

    # ---------- 非对称系数 λ：逐点 ----------
    if lam is None:
        lam = calculate_lambda_from_rho(rho_safe)   # 逐点 λ(1)=0、天然有界
    else:
        lam = np.asarray(lam, dtype=float)          # 显式传入（敏感/对比图）保持用户设定

    # z50 逐点：每个窗口深度点用自己局部 ρ 定特征长度（对齐 B&D2018 的 z50_dyn）
    z50 = calculate_z50(rho_safe)

    # 基础半宽 d0（沿用 z50 物理尺度，绝对窗口留桩径/锥径量级）
    d0 = (z50 + 5.0) / 3.5

    # ---------- 上/下非对称半窗 d_s / d_d（命名对齐 Hammer，公式为本方法定义）----------
    #   z' < 0（桩尖以上）→ d_s（sensing）
    #   z' ≥ 0（桩尖以下）→ d_d（developing）
    #   d_s = d0·(1 − b·λ)，d_d = d0·(1 + b·λ)；λ=0 时 d_s = d_d = d0（对称）
    d_s = d0 * (1.0 - ASYM_B * lam)
    d_d = d0 * (1.0 + ASYM_B * lam)
    # 防止显式 lam 极端值（敏感性扫描）导致半窗非正；正常 ρ 推导下恒正
    d_s = np.maximum(d_s, 1e-6)
    d_d = np.maximum(d_d, 1e-6)

    # ---------- 几何核 k1 + 强度修正 k2 ----------
    # k1 = [1 / ((|z'|/d)³ + 1)]^2.5，d 按分支取 d_s(上方) / d_d(下方)
    z_abs = np.abs(z_prime)
    d = np.where(z_prime < 0, d_s, d_d)
    term = (z_abs / d) ** 3 + 1.0
    k1 = (1.0 / term) ** 2.5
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
