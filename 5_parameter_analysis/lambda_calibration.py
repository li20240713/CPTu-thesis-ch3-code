"""
lambda_calibration.py — 验证3：λ 的 A/B/b 标定（对照 Hammer 2022 物理区间）。

核心思想：本文方法核的非对称由 λ = A·tanh(B·(ρ−1)) 驱动，
上/下非对称半窗 d_s = d0·(1−bλ)、d_d = d0·(1+bλ)，故
    d_d / d_s = (1 + b·A·tanh(B(ρ−1))) / (1 − b·A·tanh(B(ρ−1)))
该比值只依赖乘积 s = b·A 与陡度 B，与 A、b 各自无关（仅乘积可辨）。

Hammer(2022) 物理实测区间（单位 d_c）：
    - 砂（sand，近均匀 ρ≈1）：d_s ≈ d_d ≈ 2–5 d_c  →  dd/ds ≈ 1
    - 黏（clay，软→硬界面）：d_s ≈ 1 d_c，d_d ≈ 2–6 d_c  →  dd/ds ≈ 2–6
故 dd/ds 随 ρ（层间阻力比）从 1（砂）单调增至 ~6（黏，饱和）。

做法：
    1. 用 Hammer 典型 dd/ds(ρ) 曲线作目标，最小二乘拟合 s=bA 与 B；
    2. 叠加当前参数（A=1.3,B=1.0,b=0.5 → s0=0.65）模型曲线作对比；
    3. 核算绝对距离 d_s/d_d(ρ)（当前参数），对照 Hammer 砂/黏端元。

公式真相源统一来自 methods.proposed（禁止脚本内重复定义），calibration 仅改写模块级
常量 LAM_A/LAM_B/ASYM_B 后调用 calculate_lambda_from_rho / calculate_z50。
输出：2Output/5_parameter_analysis/sensitivity/lambda_calibration_*.svg
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from scipy.optimize import curve_fit

from methods.plot_style import set_style, apply_base_style, label_panel, save
import methods.proposed as P
import paths

set_style()

# ===================== Hammer 目标：dd/ds 随 ρ 的典型曲线 =====================
# ρ 为层间比强度（下卧层/上覆层阻力比）；ρ=1 均匀(砂)→比值1；ρ=2–4 软→硬黏界面→2–6。
RHO_T = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
R_T = np.array([1.0, 1.5, 2.2, 3.2, 4.3, 5.2, 6.0, 6.0])   # Hammer 中央趋势（饱和于黏土上限 6）


def ratio_model(rho, s, B):
    """dd/ds 模型：s = b·A（乘积），B 陡度。λ 仅以 s·tanh(B(ρ−1)) 进入比值。"""
    lam_eff = s * np.tanh(B * (rho - 1.0))
    return (1.0 + lam_eff) / (1.0 - lam_eff)


# ===================== 最小二乘拟合 s=bA 与 B =====================
popt, _ = curve_fit(ratio_model, RHO_T, R_T,
                    p0=[0.65, 1.0], bounds=([0.30, 0.30], [0.90, 3.0]))
s_fit, B_fit = popt
print(f"[Calib] 拟合结果: s=bA = {s_fit:.3f},  B = {B_fit:.3f}")
print(f"[Calib] 当前参数: s0=bA = {0.5*1.3:.3f} (A=1.3, b=0.5),  B0 = 1.0")

# ===================== 当前参数与拟合参数的 dd/ds 曲线 =====================
rho_grid = np.linspace(1.0, 5.0, 200)
R_current = ratio_model(rho_grid, 0.5 * 1.3, 1.0)        # 当前 s0=0.65, B0=1.0
R_fit = ratio_model(rho_grid, s_fit, B_fit)              # 拟合
R_sat_current = (1.0 + 0.65) / (1.0 - 0.65)              # 当前饱和上限 dd/ds
R_sat_fit = (1.0 + s_fit) / (1.0 - s_fit)               # 拟合饱和上限


def ds_dd(rho, A, B, b):
    """绝对半窗 d_s/d_d（单位 d_c），复用 methods.proposed 真相源。"""
    P.LAM_A, P.LAM_B, P.ASYM_B = A, B, b
    lam = P.calculate_lambda_from_rho(np.asarray(rho, float))
    z50 = P.calculate_z50(np.asarray(rho, float))
    d0 = (z50 + 5.0) / 3.5
    ds = d0 * (1.0 - b * lam)
    dd = d0 * (1.0 + b * lam)
    return ds, dd, lam


# 当前参数下绝对距离（端元对照）
ds_cur, dd_cur, _ = ds_dd(rho_grid, 1.3, 1.0, 0.5)
# 代表性黏土层界面 ρ=3 处数值（Hammer 黏土端元）
ds_3, dd_3, lam_3 = ds_dd(3.0, 1.3, 1.0, 0.5)
ds_1, dd_1, lam_1 = ds_dd(1.0, 1.3, 1.0, 0.5)            # 砂端元 (ρ=1)
print(f"[Calib] ρ=1 (砂):      d_s={ds_1:.2f} d_c, d_d={dd_1:.2f} d_c  (Hammer 砂: ≈2–5 d_c, 对称)")
print(f"[Calib] ρ=3 (黏土界面): d_s={ds_3:.2f} d_c, d_d={dd_3:.2f} d_c  "
      f"(Hammer 黏: d_s≈1, d_d≈2–6 d_c)")
print(f"[Calib] 当前饱和 dd/ds = {R_sat_current:.2f} (Hammer 黏上限 6); "
      f"拟合饱和 dd/ds = {R_sat_fit:.2f}")

# ===================== 图1：dd/ds 比值对照 + 最小二乘拟合 =====================
fig1, ax = plt.subplots(figsize=(6.5, 5))
# Hammer 实测可接纳区间 [1, 6]（砂 1 → 黏 6）
ax.axhspan(1.0, 6.0, color="#BDBDBD", alpha=0.25, label="Hammer(2022) range [1, 6]")
ax.plot(RHO_T, R_T, "o", color="#444444", ms=6, label="Hammer target (central)")
ax.plot(rho_grid, R_current, color="#1C4D8D", lw=2.0,
        label=f"Current (s={0.5*1.3:.2f}, B=1.0)")
ax.plot(rho_grid, R_fit, color="#C00000", lw=2.0, ls="--",
        label=f"Fitted (s={s_fit:.2f}, B={B_fit:.2f})")
ax.set_xlim(1, 5)
ax.set_ylim(0, 7)
ax.set_xticks(np.arange(1, 5.0001, 1))
ax.set_yticks(np.arange(0, 7.0001, 1))
apply_base_style(ax, xlabel=r"比强度 $\rho$ (层间阻力比)",
                 ylabel=r"非对称比 $d_d/d_s$",
                 invert_y=False, add_tip_label=False, grid=False)
label_panel(ax, "(a)", loc="tl")
legend = ax.legend(loc="lower right", frameon=True, fancybox=False,
                   edgecolor="black")
legend.get_frame().set_linewidth(1.5)
fig1.tight_layout()
save(fig1, paths.output("04_标定与验证", "Fig12_lambda_calibration_ratio.svg"), dpi=300)
plt.close(fig1)

# ===================== 图2：绝对距离 d_s / d_d（单位 d_c）对照 Hammer 端元 =====================
fig2, ax2 = plt.subplots(figsize=(6.5, 5))
ax2.plot(rho_grid, ds_cur, color="#1C4D8D", lw=2.0, label=r"$d_s$ (sensing, current)")
ax2.plot(rho_grid, dd_cur, color="#C00000", lw=2.0, label=r"$d_d$ (developing, current)")
# Hammer 黏土参考：d_s≈1，d_d∈[2,6]
ax2.axhline(1.0, color="#1C4D8D", ls=":", lw=1.2)
ax2.axhspan(2.0, 6.0, color="#C00000", alpha=0.12, label=r"Hammer clay $d_d\in[2,6]$")
ax2.axhline(1.0, color="#1C4D8D", ls=":", lw=1.2)
ax2.scatter([3.0], [ds_3], color="#1C4D8D", zorder=5)
ax2.scatter([3.0], [dd_3], color="#C00000", zorder=5)
ax2.annotate(f"ρ=3: d_s={ds_3:.1f}, d_d={dd_3:.1f} d_c",
              xy=(3.0, dd_3), xytext=(3.15, 4.0),
              fontsize=10, fontproperties=FontProperties(family="Times New Roman"),
              arrowprops=dict(arrowstyle="->", color="black"))
ax2.set_xlim(1, 5)
ax2.set_ylim(0, 7)
ax2.set_xticks(np.arange(1, 5.0001, 1))
ax2.set_yticks(np.arange(0, 7.0001, 1))
apply_base_style(ax2, xlabel=r"比强度 $\rho$",
                 ylabel=r"感知/发展距离 (× $d_c$)",
                 invert_y=False, add_tip_label=False, grid=False)
label_panel(ax2, "(b)", loc="tl")
legend2 = ax2.legend(loc="upper left", frameon=True, fancybox=False,
                      edgecolor="black")
legend2.get_frame().set_linewidth(1.5)
fig2.tight_layout()
save(fig2, paths.output("04_标定与验证", "Fig13_lambda_calibration_distance.svg"), dpi=300)
plt.close(fig2)

# 还原模块级常量（不影响其他脚本，仅本进程）
P.LAM_A, P.LAM_B, P.ASYM_B = 1.3, 1.0, 0.5

print("λ A/B/b 标定图绘制完成。")
