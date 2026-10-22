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

做法（一致性检验，非定量标定）：
    1. 绘制本文模型 dd/ds(ρ) 曲线（当前参数 A=1.3,B=1.0,b=0.5 → s0=0.65）；
    2. 叠加 Hammer(2022) §6.1 报道的砂→黏经验区间 [1, 6] 作对照；
    3. 核算绝对距离 d_s/d_d(ρ)（当前参数），对照 Hammer 砂/黏端元（Fig13）。
注：Hammer 经验区间来自其 §6.1 文字描述，非逐点实测；若需定量标定，
    应 digitize 其 Table 1 / Figures 4–7 中的真实 sensing/developing 距离。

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
from methods.plot_style import set_style, apply_base_style, label_panel, save, FONT_CN, FONT_EN
import methods.proposed_legacy as P
import paths

set_style()

# 中文 + 公式混排支持：mathtext 正文字体设为 STSong（单文件 .ttf 宋体；
# mathtext 读不了 .ttc 的 SimSun，故用同属宋体的 STSong 承载 \text{} 中文）。
# 数学变量/数字用 Times New Roman 斜体，保证 d_s/d_d 等呈公式样式。
plt.rcParams["mathtext.fontset"] = "custom"
plt.rcParams["mathtext.rm"] = "STSong"             # \text{} 中文走宋体
plt.rcParams["mathtext.it"] = "Times New Roman"    # 数学变量（d_s 等）斜体公式
plt.rcParams["mathtext.bf"] = "Times New Roman"
plt.rcParams["mathtext.sf"] = "Times New Roman"

# 注：Hammer(2022) 经验区间 [1, 6] 来自其 §6.1 文字描述（砂 d_s≈d_d；黏土 d_d 可达 6 倍 d_s），
# 非逐点实测。若需定量标定，应 digitize 其 Table 1 / Figures 4–7 的真实 sensing/developing 距离。


def ratio_model(rho, s, B):
    """dd/ds 模型：s = b·A（乘积），B 陡度。λ 仅以 s·tanh(B(ρ−1)) 进入比值。"""
    lam_eff = s * np.tanh(B * (rho - 1.0))
    return (1.0 + lam_eff) / (1.0 - lam_eff)


# ===================== 当前参数的 dd/ds 曲线（一致性检验，不做拟合） =====================
rho_grid = np.linspace(1.0, 5.0, 200)
R_current = ratio_model(rho_grid, 0.5 * 1.3, 1.0)        # 当前 s0=0.65, B0=1.0
R_sat_current = (1.0 + 0.65) / (1.0 - 0.65)              # 当前饱和上限 dd/ds
print(f"[Calib] 当前参数: s0=bA = {0.5*1.3:.3f} (A=1.3, b=0.5),  B0 = 1.0")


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
print(f"[Calib] 当前饱和 dd/ds = {R_sat_current:.2f} (Hammer 黏上限 6)")

# ===================== 图1：dd/ds 比值 vs Hammer(2022) 报道区间（一致性检验） =====================
fig1, ax = plt.subplots(figsize=(6.5, 5))
# Hammer(2022) §6.1 报道经验区间：砂 d_s≈d_d (≈1) → 黏土 d_d 可达 6 倍 d_s
ax.axhspan(1.0, 6.0, color="#BDBDBD", alpha=0.25,
           label="Hammer (2022) 经验区间 [1, 6]")
# 多组 (S, B) 曲线，展示非对称幅度 S=bA 与陡度 B 的敏感性
#   S 增大 → 饱和 dd/ds 更高（更不对称）；B 增大 → 过渡更陡（更早达饱和）
param_sets = [
    # (S,    B,   label,                    color,     ls,              lw)
    (0.40, 1.0, r"$S=0.40,\ B=1.0$",        "#7F7F7F", "--",             1.5),
    (0.65, 1.0, r"$S=0.65,\ B=1.0$",        "#1C4D8D", "-",              2.5),
    (0.70, 1.0, r"$S=0.70,\ B=1.0$",        "#E07B39", ":",              1.5),
    (0.65, 0.6, r"$S=0.65,\ B=0.6$",        "#2E8B57", "-.",             1.5),
    (0.75, 1.0, r"$S=0.75,\ B=1.0$",        "#C00000", (0, (3, 1, 1, 1)), 1.5),
]
for _S, _B, _lab, _col, _ls, _lw in param_sets:
    ax.plot(rho_grid, ratio_model(rho_grid, _S, _B),
            color=_col, lw=_lw, ls=_ls, label=_lab)
ax.set_xlim(1, 5)
ax.set_ylim(0, 7)
ax.set_xticks(np.arange(1, 5.0001, 1))
ax.set_yticks(np.arange(0, 7.0001, 1))
apply_base_style(ax, xlabel=r"比强度 $\rho$ (层间阻力比)",
                 ylabel=r"非对称比 $d_d/d_s$",
                 invert_y=False, add_tip_label=False, grid=False)
# 图例置于图内右下角空白区（高 ρ、低 dd/ds 处曲线不经过），避免与 x 轴标签重叠
legend = ax.legend(loc="lower right", frameon=True, fancybox=False,
                   edgecolor="black", facecolor="white", framealpha=1.0, ncol=2)
legend.get_frame().set_linewidth(1.5)
# 图例：英文走 Times New Roman，中文走 SimSun（字体回退）
_legend_fp = FontProperties(family=[FONT_EN, FONT_CN])
for _t in legend.get_texts():
    _t.set_fontproperties(_legend_fp)
fig1.tight_layout()
save(fig1, paths.output("04_标定与验证", "Fig12_lambda_calibration_ratio.svg"), dpi=300)
plt.close(fig1)

# ===================== 图2：绝对距离 d_s / d_d（单位 d_c）对照 Hammer 端元 =====================
fig2, ax2 = plt.subplots(figsize=(6.5, 5))
ax2.plot(rho_grid, ds_cur, color="#1C4D8D", lw=2.0, label=r"$d_s\,\text{感知距离}$")
ax2.plot(rho_grid, dd_cur, color="#C00000", lw=2.0, ls="--", label=r"$d_d\,\text{发展距离}$")
# Hammer 黏土参考：d_s≈1，d_d∈[2,6]
ax2.axhline(1.0, color="#1C4D8D", ls=":", lw=1.2, label=r"$\text{Hammer 黏土 }d_s\approx1$")
ax2.axhspan(2.0, 6.0, color="#C00000", alpha=0.12, label=r"$\text{Hammer 黏土 }d_d\in[2,6]$")
ax2.set_xlim(1, 5)
ax2.set_ylim(0, 7)
ax2.set_xticks(np.arange(1, 5.0001, 1))
ax2.set_yticks(np.arange(0, 7.0001, 1))
apply_base_style(ax2, xlabel=r"比强度 $\rho$",
                 ylabel=r"感知/发展距离 (× $d_c$)",
                 invert_y=False, add_tip_label=False, grid=False)
legend2 = ax2.legend(loc="upper left", frameon=True, fancybox=False,
                      edgecolor="black")
legend2.get_frame().set_linewidth(1.5)
for _t in legend2.get_texts():
    _t.set_fontproperties(_legend_fp)
fig2.tight_layout()
save(fig2, paths.output("04_标定与验证", "Fig13_lambda_calibration_distance.svg"), dpi=300)
plt.close(fig2)

# 还原模块级常量（不影响其他脚本，仅本进程）
P.LAM_A, P.LAM_B, P.ASYM_B = 1.3, 1.0, 0.5

print("λ A/B/b 标定图绘制完成。")
