"""
hyperparams_sensitivity.py — 本文方法超参数 A / B 敏感性分析（λ(ρ) 响应）。

超参数定义（methods.proposed 模块级常量，当前标定取值）：
    A  = LAM_A   —— 非对称系数 λ 的幅度（|λ| ≤ A）
    B  = LAM_B   —— λ = A·tanh(B·(ρ−1)) 的陡度
    b  = ASYM_B  —— 上下非对称半窗幅度：d_s=d0·(1−bλ), d_d=d0·(1+bλ)

扫描方式：临时改写 methods.proposed 的模块级常量，核函数与公式仍统一来自
methods.proposed（单一真相源），不在本脚本内重复定义。

工况：λ(ρ)=A·tanh(B(ρ−1))，扫描 A∈{0.5,1.0,1.3,2.0} 与 B∈{0.5,1.0,2.0}。
输出：2Output/5_parameter_analysis/sensitivity/hyperparams_1_lambda_rho.svg
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

from methods.plot_style import set_style, apply_base_style, save
import methods.proposed_legacy as P
from methods.proposed_legacy import calculate_lambda_from_rho
import paths

set_style()

# 与同目录敏感性脚本保持一致的调色板
custom_colors = ["#1C4D8D", "#2B6CB0", "#088395", "#6B4C9A", "#9B5DE0"]

# 基准（标定）取值
A0, B0, b0 = 1.3, 1.0, 0.5

# 核形状扫描用的归一化深度网格与工况（已删除核形状敏感性图，本节保留还原函数）
def _restore():
    """还原模块级常量为标定取值，避免影响后续计算/导入。"""
    P.LAM_A, P.LAM_B, P.ASYM_B = A0, B0, b0


# ===================== 图1：λ(ρ) 对 A / B 的响应 =====================
rho_line = np.linspace(0.05, 10, 400)
fig1, (axA, axB) = plt.subplots(1, 2, figsize=(10, 5))

A_list = [0.5, 1.0, 1.3, 2.0]
for i, A in enumerate(A_list):
    P.LAM_A, P.LAM_B = A, B0
    axA.plot(rho_line, calculate_lambda_from_rho(rho_line),
             color=custom_colors[i % len(custom_colors)], linewidth=1.5, label=f"$A={A}$")
axA.axhline(0, color="black", linestyle=":", linewidth=1.0)
axA.axvline(1, color="black", linestyle=":", linewidth=1.0)
apply_base_style(axA, xlabel=r"比强度 $\rho$", ylabel=r"非对称系数 $\lambda$",
                 invert_y=False, add_tip_label=False)
axA.legend(loc="lower right", frameon=True, fancybox=False, edgecolor="black").get_frame().set_linewidth(1.5)

B_list = [0.5, 1.0, 2.0]
for i, B in enumerate(B_list):
    P.LAM_A, P.LAM_B = A0, B
    axB.plot(rho_line, calculate_lambda_from_rho(rho_line),
             color=custom_colors[i % len(custom_colors)], linewidth=1.5, label=f"$B={B}$")
axB.axhline(0, color="black", linestyle=":", linewidth=1.0)
axB.axvline(1, color="black", linestyle=":", linewidth=1.0)
apply_base_style(axB, xlabel=r"比强度 $\rho$", ylabel=r"非对称系数 $\lambda$",
                 invert_y=False, add_tip_label=False)
axB.legend(loc="lower right", frameon=True, fancybox=False, edgecolor="black").get_frame().set_linewidth(1.5)

# y 轴：规整刻度（0.5 步长，结尾 0/5）
# (a) A 扫描：λ 幅度可达 ±2.0
axA.set_ylim(-1.5, 2.5)
axA.set_yticks(np.arange(-1.5, 2.5001, 0.5))
axA.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))   # 强制 "2.0"/"2.5" 显示
# (b) B 扫描：仅调陡度，λ 上限约 1.3
axB.set_ylim(-1.5, 1.5)
axB.set_yticks(np.arange(-1.5, 1.5001, 0.5))
axB.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

# 子图编号 (a)/(b) 置于右上角
for ax, tag in ((axA, "(a)"), (axB, "(b)")):
    ax.text(0.98, 0.98, tag, transform=ax.transAxes, ha="right", va="top",
            fontsize=13, fontweight="normal")

plt.tight_layout()
save(fig1, paths.output("03_参数敏感性", "Fig10_hyperparams_lambda_rho.svg"), dpi=300)
plt.close(fig1)
_restore()

# ===================== 核形状对 A/B/b 的响应图已删除（按用户要求）=====================

print("超参数 A/B 敏感性分析完成，已保存 1 张 SVG。")
