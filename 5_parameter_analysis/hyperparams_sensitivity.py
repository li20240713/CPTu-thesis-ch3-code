"""
hyperparams_sensitivity.py — 本文方法超参数 A / B / b 敏感性分析。

超参数定义（methods.proposed 模块级常量，当前标定取值）：
    A  = LAM_A   —— 非对称系数 λ 的幅度（|λ| ≤ A）
    B  = LAM_B   —— λ = A·tanh(B·(ρ−1)) 的陡度
    b  = ASYM_B  —— 上下非对称半窗幅度：d_s=d0·(1−bλ), d_d=d0·(1+bλ)

扫描方式：临时改写 methods.proposed 的模块级常量，核函数与公式仍统一来自
methods.proposed（单一真相源），不在本脚本内重复定义。

工况：ρ=5（非对称典型工况，d_d 长、d_s 短），最能体现 A/B/b 对核形状的影响。
输出：2Output/5_parameter_analysis/sensitivity/hyperparams_*.svg
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt

from methods.plot_style import set_style, apply_base_style, save
import methods.proposed as P
from methods.proposed import proposed_kernel, calculate_lambda_from_rho
import paths

set_style()

# 与同目录敏感性脚本保持一致的调色板
custom_colors = ["#1C4D8D", "#2B6CB0", "#088395", "#6B4C9A", "#9B5DE0"]

# 基准（标定）取值
A0, B0, b0 = 1.3, 1.0, 0.5

# 核形状扫描用的归一化深度网格与工况
Z_PRIME = np.linspace(-15, 15, 800)
RHO = 5.0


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
axA.legend(loc="best", frameon=True, fancybox=False, edgecolor="black").get_frame().set_linewidth(1.5)

B_list = [0.5, 1.0, 2.0]
for i, B in enumerate(B_list):
    P.LAM_A, P.LAM_B = A0, B
    axB.plot(rho_line, calculate_lambda_from_rho(rho_line),
             color=custom_colors[i % len(custom_colors)], linewidth=1.5, label=f"$B={B}$")
axB.axhline(0, color="black", linestyle=":", linewidth=1.0)
axB.axvline(1, color="black", linestyle=":", linewidth=1.0)
apply_base_style(axB, xlabel=r"比强度 $\rho$", ylabel=r"非对称系数 $\lambda$",
                 invert_y=False, add_tip_label=False)
axB.legend(loc="best", frameon=True, fancybox=False, edgecolor="black").get_frame().set_linewidth(1.5)

fig1.suptitle(r"Sensitivity of $\lambda(\rho)=A\cdot\tanh\!\left(B(\rho-1)\right)$ to amplitude $A$ and steepness $B$",
              fontsize=13)
plt.tight_layout()
save(fig1, paths.output("5_parameter_analysis", "sensitivity", "hyperparams_1_lambda_rho.svg"), dpi=300)
plt.close(fig1)
_restore()

# ===================== 图2：核形状对 A 的响应（B=1.0, b=0.5）=====================
fig2, ax2 = plt.subplots(figsize=(6, 6))
for i, A in enumerate(A_list):
    P.LAM_A, P.LAM_B, P.ASYM_B = A, B0, b0
    w = proposed_kernel(Z_PRIME, rho=RHO, lam=None, normalize="tip")
    ax2.plot(w, Z_PRIME, color=custom_colors[i % len(custom_colors)],
             linewidth=1.5, label=f"$A={A}$")
ax2.set_xlim(0, 1)
ax2.set_ylim(15, -15)
apply_base_style(ax2, xlabel=r"归一化权重 $w(z)/w(z_{\mathrm{tip}})$",
                 ylabel=r"归一化深度 $z'=(z-z_{\mathrm{tip}})/D$")
ax2.legend(loc="best", frameon=True, fancybox=False, edgecolor="black").get_frame().set_linewidth(1.5)
plt.tight_layout()
save(fig2, paths.output("5_parameter_analysis", "sensitivity", "hyperparams_2_kernel_A.svg"), dpi=300)
plt.close(fig2)
_restore()

# ===================== 图3：核形状对 B 的响应（A=1.3, b=0.5）=====================
fig3, ax3 = plt.subplots(figsize=(6, 6))
for i, B in enumerate(B_list):
    P.LAM_A, P.LAM_B, P.ASYM_B = A0, B, b0
    w = proposed_kernel(Z_PRIME, rho=RHO, lam=None, normalize="tip")
    ax3.plot(w, Z_PRIME, color=custom_colors[i % len(custom_colors)],
             linewidth=1.5, label=f"$B={B}$")
ax3.set_xlim(0, 1)
ax3.set_ylim(15, -15)
apply_base_style(ax3, xlabel=r"归一化权重 $w(z)/w(z_{\mathrm{tip}})$",
                 ylabel=r"归一化深度 $z'=(z-z_{\mathrm{tip}})/D$")
ax3.legend(loc="best", frameon=True, fancybox=False, edgecolor="black").get_frame().set_linewidth(1.5)
plt.tight_layout()
save(fig3, paths.output("5_parameter_analysis", "sensitivity", "hyperparams_3_kernel_B.svg"), dpi=300)
plt.close(fig3)
_restore()

# ===================== 图4：核形状对 b 的响应（A=1.3, B=1.0）=====================
b_list = [0.3, 0.5, 0.8]
fig4, ax4 = plt.subplots(figsize=(6, 6))
for i, b in enumerate(b_list):
    P.LAM_A, P.LAM_B, P.ASYM_B = A0, B0, b
    w = proposed_kernel(Z_PRIME, rho=RHO, lam=None, normalize="tip")
    ax4.plot(w, Z_PRIME, color=custom_colors[i % len(custom_colors)],
             linewidth=1.5, label=f"$b={b}$")
ax4.set_xlim(0, 1)
ax4.set_ylim(15, -15)
apply_base_style(ax4, xlabel=r"归一化权重 $w(z)/w(z_{\mathrm{tip}})$",
                 ylabel=r"归一化深度 $z'=(z-z_{\mathrm{tip}})/D$")
ax4.legend(loc="best", frameon=True, fancybox=False, edgecolor="black").get_frame().set_linewidth(1.5)
plt.tight_layout()
save(fig4, paths.output("5_parameter_analysis", "sensitivity", "hyperparams_4_kernel_b.svg"), dpi=300)
plt.close(fig4)
_restore()

print("超参数 A/B/b 敏感性分析完成，已保存 4 张 SVG。")
