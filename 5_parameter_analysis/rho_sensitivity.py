"""
rho_sensitivity.py — 比强度 ρ 敏感性分析（原 rho.py）。
三张图：核函数曲线 / ρ–z50 / ρ–k2。核函数来自 methods.proposed。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt

from methods.plot_style import set_style, apply_base_style, save
from methods.proposed import proposed_kernel, calculate_z50, calculate_k2
import paths

set_style()

custom_colors = ["#1C4D8D", "#2B6CB0", "#088395", "#6B4C9A", "#9B5DE0"]


def main():
    # ==================== 图1：核函数 ====================
    z_prime = np.linspace(-15, 15, 800)
    rho_list = [1.0, 2.0, 4.0, 6.0, 8.0]
    lam_val = 0

    fig1, ax1 = plt.subplots(figsize=(6, 6))
    for i, rho in enumerate(rho_list):
        color = custom_colors[i % len(custom_colors)]
        w = proposed_kernel(z_prime, rho=rho, lam=lam_val)
        ax1.plot(w, z_prime, color=color, linewidth=1.5, label=rf"$\rho={rho}$")

    apply_base_style(ax1,
                     xlabel=r"归一化权重 $w(z)/w(z_{tip})$",
                     ylabel=r"归一化深度 $z' = (z - z_{tip})/D$")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(12, -12)
    ax1.set_yticks(np.arange(12, -13, -4))

    legend1 = ax1.legend(frameon=True, fancybox=False, edgecolor="black", loc="best")
    legend1.get_frame().set_linewidth(1.5)
    legend1.get_frame().set_facecolor("white")
    legend1.get_frame().set_alpha(0.9)
    plt.tight_layout()
    save(fig1, paths.output("5_parameter_analysis", "rho", "1_figure1_kernel.svg"), dpi=300)
    plt.close(fig1)

    # ==================== 图2：rho - z50 ====================
    rho_vals = np.linspace(0.05, 20, 400)
    z50_vals = calculate_z50(rho_vals)

    fig2, ax2 = plt.subplots(figsize=(6, 5))
    ax2.set_xlim(0, 20)
    ax2.set_ylim(0, 20)
    ax2.grid(False)
    lam = 0.5
    ax2.plot(rho_vals, z50_vals, color=custom_colors[0], linewidth=1.5, linestyle="-", label=r"$h_{50}$")
    ax2.plot(rho_vals, z50_vals / (1 + lam), color=custom_colors[2], linewidth=1.5, linestyle="--", label=r"$h^+$")
    ax2.plot(rho_vals, z50_vals * (1 + lam), color=custom_colors[3], linewidth=1.5, linestyle="--", label=r"$h^-$")
    ax2.legend(loc="best", frameon=True, fancybox=False, edgecolor="black", fontsize=12).get_frame().set_linewidth(1.5)
    apply_base_style(ax2, xlabel=r"比强度 $\rho$", ylabel="归一化的影响区域范围",
                     invert_y=False, add_tip_label=False)
    plt.tight_layout()
    save(fig2, paths.output("5_parameter_analysis", "rho", "2_figure2_Z50.svg"), dpi=300)
    plt.close(fig2)

    # ==================== 图3：rho - k2 ====================
    k2_vals = calculate_k2(rho_vals)

    fig3, ax3 = plt.subplots(figsize=(6, 5))
    ax3.plot(rho_vals, k2_vals, color=custom_colors[2], linewidth=1.5)
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 5)
    ax3.grid(False)
    apply_base_style(ax3, xlabel=r"比强度 $\rho$", ylabel=r"强度修正项 $k_2$",
                     invert_y=False, add_tip_label=False)
    plt.tight_layout()
    save(fig3, paths.output("5_parameter_analysis", "rho", "3_figure3_k2.svg"), dpi=300)
    plt.close(fig3)

    print("绘图完成！已保存 rho 敏感性三张 SVG。")


if __name__ == "__main__":
    main()
