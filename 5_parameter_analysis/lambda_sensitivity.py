"""
lambda_sensitivity.py — 非对称系数 λ 敏感性分析（原 lam.py）。
扫描 λ∈{0, 0.5, 1, 1.5, 2} 的核函数曲线。核函数来自 methods.proposed。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt

from methods.plot_style import set_style, apply_base_style, save
from methods.proposed import proposed_kernel
import paths

set_style()

custom_colors = ["#1C4D8D", "#2B6CB0", "#088395", "#6B4C9A", "#9B5DE0"]


def main():
    z_prime = np.linspace(-15, 15, 800)
    lam_list = [0.0, 0.5, 1.0, 1.5, 2.0]
    rho_val = 1

    fig1, ax1 = plt.subplots(figsize=(6, 6))
    for i, lam in enumerate(lam_list):
        color = custom_colors[i % len(custom_colors)]
        w = proposed_kernel(z_prime, rho=rho_val, lam=lam)
        ax1.plot(w, z_prime, color=color, linewidth=1.5, label=rf"$\lambda={lam}$")

    apply_base_style(ax1,
                     xlabel=r"归一化权重 $w(z)/w(z_{tip})$",
                     ylabel=r"归一化深度 $z' = (z - z_{tip})/D$")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(15, -5)

    legend1 = ax1.legend(frameon=True, fancybox=False, edgecolor="black", loc="best")
    legend1.get_frame().set_linewidth(1.5)
    legend1.get_frame().set_facecolor("white")
    legend1.get_frame().set_alpha(0.9)
    plt.tight_layout()
    save(fig1, paths.output("5_parameter_analysis", "sensitivity", "lambda_1_figure1_kernel.svg"), dpi=300)
    plt.close(fig1)

    print("绘图完成！已保存 lambda 敏感性 SVG。")


if __name__ == "__main__":
    main()
