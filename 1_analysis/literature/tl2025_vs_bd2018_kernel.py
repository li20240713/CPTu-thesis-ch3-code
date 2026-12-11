"""
1_analysis/tl2025_vs_bd2018_kernel.py — T&L2025 与 B&D2018 核函数对比（ρ=1）。
核函数来自 methods.tl2025 / methods.bd2018。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

from methods.m00_format.plot_style import set_style, save
from methods.m01_literature.tl2025 import tl2025_filter_weights
from methods.m01_literature.bd2018 import bd2018_filter_weights
import paths

set_style()


def main():
    z_prime = np.linspace(-15, 15, 2001)
    rho_val = 1.0

    wc_tl = tl2025_filter_weights(z_prime, rho_val)
    wc_bd = bd2018_filter_weights(z_prime, rho_val)

    idx_tip = np.argmin(np.abs(z_prime))
    wc_tl_norm = wc_tl / wc_tl[idx_tip]
    wc_bd_norm = wc_bd / wc_bd[idx_tip]

    fig, ax = plt.subplots(figsize=(5, 6))

    ax.plot(wc_tl_norm, z_prime, color="#00796B", linewidth=1.5,
            label=r"$\mathrm{T&L2025}$法")
    ax.plot(wc_bd_norm, z_prime, color="#448AFF", linewidth=1.5, linestyle="--",
            label=r"$\mathrm{B&D2018}$法")

    ax.axhline(0, color="black", linewidth=1.0, linestyle="-", alpha=0.5)

    ax.set_xlabel(r"归一化权重 $w_c / w_{tip}$", fontsize=12, fontname="SimSun")
    ax.set_ylabel(r"归一化深度 $z'$", fontsize=12, fontname="SimSun")

    ax.set_xlim(0, 1.0)
    ax.set_ylim(-15, 15)
    ax.invert_yaxis()

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    ax.tick_params(axis="both", which="major", labelsize=12, width=1.5)

    font_cn_legend = FontProperties(family="SimSun", size=12, math_fontfamily="stix")
    legend = ax.legend(loc="upper right", frameon=True, fancybox=False,
                       edgecolor="black", facecolor="white", prop=font_cn_legend)
    legend.get_frame().set_linewidth(1.2)

    plt.tight_layout()

    save_path = paths.output("00_convolution_method/2TL2025", "Comparison_Kernel.svg")
    save(fig, save_path)
    print(f"✓ 对比图已保存至: {save_path}")
    plt.close()


if __name__ == "__main__":
    main()
