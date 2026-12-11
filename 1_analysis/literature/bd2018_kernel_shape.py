"""
1_analysis/bd2018_kernel_shape.py — B&D2018 工程版卷积核（5 个 ρ 值）。
核函数来自 methods.bd2018（单一真相源）。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import matplotlib.pyplot as plt

from methods.m00_format.plot_style import set_style, save
from methods.m01_literature.bd2018 import bd2018_filter_weights
import paths

set_style()

BLUE = "#1C4D8D"  # 核曲线统一蓝色（与全文配色一致）


def main():
    z_prime = np.linspace(-10, 20, 2001)
    rhos = [0.01, 0.1, 1, 10, 100]

    fig, ax = plt.subplots(figsize=(8, 8))

    for rho in rhos:
        wc = bd2018_filter_weights(z_prime, rho)
        # 按锥尖处归一化
        idx_tip = np.argmin(np.abs(z_prime))
        wc_plot = wc / wc[idx_tip]
        ax.plot(wc_plot, z_prime, linewidth=1.5, color=BLUE)

    ax.set_xlabel(r"归一化权重 $w_c / w_{tip}$", fontsize=12, fontname="SimSun")
    ax.set_ylabel(r"归一化深度 $z'$", fontsize=12, fontname="SimSun")

    ax.set_xlim(0, 1.0)
    ax.set_ylim(-10, 20)
    ax.invert_yaxis()

    ax.tick_params(axis="both", which="major", labelsize=12, pad=8,
                   direction="out", width=1.5)

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    plt.tight_layout()

    save_path = paths.output("00_convolution_method/1BD2018", "1_Fig_BD2018_engineering_kernel.svg")
    save(fig, save_path)
    print(f"BD2018 卷积核已保存至: {save_path}")
    plt.close()


if __name__ == "__main__":
    main()
