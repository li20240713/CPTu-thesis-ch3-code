"""
uwa05.py — UWA-05 砂土桩-土临界摩擦角 δ_f′ 与 d50 关系。
输入 UWA-05.xlsx 与本脚本同目录；输出到 5_Output/01_literature_classification/uwa05/。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

from methods.m00_format.plot_style import set_style, save
import paths

set_style()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    df = pd.read_excel(os.path.join(SCRIPT_DIR, "UWA-05.xlsx"))

    x1, y1 = df["d50_1"], df["Psi_1"]
    x2, y2 = df["d50_2"], df["Psi_2"]
    x3, y3 = df["d50_3"], df["Psi_3"]

    fig, ax = plt.subplots()

    ax.plot(x1, y1, color="#1F77FF", linewidth=1.8, linestyle="-",  label="Jardine et al. (1992)")
    ax.plot(x2, y2, color="#FF2D2D", linewidth=1.8, linestyle="--", label="Shell UK Ltd database")
    ax.plot(x3, y3, color="#9B30FF", linewidth=1.8, linestyle="-.", label="CUR (2001)")

    ax.set_xlabel(r"平均粒径 $d_{50}\ \mathrm{(mm)}$", fontname="SimSun")
    ax.set_ylabel(r"桩土临界摩擦角 $\delta_f\prime$", fontname="SimSun")

    ax.tick_params(which="major", direction="in", length=5, width=1.5)
    ax.tick_params(which="minor", direction="in", length=3, width=1.2)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    formatter = ScalarFormatter(useMathText=False)
    formatter.set_scientific(False)
    formatter.set_useOffset(False)

    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.1, 1, 10])
    ax.xaxis.set_major_formatter(formatter)

    ax.set_ylim(20, 40)
    ax.set_yticks(np.arange(20, 41, 4))

    legend = ax.legend(loc="upper right", frameon=True, fancybox=False,
                       edgecolor="black", facecolor="white")
    legend.get_frame().set_linewidth(1.5)

    plt.tight_layout()
    save_path = paths.output("01_literature_classification", "uwa05", "Fig03_UWA05_interface_friction.svg")
    save(fig, save_path, dpi=300)
    print(f"✓ 图已保存为 {save_path}")
    plt.show()


if __name__ == "__main__":
    main()
