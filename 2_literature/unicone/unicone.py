"""
unicone.py — Unicone Method (Eslami & Fellenius, 1997) 土分类图复现。
输出到 5_Output/01_literature_classification/unicone/。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from methods.m00_format.plot_style import set_style, save
import paths

set_style()

ZONE_COEFFICIENTS = {
    1: 0.08,   # Collapsive-Sensitive soil
    2: 0.05,   # Soft clay-Soft silt
    3: 0.025,  # Silty clay-Stiff clay
    4: 0.01,   # Silty sand-Silty silt
    5: 0.004,  # Sand-Gravel
}


def curve_y3(x):
    k, b = np.polyfit(np.log10([1, 1000]), np.log10([1, 30]), 1)
    return 10 ** (k * np.log10(x) + b)


def curve_y4(x):
    k, b = np.polyfit(np.log10([7, 1000]), np.log10([1, 10]), 1)
    return 10 ** (k * np.log10(x) + b)


def curve_y5(x):
    k, b = np.polyfit(np.log10([20, 1000]), np.log10([1, 3]), 1)
    return 10 ** (k * np.log10(x) + b)


def plot_unicone_chart(fs_data=None, qe_data=None):
    fig, ax = plt.subplots(figsize=(6.5, 6.0))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 1000)
    ax.set_ylim(0.1, 100)

    x1 = np.linspace(1, 20, 100)
    y1 = np.ones_like(x1)
    ax.plot(x1, y1, color="black", linewidth=1.5)

    y2 = np.linspace(0.1, 1, 100)
    x2 = np.ones_like(y2) * 20
    ax.plot(x2, y2, color="black", linewidth=1.5)

    x3 = np.logspace(np.log10(1), np.log10(1000), 200)
    ax.plot(x3, curve_y3(x3), color="black", linewidth=1.5)
    x4 = np.logspace(np.log10(7), np.log10(1000), 200)
    ax.plot(x4, curve_y4(x4), color="black", linewidth=1.5)
    x5 = np.logspace(np.log10(20), np.log10(1000), 200)
    ax.plot(x5, curve_y5(x5), color="black", linewidth=1.5)

    ax.text(2, 0.25, "Zone 1")
    ax.text(50, 0.25, "Zone 2")
    ax.text(200, 3, "Zone 3")
    ax.text(100, 6, "Zone 4")
    ax.text(40, 10, "Zone 5")

    text_content = (
        r"$1 - $ 湿陷性-敏感性土, $C_{se}=0.08$" + "\n"
        r"$2 - $ 软黏土-软粉土, $C_{se}=0.05$" + "\n"
        r"$3 - $ 粉质黏土-硬黏土, $C_{se}=0.025$" + "\n"
        r"$4 - $ 粉砂-粉土, $C_{se}=0.01$" + "\n"
        r"$5 - $ 砂-砾石, $C_{se}=0.004$"
    )
    ax.text(1.2, 85, text_content, fontsize=10, fontname="SimSun", ha="left", va="top",
            bbox=dict(facecolor="white", edgecolor="black", linewidth=1.5))

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.set_xticks([1, 10, 100, 1000])
    ax.set_yticks([0.1, 1, 10, 100])
    ax.set_xlabel(r"侧摩阻力 $f_s\  \mathrm{(kPa)}$", fontname="SimSun")
    ax.set_ylabel(r"净锥尖阻力 $q_E\  \mathrm{(MPa)}$", fontname="SimSun")
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.get_yaxis().set_major_formatter(plt.ScalarFormatter())
    ax.tick_params(which="major", direction="in", length=7, width=1.5)
    ax.tick_params(which="minor", direction="in", length=4, width=1.2)

    plt.tight_layout()
    save_path = paths.output("01_literature_classification", "unicone", "Fig01_Unicone_classification.svg")
    save(fig, save_path, dpi=300)
    print(f"图已保存为 {save_path}")
    plt.show()


def get_zone(fs, qe):
    fs = pd.Series(fs)
    qe = pd.Series(qe)
    y3 = curve_y3(fs)
    y4 = curve_y4(fs)
    y5 = curve_y5(fs)
    zone = pd.Series(index=fs.index, dtype="float")
    zone[(fs >= 1) & (fs <= 20) & (qe <= 1)] = 1
    zone[(fs >= 20) & (qe >= 0.1) & (qe < y5)] = 2
    zone[qe >= y3] = 5
    zone[qe > y4] = 4
    zone[qe > y5] = 3
    return zone


def calculate_fp(fs, qe):
    fs = pd.Series(fs)
    qe = pd.Series(qe)
    zones = get_zone(fs, qe)
    fp = pd.Series(index=qe.index, dtype="float")
    for z, coef in ZONE_COEFFICIENTS.items():
        mask = (zones == z)
        fp[mask] = qe[mask] * coef
    return fp


def calculate_qEg(depth, qe, pile_length, pile_diameter):
    depth = pd.Series(depth)
    qe = pd.Series(qe)
    mask = ((depth >= pile_length - 4 * pile_diameter) &
            (depth <= pile_length + 2 * pile_diameter))
    influence_zone = qe[mask]
    return np.exp(np.mean(np.log(influence_zone)))


if __name__ == "__main__":
    fs = np.array([10, 30, 100, 300])
    qe = np.array([0.5, 0.8, 5, 20])
    plot_unicone_chart(fs, qe)
    fp = calculate_fp(fs, qe)
    print("fp = ")
    print(fp)
