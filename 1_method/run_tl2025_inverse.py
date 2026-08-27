"""
run_tl2025_inverse.py — T&L2025 反滤波主程序（补齐原 T&B2025.py 空文件）。

由实测 qc 还原真实 qt，再做正向重卷积校验。
核函数 / 正-反滤波来自 methods.tl2025。
注：反滤波 dc 默认 0.0357（= DC_STANDARD，特征长度取 1 个锥径）、收敛判据类比 B&D2018，请跑通后复核。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from methods.plot_style import set_style, save
from methods.tl2025 import (
    tl2025_inverse_filter,
    tl2025_forward_filter,
)
import paths

set_style()


def main():
    df = pd.read_excel(paths.data("qc_raw.xlsx"))
    depth = df["depth_m"].values
    qm_measured = df["qc_MPa"].values

    # 反滤波
    qt_inverse = tl2025_inverse_filter(qm_measured, depth)

    # 正向重卷积
    qct_forward = tl2025_forward_filter(qt_inverse, depth)

    # 保存结果
    output_df = pd.DataFrame({
        "depth_m": depth,
        "qc_measured_MPa": qm_measured,
        "qc_inverse_MPa": qt_inverse,
        "qc_forward_reconvolved_MPa": qct_forward,
    })
    out_xlsx = paths.output("00_历史版本/tl2025", "qc_inverse_output.xlsx")
    output_df.to_excel(out_xlsx, index=False)
    print(f"Results saved to {out_xlsx}")

    # 绘图
    fig, ax = plt.subplots(figsize=(6, 8))
    ax.plot(qm_measured, depth, label="Measured qc")
    ax.plot(qt_inverse, depth, label="Inverse qc")
    ax.plot(qct_forward, depth, linestyle="--", label="Forward reconvolved qc")

    ax.invert_yaxis()
    ax.set_xlabel("Cone resistance (MPa)", fontsize=12)
    ax.set_ylabel("Depth (m)", fontsize=12)
    ax.tick_params(axis="both", which="major", labelsize=12, pad=8,
                   direction="out", width=1.5)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    legend = ax.legend(fontsize=12, loc="best", frameon=True,
                       framealpha=1.0, edgecolor="black", facecolor="white",
                       handlelength=2.0, borderpad=0.4, labelspacing=0.4,
                       handletextpad=0.5)
    legend.get_frame().set_linewidth(1)
    legend.get_frame().set_boxstyle("square", pad=0.2)

    plt.tight_layout()
    out_svg = paths.output("00_历史版本/tl2025", "qc_inverse_plot.svg")
    save(fig, out_svg)
    print(f"Figure saved to {out_svg}")
    plt.close(fig)

    print("T&L2025 inverse filtering completed.")


if __name__ == "__main__":
    main()
