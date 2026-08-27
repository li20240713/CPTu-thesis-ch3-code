"""
predict_qp.py — 桩端阻力 qp 预测与标定主程序（原 pre_qp.py）。

平滑 → 三种核预测 → curve_fit 标定 α=k·Dⁿ。
核函数与预测引擎来自 methods。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit
import logging

from methods.plot_style import set_style, save
from methods.utils import smooth_data, predict_qp, DC_STANDARD
import paths

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# 统一配色方案
COLORS = ["#1C4D8D", "#088395", "#6B4C9A", "#7f7f7f"]  # 深蓝, 青色, 紫色, 灰色（Begemann）


# ==================== 绘图主逻辑 ====================
def run_visual_analysis(cases, qc_all, depth_all, k, n):
    fig, axes = plt.subplots(2, 2, figsize=(10, 10), sharey=True)

    configs = [
        (0, 0, 0, ["begemann", "proposed", "bd2018"]),
        (0, 1, 1, ["begemann", "proposed", "bd2018"]),
        (1, 0, 0, ["begemann", "proposed", "tl2018"]),
        (1, 1, 1, ["begemann", "proposed", "tl2018"]),
    ]

    m_styles = {
        "begemann": {"label": r"$\mathrm{Begemann}$法", "color": COLORS[3], "ls": "--"},
        "proposed": {"label": "本文方法", "color": COLORS[0], "ls": "-"},
        "bd2018": {"label": r"$\mathrm{B&D2018}$法", "color": COLORS[2], "ls": ":"},
        "tl2018": {"label": r"$\mathrm{T&L2025}$法", "color": COLORS[1], "ls": "-."},
    }

    from matplotlib.font_manager import FontProperties
    font_cn_legend = FontProperties(family="SimSun", size=12)

    for r, c, c_idx, m_list in configs:
        ax = axes[r, c]
        case = cases[c_idx]
        D = case["D"]

        m_z, m_qp = case["df_meas"]["depth_m"].values, case["df_meas"][case["col"]].values
        mask = (m_z >= 3.0) & (m_z <= 4.9)

        if D == 0.1:
            ax.scatter(m_qp[mask][::2], m_z[mask][::2], marker="^", facecolor="none",
                       edgecolor="red", s=40, alpha=0.8, label=r"$\mathrm{D=100\ mm}$")
        else:
            ax.scatter(m_qp[mask][::2], m_z[mask][::2], marker="o", facecolor="none",
                       edgecolor="black", s=40, alpha=0.8, label=r"$\mathrm{D=65\ mm}$")

        for mid in m_list:
            gz, gqp = predict_qp(qc_all, depth_all, D, mid)
            alpha = k * (D ** n) if mid == "proposed" else 1.0
            ax.plot(gqp, gz, color=m_styles[mid]["color"], linestyle=m_styles[mid]["ls"],
                    linewidth=1.5, label=m_styles[mid]["label"])

        ax.set_ylim(3.0, 5.0)
        ax.set_yticks(np.arange(3.0, 5.1, 0.25))
        ax.invert_yaxis()

        if c == 1:
            ax.set_xlim(0, 50)
            ax.set_xticks(np.arange(0, 51, 10))
        else:
            ax.set_xlim(0, 60)
            ax.set_xticks(np.arange(0, 61, 10))

        ax.set_xlabel(r"桩端阻力 $q_p\ \mathrm{(MPa)}$", fontname="SimSun", fontsize=12)
        if c == 0:
            ax.set_ylabel(r"深度 $z\ \mathrm{(m)}$", fontname="SimSun", fontsize=12)

        ax.tick_params(axis="both", which="major", labelsize=12, pad=8,
                       direction="out", width=1.5, length=6)

        for spine in ax.spines.values():
            spine.set_linewidth(1.5)

        legend = ax.legend(loc="upper right", frameon=True, fancybox=False,
                           edgecolor="black", prop=font_cn_legend)
        legend.get_frame().set_linewidth(1.5)

    plt.tight_layout()
    save_path = paths.output("05_工程应用", "Fig15_65mm_100mm_prediction.svg")
    save(fig, save_path, dpi=300)
    print(f"✓ 图已保存：{save_path}")
    plt.close(fig)


# ==================== 主程序入口 ====================
def main():
    logger.info("开始论文风格预测分析...")

    try:
        df_cpt = pd.read_excel(paths.data("qc_raw.xlsx"))
        df_65 = pd.read_excel(paths.data("qp_65mm_raw.xlsx"))
        df_100 = pd.read_excel(paths.data("qp_100mm_raw.xlsx"))
    except FileNotFoundError as e:
        logger.error(f"未找到数据文件：{e}")
        return

    qc_all = smooth_data(df_cpt["qc_MPa"].values)
    depth_all = df_cpt["depth_m"].values

    cases = [
        {"name": "65mm", "df_meas": df_65, "col": "qp_65mm_MPa", "D": 0.065},
        {"name": "100mm", "df_meas": df_100, "col": "qp_100mm_MPa", "D": 0.100},
    ]

    logger.info("拟合本文方法的 alpha 参数...")
    diameters, alphas = [], []
    for case in cases:
        gz, gqp = predict_qp(qc_all, depth_all, case["D"], "proposed")
        f = interp1d(gz, gqp, bounds_error=False, fill_value=np.nan)
        m_z, m_qp = case["df_meas"]["depth_m"].values, case["df_meas"][case["col"]].values
        mask = (m_z >= 3.0) & (m_z <= 4.9)
        pred = f(m_z[mask])
        v = np.isfinite(pred)
        alpha = np.dot(pred[v], m_qp[mask][v]) / np.dot(pred[v], pred[v])
        diameters.append(case["D"])
        alphas.append(alpha)

    k, n = curve_fit(lambda D, k, n: k * (D ** n), diameters, alphas)[0]
    logger.info(f"拟合结果: alpha = {k:.4f} * D^{n:.4f}")

    run_visual_analysis(cases, qc_all, depth_all, k, n)


if __name__ == "__main__":
    set_style()
    main()
