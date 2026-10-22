"""
case_lehane.py — Lehane (1994) 黏土数据验证（原 Case1.py）。

用本文方法（变 λ，由 ρ 经 calculate_lambda_from_rho 推导）做 qp 卷积预测，
对比实测 qb 区间。核函数来自 methods.proposed。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from methods.plot_style import set_style, apply_base_style, save
from methods.proposed_legacy import (
    proposed_kernel,
    calculate_lambda_from_rho,
    calculate_z50,
    calculate_k2,
)
import paths

set_style()


def main():
    # ==================== 数据读取 ====================
    df = pd.read_excel(paths.data("Lehane_1994", "Lehane1994.xlsx"))

    qc = df[["depth3", "qc"]].dropna().rename(columns={"depth3": "Depth"})
    u2 = df[["depth4", "u2"]].dropna().rename(columns={"depth4": "Depth"})

    qc_u2 = pd.merge(qc, u2, on="Depth", how="outer").sort_values("Depth")
    qc_u2[["qc", "u2"]] = qc_u2[["qc", "u2"]].interpolate()

    # ==================== su 计算 ====================
    a_ratio, M, delta_c_deg = 0.632, 1.17, 28.5
    qc_u2["qt"] = qc_u2["qc"] + (1 - a_ratio) * qc_u2["u2"]
    Nke = (2 / M + 4 / 3) * (1 + np.sqrt(3) * np.tan(np.radians(delta_c_deg)))
    qc_u2["su_calc"] = (qc_u2["qt"] - qc_u2["u2"]) / Nke

    depth_arr = qc_u2["Depth"].values
    qc_arr = qc_u2["qc"].values
    su_arr = qc_u2["su_calc"].values

    # ==================== 卷积计算 ====================
    D_CONST = 0.102
    qp_pred = np.zeros_like(qc_arr)
    lam_recorded = np.zeros_like(qc_arr)
    rho_recorded = np.zeros_like(qc_arr)
    quality_flag = np.ones_like(qc_arr)

    for i in range(len(depth_arr)):
        z_tip = depth_arr[i]
        qc_tip = qc_arr[i]

        window_size = max(15 * D_CONST, 1.0)
        mask = (depth_arr >= z_tip - window_size) & (depth_arr <= z_tip + window_size)

        z_win = depth_arr[mask]
        qc_win = qc_arr[mask]

        if len(z_win) < 5:
            qp_pred[i] = qc_tip
            quality_flag[i] = 0
            continue

        z_prime = (z_win - z_tip) / D_CONST
        rho = qc_win / max(qc_tip, 1e-6)

        rho_mean = np.mean(rho)
        rho_recorded[i] = rho_mean

        # λ 改为逐点：由局部 ρ 在每个窗口深度点各自推导（见 proposed_kernel）；
        # 此处仅记录逐点 λ 的均值作为代表值，用于后续分析。
        lam_repr = float(np.mean(calculate_lambda_from_rho(rho)))
        lam_recorded[i] = lam_repr

        w = proposed_kernel(z_prime, rho, lam=None, normalize="none")

        if np.sum(w) > 1e-10:
            qp_pred[i] = np.sum(qc_win * w) / np.sum(w)
        else:
            qp_pred[i] = qc_tip
            quality_flag[i] = 0

    qc_u2["qp_pred"] = qp_pred
    qc_u2["quality_flag"] = quality_flag

    # ==================== 实验数据 ====================
    qb1 = df[["depth1", "qb1"]].dropna().rename(columns={"depth1": "Depth"})
    qb2 = df[["depth2", "qb2"]].dropna().rename(columns={"depth2": "Depth"})
    qb_range_df = pd.merge(qb1, qb2, on="Depth", how="outer").sort_values("Depth")
    qb_range_df[["qb1", "qb2"]] = qb_range_df[["qb1", "qb2"]].interpolate()

    su1 = df[["depth5", "su1"]].dropna().rename(columns={"depth5": "Depth"})
    su3 = df[["depth7", "su3"]].dropna().rename(columns={"depth7": "Depth"})
    su_range_df = pd.merge(su1, su3, on="Depth", how="outer").sort_values("Depth")
    su_range_df[["su1", "su3"]] = su_range_df[["su1", "su3"]].interpolate()

    # ==================== 绘图 ====================
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 5.2), sharey=True)

    ax1.plot(qc_u2["qt"], qc_u2["Depth"], color="#2F5597", lw=1.8, label=r"$q_t$")
    ax1.plot(qc_u2["u2"], qc_u2["Depth"], color="#6C8EBF", lw=1.5, ls="--", label=r"$u_2$")
    apply_base_style(ax1, xlabel="应力 (kPa)", ylabel="深度 (m)",
                     add_tip_label=False)
    ax1.legend(frameon=False)
    ax1.text(0.03, 0.97, "(a)", transform=ax1.transAxes, va="top")

    ax2.plot(qc_u2["su_calc"], qc_u2["Depth"], color="#2F5597", lw=1.8, label=r"$s_u$")
    ax2.fill_betweenx(su_range_df["Depth"], su_range_df["su1"], su_range_df["su3"],
                      color="#D87C5A", alpha=0.25, label="试验范围")
    apply_base_style(ax2, xlabel=r"$s_u$ (kPa)", add_tip_label=False)
    ax2.legend(frameon=False)
    ax2.text(0.03, 0.97, "(b)", transform=ax2.transAxes, va="top")

    ax3.plot(qc_u2["qc"], qc_u2["Depth"], color="gray", lw=1.0, alpha=0.5, label=r"$q_c$")
    ax3.plot(qc_u2["qp_pred"], qc_u2["Depth"], color="black", lw=2.2, label=r"$q_p$")
    mask = qc_u2["quality_flag"] == 0
    ax3.scatter(qc_u2.loc[mask, "qp_pred"], qc_u2.loc[mask, "Depth"],
                color="red", s=15, marker="x")
    ax3.fill_betweenx(qb_range_df["Depth"], qb_range_df["qb1"], qb_range_df["qb2"],
                      color="#D87C5A", alpha=0.25, label="试验范围")
    apply_base_style(ax3, xlabel="应力 (kPa)", add_tip_label=False)
    ax3.legend(frameon=False)
    ax3.text(0.03, 0.97, "(c)", transform=ax3.transAxes, va="top")

    plt.tight_layout()
    save_path = paths.output("05_工程应用", "Fig18_Case1_qp_convolution.svg")
    save(fig, save_path, dpi=300)
    print(f"✓ 图已保存：{save_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
