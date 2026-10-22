"""
5_parameter_analysis/boussinesq_validation.py — Boussinesq 核基线验证（Zhang 2020）。

无参数基线：χ=1.00（对应 φ=30°）、η=1.00（上下对称）、α=0.70（NEN 9997-1）。
版式为横向三联（左中右）：
    (a) qc 剖面 + 本文 qp(z) 扫描曲线 + 实测点
    (b) χ 扫描（η=1）：RMSE / R² / bias
    (c) η 扫描（χ=1）：RMSE / R² / bias

输出
    图  2Output/04_标定与验证/Fig_Boussinesq_Zhang_validation.svg
    数据 0Data/generated/validation/Boussinesq_Zhang_metrics.csv
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths
from methods import plot_style as ps
from methods import proposed as P

OUT_DIR = os.path.join("2Output", "04_标定与验证")
OUT_FIG = os.path.join(OUT_DIR, "Fig_Boussinesq_Zhang_validation.svg")
OUT_CSV = paths.generated("validation", "Boussinesq_Zhang_metrics.csv")
D = 0.4
ALPHA = P.ALPHA_NEN

FONT_CN = FontProperties(family="SimSun", size=10)


def metrics(yt, yp):
    m = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[m], yp[m]
    if yt.size < 3:
        return np.nan, np.nan, np.nan, yt.size
    rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
    bias = float(np.mean(yp - yt))
    r2 = float(np.corrcoef(yp, yt)[0, 1] ** 2)
    return rmse, bias, r2, yt.size


def _scan_axis(ax, xs, res, xlabel, ref):
    """单个参数扫描面板：左轴 RMSE/bias（MPa），右轴 R²（无量纲）。"""
    rm = [x[0] for x in res]
    bias = [x[1] for x in res]
    r2 = [x[2] for x in res]

    ax.plot(xs, rm, "-o", color=ps.PALETTE["navy"], ms=4, lw=1.6,
            label="均方根误差")
    ax.plot(xs, bias, "--^", color=ps.PALETTE["amber"], ms=4, lw=1.3,
            label="偏差")
    ax.axhline(0.0, color=ps.PALETTE["grey"], lw=0.8, ls=":", zorder=0)
    ax.set_xlabel(xlabel, fontsize=12, fontname=ps.FONT_CN, labelpad=10)
    ax.set_ylabel("均方根误差、偏差  (MPa)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=10)
    ps.apply_base_style(ax, invert_y=False, add_tip_label=False)

    ax2 = ax.twinx()
    ax2.plot(xs, r2, "-s", color=ps.PALETTE["teal"], ms=4, lw=1.5,
             label="判定系数")
    ax2.set_ylabel("判定系数", fontsize=12, fontname=ps.FONT_CN,
                   labelpad=10, color=ps.PALETTE["teal"])
    ax2.tick_params(axis="y", colors=ps.PALETTE["teal"], labelsize=12,
                    direction="out", width=1.5, length=6)
    ax2.set_ylim(0.0, 1.0)
    for s in ax2.spines.values():
        s.set_linewidth(1.5)

    if ref is not None:
        for a in (ax, ax2):
            a.axvline(ref, color=ps.PALETTE["grey"], lw=0.9, ls=":", zorder=0)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    leg = ax.legend(h1 + h2, l1 + l2, loc="center left", frameon=True,
                    prop=FONT_CN, borderaxespad=0.6)
    leg.get_frame().set_linewidth(1.0)


def main():
    ps.set_style()
    os.makedirs(OUT_DIR, exist_ok=True)
    d = pd.read_excel(paths.data("2020_zhang", "data.xlsx"))
    zq, qc = d[["depth_m_1", "qc_Mpa"]].dropna().values.T
    zm, qm = d[["depth_m_2", "qp_Mpa"]].dropna().values.T

    fig, axs = ps.new_figure(11.0, 4.0, nrows=1, ncols=3)

    # ---------------- (a) 剖面对比 ----------------
    ax = axs[0]
    zs, qp = P.scan_qp(zq, qc, D, alpha=ALPHA, chi=1.0, eta=1.0, step=0.05)
    ax.plot(qc, zq, color=ps.PALETTE["grey"], lw=0.9, label=r"实测 $q_c$")
    ax.plot(qp, zs, color=ps.PALETTE["navy"], lw=1.8, label=r"本文预测 $q_p$")
    ax.plot(qm, zm, "o", mfc="none", mec=ps.PALETTE["red"], mew=1.4,
            ms=5.5, label=r"实测 $q_p$")
    ax.set_xlim(0, 8)
    ax.set_xlabel("锥尖阻力、桩端阻力  (MPa)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=10)
    ax.set_ylabel(r"深度  $z$  (m)", fontsize=12, fontname=ps.FONT_CN,
                  labelpad=10)
    ps.apply_base_style(ax, invert_y=True, add_tip_label=False)
    leg = ax.legend(loc="lower right", frameon=True, prop=FONT_CN)
    leg.get_frame().set_linewidth(1.0)
    ps.label_panel(ax, "(a)")

    # ---------------- (b)(c) 参数扫描 ----------------
    chis = np.linspace(*P.CHI_BOUNDS, 12)
    etas = np.linspace(0.4, 3.0, 14)
    rows = []
    r_chi = [metrics(qm, np.array([P.predict_qp(zq, qc, t, D, alpha=ALPHA,
                                                chi=c, eta=1.0)
                                   for t in zm])) for c in chis]
    r_eta = [metrics(qm, np.array([P.predict_qp(zq, qc, t, D, alpha=ALPHA,
                                                chi=1.0, eta=k)
                                   for t in zm])) for k in etas]
    for c, (r, b, r2, n) in zip(chis, r_chi):
        rows.append({"param": "chi", "value": c, "RMSE": r, "bias": b,
                     "R2": r2, "n": n})
    for k, (r, b, r2, n) in zip(etas, r_eta):
        rows.append({"param": "eta", "value": k, "RMSE": r, "bias": b,
                     "R2": r2, "n": n})
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    _scan_axis(axs[1], chis, r_chi, r"破坏区尺度因子  $\chi$", 1.0)
    ps.label_panel(axs[1], "(b)")
    _scan_axis(axs[2], etas, r_eta, r"上下尺度比  $\eta$", 1.0)
    ps.label_panel(axs[2], "(c)")

    fig.tight_layout()
    ps.save(fig, OUT_FIG, bbox=None)
    plt.close(fig)

    # ---------------- 控制台摘要 ----------------
    base = metrics(qm, np.array([P.predict_qp(zq, qc, t, D, alpha=ALPHA)
                                 for t in zm]))
    best_chi = chis[int(np.argmin([x[0] for x in r_chi]))]
    best_eta = etas[int(np.argmin([x[0] for x in r_eta]))]
    print(f"[Zhang] 实测 {zm.size} 点 | qp {qm.min():.2f}-{qm.max():.2f} MPa")
    print(f"  本文基线 : RMSE={base[0]:.3f}  bias={base[1]:+.3f}  R2={base[2]:.3f}")
    print(f"  χ 扫描最优 = {best_chi:.2f}（RMSE {min(x[0] for x in r_chi):.3f}）")
    print(f"  η 扫描最优 = {best_eta:.2f}（RMSE {min(x[0] for x in r_eta):.3f}）")
    print(f"  保存 → {OUT_FIG}\n  保存 → {OUT_CSV}")


if __name__ == "__main__":
    main()
