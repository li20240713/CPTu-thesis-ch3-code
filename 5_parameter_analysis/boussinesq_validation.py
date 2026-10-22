"""
5_parameter_analysis/boussinesq_validation.py — Boussinesq 核基线验证（Zhang 2020）。

无参数基线：χ=1.00（对应 φ=30°）、κ=1.00（上下对称）、α=0.70（NEN 9997-1），
在 Zhang (2020) 场地上与实测端阻逐点对比，并扫描 χ、κ 两个尺度参数的敏感性。

面板：
    (a) qc 剖面 + 本文 qp(z) 扫描曲线 + 旧核(legacy) 对照 + 实测点
    (b) χ 扫描（κ=1）：RMSE / R² / bias
    (c) κ 扫描（χ=1）：RMSE / R² / bias

输出 2Output/04_标定与验证/
    Fig_Boussinesq_Zhang_validation.svg
    Boussinesq_Zhang_metrics.csv
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths
from methods import plot_style as ps
from methods import proposed as P
from methods import proposed_legacy as L

OUT_DIR = os.path.join("2Output", "04_标定与验证")
OUT_FIG = os.path.join(OUT_DIR, "Fig_Boussinesq_Zhang_validation.svg")
OUT_CSV = os.path.join(OUT_DIR, "Boussinesq_Zhang_metrics.csv")
D = 0.4
ALPHA = P.ALPHA_NEN


def metrics(yt, yp):
    m = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[m], yp[m]
    if yt.size < 3:
        return np.nan, np.nan, np.nan, yt.size
    rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
    bias = float(np.mean(yp - yt))
    r2 = float(np.corrcoef(yp, yt)[0, 1] ** 2)
    return rmse, bias, r2, yt.size


def legacy_qp(z_tip, alpha=ALPHA, win=15.0):
    """旧核（λ 驱动，锥径尺度窗口 15·D）对照。"""
    m = (zq >= z_tip - win * D) & (zq <= z_tip + win * D)
    zw, qw = zq[m], qc[m]
    if zw.size < 5:
        return np.nan
    qtip = qc[np.argmin(np.abs(zq - z_tip))]
    rho = qw / max(qtip, 1e-6)
    w = L.proposed_kernel((zw - z_tip) / D, rho, normalize="integral")
    s = float(np.sum(w))
    return alpha * float(np.sum(qw * w) / s) if s > 0 else np.nan


def main():
    ps.set_style()
    d = pd.read_excel(paths.data("2020_zhang", "data.xlsx"))
    global zq, qc
    zq, qc = d[["depth_m_1", "qc_Mpa"]].dropna().values.T
    zm, qm = d[["depth_m_2", "qp_Mpa"]].dropna().values.T

    fig, axs = ps.new_figure(7.6, 8.6, nrows=3, ncols=1)

    # ---------------- (a) 剖面对比 ----------------
    ax = axs[0]
    zs, qp = P.scan_qp(zq, qc, D, alpha=ALPHA, chi=1.0, kappa=1.0, step=0.05)
    pred_old = np.array([legacy_qp(t) for t in np.linspace(zs.min(), zs.max(), 200)])
    zold = np.linspace(zs.min(), zs.max(), 200)
    ax.plot(qc, zq, color=ps.PALETTE["grey"], lw=0.9, label="CPT $q_c$")
    ax.plot(pred_old, zold, color=ps.PALETTE["grey"], ls="--", lw=1.3,
            label="Legacy kernel ($\\times\\alpha$)")
    ax.plot(qp, zs, color=ps.PALETTE["navy"], lw=1.8,
            label=r"Boussinesq ($\chi$=1.0, $\kappa$=1.0, $\times\alpha$)")
    ax.plot(qm, zm, "o", mfc="none", mec=ps.PALETTE["red"], mew=1.4,
            ms=5.5, label="Measured $q_p$")
    ax.set_xlim(0, 8)
    ps.apply_base_style(ax, xlabel=None, ylabel=None)
    ax.set_ylabel(r"Depth  $z$ $(\mathrm{m})$", fontsize=12, fontname=ps.FONT_EN)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    ps.label_panel(ax, "(a)")

    # ---------------- (b)(c) 参数扫描 ----------------
    chis = np.linspace(0.87, 1.40, 12)
    kappas = np.linspace(0.4, 3.0, 14)
    rows = []
    r_chi = [metrics(qm, np.array([P.predict_qp(zq, qc, t, D, alpha=ALPHA,
                                                   chi=c, kappa=1.0)
                                   for t in zm])) for c in chis]
    r_kap = [metrics(qm, np.array([P.predict_qp(zq, qc, t, D, alpha=ALPHA,
                                                chi=1.0, kappa=k)
                                   for t in zm])) for k in kappas]
    for c, (r, b, r2, n) in zip(chis, r_chi):
        rows.append({"param": "chi", "value": c, "RMSE": r, "bias": b,
                     "R2": r2, "n": n})
    for k, (r, b, r2, n) in zip(kappas, r_kap):
        rows.append({"param": "kappa", "value": k, "RMSE": r, "bias": b,
                     "R2": r2, "n": n})
    df = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    for ax, (xs, res, xlab, mark, ref) in zip(
            axs[1:], [(chis, r_chi, r"$\chi$  (scale factor)", 1.0, 1.0),
                      (kappas, r_kap, r"$\kappa$  (top/bottom ratio)", 1.0, None)]):
        rm = [x[0] for x in res]
        b2 = [x[1] for x in res]
        rr = [x[2] for x in res]
        ax.plot(xs, rm, "-o", color=ps.PALETTE["navy"], ms=4, lw=1.5,
                label="RMSE")
        ax.plot(xs, rr, "-s", color=ps.PALETTE["teal"], ms=4, lw=1.5,
                label=r"$R^2$")
        ax.plot(xs, b2, "--^", color=ps.PALETTE["amber"], ms=4, lw=1.3,
                label="bias")
        if ref is not None:
            ax.axvline(mark, color=ps.PALETTE["grey"], lw=0.9, ls=":")
        ax.set_xlabel(xlab, fontsize=12, fontname=ps.FONT_EN)
        ps.apply_base_style(ax, invert_y=False, add_tip_label=False,
                            ylabel=None)
        ax.legend(loc="best", frameon=True, fontsize=9)
    axs[1].set_ylabel(r"RMSE / $R^2$ / bias  $(\mathrm{MPa})$",
                      fontsize=12, fontname=ps.FONT_EN)
    axs[2].set_ylabel(r"RMSE / $R^2$ / bias  $(\mathrm{MPa})$",
                      fontsize=12, fontname=ps.FONT_EN)
    ps.label_panel(axs[1], "(b)")
    ps.label_panel(axs[2], "(c)")

    ps.save(fig, OUT_FIG)
    plt.close(fig)

    # ---------------- 控制台摘要 ----------------
    base = metrics(qm, np.array([P.predict_qp(zq, qc, t, D, alpha=ALPHA)
                                 for t in zm]))
    old = metrics(qm, np.array([legacy_qp(t) for t in zm]))
    best_chi = chis[int(np.argmin([x[0] for x in r_chi]))]
    best_kap = kappas[int(np.argmin([x[0] for x in r_kap]))]
    print(f"[Zhang] 实测 {zm.size} 点 | qp {qm.min():.2f}-{qm.max():.2f} MPa")
    print(f"  Boussinesq 基线 : RMSE={base[0]:.2f}  bias={base[1]:+.2f}  R2={base[2]:.3f}")
    print(f"  legacy 15D 对照 : RMSE={old[0]:.2f}  bias={old[1]:+.2f}  R2={old[2]:.3f}")
    print(f"  χ 扫描最优 = {best_chi:.2f}（RMSE {min(x[0] for x in r_chi):.2f}）")
    print(f"  κ 扫描最优 = {best_kap:.2f}（RMSE {min(x[0] for x in r_kap):.2f}）")
    print(f"  保存 → {OUT_FIG}\n  保存 → {OUT_CSV}")


if __name__ == "__main__":
    main()
