"""
3_apply/dataset_summary.py — 图 4：全部数据集预测–实测 1:1 汇总（本文方法）。

数据集与口径（本文方法统一：χ = η = 1 无参数基线，α = 0.70）
--------------------------------------------------------------
    T&L2025 65/100 mm   模型桩，实测窗 3.0–4.9 m（⚠ 数据来源未记录，仅演示）
    Lehane 1994         黏土场地 D=0.102 m（⚠ 砂土机构外推，见 clay_lehane1994_cpt_pile）
    Zhang 2020          D=0.4 m 连续贯入（59 点，样本非独立）
    Amaliahaven         P02/P09/P10 打入桩桩端单点（4TU, CC BY 4.0）

面板（单幅，7×6 英寸）
------------------------
    预测–实测 1:1 对数散点（各数据集一色）+ 1:1 线 + ±25% 带

输出
----
    图   2Output/05_工程应用/Fig_dataset_summary.svg
    数据 0Data/generated/validation/Dataset_summary_metrics.csv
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

paths.add_data_path()
from amaliahaven_data import (find_cpt, gauge_levels, load_datums,
                              load_load_distrib, load_pile_details,
                              load_topside)

OUT_FIG = paths.output("05_工程应用", "Fig_dataset_summary.svg")
OUT_CSV = paths.generated("validation", "Dataset_summary_metrics.csv")

ALPHA_NEN = P.ALPHA_NEN
D_LEHANE = 0.102
D_ZHANG = 0.4
Z_RANGE_TL = (3.0, 4.9)
TAIL_FRAC = 0.35
PILE_AA = ("P02", "P09", "P10")
FONT_CN = FontProperties(family="SimSun", size=12, math_fontfamily="stix")

# 数据集样式：label, 颜色, marker
DATASETS_STYLE = {
    "T&L2025 65mm":   (r"$\mathrm{T&L2025}$ 65$\,\mathrm{mm}$",  "#088395", "o"),
    "T&L2025 100mm":  (r"$\mathrm{T&L2025}$ 100$\,\mathrm{mm}$", "#E8A33D", "^"),
    "Lehane 1994":    (r"$\mathrm{Lehane\ 1994}$",               "#6B4C9A", "D"),
    "Zhang 2020":     (r"$\mathrm{Zhang\ 2020}$",                "#C0504D", "s"),
    "Amaliahaven":    (r"$\mathrm{Amaliahaven}$",                "#1C4D8D", "*"),
}


def predict_at(z_raw, qc_raw, z_targets, D):
    """在给定桩端深度处逐点预测 qp = α·qc,avg（χ=η=1 基线）。"""
    z = np.asarray(z_raw, float)
    q = np.asarray(qc_raw, float)
    m = np.isfinite(z) & np.isfinite(q)
    z, q = z[m], q[m]
    return np.array([P.predict_qp(z, q, float(t), D, alpha=ALPHA_NEN,
                                  chi=1.0, eta=1.0)
                     for t in np.atleast_1d(z_targets)])


def metrics(yt, yp):
    yt, yp = np.asarray(yt, float), np.asarray(yp, float)
    m = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[m], yp[m]
    n = int(yt.size)
    if n < 3:
        return dict(n=n, RMSE=np.nan, bias=np.nan, MAPE=np.nan, R2=np.nan)
    err = yp - yt
    ss_tot = float(np.sum((yt - float(np.mean(yt))) ** 2))
    return dict(n=n,
                RMSE=float(np.sqrt(np.mean(err ** 2))),
                bias=float(np.mean(err)),
                MAPE=float(np.mean(np.abs(err / yt))) * 100.0,
                R2=float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else np.nan)


# ---------------------------------------------------------------- 加载层
def load_tl2025():
    qc_df = pd.read_excel(paths.data("T&L2025", "qc_raw.xlsx"))
    z, qc = qc_df["depth_m"].values, qc_df["qc_MPa"].values
    out = []
    for tag, f, col, D in [("T&L2025 65mm", "qp_65mm_raw.xlsx",
                            "qp_65mm_MPa", 0.065),
                           ("T&L2025 100mm", "qp_100mm_raw.xlsx",
                            "qp_100mm_MPa", 0.100)]:
        dm = pd.read_excel(paths.data("T&L2025", f))
        zm = dm["depth_m"].values
        mask = (zm >= Z_RANGE_TL[0]) & (zm <= Z_RANGE_TL[1])
        out.append((tag, z, qc, zm[mask], dm[col].values[mask], D))
    return out


def load_lehane():
    d = pd.read_excel(paths.data("Lehane_1994", "Lehane1994.xlsx"))
    zq = d["depth3"].dropna().values
    qq = d.loc[d["depth3"].notna(), "qc"].values / 1000.0
    o = np.argsort(zq)
    zq, qq = zq[o], qq[o]
    grid = np.arange(zq.min(), zq.max() + 1e-9, 0.005)
    qc_i = np.interp(grid, zq, qq)
    b1 = d[["depth1", "qb1"]].dropna()
    b2 = (d[["depth2", "qb2"]].dropna()
          .rename(columns={"depth2": "depth1", "qb2": "qb1"}))
    qb = pd.concat([b1, b2]).sort_values("depth1")
    return grid, qc_i, qb["depth1"].values, \
        qb["qb1"].interpolate().values / 1000.0


def tip_qp_amaliahaven(pile, D_eq):
    dm = load_datums(pile)
    ld = (load_load_distrib(pile, "fbg").dropna(subset=["timestamp"])
          .set_index("timestamp").sort_index())
    tp = (load_topside(pile).dropna(subset=["timestamp"])
          .set_index("timestamp").sort_index())
    deepest = str(gauge_levels(ld.reset_index())[-1])
    A = 0.25 * np.pi * D_eq ** 2
    best_f, q_best = -np.inf, np.nan
    for _, r in dm.iterrows():
        if not str(r.iloc[0]).startswith("step"):
            continue
        t0, t1 = r.iloc[2], r.iloc[3]
        if pd.isna(t0) or pd.isna(t1):
            continue
        ta = t0 + (t1 - t0) * (1.0 - TAIL_FRAC)
        seg = tp.loc[(tp.index >= ta) & (tp.index <= t1)]
        if seg.empty:
            continue
        F = float(seg["F_total"].mean())
        if F > best_f:
            best_f = F
            seg2 = ld.loc[(ld.index >= ta) & (ld.index <= t1), deepest]
            q_best = (float(seg2.mean()) / A / 1000.0
                      if not seg2.empty else np.nan)
    return q_best


def load_amaliahaven():
    det = load_pile_details().set_index("pile")
    qm, qp = [], []
    for p in PILE_AA:
        r = det.loc[p]
        D = float(r["D_eq"])
        g = find_cpt(p)
        if g is None:
            continue
        fin = np.isfinite(g["depth"]) & np.isfinite(g["qc"])
        z_tip = g["z_surface"] - float(r["pile_depth"])
        qm.append(tip_qp_amaliahaven(p, D))
        qp.append(float(P.predict_qp(g["depth"][fin], g["qc"][fin], z_tip, D,
                                     alpha=ALPHA_NEN, chi=1.0, eta=1.0)))
    return np.array(qm), np.array(qp)


def load_zhang():
    d = pd.read_excel(paths.data("2020_zhang", "data.xlsx"))
    c = d[["depth_m_1", "qc_Mpa"]].dropna()
    m = d[["depth_m_2", "qp_Mpa"]].dropna()
    return c["depth_m_1"].values, c["qc_Mpa"].values, \
        m["depth_m_2"].values, m["qp_Mpa"].values


def main():
    groups = []   # (label, yt, yp)

    for tag, z, qc, zm, qm, D in load_tl2025():
        groups.append((tag, qm, predict_at(z, qc, zm, D)))

    z, qc, zm, qm = load_lehane()
    groups.append(("Lehane 1994", qm, predict_at(z, qc, zm, D_LEHANE)))

    z, qc, zm, qm = load_zhang()
    groups.append(("Zhang 2020", qm, predict_at(z, qc, zm, D_ZHANG)))

    qm, qp = load_amaliahaven()
    groups.append(("Amaliahaven", qm, qp))

    fig, ax = ps.new_figure(7, 6)
    lims = [np.inf, -np.inf]
    for tag, yt, yp in groups:
        label, color, mk = DATASETS_STYLE[tag]
        m = np.isfinite(yt) & np.isfinite(yp)
        ax.plot(yt[m], yp[m], mk, mfc="none", mec=color, mew=1.2, ms=5.5,
                label=label, ls="none", zorder=4)
        lims[0] = min(lims[0], float(np.min(yt[m])), float(np.min(yp[m])))
        lims[1] = max(lims[1], float(np.max(yt[m])), float(np.max(yp[m])))

    lo = 10 ** (np.floor(np.log10(lims[0] * 0.7) * 2) / 2)
    hi = 10 ** (np.ceil(np.log10(lims[1] * 1.4) * 2) / 2)
    ref = np.logspace(np.log10(lo), np.log10(hi), 60)
    ax.fill_between(ref, ref * 0.75, ref * 1.25, color="grey", alpha=0.15,
                    lw=0, zorder=1)
    ax.plot(ref, ref, "-", color="black", lw=1.0, zorder=2)
    ax.plot(ref, ref * 1.25, "--", color="grey", lw=0.8, zorder=2)
    ax.plot(ref, ref * 0.75, "--", color="grey", lw=0.8, zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(r"实测  $q_p$  ($\mathrm{MPa}$)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=10)
    ax.set_ylabel(r"预测  $q_p$  ($\mathrm{MPa}$)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=10)
    ps.apply_base_style(ax, invert_y=False, add_tip_label=False)
    leg = ax.legend(loc="upper left", frameon=True, prop=FONT_CN)
    leg.get_frame().set_linewidth(1.0)

    fig.tight_layout()
    ps.save(fig, OUT_FIG, dpi=300, bbox=None)
    print(f"已保存 {OUT_FIG}")

    rows = []
    for tag, yt, yp in groups:
        rows.append(dict(dataset=tag, **metrics(yt, yp)))
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"已保存 {OUT_CSV}")
    for r in rows:
        print(f"  {r['dataset']:<15s} n={r['n']:3d}  RMSE={r['RMSE']:.3f}  "
              f"bias={r['bias']:+.3f}  MAPE={r['MAPE']:.1f}%  R2={r['R2']:.3f}")


if __name__ == "__main__":
    ps.set_style()
    main()
