"""
5_parameter_analysis/dataset_comparison.py — 本文方法在多数据集上的预测对比。

统一口径：qp = α·qc,avg，α = 0.70（NEN 9997-1），χ = η = 1（无参数基线），
预测一律取实测桩端深度处的 qc,avg；单位统一 MPa。

数据集
------
1. T&L2025     65/100 mm 双桩径模型桩（⚠ 来源未记录，仅供管线演示）
2. Lehane 1994 黏土场地，D = 0.102 m，实测 qb 取 (qb1+qb2)/2；
   ⚠ 原始 qc 采样间距 ≈ 0.18 m，大于核窗口，对比前线性插值到 0.005 m
3. Amaliahaven P02/P09/P10 打入桩，实测 qp 取最大加载级末段最深光纤测点轴力
4. Zhang 2020  （与 boussinesq_validation.py 同源，一并入总表）

面板（左中右）：
    (a) T&L2025：qc + 本文预测 qp(z)（双桩径）+ 实测点
    (b) Lehane 1994：qc + 本文预测 qp(z) + 实测 qb 中线
    (c) 全部数据集 预测–实测 1:1 散点

输出
    图  2Output/04_标定与验证/Fig_dataset_comparison.svg
    数据 0Data/generated/validation/Dataset_comparison_metrics.csv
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

OUT_DIR = os.path.join("2Output", "04_标定与验证")
OUT_FIG = os.path.join(OUT_DIR, "Fig_dataset_comparison.svg")
OUT_CSV = paths.generated("validation", "Dataset_comparison_metrics.csv")

ALPHA = P.ALPHA_NEN
D_LEHANE = 0.102
PILE_AA = ("P02", "P09", "P10")
TAIL_FRAC = 0.35

FONT_CN = FontProperties(family="SimSun", size=10)


def predict_at(z_raw, qc_raw, z_targets, D):
    """在给定深度处逐点预测 qp = α·qc,avg。"""
    z = np.asarray(z_raw, float)
    q = np.asarray(qc_raw, float)
    m = np.isfinite(z) & np.isfinite(q)
    z, q = z[m], q[m]
    return np.array([P.predict_qp(z, q, float(t), D, alpha=ALPHA,
                                  chi=1.0, eta=1.0)
                     for t in np.atleast_1d(z_targets)])


def metrics(yt, yp):
    yt = np.asarray(yt, float)
    yp = np.asarray(yp, float)
    m = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[m], yp[m]
    if yt.size < 3:
        return {"n": int(yt.size), "RMSE": np.nan, "bias": np.nan,
                "MAPE": np.nan, "R2": np.nan}
    return {
        "n": int(yt.size),
        "RMSE": float(np.sqrt(np.mean((yp - yt) ** 2))),
        "bias": float(np.mean(yp - yt)),
        "MAPE": float(np.mean(np.abs((yp - yt) / yt))) * 100.0,
        "R2": float(np.corrcoef(yp, yt)[0, 1] ** 2),
    }


# ---------------------------------------------------------------- 加载层
def load_tl2025():
    """T&L2025：返回 [(tag, z, qc, zm, qm, D), ...]。"""
    qc_df = pd.read_excel(paths.data("T&L2025", "qc_raw.xlsx"))
    z, qc = qc_df["depth_m"].values, qc_df["qc_MPa"].values
    out = []
    for tag, f, col, D in [("T&L2025 65mm", "qp_65mm_raw.xlsx",
                            "qp_65mm_MPa", 0.065),
                           ("T&L2025 100mm", "qp_100mm_raw.xlsx",
                            "qp_100mm_MPa", 0.100)]:
        dm = pd.read_excel(paths.data("T&L2025", f))
        out.append((tag, z, qc, dm["depth_m"].values, dm[col].values, D))
    return out


def load_lehane():
    """qc 插值到 0.005 m；实测 qb 取 (qb1+qb2)/2，kPa → MPa。"""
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
    zm = qb["depth1"].values
    qm = qb["qb1"].interpolate().values / 1000.0
    return ("Lehane 1994", grid, qc_i, zm, qm, D_LEHANE)


def tip_qp_amaliahaven(pile, D_eq):
    """实测 qp：最大加载级末段最深光纤测点轴力均值 / 面积（MPa）。"""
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
    """返回逐桩 dict（含实测 qp 与本文预测 qp）。"""
    det = load_pile_details().set_index("pile")
    recs = []
    for p in PILE_AA:
        r = det.loc[p]
        D = float(r["D_eq"])
        g = find_cpt(p)
        if g is None:
            print(f"{p}: 无桩位 CPT，跳过")
            continue
        fin = np.isfinite(g["depth"]) & np.isfinite(g["qc"])
        z_tip = g["z_surface"] - float(r["pile_depth"])
        recs.append({
            "pile": p, "D": D, "z_tip": z_tip,
            "measured": tip_qp_amaliahaven(p, D),
            "predicted": float(P.predict_qp(g["depth"][fin], g["qc"][fin],
                                            z_tip, D, alpha=ALPHA,
                                            chi=1.0, eta=1.0)),
        })
    return recs


def load_zhang():
    d = pd.read_excel(paths.data("2020_zhang", "data.xlsx"))
    z, qc = d[["depth_m_1", "qc_Mpa"]].dropna().values.T
    zm, qm = d[["depth_m_2", "qp_Mpa"]].dropna().values.T
    return ("Zhang 2020", z, qc, zm, qm, 0.4)


# ---------------------------------------------------------------- 主流程
def main():
    ps.set_style()
    os.makedirs(OUT_DIR, exist_ok=True)
    fig, axs = ps.new_figure(11.0, 4.0, nrows=1, ncols=3)

    rows = []                                # 指标表
    parity = []                              # (name, zm, yp, color, marker)

    # ---------------- (a) T&L2025 ----------------
    ax = axs[0]
    for (tag, z, qc, zm, qm, D), c_pred, mk in zip(
            load_tl2025(), (ps.PALETTE["navy"], ps.PALETTE["teal"]), ("o", "^")):
        ax.plot(qc, z, color=ps.PALETTE["grey"], lw=0.7, alpha=0.8)
        yp = predict_at(z, qc, zm, D)
        ax.plot(yp, zm, "-", color=c_pred, lw=1.6, label=f"本文预测  {tag[-5:]}")
        ax.plot(qm, zm, mk, mfc="none", mec=ps.PALETTE["red"], mew=1.1,
                ms=4.0, ls="none", label="实测  $q_p$" if D == 0.065 else None)
        rows.append({"dataset": tag, **metrics(qm, yp)})
        parity.append((tag, zm, yp, c_pred, mk))
    ax.set_xlim(0, 70)
    ax.set_ylim(3.0, 5.5)
    ax.set_xlabel(r"$q_p$  (MPa)", fontsize=12, fontname=ps.FONT_EN, labelpad=8)
    ax.set_ylabel(r"深度  $z$  (m)", fontsize=12, fontname=ps.FONT_CN, labelpad=8)
    ps.apply_base_style(ax, invert_y=True, add_tip_label=False)
    leg = ax.legend(loc="upper right", frameon=True, prop=FONT_CN)
    leg.get_frame().set_linewidth(1.0)
    ax.set_title("T&L2025", fontsize=12, fontname=ps.FONT_EN, pad=6)
    ps.label_panel(ax, "(a)")

    # ---------------- (b) Lehane 1994 ----------------
    ax = axs[1]
    tag, z, qc, zm, qm, D = load_lehane()
    ax.plot(qc, z, color=ps.PALETTE["grey"], lw=0.8)
    yp = predict_at(z, qc, zm, D)
    ax.plot(yp, zm, "-", color=ps.PALETTE["navy"], lw=1.7,
            label=r"本文预测  $q_p$")
    ax.plot(qm, zm, "o", mfc="none", mec=ps.PALETTE["red"], mew=1.2,
            ms=5, ls="none", label=r"实测  $q_b$（中线）")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0.5, 6.2)
    ax.set_xlabel(r"$q_p$  (MPa)", fontsize=12, fontname=ps.FONT_EN, labelpad=8)
    ax.set_ylabel(r"深度  $z$  (m)", fontsize=12, fontname=ps.FONT_CN, labelpad=8)
    ps.apply_base_style(ax, invert_y=True, add_tip_label=False)
    leg = ax.legend(loc="lower right", frameon=True, prop=FONT_CN)
    leg.get_frame().set_linewidth(1.0)
    ax.set_title("Lehane 1994", fontsize=12, fontname=ps.FONT_EN, pad=6)
    ps.label_panel(ax, "(b)")
    rows.append({"dataset": tag, **metrics(qm, yp)})
    parity.append((tag, zm, yp, ps.PALETTE["amber"], "D"))

    # ---------------- (c) 1:1 散点（全部数据集） ----------------
    ax = axs[2]
    tag, z, qc, zm, qm, D = load_zhang()
    yp_z = predict_at(z, qc, zm, D)
    parity.append((tag, zm, yp_z, ps.PALETTE["grey"], "s"))
    rows.append({"dataset": tag, **metrics(qm, yp_z)})

    for name, zm_i, yp_i, c, mk in parity:
        ax.plot(zm_i, yp_i, mk, mfc="none", mec=c, mew=1.2, ms=4.5,
                ls="none", label=name)

    # Amaliahaven（逐桩单点）
    aa = load_amaliahaven()
    if aa:
        xm = np.array([r["measured"] for r in aa])
        yv = np.array([r["predicted"] for r in aa])
        ax.plot(xm, yv, "*", mec=ps.PALETTE["red"], mfc="none", mew=1.4,
                ms=11, ls="none", label="Amaliahaven")
        for r in aa:
            rows.append({"dataset": f"Amaliahaven {r['pile']}",
                         **metrics([r["measured"]], [r["predicted"]])})

    lim = (0.1, 100.0)
    ax.plot(lim, lim, "--", color="black", lw=1.2)
    band = np.logspace(np.log10(lim[0]), np.log10(lim[1]), 50)
    ax.fill_between(band, band * 0.75, band * 1.25,
                    color=ps.PALETTE["grey"], alpha=0.12, lw=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel(r"实测  $q_p$  (MPa，对数)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=8)
    ax.set_ylabel(r"本文预测  $q_p$  (MPa，对数)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=8)
    ps.apply_base_style(ax, invert_y=False, add_tip_label=False)
    ax.tick_params(axis="both", which="minor", direction="out", width=1.0,
                   length=3)
    leg = ax.legend(loc="upper left", frameon=True, prop=FONT_CN)
    leg.get_frame().set_linewidth(1.0)
    ax.set_title("预测–实测 1:1", fontsize=12, fontname=ps.FONT_CN, pad=6)
    ps.label_panel(ax, "(c)")

    fig.tight_layout()
    ps.save(fig, OUT_FIG, bbox=None)
    plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    for r in aa:
        print(f"[Amaliahaven {r['pile']}] D={r['D']:.3f} m  z_tip={r['z_tip']:.2f} m  "
              f"实测={r['measured']:.2f}  预测={r['predicted']:.2f} MPa")
    print(f"\n保存 → {OUT_FIG}\n保存 → {OUT_CSV}")
    print("注意：Lehane 原始 qc 采样间距 ≈ 0.18 m，大于核窗口，已线性插值到 0.005 m，"
          "其指标受插值平滑影响，仅供参考。")


if __name__ == "__main__":
    main()
