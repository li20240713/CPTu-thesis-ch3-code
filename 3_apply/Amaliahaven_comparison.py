"""
3_apply/Amaliahaven_comparison.py — 图 3：Amaliahaven 场地三桩预测对比。

数据
----
    0Data/amaliahaven/（4TU, CC BY 4.0）：三根静压桩 P02/P09/P10 的
    桩位 CPT + 光纤（FBG）荷载传递实测。
    实测 qp = 最大加载级末段（最后 35% 时段）最深光纤测点轴力均值 / 桩端面积。
    每桩仅一个实测/预测点（桩端单点，无连续曲线）。

口径
----
    本文方法：χ = η = 1 无参数基线，qp = α·qc,avg，α = 0.70（NEN 9997-1 打入桩）。

面板（1×2，10×5 英寸）
------------------------
    (a) 三桩预测–实测 1:1 对数散点 + 1:1 线 + ±25% 带
    (b) 三桩分组柱状：每桩实测/预测两柱并排 + 顶部标数值

输出
----
    图   2Output/05_工程应用/Fig_Amaliahaven_comparison.svg
    数据 0Data/generated/validation/Amaliahaven_metrics.csv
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

OUT_FIG = paths.output("05_工程应用", "Fig_Amaliahaven_comparison.svg")
OUT_CSV = paths.generated("validation", "Amaliahaven_metrics.csv")

ALPHA_NEN = P.ALPHA_NEN
PILE_AA = ("P02", "P09", "P10")
TAIL_FRAC = 0.35
FONT_CN = FontProperties(family="SimSun", size=12, math_fontfamily="stix")
PILE_COLORS = {"P02": "#1C4D8D", "P09": "#088395", "P10": "#C0504D"}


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
    """三桩：实测 qp、桩端深度、本文方法预测 qp。"""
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
                                            z_tip, D, alpha=ALPHA_NEN,
                                            chi=1.0, eta=1.0)),
        })
    return recs


def main():
    recs = load_amaliahaven()

    fig, (ax_a, ax_b) = ps.new_figure(10, 5, nrows=1, ncols=2)

    # ---------------- (a) 1:1 对数 ----------------
    qm = np.array([r["measured"] for r in recs])
    qp = np.array([r["predicted"] for r in recs])
    lo = 10.0
    hi = 100.0
    ref = np.logspace(1.0, 2.0, 40)
    ax_a.fill_between(ref, ref * 0.75, ref * 1.25, color="grey", alpha=0.15,
                      lw=0, zorder=1)
    ax_a.plot(ref, ref, "-", color="black", lw=1.0, zorder=2)
    ax_a.plot(ref, ref * 1.25, "--", color="grey", lw=0.8, zorder=2)
    ax_a.plot(ref, ref * 0.75, "--", color="grey", lw=0.8, zorder=2)
    # 三点几乎重叠，标注按桩错开避免互相覆盖
    ANNO_OFF = {"P02": (8, -16), "P09": (8, 10), "P10": (8, -34)}
    for r in recs:
        c = PILE_COLORS[r["pile"]]
        ax_a.plot(r["measured"], r["predicted"], "o", mfc="none", mec=c,
                  mew=1.6, ms=8, label=rf"$\mathrm{{{r['pile']}}}$", zorder=5)
        off = (r["predicted"] / r["measured"] - 1.0) * 100.0
        ax_a.annotate(rf"${off:+.1f}\%$",
                      xy=(r["measured"], r["predicted"]),
                      xytext=ANNO_OFF[r["pile"]], textcoords="offset points",
                      fontsize=10, color=c)
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(lo, hi)
    ax_a.set_ylim(lo, hi)
    ax_a.set_aspect("equal")
    ax_a.set_xlabel(r"实测  $q_p$  ($\mathrm{MPa}$)", fontsize=12,
                    fontname=ps.FONT_CN, labelpad=10)
    ax_a.set_ylabel(r"预测  $q_p$  ($\mathrm{MPa}$)", fontsize=12,
                    fontname=ps.FONT_CN, labelpad=10)
    ps.apply_base_style(ax_a, invert_y=False, add_tip_label=False)
    leg = ax_a.legend(loc="upper left", frameon=True, prop=FONT_CN)
    leg.get_frame().set_linewidth(1.0)
    ps.label_panel(ax_a, "(a)")

    # ---------------- (b) 分组柱状 ----------------
    x = np.arange(len(recs))
    w = 0.35
    bars_m = ax_b.bar(x - w / 2, qm, w, color="none", edgecolor="#1C4D8D",
                      linewidth=1.5, label=r"实测 $q_p$", zorder=3)
    bars_p = ax_b.bar(x + w / 2, qp, w, color="#088395", alpha=0.85,
                      label=r"预测 $q_p$", zorder=3)
    for b, v in zip(bars_m, qm):
        ax_b.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}",
                  ha="center", va="bottom", fontsize=10)
    for b, v in zip(bars_p, qp):
        ax_b.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}",
                  ha="center", va="bottom", fontsize=10)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([rf"$\mathrm{{{r['pile']}}}$" for r in recs],
                         fontsize=12)
    ax_b.set_ylabel(r"桩端阻力  $q_p$  ($\mathrm{MPa}$)", fontsize=12,
                    fontname=ps.FONT_CN, labelpad=10)
    ax_b.set_xlabel("桩编号", fontsize=12, fontname=ps.FONT_CN, labelpad=10)
    ax_b.set_ylim(0, 44)
    ps.apply_base_style(ax_b, invert_y=False, add_tip_label=False)
    leg = ax_b.legend(loc="upper left", frameon=True, prop=FONT_CN)
    leg.get_frame().set_linewidth(1.0)
    ps.label_panel(ax_b, "(b)")

    fig.tight_layout()
    ps.save(fig, OUT_FIG, dpi=300, bbox=None)
    print(f"已保存 {OUT_FIG}")

    rows = [dict(pile=r["pile"], D=r["D"], z_tip=r["z_tip"],
                 measured=r["measured"], predicted=r["predicted"],
                 ratio=r["predicted"] / r["measured"]) for r in recs]
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"已保存 {OUT_CSV}")
    for r in rows:
        print(f"  {r['pile']}  D={r['D']:.3f} m  z_tip={r['z_tip']:.2f} m  "
              f"实测={r['measured']:.1f}  预测={r['predicted']:.1f}  "
              f"偏差={(r['ratio'] - 1) * 100:+.1f}%")


if __name__ == "__main__":
    ps.set_style()
    main()
