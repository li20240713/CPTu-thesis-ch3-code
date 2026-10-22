"""
3_apply/plot_qp_profile.py — Amaliahaven 各桩：CPT qc 剖面 + 卷积预测 qp 曲线 + 实测端阻点。

每根桩一张图（竖版），三要素同框：
    ① 灰色细线：桩位 CPT 实测 qc 沿深度剖面（20 mm 采样）
    ② 蓝实线 / 绿虚线：由 qc 卷积得到的预测端阻 qm 沿深度扫描曲线
       （本文方法 Proposed，并以 B&D 2018 作对照；沿深度每 0.01 m 一点）
    ③ 红色空心圆：该桩实测桩端阻力 qp，标注在桩端深度处

实测 qp 取最大加载级（仅 step* 级，排除 refSLT / 5%(i) 卸载级 / close hydr.）
后 35% 时段内最深光纤测点轴力的均值，除以 A = π/4·D_eq²。

输出 2Output/05_工程应用/Fig19_…~Fig25_Amaliahaven_<PILE>_qp_profile.svg
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths
from methods import plot_style as ps
from methods.utils import predict_qp

paths.add_data_path()          # 数据加载层放在 0Data/ 下
from amaliahaven_data import (find_cpt, gauge_levels, load_datums,
                              load_load_distrib, load_pile_details, load_topside)

OUT_DIR = "05_工程应用"

# 仅打入预制桩：螺旋灌注桩 qp 仅 3~5 MPa（荷载几乎全由侧阻承担），qp/qm 差一个数量级，
# 混在同一组图里会误导读者，已按用户要求剔除（2026-10-21）。
PILES = ["P02", "P09", "P10"]
FIG_NO = {"P02": 19, "P09": 20, "P10": 21}

TAIL_FRAC = 0.35          # 每级取后 35% 时段代表该级稳定值
X_MAX = 90.0              # qc / qm / qp 统一量程（MPa）
PREF = ("proposed", "bd2018")
STYLE = {"proposed": dict(color="blue", ls="-", lw=1.6,
                          label=r"Predicted  $q_m$ (Proposed)"),
         "bd2018": dict(color="green", ls="--", lw=1.3,
                        label=r"Predicted  $q_m$ (B&D 2018)")}


def tip_qp(pile: str, D_eq: float) -> tuple:
    """实测桩端阻力：返回 (qp_MPa, F_total_kN, Q_tip_kN)。"""
    dm = load_datums(pile)
    ld = (load_load_distrib(pile, "fbg").dropna(subset=["timestamp"])
          .set_index("timestamp").sort_index())
    tp = (load_topside(pile).dropna(subset=["timestamp"])
          .set_index("timestamp").sort_index())
    deepest = str(gauge_levels(ld.reset_index())[-1])
    A = 0.25 * np.pi * D_eq ** 2

    best = (np.nan, np.nan)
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
        if np.isnan(best[0]) or F > best[0]:
            seg2 = ld.loc[(ld.index >= ta) & (ld.index <= t1), deepest]
            best = (F, float(seg2.mean()) if not seg2.empty else np.nan)

    F, Q = best
    return Q / A / 1000.0, F, Q


def main() -> None:
    det = load_pile_details().set_index("pile")
    made = []

    for p in PILES:
        r = det.loc[p]
        D = float(r["D_eq"])
        g = find_cpt(p)
        if g is None:
            print(f"{p}: 无桩位 CPT，跳过")
            continue

        fin = np.isfinite(g["depth"]) & np.isfinite(g["qc"])
        depth, qc = g["depth"][fin], g["qc"][fin]
        z_tip = g["z_surface"] - float(r["pile_depth"])
        z_end = float(np.nanmax(depth))

        qp, F, Q = tip_qp(p, D)

        fig, ax = ps.new_figure(width=6.0, height=9.0)

        # ① qc 实测剖面
        ax.plot(qc, depth, color="0.55", lw=0.8, alpha=0.75,
                label=r"Measured  $q_c$")

        # ② 卷积预测 qm 沿深度扫描
        z0, z1 = D, z_end - D
        qm_at_tip = {}
        for meth in PREF:
            zs, pred = predict_qp(qc, depth, D, meth, z_range=(z0, z1))
            ax.plot(pred, zs, **STYLE[meth], zorder=3)
            qm_at_tip[meth] = float(np.interp(z_tip, zs, pred))

        # ③ 实测端阻点
        ax.plot([qp], [z_tip], marker="o", mfc="none", mec="red", ms=10,
                mew=1.8, ls="none", zorder=6,
                label=r"Measured  $q_p$")
        ax.annotate(rf"$q_p$ = {qp:.1f} MPa",
                    xy=(qp, z_tip), xytext=(qp + 10.0, z_tip - 2.2),
                    fontsize=11, color="red", fontname=ps.FONT_EN,
                    arrowprops=dict(arrowstyle="->", color="red", lw=1.2))

        # 桩端位置参考线
        ax.axhline(z_tip, color="black", ls=":", lw=1.2)
        ax.text(0.97, z_tip, rf"  $z_{{tip}}$ = {z_tip:.2f} m",
                transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                fontsize=11, fontname=ps.FONT_EN)

        ax.set_xlim(0, X_MAX)
        ax.set_ylim(z_end, 0)
        ax.set_xticks([0, 20, 40, 60, 80])
        ax.set_yticks(np.arange(0, z_end + 1, 10))
        ax.set_xlabel(r"$q_c,\; q_m,\; q_p$  (MPa)", fontsize=12)
        ax.set_ylabel(r"Depth below surface,  $z$  (m)", fontsize=12)
        ax.tick_params(axis="both", labelsize=12)
        for s in ax.spines.values():
            s.set_linewidth(1.5)
        ax.legend(loc="upper right", frameon=True, edgecolor="0.4",
                  framealpha=0.95, fontsize=11)

        ptype = str(r["pile_type"]).replace("_", " ")
        ax.set_title(f"{p}  ({ptype})   $D_{{eq}}$ = {D:.2f} m", fontsize=12)

        fname = f"Fig{FIG_NO[p]}_Amaliahaven_{p}_qp_profile.svg"
        ps.save(fig, paths.output(OUT_DIR, fname))
        made.append((p, fname, qp, qm_at_tip.get("proposed", np.nan),
                     qm_at_tip.get("bd2018", np.nan)))
        plt_close(fig)

    print(f"{'桩':<5}{'图号/文件名':<42}{'qp实测':>9}{'qm(本文)':>10}{'qm(B&D)':>10}{'qp/qm':>8}")
    for p, f, qp, q1, q2 in made:
        print(f"{p:<5}{f:<42}{qp:>9.2f}{q1:>10.2f}{q2:>10.2f}{qp / q1:>8.3f}")
    print(f"\n输出目录：{paths.output(OUT_DIR, '_')[:-2]}")


def plt_close(fig) -> None:
    import matplotlib.pyplot as plt
    plt.close(fig)


if __name__ == "__main__":
    main()
