"""
4_ablation/prop_ablation_tl2025.py — 图 3-7：T&L2025 砂土场地消融案例（大纲 3.3.3）。

目的
----
    层状砂剖面上「窗口怎么取」的变体差异被放大——均匀土场地里各档曲线
    挤在一起，本场地的高频层理使窗口长度的响应直接可见，为第一组
    「取多长」消融提供单场地直观证据；双桩径（65 / 100 mm）提供同剖面
    双尺度对照。

面板（1×2，2026-11-19 用户定：65 mm 的 W 组结果，图号右上角、图例单列）
----------------------------------------------------------------
    (a) 65 mm：全深度 q_p 预测曲线 W0~W3 四档叠加 + 实测 q_p 离散点，
        深度向下增大（2.5 m 在上），左下角标注桩径；
    (b) 65 mm：各档 bias / MAPE 双柱（实测为分母）。
    版面用 constrained 布局；图例英文部分（W0~W3、q_p、bias、MAPE）
    用 \mathrm 包裹（2026-11-19 用户定）。

变体（与 4_ablation/prop_ablation_study.py 同一套补丁，L + W 系列）
--------------------------------------------------------------
    W 系列：W0 本文 Boussinesq 加权（基准，同 L0）；W1 窗内算术等权；
    W2 窗内几何平均；W3 T&L2025 权重（dc 尺度、含 ρ 自适应）。
    L 系列：L0 本文窗口（基准）；L1 固定上下各 4D；L2 固定上下各 3D；
    L3  固定上下各 3.5D。本场地按「other」走砂土窗口（3.4.4 同口径），
    固定窗档不分土性、直接生效。T&L2025 不进组均值汇总（演示场地）。

数据与口径
----------
    0_Data/T&L2025/qc_raw.xlsx + qp_65mm_raw.xlsx + qp_100mm_raw.xlsx
    （加载层复用 3_apply/sand_tl2025_cpt_pile.load_tl2025）；
    应用窗 Z_RANGE = (3.0, 4.9) m、STEP = 0.05（沿用场地脚本口径）；
    α = 0.60（2026-11-19 用户试验口径，ALPHA_TRIAL；正式口径为 alpha_for
    的砂土 0.70，α 试验历程 1.10 → 0.60）。

输出
----
    5_Output/06_parameter_analysis/Fig_prop_ablation_tl2025.svg          图 3-7
    0_Data/generated/validation/ablation_tl2025_metrics.csv    变体 × 桩径指标
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "3_apply"))
sys.path.insert(0, os.path.join(ROOT, "4_ablation"))

import paths
from methods import plot_style as ps
from methods import prop_window as W

from sand_tl2025_cpt_pile import load_tl2025, Z_RANGE, STEP
from prop_ablation_study import apply_variant, restore_variant

OUT_FIG = paths.output("06_parameter_analysis", "Fig_prop_ablation_tl2025.svg")
OUT_CSV = paths.generated("validation", "ablation_tl2025_metrics.csv")

KINDS_L = ["L0", "L1", "L2", "L3"]
KINDS_W = ["W0", "W1", "W2", "W3"]   # W0 = 本文基准（同 L0）
KIND_COLOR = {"L0": "#1C4D8D", "L1": "#C65B5B",
              "L2": "#2E8B57", "L3": "#E8A33D",
              "W0": "#1C4D8D", "W1": "#C65B5B",
              "W2": "#2E8B57", "W3": "#E8A33D"}

C_BIAS = "#C65B5B"          # bias 柱（红，与图 3-15/3-16 同口径）
C_MAPE = "#56A6C8"          # MAPE 柱（蓝）
BAR_W = 0.36
BAR_LW = 1.5                # 柱描边线宽（与图 3-6 同口径）

# 2026-11-19 用户试验口径：α = 0.60（正式口径为 alpha_for 的 0.70）
ALPHA_TRIAL = 0.60


def variant_curves(z, qc, D, kind):
    """在指定变体补丁下取本文方法 q_p 预测曲线（跑完即恢复补丁）。"""
    apply_variant(kind)
    try:
        zz, qp = W.proposed_curves(z, qc, D, "other", W.sigma_v_default,
                                   z_range=Z_RANGE, step=STEP,
                                   alpha=ALPHA_TRIAL)
    finally:
        restore_variant()
    return zz, qp


def _panel_metrics(curves, cases, tag, kinds):
    """单桩径各档指标：在该桩径实测深度处插值（Z_RANGE 内）。"""
    rows = []
    for kind in kinds:
        zz, qp = curves[(kind, tag)]
        yp_all, qm_all = [], []
        for t2, z, qc, zm, qm, D in cases:
            if t2 != tag:
                continue
            yp = np.interp(zm, zz, qp, left=np.nan, right=np.nan)
            m = (np.isfinite(yp) & np.isfinite(qm)
                 & (zm >= Z_RANGE[0]) & (zm <= Z_RANGE[1]))
            yp_all.append(yp[m])
            qm_all.append(qm[m])
        yp_all = np.concatenate(yp_all)
        qm_all = np.concatenate(qm_all)
        e = yp_all - qm_all
        rows.append(dict(variant=kind, diameter=tag,
                         n=int(yp_all.size),
                         bias=float(np.mean(e / qm_all) * 100),
                         mape=float(np.mean(np.abs(e / qm_all)) * 100)))
    return rows


def main():
    cases = load_tl2025()          # [(tag, z, qc, zm, qm, D), ...]

    # ---- 曲线与逐桩径指标（L、W 两组都算，CSV 全量记录）----
    curves = {}                    # (kind, tag) -> (zz, qp)
    for tag, z, qc, zm, qm, D in cases:
        for kind in KINDS_L + KINDS_W:
            curves[(kind, tag)] = variant_curves(z, qc, D, kind)

    rows = []
    for group, kinds in (("L", KINDS_L), ("W", KINDS_W)):
        for tag in ("65mm", "100mm"):
            rows += [dict(group=group, **r)
                     for r in _panel_metrics(curves, cases, tag, kinds)]
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print("已保存", OUT_CSV)
    print("\n== 逐桩径指标 ==")
    print(df.round(1).to_string(index=False))

    # ---- 图 3-7（1×2，65 mm 的 W 组；2026-11-19 用户定：图号右上角、图例单列）----
    ps.set_style()
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 4.9), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.08, wspace=0.08)

    KINDS = KINDS_W
    TAG = "65mm"

    def _panel_no(ax, panel):
        """图号放右上角（2026-11-19 用户定）。"""
        ax.text(0.98, 0.98, panel, transform=ax.transAxes,
                va="top", ha="right", fontsize=11)

    # (a) 曲线面板：100 mm
    ax = axs[0]
    for kind in KINDS:
        zz, qp = curves[(kind, TAG)]
        m = np.isfinite(qp)
        ax.plot(qp[m], zz[m], color=KIND_COLOR[kind], lw=1.5,
                label=rf"$\mathrm{{{kind}}}$", zorder=3)
    for t2, z, qc, zm, qm, D in cases:
        if t2 != TAG:
            continue
        m = (zm >= 2.5) & (zm <= 5.5) & np.isfinite(qm)
        ax.plot(qm[m], zm[m], "s", mfc="none", mec="black", mew=1.0,
                ms=5, ls="none", zorder=5, label=rf"实测 $q_\mathrm{{p}}$")
    ax.set_xlim(0.0, 20.0)
    ax.set_xticks(np.arange(0.0, 20.1, 5.0))
    # 深度向下增大：2.5 m 在上、5.5 m 在下
    ax.set_ylim(5.5, 2.5)
    ax.set_yticks(np.arange(2.5, 5.6, 0.5))
    ax.set_xlabel(r"桩端阻力 $q_\mathrm{p}$ ($\mathrm{MPa}$)", fontsize=12,
                  labelpad=6, fontname=ps.FONT_CN)
    ax.set_ylabel(r"深度 $z$ ($\mathrm{m}$)", fontsize=12, labelpad=8,
                  fontname=ps.FONT_CN)
    ps.apply_base_style(ax, invert_y=False, add_tip_label=False)
    ax.text(0.04, 0.04, r"桩径 $D$ = 65 $\mathrm{mm}$",
            transform=ax.transAxes, va="bottom", ha="left",
            fontsize=11, fontname=ps.FONT_CN)
    lg = ax.legend(loc="lower right", frameon=True, edgecolor="black",
                   facecolor="white", framealpha=1.0, handlelength=1.7,
                   borderpad=0.45, fontsize=9, ncol=1)
    lg.get_frame().set_linewidth(1.0)
    for t in lg.get_texts():
        t.set_fontname(ps.FONT_CN)
    _panel_no(ax, "(a)")

    # (b) 指标柱面板：65 mm（bias 为负 → 纵轴下探到负半轴，2026-11-19）
    ax = axs[1]
    g = df[(df.group == "W") & (df.diameter == TAG)].set_index(
        "variant").reindex(KINDS)
    biases = g["bias"].to_numpy(float)
    mapes = g["mape"].to_numpy(float)
    vmax = float(np.nanmax(np.r_[biases, mapes]))
    vmin = float(np.nanmin(np.r_[biases, mapes]))
    ytop = max(20.0, float(np.ceil(vmax / 20.0) * 20.0)) + 20.0  # 顶部留一档，防图例压柱
    ybot, ytop = -60.0, 80.0   # 2026-11-19 用户定：-60~80、刻度 20
    x = np.arange(len(KINDS))
    ax.bar(x - BAR_W / 2, biases, BAR_W, color=C_BIAS, edgecolor="black",
           linewidth=BAR_LW, label=r"$\mathrm{bias}$", zorder=3)
    ax.bar(x + BAR_W / 2, mapes, BAR_W, color=C_MAPE, edgecolor="black",
           linewidth=BAR_LW, label=r"$\mathrm{MAPE}$", zorder=3)
    ax.axhline(0.0, color="0.35", lw=0.9, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(KINDS, fontsize=11)
    ax.set_ylim(ybot, ytop)
    ax.set_yticks(np.arange(ybot, ytop + 0.1, 20.0))
    ax.set_xlabel("消融档位", fontsize=12, labelpad=6,
                  fontname=ps.FONT_CN)
    ax.set_ylabel(r"$\mathrm{bias}\ /\ \mathrm{MAPE}\ (\%)$",
                  fontsize=12, labelpad=6)
    ps.apply_base_style(ax, invert_y=False, add_tip_label=False)
    lg = ax.legend(loc="upper left", frameon=True, edgecolor="black",
                   facecolor="white", framealpha=1.0, handlelength=1.6,
                   borderpad=0.4, fontsize=9.5, ncol=1)
    lg.get_frame().set_linewidth(1.0)
    _panel_no(ax, "(b)")

    if os.environ.get("PREVIEW") == "1":
        prev = os.path.join(ROOT, ".workbuddy", "tmp_preview")
        os.makedirs(prev, exist_ok=True)
        fig.savefig(os.path.join(prev, "Fig_prop_ablation_tl2025.png"), dpi=110)
    ps.save(fig, OUT_FIG, dpi=300, bbox=None)
    print("已保存", OUT_FIG)


if __name__ == "__main__":
    main()
