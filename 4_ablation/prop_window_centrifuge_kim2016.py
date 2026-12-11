"""
4_ablation/prop_window_centrifuge_kim2016.py — 离心机窗口廊道（实证）。

定位（2026-11-18 用户定）
------------------------
    Kim et al. (2016, JGGE 142 卷) 硅砂离心机微型锥三试验（S1/S2/S3，
    锥 B = 10 mm，原型锥径 0.30 m @ 30g；试验 T2-3，Dr = 82%）。
    三条试验的 φ′ 反演深部中位几乎相同
    （33.6°/34.2°/34.6°）、应力水平差 2.3 倍（σ′v 峰值 137/228/319 kPa）
    ——按「同一砂、不同应力水平」口径表述（2026-11-18 用户定；深度–qc
    对应经用户确认无需核对，2026-11-19）。

    两个正方形子图（2026-11-18 用户改，曾合并单面板又拆回）：
    (a) H_u/D 三条廊道 + Yang 上带（1.5–2.5）；
    (b) H_d/D 三条廊道 + Yang 下带（3.5–5.5）。
    横轴 z/D（2026-11-18 用户改：数据文件的 z/B 中 B = 10 mm 微型锥径，
    其原型折算 0.30 m 与等效桩径 D 同一口径，故统一记作 D，避免双字母）。
    曲线冷色调（深蓝 / 中蓝 / 青绿）；每条曲线加数据点（ms=5，空心），
    同一子图数据点形状一致（(a) 三角、(b) 菱形），子图间不同。
    图例标注各试验 g 档（S1 = 30g、S2 = 50g、S3 = 70g；2026-11-19 回原文
    核实——原文 Table 试验 T2-3 行，与反推值一致）。

    高岭土（Randolph2004）对照面板已去掉（2026-11-18 用户定）；黏土窗口
    恒定 2.68D 的实证只在正文文字交代。

口径
----
    · 锥数据无桩端阻力，只演示窗口机制；H/D 无量纲、腔扩张理论尺度无关，
      锥尺度可用（图注须声明）；
    · φ′ 逐点 Kulhawy–Mayne 反演（平滑 0.30 m 原型深度、夹断 [25°, 40°]，
      σ′v 用数据自带原型 kPa）；G = 0.30·Rix & Stokoe；p′₀ = (1+2K₀)/3·σ′v；
    · H/D 显示前按 ±1B（0.60 m 原型深度）滑动平均压制 qc 数字化噪声。

绘图标准（2026-11-18 用户定）
------------------------
    · 公式一律斜体（mathtext 默认；单位保持正体）；
    · 无数字标注；仅 (a)(b) 标号；y 轴标签「归一化窗口 H/D」。

输出
----
    5_Output/06_parameter_analysis/Fig_prop_window_centrifuge_kim2016.svg（1×2，10.4×5.0）
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths
from methods import plot_style as ps
from methods import prop_window as W
from methods import prop_phi_cpt as PH

OUT_FIG = paths.output("06_parameter_analysis",
                       "Fig_prop_window_centrifuge_kim2016.svg")

DATA_DIR = ("Lee1990_Chung2006_Kim2016",)
D_PROT = 0.30            # 等效桩径 D（= 微型锥 B = 10 mm × Ng = 30），m；z/D 换算用
SMOOTH_Z = 0.60          # H/D 显示平滑窗（±1B，原型 m）

TESTS = [                                # (标签, g 档, 颜色[深冷色调], 文件)
    ("S1", 30, "#0D3B66", "kim2016_s1.csv"),
    ("S2", 50, "#2E6FA3", "kim2016_s2.csv"),
    ("S3", 70, "#1D6F6F", "kim2016_s3.csv"),
]

LW = 1.5
MS = 8                   # 数据点尺寸（用户标准）
MARK_EVERY = 10          # 数据点抽样间隔
SHAPES = ["o", "s", "^"]  # 三试验数据点形状（同试验两子图一致，试验间不同）
X_LIM = (0.0, 30.0)
X_TICKS = [0.0, 10.0, 20.0, 30.0]
BAND_UP = (1.5, 2.5)
BAND_DN = (3.5, 5.5)
C_BAND = "#c9c9c9"


def load_corridor(csv_name):
    """读单个试验 → (z/B, H_u/D, H_d/D)（平滑后）。"""
    d = pd.read_csv(paths.data(*DATA_DIR, csv_name))
    m = (np.isfinite(d["z_over_B"]) & np.isfinite(d["qc_MPa"])
         & np.isfinite(d["sigma_v_kPa"]))
    d = d[m].sort_values("z_over_B")
    zb = d["z_over_B"].to_numpy(float)
    z = zb * D_PROT                                    # 原型深度（m）
    qc = d["qc_MPa"].to_numpy(float)
    sv = d["sigma_v_kPa"].to_numpy(float)

    # φ′ 反演（σ′v 逐点给定；已排序、无缺测 ⇒ 返回数组与 qc/sv 对齐）
    zf, _raw, phi = PH.phi_from_cpt(z, qc, smooth_window=0.30, sigma_v=sv)

    hu = np.empty_like(zf)
    hd = np.empty_like(zf)
    for i, (qi, si, pfi) in enumerate(zip(qc, sv, phi)):
        G = W.g_from_cpt(qi * 1000.0, si)              # MPa → kPa
        p0 = (1.0 + 2.0 * W.K0) / 3.0 * si
        hu[i], hd[i], _z, _ir, _d = W.yang_window(pfi, G, p0, 1.0)

    hu_s = PH._moving_average(zf, hu, SMOOTH_Z)
    hd_s = PH._moving_average(zf, hd, SMOOTH_Z)
    return zf / D_PROT, hu_s, hd_s


def _style(ax, ylabel):
    ax.set_xlim(*X_LIM)
    ax.set_xticks(X_TICKS)
    ax.set_xlabel(r"归一化深度 $z/D$", fontsize=12, labelpad=6,
                  fontname=ps.FONT_CN)
    ax.set_ylabel(ylabel, fontsize=12, labelpad=8, fontname=ps.FONT_CN)
    ax.set_box_aspect(1)               # 子图正方形
    ps.apply_base_style(ax, invert_y=False, add_tip_label=False)
    lg = ax.legend(loc="upper right", frameon=True, edgecolor="black",
                   facecolor="white", framealpha=1.0, handlelength=2.2,
                   borderpad=0.45, fontsize=10.0, labelspacing=0.35)
    lg.get_frame().set_linewidth(1.0)
    plt.setp(lg.get_texts(), fontfamily=ps.FONT_EN)


def main():
    results = []
    for lab, ng, color, csv_name in TESTS:
        zb, hu, hd = load_corridor(csv_name)
        results.append((lab, ng, color, zb, hu, hd))
        print(f"{lab} ({ng}g): 有效点 {len(zb)}，z/D {zb.min():.1f}–{zb.max():.1f}，"
              f"H_u/D {np.nanmin(hu):.2f}–{np.nanmax(hu):.2f}，"
              f"H_d/D {np.nanmin(hd):.2f}–{np.nanmax(hd):.2f}")

    fig, axes = ps.new_figure(10.4, 5.0, nrows=1, ncols=2)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.96, bottom=0.12,
                        wspace=0.30)

    # ---- (a) 上窗口廊道（三试验三种数据点形状）----
    ax = axes[0]
    ax.axhspan(*BAND_UP, color=C_BAND, alpha=0.5, zorder=0)
    for (lab, ng, color, zb, hu, _hd), mk in zip(results, SHAPES):
        ax.plot(zb, hu, "-", color=color, lw=LW, zorder=3, marker=mk,
                mfc="none", mec=color, mew=0.9, ms=MS, markevery=MARK_EVERY,
                label=f"{lab} ({ng}$g$)")
    ax.set_ylim(1.0, 3.0)                 # 用户定：1–3
    ax.set_yticks(np.arange(1.0, 3.0 + 1e-9, 0.5))
    _style(ax, r"归一化窗口 $H_u/D$")
    ps.label_panel(ax, "(a)")

    # ---- (b) 下窗口廊道（数据点形状与 (a) 对应一致）----
    ax = axes[1]
    ax.axhspan(*BAND_DN, color=C_BAND, alpha=0.5, zorder=0)
    for (lab, ng, color, zb, _hu, hd), mk in zip(results, SHAPES):
        ax.plot(zb, hd, "-", color=color, lw=LW, zorder=3, marker=mk,
                mfc="none", mec=color, mew=0.9, ms=MS, markevery=MARK_EVERY,
                label=f"{lab} ({ng}$g$)")
    ax.set_ylim(2.0, 8.0)                 # 用户定：2–8
    ax.set_yticks(np.arange(2.0, 8.0 + 1e-9, 1.0))
    _style(ax, r"归一化窗口 $H_d/D$")
    ps.label_panel(ax, "(b)")

    ps.save(fig, OUT_FIG, dpi=300, bbox=None)

    if os.environ.get("PREVIEW") == "1":
        png = os.path.join(paths.BASE_DIR, ".workbuddy", "tmp_preview",
                           "prop_window_centrifuge_kim2016.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        fig.savefig(png, dpi=130, bbox_inches="tight")
        print("目检 PNG:", png)
    plt.close(fig)


if __name__ == "__main__":
    main()
