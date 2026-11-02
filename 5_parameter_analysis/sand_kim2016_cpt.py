"""
5_parameter_analysis/sand_kim2016_cpt.py — Kim (2016) 离心机砂土 CPT 与本文自适应核对照。

数据
----
    0Data/Lee1990_Chung2006_Kim2016/kim2016_s1..s3.csv
        （自 0Data/otherdata/2026_CEM_CPT_Pile/Validation_Kim2016 数字化导出）
        列：z_over_B（归一化深度，图上按 $z/D$ 标注）、qc_MPa、sigma_v_kPa（随数据给出）。
        Kim (2016) 砂，微型锥 D = 10 mm、Ng = 30，三档相对密实度试验 S1/S2/S3。
        注：仓库内 CSV 列名沿用导出时的 z_over_B；论文/图面一律记作 D（锥/桩直径）。

链条（本图的核心：χ 不再是常数）
------------------------------
    qc(z) + σ′ᵥ(z) --Kulhawy & Mayne(1990)--> φ′(z) --prop_prandtl.chi_from_phi--> χ(z)
    χ(z) --prop_kernel.scan_qp(chi_of_z=...)--> 自适应窗口核平均 q_c,avg(z)

    即核的窗口长度随深度处土性而变：
        a_eff(z) = χ(z)·D/2，  d_d(z) = 1.585·χ(z)·D，  d_s(z) = η·d_d(z)
    本图 D = 1 个锥径（z/D 坐标），故 d_d 直接以 z/D 为单位读出。

口径与局限（论文须声明）
----------------------
    * 本组数据是**锥**贯入记录，**无桩端阻力**，不构成 qp 预测验证；此处核以
      "D = 1 个锥径"施加，仅借其形状展示加权平均行为。锥尺度与桩尺度的 d_s/d_d
      不可互译（Hammer 2022 的 d_s/d_d 为锥径 d_c 尺度薄层过渡量，同名不同义）。
    * φ′ 夹断于 [25°, 40°]（χ ∈ [0.85, 1.48]）；本图只呈现 χ(z) 的最终结果，
      越界情况（离心机低应力极密砂 φ′ 可达 46°）见 3.3 节正文讨论。
    * 核平均与实测的偏离很小（RMSE 0.003–0.006 MPa，约占剖面均值 0.13–0.15%），
      主图上肉眼重合，故 (a) 图图例下方内嵌 RMSE 柱状图量化该差距；
      对应的下侧窗口 d_d = 1.585·χ 由 χ 唯一换算，不再设第二横轴。

输出
----
    图   2Output/04_标定与验证/Fig_sand_kim2016_cpt.svg（1×2，10×5）
    数据 0Data/generated/validation/kim2016_adaptive_kernel.csv
         0Data/generated/validation/kim2016_kernel_rmse.csv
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
from methods import prop_phi_cpt as PH
from methods import plot_style as ps
from methods import prop_kernel as P

BASE = paths.data("Lee1990_Chung2006_Kim2016")
OUT_FIG = paths.output("04_标定与验证", "Fig_sand_kim2016_cpt.svg")
OUT_CSV = paths.generated("validation", "kim2016_adaptive_kernel.csv")
OUT_RMSE = paths.generated("validation", "kim2016_kernel_rmse.csv")

# 含中文/公式混排的图例与标签必须显式中文字体（svg path 导出无回退链）
LEGEND_CN = FontProperties(family="SimSun", size=9, math_fontfamily="stix")
FONT_LBL = FontProperties(family="SimSun", size=12, math_fontfamily="stix")
FONT_TICK = FontProperties(family="SimSun", size=8, math_fontfamily="stix")

SMOOTH_KIM = 2.0                     # φ′ 深度窗平滑宽度（z/D 单位，≈2D）
D_CONES = 1.0                        # 核尺度：D = 1 个锥径（z/D 坐标）
XI_DD = 1.585276360159097            # d_d = ξ_max·χ·D/2 = 1.585·χ·D（D=1 时的 χ 系数）
TESTS = ["s1", "s2", "s3"]
COLORS = ["C1", "C2", "C0"]

CONV_LBL = "卷积预测"
BOUND_LBL = r"$\chi$ 区间 [$0.85$, $1.48$]"


def load_kim(tag):
    """返回 (z/D, qc, φ′, χ)，σ′ᵥ 随数据给出。"""
    df = pd.read_csv(os.path.join(BASE, f"kim2016_{tag}.csv"))
    zb = df["z_over_B"].to_numpy(float)
    q = df["qc_MPa"].to_numpy(float)
    sv = df["sigma_v_kPa"].to_numpy(float)
    keep = np.isfinite(zb) & np.isfinite(q) & np.isfinite(sv)
    zb, q, sv = zb[keep], q[keep], sv[keep]
    order = np.argsort(zb)
    zb, q, sv = zb[order], q[order], sv[order]
    z, _raw, phi = PH.phi_from_cpt(zb, q, smooth_window=SMOOTH_KIM, sigma_v=sv)
    chi = np.array([P.chi_from_phi(p) for p in phi])
    return z, q, phi, chi


def adaptive_kernel(z, q, chi):
    """χ(z) 自适应核平均（α=1，不折减）。"""
    f = lambda zt: float(np.interp(zt, z, chi))
    return P.scan_qp(z, q, D=D_CONES, alpha=1.0, chi_of_z=f, step=0.1)


def style_depth(ax, xlabel, ylabel, xlim, xticks, ylim, yticks):
    ps.apply_base_style(ax, invert_y=True, add_tip_label=False)
    ax.set_xlim(*xlim)
    ax.set_ylim(ylim[1], ylim[0])          # 深度向下（0 在上）
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xlabel(xlabel, fontproperties=FONT_LBL)
    ax.set_ylabel(ylabel, fontproperties=FONT_LBL)


def rmse_of(d):
    """卷积预测相对实测插值的 RMSE（MPa）与占剖面均值的百分比。"""
    ok = np.isfinite(d["qs"])
    res = d["qs"][ok] - np.interp(d["zs"][ok], d["z"], d["q"])
    rmse = float(np.sqrt(np.mean(res ** 2)))
    return rmse, rmse / float(np.mean(d["q"])) * 100.0


def main():
    data = {}
    for tag in TESTS:
        z, q, phi, chi = load_kim(tag)
        zs, qs = adaptive_kernel(z, q, chi)
        data[tag] = dict(z=z, q=q, phi=phi, chi=chi, zs=zs, qs=qs)

    fig, axs = ps.new_figure(10, 5, nrows=1, ncols=2)

    # ---------------- (a) qc 剖面 + 卷积预测 + RMSE 柱状图 ----------------
    ax = axs[0]
    last = len(TESTS) - 1
    for i, tag in enumerate(TESTS):
        d = data[tag]
        ax.plot(d["q"], d["z"], color=COLORS[i], lw=1.2, marker="o", ms=3.2,
                mfc="none", markeredgecolor=COLORS[i], markevery=2,
                label=rf"$S_{i+1}$（实测）")
        ax.plot(d["qs"], d["zs"], color=COLORS[i], lw=1.4, ls="--",
                label=CONV_LBL if i == last else None)
    style_depth(ax, r"$q_c$ ($\mathrm{MPa}$)", r"$z/D$",
                (0, 10), np.arange(0, 10.1, 2), (0, 30), np.arange(0, 31, 10))
    ax.legend(prop=LEGEND_CN, loc="upper right", frameon=True)

    # RMSE 柱状图：量化卷积预测与实测的差距极小（放图例正下方的空白区）
    # 占位核验：z ≤ 16 时三条剖面最大 qc 仅 4.37 MPa < 5.6（左缘），故该区无曲线穿过
    axin = ax.inset_axes([0.56, 0.50, 0.40, 0.24])
    vals = []
    rels = []
    for i, tag in enumerate(TESTS):
        rmse, rel = rmse_of(data[tag])
        vals.append(rmse * 1e3)            # 以 10⁻³ MPa 计，便于读数
        rels.append(rel)
    axin.bar(np.arange(len(TESTS)), vals, width=0.55, color=COLORS,
             edgecolor="0.25", linewidth=0.8)
    for i, v in enumerate(vals):
        axin.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    axin.set_xticks(np.arange(len(TESTS)))
    axin.set_xticklabels([rf"$S_{i+1}$" for i in range(len(TESTS))],
                         fontproperties=FONT_TICK)
    axin.set_ylim(0, max(vals) * 1.35)
    axin.set_yticks([0, 2, 4, 6])
    axin.tick_params(axis="both", labelsize=7)
    axin.set_ylabel(r"$\mathrm{RMSE\ (10^{-3}\,MPa)}$", fontsize=7.5)
    axin.set_title(f"卷积预测误差（占均值 {max(rels):.2f}% 以内）",
                   fontproperties=FONT_TICK, pad=4)
    axin.set_facecolor("white")
    for s in axin.spines.values():
        s.set_linewidth(0.8)

    # ---------------- (b) χ(z) 剖面 + 下侧窗口 d_d(z) 双轴 ----------------
    ax = axs[1]
    for i, tag in enumerate(TESTS):
        d = data[tag]
        ax.plot(d["chi"], d["z"], color=COLORS[i], lw=1.4,
                label=rf"$S_{i+1}$")
    for xv in (P.CHI_BOUNDS[0], P.CHI_BOUNDS[1]):
        ax.axvline(xv, color="0.45", ls="--", lw=1.0,
                   label=BOUND_LBL if xv == P.CHI_BOUNDS[0] else None)
    chi_lo, chi_hi = 0.75, 1.50
    style_depth(ax, r"尺度因子 $\chi$", r"$z/D$",
                (chi_lo, chi_hi), np.arange(0.75, 1.501, 0.25),
                (0, 30), np.arange(0, 31, 10))
    ax.legend(prop=LEGEND_CN, loc="upper right", frameon=True)

    for i, ax in enumerate(axs):
        ps.label_panel(ax, f"({chr(97+i)})", loc="tl")

    fig.tight_layout()
    ps.save(fig, OUT_FIG)
    print(f"已保存 {OUT_FIG}")

    # ---------------- 导出曲线（供论文复用） ----------------
    rows = []
    for i, tag in enumerate(TESTS):
        d = data[tag]
        ok = np.isfinite(d["qs"])
        for zt, qk in zip(d["zs"][ok], d["qs"][ok]):
            rows.append((tag.upper(), zt, float(np.interp(zt, d["z"], d["chi"])),
                         float(np.interp(zt, d["z"], d["q"])), float(qk),
                         float(qk - np.interp(zt, d["z"], d["q"]))))
    df = pd.DataFrame(rows, columns=["test", "z_over_B", "chi", "qc_MPa",
                                     "q_kernel_MPa", "delta_MPa"])
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"已保存 {OUT_CSV}")

    rrows = []
    for tag in TESTS:
        d = data[tag]
        rmse, rel = rmse_of(d)
        ok = np.isfinite(d["qs"])
        res = d["qs"][ok] - np.interp(d["zs"][ok], d["z"], d["q"])
        rrows.append((tag.upper(), float(d["chi"].min()), float(d["chi"].max()),
                      XI_DD * float(d["chi"].min()), XI_DD * float(d["chi"].max()),
                      rmse, rel, float(np.nanmax(np.abs(res))),
                      float(np.nanmax(np.abs(res)) / np.mean(d["q"]) * 100)))
    pd.DataFrame(rrows, columns=["test", "chi_min", "chi_max",
                                 "dd_min_z_over_D", "dd_max_z_over_D",
                                 "rmse_MPa", "rmse_pct_of_mean",
                                 "max_abs_delta_MPa", "max_abs_delta_pct"]
                 ).to_csv(OUT_RMSE, index=False, encoding="utf-8-sig")
    print(f"已保存 {OUT_RMSE}")
    for tag, r in zip(TESTS, rrows):
        print(f"  {tag.upper()}: χ {r[1]:.3f}–{r[2]:.3f}，"
              f"d_d {r[3]:.3f}–{r[4]:.3f} z/D，"
              f"RMSE {r[5]*1e3:.2f}×10⁻³ MPa（占均值 {r[6]:.2f}%），"
              f"|Δq|max {r[7]:.4f} MPa（{r[8]:.2f}%）")


if __name__ == "__main__":
    main()
