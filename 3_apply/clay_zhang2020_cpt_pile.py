"""
3_apply/clay_zhang2020_cpt_pile.py — Zhang (2020) 东营粉土/粉质黏土场地：黏土口径逐桩验证。

场地与土性更正（2026-11-12）
----------------------------
    原始文献：Zhang M., Liu X., Wang Y., Bai X., Sang S. (2020). Field test on
    influencing mechanism of silty soil and silty clay on tip resistance of
    static pressure pile. 吉林大学学报(地球科学版) 50(6): 1804–1813.
    场地：中国山东东营，**粉土与粉质黏土互层**（CEM-CPT-PILE 2024 稿 §5.3：
    "Closed-ended piles in silt and clay layers at Dongying, China"）。
    ⇒ 本脚本自 2026-11-12 起由砂土组移出、改用**黏土口径**（Mo & Yu 2017 球形孔
      + α_LCPC(D)），不再用 Yang (2006) 砂土窗口与 α = 0.70。

数据
----
    0Data/2020_zhang/data.xlsx（同源于 CPT_PILE_Zhang2020/Zhang2020_Fig.mat）
      qc          224 点，z 0.05–12.98 m（锥 B = 35.6 mm），MPa
      P1/P2/P3    三组逐桩贯入记录（PRAW 为 kN，P 已折算为 MPa）：
                    P1 86 点 0.168–12.040 m
                    P2 141 点 0.196–9.996 m
                    P3 172 点 0.196–12.012 m
      原表另有一条 59 点合成 qp 列，本脚本**不再使用**（逐桩统计用 P1–P3）。

口径
----
    黏土窗口：Mo & Yu (2017) 球形孔 + CASM 弹性式 ⇒ H_u = H_d = 2.68·D，
              与深度/应力/q_c 无关（G₀ ∝ p′₀ 使 p′₀ 约去）。
    α：α_LCPC(D) = 1 − 0.5·log10(D/36 mm)，D = 0.40 m ⇒ α = 0.4771。
    q_p = α · q_c,avg（窗口内 Boussinesq 加权平均）。

⚠ 三条必须写进 3.4 的限制
--------------------------
1. **土性归类**：原文为粉土/粉质黏土互层，按黏土口径处理是归类假设。
   若改按砂性处理需另一套窗口，本文不用，须在图注交代。
2. **共用同一条 qc**：数据未给各桩位 CPT，三组记录共用一条 qc 剖面，逐桩差异
   只来自实测侧（预测曲线三组完全重合），不能据此宣称"逐桩独立验证"。
3. **样本相关性**：实测为贯入过程的连续记录，相邻间距 0.1–0.2 m，远小于窗口总长
   2.14 m（5.36D），窗口高度重叠；指标是"轨迹拟合优度"，不是独立试桩统计。

图
----
    Fig_clay_zhang2020_cpt_pile.svg（1×2，10×5）
      (a) 实测 qc 剖面 + 黏土窗口示意（P2 桩端，上下各 2.68D 灰色带）
      (b) 本文黏土口径 qp 曲线（三组共用，一条）+ 三组实测（○ □ △）

数据
----
    0Data/generated/validation/Zhang2020_clay_metrics.csv   逐桩 + 合并指标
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
from methods import prop_kernel as P
from methods import prop_window as W

OUT_FIG = paths.output("05_工程应用", "Fig_clay_zhang2020_cpt_pile.svg")
OUT_CSV = paths.generated("validation", "Zhang2020_clay_metrics.csv")

D = 0.40                     # 桩径（m），闭口静压桩
STEP = 0.05

FONT_CN = FontProperties(family="SimSun", size=12, math_fontfamily="stix")

# 图面配色（沿用原脚本口径）
C_QC = "#2878B5"      # 实测 qc
C_QP = "#174A7E"      # 预测 qp
C_OBS = "#2693A5"     # 实测 qp
MARKERS = {"P1": "o", "P2": "s", "P3": "^"}   # 逐桩标记：同色不同形状


def metrics(yt, yp):
    """误差指标。R² 用 1−SS_res/SS_tot（以实测均值为基准）。"""
    yt = np.asarray(yt, dtype=float)
    yp = np.asarray(yp, dtype=float)
    m = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[m], yp[m]
    n = int(yt.size)
    if n < 3:
        return dict(n=n, RMSE=np.nan, bias=np.nan, MAPE=np.nan, R2=np.nan)
    err = yp - yt
    ss_tot = float(np.sum((yt - float(np.mean(yt))) ** 2))
    return dict(
        n=n,
        RMSE=float(np.sqrt(np.mean(err ** 2))),
        bias=float(np.mean(err / yt) * 100.0),
        MAPE=float(np.mean(np.abs(err / yt)) * 100.0),
        R2=1.0 - float(np.sum(err ** 2)) / ss_tot if ss_tot > 0 else np.nan,
    )


def load_piles():
    """读 qc 剖面与三组逐桩贯入记录，返回 (zq, qc, {"P1": (z, q), ...})。"""
    d = pd.read_excel(paths.data("2020_zhang", "data.xlsx"))
    zq, qc = d[["depth_m_1", "qc_Mpa"]].dropna().values.T
    piles = {}
    for g in (1, 2, 3):
        z, q = d[[f"DEPTH{g}", f"P{g}"]].dropna().values.T
        piles[f"P{g}"] = (np.asarray(z, float), np.asarray(q, float))
    return np.asarray(zq, float), np.asarray(qc, float), piles


def style_profile_axes(ax):
    ax.set_ylabel(r"深度  $z$  ($\mathrm{m}$)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=10)
    ps.apply_base_style(ax, invert_y=True, add_tip_label=False)
    ax.set_ylim(13, 0)   # qc/qp 数据止于 ~13 m，避免曲线端点竖线


def plot_fig(zq, qc, piles, zs, qp):
    fig, axs = ps.new_figure(10.0, 5.0, nrows=1, ncols=2)

    # ---------------- (a) qc 剖面 + 黏土窗口示意 ----------------
    ax = axs[0]
    ax.plot(qc, zq, "-", color=C_QC, lw=1.5, label=r"实测 $q_c$")
    ax.set_xlim(0, 8)
    ax.set_xlabel(r"锥尖阻力  $q_c$  ($\mathrm{MPa}$)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=10)
    style_profile_axes(ax)

    # 窗口带：以 P2 桩端为例（上下各 2.68D，黏土口径为常数）
    z_tip = float(piles["P2"][0].max())
    h_up, h_dn = W.window_fn("clay", zq, qc, D, W.sigma_v_default)(z_tip)
    ax.axhspan(z_tip - h_up, z_tip + h_dn, color="0.80", alpha=0.55,
               lw=0, zorder=0)
    for zz in (z_tip - h_up, z_tip, z_tip + h_dn):
        ax.axhline(zz, color="0.35", lw=0.9,
                   ls="-" if zz == z_tip else "--", zorder=1)
    ax.text(0.97, 0.62, r"$H_u=H_d=2.68D$", transform=ax.transAxes,
            ha="right", va="center", fontproperties=FONT_CN, fontsize=11,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="none",
                      alpha=0.85), zorder=6)
    leg = ax.legend(loc="lower right", frameon=True, prop=FONT_CN)
    leg.get_frame().set_linewidth(1.0)
    ps.label_panel(ax, "(a)")

    # ---------------- (b) 预测曲线 + 逐桩实测 ----------------
    ax = axs[1]
    ax.plot(qp, zs, "-", color=C_QP, lw=1.8,
            label=r"预测 $q_p$（黏土窗口）")
    for tag in ("P1", "P2", "P3"):
        z, q = piles[tag]
        ax.plot(q, z, MARKERS[tag], mfc="none", mec=C_OBS, mew=1.3, ms=5.0,
                label=rf"实测 $\mathrm{{{tag}}}$", zorder=5)
    ax.set_xlim(0, 6)
    ax.set_xlabel(r"桩端阻力  $q_p$  ($\mathrm{MPa}$)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=10)
    style_profile_axes(ax)
    leg = ax.legend(loc="lower right", frameon=True,
                    prop=FontProperties(family="SimSun", size=10,
                                        math_fontfamily="stix"))
    leg.get_frame().set_linewidth(1.0)
    ps.label_panel(ax, "(b)")

    fig.tight_layout()
    ps.save(fig, OUT_FIG, bbox=None)
    if os.environ.get("PREVIEW") == "1":
        png = os.path.join(paths.BASE_DIR, ".workbuddy", "tmp_preview",
                           "clay_zhang2020_cpt_pile.png")
        os.makedirs(os.path.dirname(png), exist_ok=True)
        fig.savefig(png, dpi=130, bbox_inches="tight")
        print("目检 PNG:", png)
    plt.close(fig)


def main():
    ps.set_style()
    os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)
    zq, qc, piles = load_piles()
    zs, qp = W.proposed_curves(zq, qc, D, "clay", W.sigma_v_default, step=STEP)
    plot_fig(zq, qc, piles, zs, qp)

    alpha = P.alpha_for("clay", D)
    rows, all_obs, all_pred = [], [], []
    for tag in ("P1", "P2", "P3"):
        z, q = piles[tag]
        yp = np.array([np.interp(zt, zs, qp, left=np.nan, right=np.nan)
                       if zt <= zs.max() else np.nan for zt in z])
        rows.append(dict(pile=tag, **metrics(q, yp)))
        ok = np.isfinite(yp)
        all_obs.append(q[ok])
        all_pred.append(yp[ok])
    rows.append(dict(pile="all", **metrics(np.concatenate(all_obs),
                                           np.concatenate(all_pred))))
    tab = pd.DataFrame(rows)[["pile", "n", "RMSE", "bias", "MAPE", "R2"]]
    tab.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print(f"[Zhang2020] 黏土口径：D={D} m，α={alpha:.4f}，"
          f"窗口 H_u=H_d=2.68D={2.68 * D:.2f} m")
    print(f"  qc 剖面 {zq.size} 点（{zq.min():.2f}–{zq.max():.2f} m）")
    for _, r in tab.iterrows():
        print(f"  {r['pile']:<4s} n={int(r['n']):3d}  RMSE={r['RMSE']:.3f}"
              f"  bias={r['bias']:+6.1f}%  MAPE={r['MAPE']:5.1f}%"
              f"  R2={r['R2']:+.3f}")
    print("  ⚠ 三组共用同一条 qc；连续贯入记录，样本不独立（见 docstring）")
    print(f"  保存 → {OUT_FIG}\n  保存 → {OUT_CSV}")


if __name__ == "__main__":
    main()
