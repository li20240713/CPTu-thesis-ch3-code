"""
3_apply/sand_zhang2020_cpt_pile.py
Zhang (2020) 砂土场地：接入 CPT 反演 φ′ 后的预测验证 + η 敏感性分析（两张图）。

链条（本文方法 2026-10-23 起）
-----------------------------
    qc 剖面 --Kulhawy & Mayne(1990)--> φ′(z) --Prandtl 几何--> χ(z)
    --> a_eff = χ·D/2 --> Boussinesq 核加权平均 q_c,avg --> ×α=0.70 --> qp

图 1  Fig_sand_zhang2020_cpt_pile_phi_inversion.svg（φ′ 反演与基线预测，1×2）
    (a) 实测 qc 剖面（下轴）+ 反演 φ′(z)（上轴）
    (b) η=1、χ 由反演 φ′ 的预测曲线 + 实测 qp 点

图 2  Fig_sand_zhang2020_cpt_pile_eta_sensitivity.svg（η 敏感性，1×2）
    (a) η=1 预测线 + η∈[0.5, 2] 预测包络条带 + 实测 qp 点
    (b) η = 0.5 / 1.0 / 2.0 三档的均方根误差（左轴，柱）与
        判定系数（右轴，柱），不画偏差

三条必须写进论文的假设（详见 methods/prop_phi_cpt.py）
----------------------------------------------
1. q_t ≈ q_c（无孔压通道，砂土中修正量 < 5%）；
2. σ′ᵥ 按有效重度估算（本场地无水位资料）：主算 γ′=17 kN/m³；
3. φ′ 夹断于 [25°, 40°]（χ 几何定义域），夹断比例见控制台输出。

⚠ 样本独立性提醒
----------------
本数据集的 59 个 qp 实测点来自**同一根桩的连续贯入记录**，相邻间距约 0.2 m，
远小于核窗口总长（≈2·ξ_max·a_eff ≈ 1.3 m），窗口高度重叠。故 (b) 的指标是
"轨迹拟合优度"，不是 59 个独立试桩的统计；η 的最优值不宜单独作为标定结论
（实测结果：RMSE 随 η 单调下降，本场地无法内部标定 η；即 η 在此不可辨识，
默认取 1.0，依据是线性保持性，见 methods/prop_kernel.py 与
5_parameter_analysis/clay_randolph2004_cpt_linearity.py）。

输出
----
    图   2Output/05_工程应用/Fig_sand_zhang2020_cpt_pile_phi_inversion.svg
         2Output/05_工程应用/Fig_sand_zhang2020_cpt_pile_eta_sensitivity.svg
    数据 0Data/generated/validation/Zhang_phi_eta_metrics.csv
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

OUT_DIR = paths.output("05_工程应用")
OUT_FIG1 = os.path.join(OUT_DIR, "Fig_sand_zhang2020_cpt_pile_phi_inversion.svg")
OUT_FIG2 = os.path.join(OUT_DIR, "Fig_sand_zhang2020_cpt_pile_eta_sensitivity.svg")
OUT_CSV = paths.generated("validation", "Zhang_phi_eta_metrics.csv")

D = 0.4                      # 桩径（m），Zhang 数据集
ALPHA = P.ALPHA_NEN          # 0.70
GAMMA_PRIMARY = PH.GAMMA_EFF_DRY   # 17.0 kN/m³（主算：水位以上/干燥）
SMOOTH_WIN = 0.30            # φ′ 深度窗平滑宽度（m）
ETA_1 = 1.0                  # 基线上/下尺度比
ETA_BAND = (0.5, 2.0)        # 图2(a) 包络条带的 η 范围
ETA_BARS = [0.5, 1.0, 2.0]   # 图2(b) 柱状图的 η 档位
ETA_SCAN = np.linspace(0.4, 3.0, 27)   # CSV 记录用的连续扫描
STEP = 0.05

FONT_CN = FontProperties(family="SimSun", size=12, math_fontfamily="stix")


def metrics(yt, yp):
    """误差指标。R² 用 1−SS_res/SS_tot（以实测均值为基准）。"""
    yt = np.asarray(yt, dtype=float)
    yp = np.asarray(yp, dtype=float)
    m = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[m], yp[m]
    n = int(yt.size)
    if n < 3:
        return dict(RMSE=np.nan, bias=np.nan, R2=np.nan,
                    R2_corr=np.nan, MAPE=np.nan, n=n)
    err = yp - yt
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - float(np.mean(yt))) ** 2))
    return dict(
        RMSE=float(np.sqrt(np.mean(err ** 2))),
        bias=float(np.mean(err)),
        R2=1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan,
        R2_corr=float(np.corrcoef(yp, yt)[0, 1] ** 2),
        MAPE=float(np.mean(np.abs(err / yt)) * 100.0),
        n=n,
    )


def style_profile_axes(ax):
    ax.set_ylabel(r"深度  $z$  ($\mathrm{m}$)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=10)
    ps.apply_base_style(ax, invert_y=True, add_tip_label=False)


def fig1_phi_inversion(zq, qc, zm, qm, z_phi, phi, chi_of_z):
    """图 1：(a) qc + 反演 φ′；(b) η=1 预测 vs 实测。"""
    fig, axs = ps.new_figure(10.0, 5.0, nrows=1, ncols=2)

    # ---------------- (a) 实测 qc + 反演 φ′（双 x 轴） ----------------
    ax = axs[0]
    ax.plot(qc, zq, color="#0288D1", lw=1.5, label=r"实测 $q_c$")
    ax.set_xlim(0, 10)
    ax.set_xlabel(r"锥尖阻力  $q_c$  ($\mathrm{MPa}$)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=10)
    style_profile_axes(ax)
    # 深度范围固定 0–14 m，0 在顶部（用户确认：保持深度轴反向）
    ax.set_ylim(14, 0)

    ax2 = ax.twiny()
    ax2.plot(phi, z_phi, "--", color=ps.PALETTE["teal"], lw=1.5,
             label=r"反演 $\varphi'$")
    ax2.set_xlim(20, 45)
    ax2.set_xlabel(r"反演内摩擦角  $\varphi'$  ($^{\circ}$)", fontsize=12,
                   fontname=ps.FONT_CN, labelpad=10)
    ax2.tick_params(axis="x", labelsize=12,
                    direction="out", width=1.5, length=6)
    for s in ax2.spines.values():
        s.set_linewidth(1.5)
    for lbl in ax2.get_xticklabels():
        lbl.set_fontname(ps.FONT_EN)

    h = ax.get_legend_handles_labels()
    h2 = ax2.get_legend_handles_labels()
    leg = ax.legend(h[0] + h2[0], h[1] + h2[1], loc="lower right",
                    frameon=True, prop=FONT_CN)
    leg.get_frame().set_linewidth(1.0)
    ps.label_panel(ax, "(a)")

    # ---------------- (b) η=1 预测（χ 由 φ′ 反演）vs 实测 ----------------
    ax = axs[1]
    zs, qp1 = P.scan_qp(zq, qc, D, alpha=ALPHA, eta=ETA_1, step=STEP,
                        chi_of_z=chi_of_z)
    ax.plot(qp1, zs, color=ps.PALETTE["navy"], lw=1.8,
            label=r"预测 $q_p$（$\eta=1$）")
    ax.plot(qm, zm, "o", mfc="none", mec=ps.PALETTE["red"], mew=1.4, ms=5.5,
            label=r"实测 $q_p$", zorder=5)
    ax.set_xlim(0, 5.5)
    ax.set_xlabel(r"桩端阻力  $q_p$  ($\mathrm{MPa}$)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=10)
    style_profile_axes(ax)
    leg = ax.legend(loc="lower right", frameon=True, prop=FONT_CN)
    leg.get_frame().set_linewidth(1.0)
    ps.label_panel(ax, "(b)")

    fig.tight_layout()
    ps.save(fig, OUT_FIG1, bbox=None)
    plt.close(fig)


def fig2_eta_sensitivity(zq, qc, zm, qm, chi_of_z):
    """图 2：(a) η 包络条带；(b) 三档 η 的 RMSE 与 R² 柱状。"""
    fig, axs = ps.new_figure(11.0, 4.7, nrows=1, ncols=2)

    # ---------------- (a) η=1 线 + η∈[0.5,2] 包络条带 ----------------
    ax = axs[0]
    curves = {}
    for k in (ETA_1,) + tuple(ETA_BAND):
        zk, qp_k = P.scan_qp(zq, qc, D, alpha=ALPHA, eta=k, step=STEP,
                             chi_of_z=chi_of_z)
        curves[k] = (zk, qp_k)
    z1, qp1 = curves[ETA_1]
    lo_e, hi_e = ETA_BAND
    # 各 η 的扫描网格不同（上侧窗口范围随 η 变化），统一插值到 η=1 的网格；
    # 超出各自有效范围（含 coverage 过滤的 nan 段）的部分置 nan 留空。
    zk5, qp5 = curves[lo_e]
    zk2, qp2 = curves[hi_e]
    m5, m2 = np.isfinite(qp5), np.isfinite(qp2)
    band_lo = np.interp(z1, zk5[m5], qp5[m5])
    band_hi = np.interp(z1, zk2[m2], qp2[m2])
    valid = ((z1 >= zk5[m5].min()) & (z1 <= zk5[m5].max())
             & (z1 >= zk2[m2].min()) & (z1 <= zk2[m2].max()))
    band_lo = np.where(valid, band_lo, np.nan)
    band_hi = np.where(valid, band_hi, np.nan)
    band_lo, band_hi = np.fmin(band_lo, band_hi), np.fmax(band_lo, band_hi)
    z_band = z1

    ax.fill_betweenx(z_band, band_lo, band_hi,
                     color=ps.PALETTE["teal"], alpha=0.25, lw=0,
                     label=r"预测范围（$\eta=%.1f\sim%.1f$）" % ETA_BAND)
    ax.plot(qp1, z1, color=ps.PALETTE["navy"], lw=1.8,
            label=r"预测 $q_p$（$\eta=1$）")
    ax.plot(qm, zm, "o", mfc="none", mec=ps.PALETTE["red"], mew=1.4, ms=5.5,
            label=r"实测 $q_p$", zorder=5)
    ax.set_xlim(0, 5.5)
    ax.set_xlabel(r"桩端阻力  $q_p$  ($\mathrm{MPa}$)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=10)
    style_profile_axes(ax)
    # 与图 1(a) 一致：深度 0–14 m、0 在顶部
    ax.set_ylim(14, 0)
    leg = ax.legend(loc="lower right", frameon=True, prop=FONT_CN)
    leg.get_frame().set_linewidth(1.0)
    ps.label_panel(ax, "(a)")

    # ---------------- (b) 三档 η 的 RMSE / R² 分组柱状 ----------------
    rows, rmse_b, r2_b = [], [], []
    for k in ETA_SCAN:
        mp = metrics(qm, P.predict_qp_profile(zq, qc, zm, D, alpha=ALPHA,
                                              eta=k, chi_of_z=chi_of_z))
        rows.append({"eta": k, "chi_mode": "phi_inverted", **mp})
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    for k in ETA_BARS:
        i = int(np.argmin(np.abs(ETA_SCAN - k)))
        rmse_b.append(rows[i]["RMSE"])
        r2_b.append(rows[i]["R2"])

    ax = axs[1]
    x = np.arange(len(ETA_BARS), dtype=float)
    w = 0.32
    b1 = ax.bar(x - w / 2, rmse_b, w, color=ps.PALETTE["navy"],
                label=r"均方根误差  ($\mathrm{MPa}$)")
    ax.set_ylim(0, 1.4)
    ax.set_xlabel(r"上下尺度比  $\eta$", fontsize=12, fontname=ps.FONT_CN,
                  labelpad=10)
    ax.set_ylabel(r"均方根误差  ($\mathrm{MPa}$)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=10)
    ps.apply_base_style(ax, invert_y=False, add_tip_label=False)
    ax.set_xticks(x, [f"{k:g}" for k in ETA_BARS])
    ax.bar_label(b1, fmt="%.2f", padding=2, fontsize=10,
                 fontname=ps.FONT_EN)

    ax2 = ax.twinx()
    b2 = ax2.bar(x + w / 2, r2_b, w, color=ps.PALETTE["teal"],
                 label="判定系数")
    ax2.set_ylim(0, 1.0)
    ax2.set_ylabel("判定系数", fontsize=12, fontname=ps.FONT_CN,
                   labelpad=10, color=ps.PALETTE["teal"])
    ax2.tick_params(axis="y", colors=ps.PALETTE["teal"], labelsize=12,
                    direction="out", width=1.5, length=6)
    for s in ax2.spines.values():
        s.set_linewidth(1.5)
    for lbl in ax2.get_yticklabels():
        lbl.set_fontname(ps.FONT_EN)
    ax2.bar_label(b2, fmt="%.2f", padding=2, fontsize=10,
                  fontname=ps.FONT_EN, color=ps.PALETTE["teal"])

    h = ax.get_legend_handles_labels()
    h2 = ax2.get_legend_handles_labels()
    leg = ax.legend(h[0] + h2[0], h[1] + h2[1], loc="upper right",
                    frameon=True, prop=FONT_CN)
    leg.get_frame().set_linewidth(1.0)
    ps.label_panel(ax, "(b)")

    fig.tight_layout()
    ps.save(fig, OUT_FIG2, bbox=None)
    plt.close(fig)


def main():
    ps.set_style()
    os.makedirs(OUT_DIR, exist_ok=True)
    d = pd.read_excel(paths.data("2020_zhang", "data.xlsx"))
    zq, qc = d[["depth_m_1", "qc_Mpa"]].dropna().values.T
    zm, qm = d[["depth_m_2", "qp_Mpa"]].dropna().values.T

    # ---------------- φ′ 反演 ----------------
    z_phi, phi_raw, phi = PH.phi_from_cpt(
        zq, qc, smooth_window=SMOOTH_WIN, gamma_eff=GAMMA_PRIMARY)
    lo_clip, hi_clip = PH.phi_clip_report(phi_raw)
    chi_of_z, chi_info = PH.chi_interpolator(
        zq, qc, smooth_window=SMOOTH_WIN, gamma_eff=GAMMA_PRIMARY)

    fig1_phi_inversion(zq, qc, zm, qm, z_phi, phi, chi_of_z)
    fig2_eta_sensitivity(zq, qc, zm, qm, chi_of_z)

    # ---------------- 控制台摘要 ----------------
    base = metrics(qm, P.predict_qp_profile(zq, qc, zm, D, alpha=ALPHA,
                                            eta=ETA_1, chi_of_z=chi_of_z))
    print(f"[Zhang] qc 剖面 {zq.size} 点（{zq.min():.2f}–{zq.max():.2f} m）"
          f" | 实测 qp {zm.size} 点")
    print(f"  φ′ 反演（γ′={GAMMA_PRIMARY}）：{phi.min():.1f}–{phi.max():.1f}°"
          f"，均值 {phi.mean():.1f}°")
    print(f"  夹断比例：低于 {PH.PHI_CLIP[0]}° {lo_clip*100:.1f}%，"
          f"高于 {PH.PHI_CLIP[1]}° {hi_clip*100:.1f}%")
    print(f"  χ 区间：{chi_info['chi'].min():.2f}–{chi_info['chi'].max():.2f}")
    print(f"  η=1 基线：RMSE={base['RMSE']:.3f}  bias={base['bias']:+.3f}"
          f"  R2={base['R2']:.3f}  n={base['n']}")
    for k in ETA_BARS:
        mp = metrics(qm, P.predict_qp_profile(zq, qc, zm, D, alpha=ALPHA,
                                              eta=k, chi_of_z=chi_of_z))
        print(f"  η={k:g}    ：RMSE={mp['RMSE']:.3f}  R2={mp['R2']:.3f}")
    print(f"  ⚠ 59 点为同一根桩连续贯入记录（非独立样本），见 docstring")
    print(f"  保存 → {OUT_FIG1}\n  保存 → {OUT_FIG2}\n  保存 → {OUT_CSV}")


if __name__ == "__main__":
    main()
