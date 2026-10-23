"""
5_parameter_analysis/validate_zhang_phi_eta.py
Zhang (2020) 场地：接入 CPT 反演 φ′ 后的预测验证 + η 敏感性分析。

链条（本文方法 2026-10-23 起）
-----------------------------
    qc 剖面 --Kulhawy & Mayne(1990)--> φ′(z) --Prandtl 几何--> χ(z)
    --> a_eff = χ·D/2 --> Boussinesq 核加权平均 q_c,avg --> ×α=0.70 --> qp

版式（1×3 左中右）
-----------------
    (a) 输入与基线：qc 剖面 + 反演 φ′(z)（上轴）+ 实测 qp 点
        + η=1 的预测曲线（χ 由 φ′ 反演，实线；χ=1 常数基线，灰虚线对照）
    (b) η 敏感性曲线族：η = 0.5 / 1.0 / 1.5 / 2.0 / 3.0 的预测 qp(z) 与实测点
    (c) 误差随 η 的扫描：RMSE / 偏差（左轴 MPa）+ 判定系数 R²（右轴）

三条必须写进论文的假设（详见 methods/phi_cpt.py）
----------------------------------------------
1. q_t ≈ q_c（无孔压通道，砂土中修正量 < 5%）；
2. σ′ᵥ 按有效重度估算（本场地无水位资料）：主算 γ′=17 kN/m³，
   另以 γ′=9 kN/m³ 画包络带量化该假设的影响（(a) 中淡青带）；
3. φ′ 夹断于 [25°, 40°]（χ 几何定义域），夹断比例见控制台输出。

⚠ 样本独立性提醒
----------------
本数据集的 59 个 qp 实测点来自**同一根桩的连续贯入记录**，相邻间距约 0.2 m，
远小于核窗口总长（≈2·ξ_max·a_eff ≈ 1.3 m），窗口高度重叠。故 (c) 的指标是
"轨迹拟合优度"，不是 59 个独立试桩的统计；η 的最优值不宜单独作为标定结论。

输出
----
    图   2Output/04_标定与验证/Fig_Zhang_phi_eta.svg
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
from methods import phi_cpt as PH
from methods import plot_style as ps
from methods import proposed as P

OUT_DIR = os.path.join("2Output", "04_标定与验证")
OUT_FIG = os.path.join(OUT_DIR, "Fig_Zhang_phi_eta.svg")
OUT_CSV = paths.generated("validation", "Zhang_phi_eta_metrics.csv")

D = 0.4                      # 桩径（m），Zhang 数据集
ALPHA = P.ALPHA_NEN          # 0.70
GAMMA_PRIMARY = PH.GAMMA_EFF_DRY   # 17.0 kN/m³（主算：水位以上/干燥）
GAMMA_ALT = PH.GAMMA_EFF_SAT       # 9.0 kN/m³（对照：饱和砂有效重度）
SMOOTH_WIN = 0.30            # φ′ 深度窗平滑宽度（m）
ETA_SHOW = [0.5, 1.0, 1.5, 2.0, 3.0]
ETA_SCAN = np.linspace(0.4, 3.0, 27)
STEP = 0.05

FONT_CN = FontProperties(family="SimSun", size=10)


def metrics(yt, yp):
    """误差指标。R² 用 1−SS_res/SS_tot（以实测均值为基准），
    另附 corrcoef²（旧口径，仅作对照，系统偏差不进该值）。"""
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


def main():
    ps.set_style()
    os.makedirs(OUT_DIR, exist_ok=True)
    d = pd.read_excel(paths.data("2020_zhang", "data.xlsx"))
    zq, qc = d[["depth_m_1", "qc_Mpa"]].dropna().values.T
    zm, qm = d[["depth_m_2", "qp_Mpa"]].dropna().values.T

    # ---------------- φ′ 反演 ----------------
    z_phi, phi_raw, phi = PH.phi_from_cpt(
        zq, qc, smooth_window=SMOOTH_WIN, gamma_eff=GAMMA_PRIMARY)
    _, _, phi_alt = PH.phi_from_cpt(
        zq, qc, smooth_window=SMOOTH_WIN, gamma_eff=GAMMA_ALT)
    lo_clip, hi_clip = PH.phi_clip_report(phi_raw)
    chi_of_z, chi_info = PH.chi_interpolator(
        zq, qc, smooth_window=SMOOTH_WIN, gamma_eff=GAMMA_PRIMARY)

    fig, axs = ps.new_figure(13.5, 4.7, nrows=1, ncols=3)

    # ---------------- (a) 输入与基线（η=1） ----------------
    ax = axs[0]
    ax.plot(qc, zq, color=ps.PALETTE["grey"], lw=0.9, label=r"实测 $q_c$")
    zs, qp_phi = P.scan_qp(zq, qc, D, alpha=ALPHA, eta=1.0, step=STEP,
                           chi_of_z=chi_of_z)
    zs0, qp_c1 = P.scan_qp(zq, qc, D, alpha=ALPHA, eta=1.0, step=STEP,
                           chi=1.0)
    ax.plot(qp_phi, zs, color=ps.PALETTE["navy"], lw=1.8,
            label=r"预测（$\chi$ 反演）")
    ax.plot(qp_c1, zs0, "--", color=ps.PALETTE["grey"], lw=1.3,
            label=r"预测（$\chi=1$）")
    ax.plot(qm, zm, "o", mfc="none", mec=ps.PALETTE["red"], mew=1.4, ms=5.5,
            label=r"实测 $q_p$", zorder=5)
    ax.set_xlim(0, 9)
    ax.set_xlabel("锥尖阻力、桩端阻力  (MPa)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=10)
    ax.set_ylabel(r"深度  $z$  (m)", fontsize=12, fontname=ps.FONT_CN,
                  labelpad=10)
    ps.apply_base_style(ax, invert_y=True, add_tip_label=False)

    ax2 = ax.twiny()
    ax2.fill_betweenx(z_phi, phi_alt, phi, color=ps.PALETTE["teal"],
                      alpha=0.18, lw=0,
                      label=r"$\gamma'$ 影响范围")
    ax2.plot(phi, z_phi, "-", color=ps.PALETTE["teal"], lw=1.6,
             label=r"反演 $\varphi'$")
    ax2.set_xlim(20, 45)
    ax2.set_xlabel(r"反演内摩擦角  $\varphi'$  (°)", fontsize=12,
                   fontname=ps.FONT_CN, labelpad=10,
                   color=ps.PALETTE["teal"])
    ax2.tick_params(axis="x", colors=ps.PALETTE["teal"], labelsize=12,
                    direction="out", width=1.5, length=6)
    for s in ax2.spines.values():
        s.set_linewidth(1.5)
    for lbl in ax2.get_xticklabels():
        lbl.set_fontname(ps.FONT_EN)

    h = ax.get_legend_handles_labels()
    h2 = ax2.get_legend_handles_labels()
    leg = ax.legend(h[0] + h2[0], h[1] + h2[1], loc="lower right",
                    frameon=True, prop=FONT_CN, fontsize=9.5)
    leg.get_frame().set_linewidth(1.0)
    ps.label_panel(ax, "(a)")

    # ---------------- (b) η 敏感性曲线族 ----------------
    ax = axs[1]
    for i, k in enumerate(ETA_SHOW):
        zk, qp_k = P.scan_qp(zq, qc, D, alpha=ALPHA, eta=k, step=STEP,
                             chi_of_z=chi_of_z)
        ax.plot(qp_k, zk, "-", color=ps.COLOR_CYCLE[i % len(ps.COLOR_CYCLE)],
                lw=1.6, label=r"$\eta=%.1f$" % k)
    ax.plot(qm, zm, "o", mfc="none", mec=ps.PALETTE["red"], mew=1.4, ms=5.5,
            label=r"实测 $q_p$", zorder=5)
    ax.set_xlim(0, 9)
    ax.set_xlabel("桩端阻力  (MPa)", fontsize=12, fontname=ps.FONT_CN,
                  labelpad=10)
    ax.set_ylabel(r"深度  $z$  (m)", fontsize=12, fontname=ps.FONT_CN,
                  labelpad=10)
    ps.apply_base_style(ax, invert_y=True, add_tip_label=False)
    leg = ax.legend(loc="lower right", frameon=True, prop=FONT_CN,
                    fontsize=9.5)
    leg.get_frame().set_linewidth(1.0)
    ps.label_panel(ax, "(b)")

    # ---------------- (c) 误差随 η 扫描 ----------------
    rows = []
    rmse_phi, rmse_c1, r2_phi, bias_phi = [], [], [], []
    for k in ETA_SCAN:
        mp = metrics(qm, P.predict_qp_profile(zq, qc, zm, D, alpha=ALPHA,
                                              eta=k, chi_of_z=chi_of_z))
        mc = metrics(qm, P.predict_qp_profile(zq, qc, zm, D, alpha=ALPHA,
                                              eta=k, chi=1.0))
        rmse_phi.append(mp["RMSE"]); rmse_c1.append(mc["RMSE"])
        r2_phi.append(mp["R2"]); bias_phi.append(mp["bias"])
        rows.append({"eta": k, "chi_mode": "phi_inverted", **mp})
        rows.append({"eta": k, "chi_mode": "const_1.0", **mc})
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    ax = axs[2]
    ax.plot(ETA_SCAN, rmse_phi, "-o", color=ps.PALETTE["navy"], ms=3.5,
            lw=1.6, label=r"均方根误差（$\chi$ 反演）")
    ax.plot(ETA_SCAN, rmse_c1, "--", color=ps.PALETTE["grey"], lw=1.3,
            label=r"均方根误差（$\chi=1$）")
    ax.plot(ETA_SCAN, bias_phi, ":^", color=ps.PALETTE["amber"], ms=3.5,
            lw=1.2, label="偏差")
    ax.axhline(0.0, color="black", lw=0.8, ls="-", alpha=0.35, zorder=0)
    ax.set_xlabel(r"上下尺度比  $\eta$", fontsize=12, fontname=ps.FONT_CN,
                  labelpad=10)
    ax.set_ylabel("均方根误差、偏差  (MPa)", fontsize=12,
                  fontname=ps.FONT_CN, labelpad=10)
    ps.apply_base_style(ax, invert_y=False, add_tip_label=False)

    ax2 = ax.twinx()
    ax2.plot(ETA_SCAN, r2_phi, "-s", color=ps.PALETTE["teal"], ms=3.5,
             lw=1.5, label="判定系数")
    ax2.set_ylabel("判定系数", fontsize=12, fontname=ps.FONT_CN, labelpad=10,
                   color=ps.PALETTE["teal"])
    ax2.tick_params(axis="y", colors=ps.PALETTE["teal"], labelsize=12,
                    direction="out", width=1.5, length=6)
    ax2.set_ylim(0.0, 1.0)
    for s in ax2.spines.values():
        s.set_linewidth(1.5)
    for lbl in ax2.get_yticklabels():
        lbl.set_fontname(ps.FONT_EN)

    h = ax.get_legend_handles_labels()
    h2 = ax2.get_legend_handles_labels()
    leg = ax.legend(h[0] + h2[0], h[1] + h2[1], loc="center left",
                    frameon=True, prop=FONT_CN, fontsize=9.5)
    leg.get_frame().set_linewidth(1.0)
    ps.label_panel(ax, "(c)")

    fig.tight_layout()
    ps.save(fig, OUT_FIG, bbox=None)
    plt.close(fig)

    # ---------------- 控制台摘要 ----------------
    base_phi = metrics(qm, P.predict_qp_profile(zq, qc, zm, D, alpha=ALPHA,
                                                eta=1.0, chi_of_z=chi_of_z))
    base_c1 = metrics(qm, P.predict_qp_profile(zq, qc, zm, D, alpha=ALPHA,
                                               eta=1.0, chi=1.0))
    best_k = float(ETA_SCAN[int(np.nanargmin(rmse_phi))])
    print(f"[Zhang] qc 剖面 {zq.size} 点（{zq.min():.2f}–{zq.max():.2f} m）"
          f" | 实测 qp {zm.size} 点")
    print(f"  φ′ 反演（γ′={GAMMA_PRIMARY}）：{phi.min():.1f}–{phi.max():.1f}°"
          f"，均值 {phi.mean():.1f}°")
    print(f"  φ′ 反演（γ′={GAMMA_ALT}）  ：{phi_alt.min():.1f}–"
          f"{phi_alt.max():.1f}°，均值 {phi_alt.mean():.1f}°")
    print(f"  夹断比例：低于 {PH.PHI_CLIP[0]}° {lo_clip*100:.1f}%，"
          f"高于 {PH.PHI_CLIP[1]}° {hi_clip*100:.1f}%")
    print(f"  χ 区间：{chi_info['chi'].min():.2f}–{chi_info['chi'].max():.2f}")
    print(f"  η=1  χ(φ′) : RMSE={base_phi['RMSE']:.3f}  "
          f"bias={base_phi['bias']:+.3f}  R2={base_phi['R2']:.3f}"
          f"  (corr²={base_phi['R2_corr']:.3f})  n={base_phi['n']}")
    print(f"  η=1  χ=1   : RMSE={base_c1['RMSE']:.3f}  "
          f"bias={base_c1['bias']:+.3f}  R2={base_c1['R2']:.3f}"
          f"  (corr²={base_c1['R2_corr']:.3f})")
    print(f"  RMSE 最小处 η = {best_k:.2f}（RMSE {min(rmse_phi):.3f}）"
          f"  ⚠ 见 docstring 样本独立性提醒")
    print(f"  保存 → {OUT_FIG}\n  保存 → {OUT_CSV}")


if __name__ == "__main__":
    main()
