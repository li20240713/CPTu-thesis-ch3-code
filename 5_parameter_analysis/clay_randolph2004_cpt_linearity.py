"""
5_parameter_analysis/clay_randolph2004_cpt_linearity.py — 核的**线性保持性**检验（均匀 NC 高岭土剖面）。

为什么能做这个检验
------------------
Randolph & Hope (2004) 的离心机 CPTu 在**均匀正常固结高岭土**中，真值剖面是
一根笔直的斜坡（稳态梯度 16.7 kPa/m，由 N_kt=14 × s_u/σ'_v=0.185 × γ'=6.5
独立给出）。把卷积写成矩展开：

    K[q](z) = q(z) + μ₁·q'(z) + ½·μ₂·q''(z) + …

线性剖面上 q'' ≡ 0，高阶项全消失 → 核的行为**只剩 μ₁ 一项**，而 μ₁ 就是窗口
加权质心相对桩端的偏移（μ₁ = 0 ⇔ η = 1，上下对称）。所以在直线剖面上，
"核(实测) 与实测差多少"直接、干净地测出 μ₁，也只测 μ₁。

两个关键口径（务必在论文中声明）
--------------------------------
1. **不需要真值的绝对值**：比较的是"加核前后值挪了多少"，与 N_kt、γ′ 的
   ±10% 不确定无关。
2. **浅部 0–6 m 必须排除**：该段是贯入率效应/浅部破坏机理的启动段（原文：锥需
   5 倍直径贯入才达稳态梯度）。其符号与空间平均相反（实测偏低 30–57%，而半空间
   核正演偏高 ~50%），混入会污染结论。检验区间固定 **z ∈ [6, 14] m**
   （对 η ≤ 3 窗口均完整，各 η 起点一致，可比）。

能得出什么 / 不能得出什么
-------------------------
能：①核实现与矩理论一致（数据点落在理论直线上）；②η = 1 是均匀剖面上无偏的
    充要条件；③偏差的通用估计 δ ≈ 0.2603·(1−η)·(dq/dz)·D/q。
不能：**不验证核的形状（3/2 指数）与尺度（χ）**——直线上任何对称核结果相同，
    且二阶矩项在剖面上仅 ~0.2%。形状与尺度须由互层场地（Kim2016 / Amaliahaven）检验。

输出
----
    图   2Output/04_标定与验证/Fig_clay_randolph2004_cpt_linearity.svg（1×2，10×5）
          (a) 实测剖面与 η=1/2/3 的卷积结果（**全深度**；浅部为率效应启动段，
              卷积曲线与实测的分歧属预期，不作判据）
          (b) 相对偏差 δ(η)：一阶矩理论直线 + 实测数据点
              （定量判据只取稳态段 6–14 m，见下）
    数据 0Data/generated/validation/randolph2004_linearity_metrics.csv
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paths
from methods import plot_style as ps
from methods import prop_kernel as P

BASE = paths.data("Randolph2004")
OUT_FIG = paths.output("04_标定与验证", "Fig_clay_randolph2004_cpt_linearity.svg")
OUT_CSV = paths.generated("validation", "randolph2004_linearity_metrics.csv")

D_CONE = 1.0           # 锥原型直径（m）= 10 mm 模型锥 × 100 g（原文核正）
STEP = 0.05
Z_LO, Z_HI = 6.0, 14.0          # 检验区间（m）：稳态段，η ≤ 3 窗口均完整
ETAS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
ETAS_CURVE = (1.0, 2.0, 3.0)    # (a) 中画剖面的三档
COL_CURVE = {1.0: "#303F9F", 2.0: "#FF6F00", 3.0: "#C62828"}

LEGEND_CN = FontProperties(family="SimSun", size=10, math_fontfamily="stix")
FONT_LBL = FontProperties(family="SimSun", size=12, math_fontfamily="stix")
FONT_TXT = FontProperties(family="SimSun", size=10, math_fontfamily="stix")


def load_qnet():
    df = pd.read_csv(os.path.join(BASE, "randolph2004_qnet.csv"))
    z = df.iloc[:, 0].to_numpy(float)
    q = df.iloc[:, 1].to_numpy(float)
    m = np.isfinite(z) & np.isfinite(q)
    z, q = z[m], q[m]
    order = np.argsort(z)
    return z[order], q[order]


def metrics(z, q):
    """逐 η 计算：一阶矩 μ₁、理论偏差、实测偏差、RMSE。"""
    seg = (z >= Z_LO) & (z <= Z_HI)
    a = float(np.polyfit(z[seg], q[seg], 1)[0])      # 深部线性斜率 (kPa/m)
    qbar = float(q[seg].mean())
    rows = []
    for eta in ETAS:
        mu1, mu2 = P.kernel_moments(D_CONE, chi=1.0, eta=eta)
        zs, qs = P.scan_qp(z, q, D=D_CONE, alpha=1.0, chi=1.0, eta=eta,
                           step=STEP, z_range=(Z_LO, Z_HI))
        ok = np.isfinite(qs)
        ref = np.interp(zs[ok], z, q)
        d_rel = float(np.mean((qs[ok] - ref) / ref)) * 100.0
        rmse = float(np.sqrt(np.mean((qs[ok] - ref) ** 2)))
        rows.append(dict(eta=eta, mu1_m=mu1, mu2_m2=mu2,
                         delta_theory_pct=a * mu1 / qbar * 100.0,
                         delta_meas_pct=d_rel, rmse_kPa=rmse))
    return pd.DataFrame(rows), a, qbar


def main():
    z, q = load_qnet()
    df, a, qbar = metrics(z, q)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    mu1_1, mu2_1 = P.kernel_moments(D_CONE, chi=1.0, eta=1.0)
    curv2 = float(np.polyfit(z[(z >= Z_LO) & (z <= Z_HI)],
                             q[(z >= Z_LO) & (z <= Z_HI)], 2)[0]) * 2.0
    d2 = 0.5 * mu2_1 * curv2 / float(np.interp(10.0, z, q)) * 100.0

    fig, axs = ps.new_figure(10, 5, nrows=1, ncols=2)

    # ---------------- (a) 剖面：实测 + 三档 η 的卷积结果 ----------------
    ax = axs[0]
    ax.plot(q, z, color="0.25", lw=1.4, marker="o", ms=4.0, mfc="none",
            markeredgecolor="0.25", markevery=1, label="实测", zorder=3)
    for eta in ETAS_CURVE:
        zs, qs = P.scan_qp(z, q, D=D_CONE, alpha=1.0, chi=1.0, eta=eta,
                           step=STEP, z_range=(float(z.min()), float(z.max())))
        ax.plot(qs, zs, color=COL_CURVE[eta], lw=1.6, ls="--",
                label=rf"卷积结果（$\eta={eta:g}$）", zorder=4)
    ax.set_xlim(0, 300)
    ax.set_xticks(np.arange(0, 301, 50))
    ax.set_ylim(0, 16)
    ax.set_yticks(np.arange(0, 17, 2))
    ps.apply_base_style(ax, invert_y=True, add_tip_label=False)
    ax.set_xlabel(r"$q_{\mathrm{net}}$ ($\mathrm{kPa}$)",
                  fontproperties=FONT_LBL)
    ax.set_ylabel(r"深度 ($\mathrm{m}$)", fontproperties=FONT_LBL)
    ax.legend(prop=LEGEND_CN, loc="lower right", frameon=True)
    ax.text(0.97, 0.98, "(a)", transform=ax.transAxes,
            ha="right", va="top", fontsize=11)

    # ---------------- (b) δ(η)：一阶矩理论 + 实测 ----------------
    axb = axs[1]
    eta_line = np.linspace(0.5, 3.0, 251)
    mu_line = np.array([P.kernel_moments(D_CONE, chi=1.0, eta=e)[0]
                        for e in eta_line])
    axb.plot(eta_line, a * mu_line / qbar * 100.0, color="#303F9F", lw=1.8,
             label=r"一阶矩理论 $a\mu_1/\bar{q}$", zorder=3)
    axb.plot(df.eta, df.delta_meas_pct, ls="none", marker="o", ms=6.5,
             mfc="none", markeredgecolor="#FF6F00", markeredgewidth=1.5,
             label=r"实测 $\mathrm{Randolph\ 2004}$", zorder=4)
    axb.axhline(0.0, color="0.55", ls=":", lw=1.0)
    axb.axvline(1.0, color="0.75", ls="--", lw=1.0)
    axb.set_xlim(0.5, 3.0)
    axb.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    axb.set_ylim(-14, 5)
    axb.set_yticks([-15, -10, -5, 0, 5])
    ps.apply_base_style(axb, invert_y=False, add_tip_label=False)
    axb.set_xlabel(r"$\eta$", fontproperties=FONT_LBL)
    axb.set_ylabel(r"相对偏差 $\delta$ ($\%$)", fontproperties=FONT_LBL)
    axb.legend(prop=LEGEND_CN, loc="upper right", frameon=True)
    ps.label_panel(axb, "(b)")

    fig.tight_layout()
    ps.save(fig, OUT_FIG)

    print(f"深部[{Z_LO:g}, {Z_HI:g}] m：线性斜率 a = {a:.2f} kPa/m，"
          f"段均值 q̄ = {qbar:.1f} kPa")
    print(f"η=1：μ₁ = {mu1_1:.4f} m（≈0），μ₂ = {mu2_1:.4f} m²，"
          f"二阶矩项 = {d2:.3f}%")
    print(df.to_string(index=False,
                       float_format=lambda v: f"{v:9.3f}"))
    print(f"已保存 {OUT_FIG}")
    print(f"已保存 {OUT_CSV}")


if __name__ == "__main__":
    main()
