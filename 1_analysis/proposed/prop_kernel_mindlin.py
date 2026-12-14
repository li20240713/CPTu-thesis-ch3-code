"""
1_analysis/prop_kernel_mindlin.py — Mindlin 埋入圆盘解 vs 本文 Boussinesq 核（论证图）。

feat/cavity-expansion-window（2026-11-20 由 .workbuddy 探针转正）
--------------------------------------------------------------------------
定位（用户 2026-11-20 口径）：权重必须在桩端平面 z' = 0 **连续且非负**；
Mindlin 解在荷载平面存在 ±q/2 应力跳跃、桩端以上为负瓣（拉应力），**不作核**。
本脚本只产出论证素材——本文 Boussinesq 地表圆盘核对应 Mindlin 埋入圆盘解
不排水极限（ν → 0.5）时桩端以下的应力分布：

    * 桩端以下归一化形状：ξ = z/D = 1 处 Mindlin(ν=0.49) 0.640 vs Boussinesq 0.646，
      权重积分（z/D: 0→10）比 0.99 —— 两者几乎重合；
    * 排水条件（ν = 0.30）下埋入解尾部略轻：积分比 0.86，
      该差异属核形状微调，由核形状钝感性检验（§3.3）兜底；
    * 埋深比不敏感：H/a = 30~300 曲线最大差 4×10⁻⁴（已验证，图取 H/a = 100）；
    * 荷载平面 σ_z 跳跃恰为 q（+q/2 → −q/2），满足平衡（全空间理论值 1.0）。

物理构造与公式
----------
Mindlin 点力竖向应力（Poulos & Davis (1974) §8.3.2 式 8.7，荷载深度 c、观测点 (r, z)）：

    σ_z = P/(8π(1−ν)) · [F1 − F2 + F3 + F4 + F5]
    F1 = (1−2ν)(z−c)/R₁³;  F2 = (1−2ν)(z−c)/R₂³;  F3 = 3(z−c)³/R₁⁵
    F4 = [3(3−4ν)z(z+c)² − 3c(z+c)(5z−c)]/R₂⁵;  F5 = 30cz(z+c)³/R₂⁷
    R₁ = √(r²+(z−c)²);  R₂ = √(r²+(z+c)²)

沿「埋深 H、半径 a 的均布受载圆盘」数值积分（Gauss–Legendre，节点不含端点
以避开轴线奇异），得桩端平面轴线上 σ_z/q。两条极限自检内置于 selftest()：
c → 0 退化为 Boussinesq 点力解；自由表面 σ_z = 0。

产物
----
    5_Output/02_proposed_kernel/Fig_prop_kernel_mindlin.svg
    两联正方形子图：(a) 近场 −5 ≤ z/D ≤ 5（平面跳跃与负瓣全貌）
                    (b) 桩端以下 0 ≤ z/D ≤ 10（归一化权重，尾权对比）

运行
----
    python 1_analysis/prop_kernel_mindlin.py
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import paths
from methods import plot_style as ps
from methods import prop_kernel as P

OUT_FIG = paths.output("02_proposed_kernel", "Fig_prop_kernel_mindlin.svg")

# ---- 计算口径（H/a 不敏感，30~300 已验证，取中代表值）----
HA = 100.0            # 埋深比 H/a
NU_DRAINED = 0.30     # 排水（砂）
NU_UNDRAINED = 0.49   # 近不排水极限（ν → 0.5）
N_GAUSS = 600         # 圆盘径向 Gauss–Legendre 节点数
MARK_ZD = (0.5, 1.0, 2.0, 3.0, 5.0, 8.0)   # (b) 空心标记取点位置（z/D）


# ------------------------------------------------------- Mindlin 点力竖向应力
def mindlin_point_sz(r, z, c, nu):
    """单位竖向点力 P=1 在深度 c、观测点 (r, z) 的 σ_z（Poulos & Davis 式 8.7）。"""
    z1 = z - c
    z2 = z + c
    R1 = np.sqrt(r * r + z1 * z1)
    R2 = np.sqrt(r * r + z2 * z2)
    F1 = (1.0 - 2.0 * nu) * z1 / R1 ** 3
    F2 = (1.0 - 2.0 * nu) * z1 / R2 ** 3
    F3 = 3.0 * z1 ** 3 / R1 ** 5
    F4 = (3.0 * (3.0 - 4.0 * nu) * z * z2 * z2
          - 3.0 * c * z2 * (5.0 * z - c)) / R2 ** 5
    F5 = 30.0 * c * z * z2 ** 3 / R2 ** 7
    return (F1 - F2 + F3 + F4 + F5) / (8.0 * np.pi * (1.0 - nu))


def selftest():
    """两条极限自检：c→0 退化为 Boussinesq 点力；自由表面 σ_z = 0。"""
    z, r = 3.7, 0.9
    m = mindlin_point_sz(r, z, 1e-9, NU_DRAINED)
    R = np.sqrt(r * r + z * z)
    b = 3.0 * z ** 3 / (2.0 * np.pi * R ** 5)
    assert abs(m - b) / b < 1e-3, (m, b)
    assert abs(mindlin_point_sz(1.1, 1e-9, 5.0, NU_DRAINED)) < 1e-12
    print("[mindlin] 自检通过：c→0 → Boussinesq 点力；自由表面 σ_z = 0")


# ------------------------------------------------- Mindlin 圆盘轴线 σ_z/q
def mindlin_disc_w(xi, h_over_a=HA, nu=NU_DRAINED, n_gauss=N_GAUSS):
    """埋深 H = h_over_a·a、半径 a = 1 的均布圆盘在轴线上（xi = z/a，可负）的 σ_z/q。

    σ_z/q = 2π ∫₀^a σ_hat(r_d) r_d dr_d（每单位力 σ_hat）；
    Gauss 节点取开区间内部，避开 ξ=0、r_d=0 的可去奇异。
    """
    a = 1.0
    H = float(h_over_a) * a
    x, wg = np.polynomial.legendre.leggauss(int(n_gauss))
    r_d = 0.5 * a * (x + 1.0)
    wt = 0.5 * a * wg
    flat = np.ravel(np.asarray(xi, dtype=float))
    res = np.empty(flat.shape)
    for i, xii in enumerate(flat):
        z = H + xii * a
        res[i] = 2.0 * np.pi * np.sum(mindlin_point_sz(r_d, z, H, nu) * r_d * wt)
    return res.reshape(np.shape(xi))


def _tip_value(nu):
    """桩端平面单侧极限 σ_z(0+)/q（xi → 0⁺，避开网格不精确落 0）。"""
    return float(mindlin_disc_w(np.array([1e-4]), HA, nu)[0])


# ------------------------------------------------------------------ 图
def make_figure():
    """两联正方形子图：(a) 近场 −1≤z/D≤1；(b) 桩端以下 0≤z/D≤10。冷色调。"""
    xi_a = np.linspace(-10.0, 10.0, 2001)        # z/D ∈ [−5, 5]
    xi_b = np.linspace(0.0, 20.0, 2001)          # z/D ∈ [0, 10]
    wB_a = P.boussinesq_weight_xi(xi_a)
    wB_b = P.boussinesq_weight_xi(xi_b)
    mD_a = mindlin_disc_w(xi_a, HA, NU_DRAINED)
    mU_a = mindlin_disc_w(xi_a, HA, NU_UNDRAINED)
    mD_b = mindlin_disc_w(xi_b, HA, NU_DRAINED) / _tip_value(NU_DRAINED)
    mU_b = mindlin_disc_w(xi_b, HA, NU_UNDRAINED) / _tip_value(NU_UNDRAINED)
    zD_a, zD_b = xi_a / 2.0, xi_b / 2.0

    lab_B = r"$\mathrm{Boussinesq}$"   # 2026-12-11 用户定：图例去「本文」「核」
    lab_D = r"$\mathrm{Mindlin}$（$\nu=0.30$）"
    lab_U = r"$\mathrm{Mindlin}$（$\nu=0.49$）"

    fig, (axa, axb) = ps.new_figure(8.4, 4.2, nrows=1, ncols=2)

    # ---- (a) 近场：平面跳跃 + 负瓣（y=0 虚线，其余虚线一律不画）----
    axa.plot(zD_a, wB_a, color=ps.PALETTE["navy"], lw=1.8, label=lab_B)
    axa.plot(zD_a, mD_a, color=ps.PALETTE["blue"], lw=1.6, label=lab_D)
    axa.plot(zD_a, mU_a, color=ps.PALETTE["teal"], lw=1.6, ls=(0, (5, 2)),
             label=lab_U)
    axa.axhline(0.0, color=ps.PALETTE["grey"], lw=1.0, ls=(0, (4, 3)), zorder=0)
    axa.set_xlim(-5.0, 5.0)
    axa.set_ylim(-1.0, 1.0)
    axa.set_xticks(np.arange(-5.0, 5.1, 2.5))
    axa.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ps.apply_base_style(
        axa, invert_y=False, add_tip_label=False,
        xlabel=r"归一化距离  $z/D$", ylabel=r"归一化荷载  $\sigma_z/q$")
    leg = axa.legend(loc="lower right", frameon=True, framealpha=1.0,
                     fontsize=9.5, handlelength=2.4, borderpad=0.5,
                     labelspacing=0.35)
    for t in leg.get_texts():
        t.set_fontname(ps.FONT_CN)
    ps.label_panel(axa, "(a)")

    # ---- (b) 桩端以下归一化权重：空心标记 ○（ν=0.30）/ ◇（ν=0.49）----
    idx = [int(np.argmin(np.abs(zD_b - v))) for v in MARK_ZD]
    axb.plot(zD_b, wB_b, color=ps.PALETTE["navy"], lw=1.8, label=lab_B)
    axb.plot(zD_b, mD_b, color=ps.PALETTE["blue"], lw=1.6, marker="o",
             markevery=idx, ms=6.5, mfc="white", mec=ps.PALETTE["blue"],
             mew=1.3, zorder=3, label=lab_D)
    axb.plot(zD_b, mU_b, color=ps.PALETTE["teal"], lw=1.6, ls=(0, (5, 2)),
             marker="D", markevery=idx, ms=6.0, mfc="white",
             mec=ps.PALETTE["teal"], mew=1.3, zorder=3, label=lab_U)
    axb.set_xlim(0.0, 10.0)
    axb.set_ylim(0.0, 1.0)
    axb.set_xticks([0, 2, 5, 10])
    axb.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ps.apply_base_style(
        axb, invert_y=False, add_tip_label=False,
        xlabel=r"归一化距离  $z/D$（桩端以下）", ylabel=r"归一化权重  $w$")
    leg = axb.legend(loc="upper right", frameon=True, framealpha=1.0,
                     fontsize=9.5, handlelength=2.4, borderpad=0.5,
                     labelspacing=0.35)
    for t in leg.get_texts():
        t.set_fontname(ps.FONT_CN)
    ps.label_panel(axb, "(b)")

    fig.tight_layout()
    return fig


def main():
    selftest()

    # ---- 分析数值（§3.2 论证用）----
    w0p, w0m = _tip_value(NU_DRAINED), float(mindlin_disc_w(np.array([-1e-4]),
                                                            HA, NU_DRAINED)[0])
    print(f"[mindlin] 平面跳跃：σ_z(0+)/q = {w0p:.4f}，σ_z(0−)/q = {w0m:.4f}，"
          f"跳 = {w0p - w0m:.4f}（平衡理论值 1.0）")

    prob = 2.0 * np.array(MARK_ZD)               # z/D → ξ
    wB_p = P.boussinesq_weight_xi(prob)
    mD_p = mindlin_disc_w(prob, HA, NU_DRAINED) / w0p
    mU_p = mindlin_disc_w(prob, HA, NU_UNDRAINED) / _tip_value(NU_UNDRAINED)
    print("[mindlin] 桩端以下归一化形状 w/w(0)：")
    print("    z/D      " + " ".join(f"{v:7.1f}" for v in MARK_ZD))
    print("    Boussinesq " + " ".join(f"{v:7.3f}" for v in wB_p))
    print(f"    ν=0.30     " + " ".join(f"{v:7.3f}" for v in mD_p))
    print(f"    ν=0.49     " + " ".join(f"{v:7.3f}" for v in mU_p))

    xi_int = np.linspace(0.0, 20.0, 2001)
    dn_B = np.trapz(P.boussinesq_weight_xi(xi_int), xi_int / 2.0)
    dn_D = np.trapz(mindlin_disc_w(xi_int, HA, NU_DRAINED), xi_int / 2.0) / w0p
    dn_U = np.trapz(mindlin_disc_w(xi_int, HA, NU_UNDRAINED), xi_int / 2.0) \
        / _tip_value(NU_UNDRAINED)
    print(f"[mindlin] 尾权积分 ∫（z/D 0→10）：Boussinesq {dn_B:.3f}；"
          f"ν=0.30 {dn_D:.3f}（比 {dn_D / dn_B:.2f}）；ν=0.49 {dn_U:.3f}"
          f"（比 {dn_U / dn_B:.2f}）")

    fig = make_figure()
    ps.save(fig, OUT_FIG, bbox=None)
    plt.close(fig)
    print(f"[mindlin] 已保存 → {OUT_FIG}")


if __name__ == "__main__":
    main()
