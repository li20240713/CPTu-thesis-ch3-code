"""
rho_sensitivity.py — 比强度 ρ 敏感性分析（原 rho.py）。
三张图：核函数曲线 / ρ–z50 / ρ–k2。核函数来自 methods.proposed。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt

from methods.plot_style import set_style, apply_base_style, save, FONT_CN, FONT_EN
from methods.proposed_legacy import proposed_kernel, calculate_z50, calculate_lambda_from_rho, ASYM_B
import paths

set_style()

custom_colors = ["#1C4D8D", "#2B6CB0", "#088395", "#6B4C9A", "#9B5DE0"]


def main():
    # ==================== 图1：核函数 ====================
    z_prime = np.linspace(-15, 15, 800)
    # 4 条曲线：弱层(ρ<1,λ<0) → 对称基准 → 强层过渡 → 饱和；线形绑定物理含义
    rho_list = [0.5, 1.0, 2.0, 6.0]
    linestyles = [":", "-", "--", "-."]   # 点线=弱层, 实线=对称基准, 虚线=强层, 点划线=饱和
    lam_val = None  # λ 由 ρ 推导（calculate_lambda_from_rho），不再独立扫描

    fig1, ax1 = plt.subplots(figsize=(6, 6))
    for i, rho in enumerate(rho_list):
        color = custom_colors[i % len(custom_colors)]
        w = proposed_kernel(z_prime, rho=rho, lam=None)  # 每条 ρ 曲线自动取 λ=λ(ρ)
        ax1.plot(w, z_prime, color=color, linewidth=1.8,
                 linestyle=linestyles[i % len(linestyles)],
                 label=rf"$\rho={rho}$")

    apply_base_style(ax1,
                     xlabel=r"归一化权重 $w(z)/w(z_{tip})$",
                     ylabel=r"归一化深度 $z' = (z - z_{tip})/D$")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(12, -12)
    ax1.set_yticks(np.arange(12, -13, -4))

    legend1 = ax1.legend(frameon=True, fancybox=False, edgecolor="black", loc="best")
    legend1.get_frame().set_linewidth(1.5)
    legend1.get_frame().set_facecolor("white")
    legend1.get_frame().set_alpha(0.9)
    plt.tight_layout()
    save(fig1, paths.output("03_参数敏感性", "Fig07_rho_kernel.svg"), dpi=300)
    plt.close(fig1)

    # ==================== 图2：rho - 感知距离 d_s / 发展距离 d_d ====================
    rho_vals = np.linspace(0.05, 12.5, 400)
    lam_vals = calculate_lambda_from_rho(rho_vals)
    z50_vals = calculate_z50(rho_vals)
    d0_vals = (z50_vals + 5.0) / 3.5
    ds_vals = d0_vals * (1.0 - ASYM_B * lam_vals)   # 感知距离（桩尖以上，z' < 0）
    dd_vals = d0_vals * (1.0 + ASYM_B * lam_vals)   # 发展距离（桩尖以下，z' ≥ 0）

    fig2, ax2 = plt.subplots(figsize=(6, 5))
    ax2.set_xlim(0, 12.5)
    ax2.set_ylim(0, 10)
    ax2.set_xticks([0, 2.5, 5, 7.5, 10, 12.5])
    ax2.set_yticks([0, 2.5, 5, 7.5, 10])
    ax2.plot(rho_vals, ds_vals, color=custom_colors[0], linewidth=1.5, linestyle="-",
             label=r"$d_s$ 感知距离")
    ax2.plot(rho_vals, dd_vals, color=custom_colors[3], linewidth=1.5, linestyle="--",
             label=r"$d_d$ 发展距离")
    ax2.axvline(1.0, color="gray", linewidth=1.0, linestyle=":", alpha=0.7)

    # 图例：显式指定 SimSun，避免中文回退失败出现豆腐块
    legend2 = ax2.legend(loc="upper right", frameon=True, fancybox=False,
                         edgecolor="black", fontsize=12)
    legend2.get_frame().set_linewidth(1.5)
    legend2.get_frame().set_facecolor("white")
    legend2.get_frame().set_alpha(0.9)
    for _t in legend2.get_texts():
        _t.set_fontname(FONT_CN)

    apply_base_style(ax2, xlabel=r"比强度 $\rho$", ylabel="归一化的感知/发展距离 $d/D$",
                     invert_y=False, add_tip_label=False)
    plt.tight_layout()

    # d_s / d_d 公式说明框：与图例等宽、右缘对齐图例、置于图例下方 y=7 刻度处
    # 行距 1.5，字号 12 与图例一致；纯 mathtext 避免中文+数学混排宽度误估
    formula_txt = (
        r"$d_s = d_0(1 - b\lambda)$" + "\n"
        r"$d_d = d_0(1 + b\lambda)$" + "\n"
        r"$d_0 = (z_{50} + 5)/3.5$" + "\n"
        r"$\lambda = A\tanh[B(\rho-1)]$"
    )
    fig2.canvas.draw()
    _leg = legend2.get_frame().get_bbox()
    _lx0, _ = ax2.transData.inverted().transform((_leg.x0, _leg.y0))
    _lx1, _ = ax2.transData.inverted().transform((_leg.x1, _leg.y1))
    _leg_w = _lx1 - _lx0                       # 图例宽度（数据坐标）→ 公式框同宽
    # 公式说明框：FancyBboxPatch 固定宽 = 图例宽、右缘对齐图例右缘、顶 y=7；
    # 高度给足余量（4.0 data 单位，远大于 4 行公式实际高度）确保包住；
    # 文本居中于框内（va=center）。
    from matplotlib.patches import FancyBboxPatch
    _leg_cx = (_lx0 + _lx1) / 2.0
    # 公式说明框：以公式实际包围盒为准（图例比公式窄，若按图例等宽右对齐，公式会从两侧溢出）
    # 底部固定 4.5；顶部留余量；允许超出坐标轴范围以便完整包住公式（clip_on=False）
    _box_bot = 4.5
    _box_top = 7.2
    _formula = ax2.text(_leg_cx, (_box_top + _box_bot) / 2.0, formula_txt,
                        transform=ax2.transData, fontsize=12, fontname=FONT_EN,
                        va="center", ha="center", linespacing=1.5, zorder=2)
    fig2.canvas.draw()
    _fb = _formula.get_window_extent(fig2.canvas.get_renderer())
    _fx0, _fy0 = ax2.transData.inverted().transform((_fb.x0, _fb.y0))
    _fx1, _fy1 = ax2.transData.inverted().transform((_fb.x1, _fb.y1))
    _pad = 0.25
    _box_x0 = _fx0 - _pad
    _box_x1 = _fx1 + _pad
    _box_w = _box_x1 - _box_x0
    _box_h = _box_top - _box_bot
    _box = FancyBboxPatch((_box_x0, _box_bot), _box_w, _box_h,
                          boxstyle="square,pad=0", linewidth=1.5,
                          edgecolor="black", facecolor="white", alpha=0.92,
                          transform=ax2.transData, zorder=1, clip_on=False)
    ax2.add_patch(_box)

    save(fig2, paths.output("03_参数敏感性", "Fig08_rho_Z50.svg"), dpi=300)
    plt.close(fig2)

    print("绘图完成！已保存 rho 敏感性两张 SVG（图1 核函数 / 图2 感知·发展距离）。")


if __name__ == "__main__":
    main()
