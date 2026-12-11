"""
1_analysis/bd2018_fig5_reproduction.py — 复现 Boulanger & DeJong (2018) 论文 Figure 5
==================================================================

文献依据
--------
Boulanger, R.W. & DeJong, J.T. (2018). "Inverse filtering procedure to correct
cone penetration data for thin-layer and transition effects.", Proc. CPT'18,
Delft, 25-44.（官方公开 PDF：UC Davis Boulanger 主页）

论文 Fig.5 为**纯理想化合成剖面**，不含任何实测数据：
- 4 层强土 qt = 100，厚度依次 5、10、20、60 d_c；
- 围弱土 qt = 1（a）、10（b）、50（c）三组对比；
- 数字化采样间隔 20 mm；
- 图注："q^inv almost perfectly overlays q^t"——正演-反演闭环自检。

本脚本做法
----------
1. 按 (20-25)、(50-60)、(90-110)、(140-200) d_c 布设 4 层强土
   （厚度与论文一致；层位绝对间距论文未给，系对照原图读图推定，与
   ngl_tools 开源实现的解读一致）；
2. 用 methods.bd2018 的正演滤波由 qt 得 qm，再用反滤波由 qm 还原 qinv；
3. 三组剖面 1×3 子图叠绘，线型区分 qt/qm/qinv，直接对照论文 Fig.5。

参数说明
--------
- z50_ref = 4.0：论文正文基准值（p.30）。ngl_tools 开源实现取 4.2，本仓库
  methods/m01_literature/bd2018.py 现默认 4.0，以论文为准。
- rho 截断 [0.05, 20]：本仓库实现的既有设定；论文未明示截断，极端对比
  （弱土=1 对强土=100）下层内 qm 峰值会因此略有差异，属实现细节。
"""
from __future__ import annotations

import os
import sys

import numpy as np
from matplotlib import ticker as mticker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import paths
from methods.m01_literature.bd2018 import bd2018_forward_filter, bd2018_inverse_filter
from methods.m00_format.plot_style import PALETTE, label_panel, new_figure, save
from methods.m00_format.utils import DC_STANDARD

# ----------------------------------------------------------------------
# 1. 剖面构造（依论文 Fig.5）
# ----------------------------------------------------------------------
DC = DC_STANDARD            # 10 cm^2 锥：d_c = 0.0357 m
DZ = 0.020                  # 论文数字化采样间隔 20 mm
Z_MAX_DC = 260.0            # 计算深度略超出成图范围（0–250 d_c），避免底部窗口截断
LAYERS = [(20, 25), (50, 60), (90, 110), (140, 200)]   # (起,止) in d_c
THICKNESS = [5, 10, 20, 60]                            # 各层厚度 (d_c)
Q_STRONG = 100.0
Q_WEAK = [1.0, 10.0, 50.0]                             # 论文 (a)(b)(c)
PANEL = ["(a)", "(b)", "(c)"]

LINE = {   # 线型约定：真实=黑实线，实测=红虚线，反演=蓝点划线
    # 注：图例标签用纯数学符号，避免 mathtext 与中文混排导致的缺字方块
    "qt":   dict(color="black",    linestyle="-",  linewidth=1.6, label=r"$q^{t}$"),
    "qm":   dict(color=PALETTE["red"], linestyle="--", linewidth=1.4, label=r"$q^{m}$"),
    "qinv": dict(color=PALETTE["blue"], linestyle="-.", linewidth=1.2, label=r"$q^{inv}$"),
}


def build_profile(q_weak: float):
    """生成阶梯状合成 qt 剖面（物理深度 m）。"""
    depth = np.arange(0.0, Z_MAX_DC * DC, DZ)
    z_dc = depth / DC
    qt = np.full_like(depth, q_weak)
    for a, b in LAYERS:
        qt[(z_dc >= a) & (z_dc < b)] = Q_STRONG
    return depth, z_dc, qt


# ----------------------------------------------------------------------
# 2. 正演 → 反演闭环
# ----------------------------------------------------------------------
def run_case(q_weak: float):
    depth, z_dc, qt = build_profile(q_weak)
    qm = bd2018_forward_filter(qt, depth, dc=DC)          # 真实 → 实测
    qinv = bd2018_inverse_filter(qm, depth, dc=DC, max_iter=200)  # 实测 → 反演
    # 层内峰值衰减与反演回复情况（打印供核对）
    print(f"--- 弱土 qt = {q_weak:g} ---")
    for (a, b), h in zip(LAYERS, THICKNESS):
        m = (z_dc >= a) & (z_dc < b)
        print(f"  H={h:>2} d_c 层: qm 峰值 {qm[m].max():6.2f}  "
              f"qinv 峰值 {qinv[m].max():7.2f}")
    rel = np.abs(qinv - qt) / np.maximum(qt, 1e-9)
    print(f"  |qinv-qt|/qt 中位数 {np.median(rel)*100:.2f}%，"
          f"95 分位 {np.percentile(rel, 95)*100:.2f}%")
    return z_dc, qt, qm, qinv


# ----------------------------------------------------------------------
# 3. 绘图（1×3，叠绘，对照论文 Fig.5 版式：x=q，y=z'/d_c 向下）
# ----------------------------------------------------------------------
def plot_all(cases):
    # 画布高度适度加大，底部为各子图自己的图例（图框下方、两列）留出空间。
    fig, axs = new_figure(width=9.89, height=6.8, nrows=1, ncols=3)
    fig.subplots_adjust(wspace=0.26, bottom=0.16, top=0.97, left=0.072, right=0.995)

    for ax, (z_dc, qt, qm, qinv), q_weak, tag in zip(axs, cases, Q_WEAK, PANEL):
        ax.plot(qt, z_dc, **LINE["qt"])
        ax.plot(qm, z_dc, **LINE["qm"])
        ax.plot(qinv, z_dc, **LINE["qinv"])

        # 顶部标注列含义：层厚 H_sand/d_c
        ax.text(90, 3, r"$H_{\mathrm{sand}}/d_c$", fontsize=12, va="top", ha="left")
        # 各层右侧标注厚度（同论文版式，只写数值；y 位置逐层指定）
        for h, y_lab in zip(THICKNESS, (20, 55, 100, 175)):
            ax.text(105, y_lab, rf"${h}$",
                    fontsize=12, va="center", ha="left")

        ax.set_xlim(0, 120)
        ax.set_ylim(220, 0)                      # 深度向下增大，0–220 d_c
        if ax is axs[2]:
            # 图 (c)：弱土 qt=50 时信号集中于 50–100，单独收紧 x 轴
            ax.set_xlim(40, 120)
        ax.xaxis.set_major_locator(mticker.MultipleLocator(20))
        ax.yaxis.set_major_locator(mticker.MultipleLocator(50))
        ax.tick_params(labelsize=12, width=0.9)
        for spine in ax.spines.values():
            spine.set_linewidth(1.1)
        ax.set_xlabel(r"锥尖阻力 $q$", fontsize=12, fontname="SimSun", labelpad=6)
        if ax is axs[0]:
            ax.set_ylabel(r"归一化深度 $z'/d_c$", fontsize=12,
                          fontname="SimSun", labelpad=6)
        ax.text(0.96, 0.015, tag, transform=ax.transAxes, va="bottom", ha="right",
                fontsize=12, fontweight="bold")
        # 各子图自己的图例：图框下方、两列排布；边框线宽与子图边框一致（1.1）
        leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.115),
                        ncol=2, fontsize=12, frameon=True, edgecolor="0.4",
                        framealpha=0.9, handlelength=2.6, columnspacing=1.4,
                        borderpad=0.5, labelspacing=0.4)
        leg.get_frame().set_linewidth(1.1)

    save(fig, paths.output("00_convolution_method/1BD2018", "2_Fig_BD2018_reproduction.svg"))


# ----------------------------------------------------------------------
def main():
    cases = [run_case(q) for q in Q_WEAK]
    plot_all(cases)


if __name__ == "__main__":
    main()
