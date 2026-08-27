"""
proposed_kernel_comparison.py — 多种卷积核方案形状对比图。
核函数来自 methods（单一真相源）；绘图格式来自 methods.plot_style。

四种方案（含本文方法均匀土/软层两条）均按**锥尖归一**（峰值 = 1）同框可比：
  - Begemann (1969)           硬边界截断核（虚线 --）
  - Boulanger & DeJong (2018) 逐点 ρ 连续衰减核（点划线 -.）
  - Tian & Lehane (2025)       逐点 ρ 连续衰减核（虚线 --）
  - 本文方法 (Proposed)        均匀土 ρ=1（实线 -） / 软层 ρ=2（虚线 --）

线形沿用初版对比图；纵轴刻度以 0/5 结尾、深度向下反转；
x 刻度步长 1（0 与 1）；刻度数字走 Times New Roman（全局 serif = [TNR, SimSun] 前置），中文显式 SimSun。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

from methods.plot_style import set_style, apply_base_style, save
from methods.proposed import proposed_kernel
from methods.begemann import begemann_filter
from methods.bd2018 import bd2018_filter_weights
from methods.tl2025 import tl2025_filter_weights
import paths

set_style()

z_prime = np.linspace(-15, 15, 3001)
rho = 1.0
center = np.argmin(np.abs(z_prime))


def tip_norm(w):
    """锥尖归一：峰值 = 1（核形状对比图专用，使各方案同框可比）。"""
    return w / w[center] if w[center] > 1e-10 else w


# ---- 各方案核（锥尖归一）----
# Begemann (1969)：硬截断盒 [-8, 3.5]（虚线 --）
w_beg = tip_norm(begemann_filter(z_prime))

# B&D2018：逐点 ρ 连续衰减核（点划线 -.）
rho_arr = np.full_like(z_prime, rho)
w_bd = tip_norm(bd2018_filter_weights(z_prime, rho_arr))

# T&L2025：逐点 ρ 连续衰减核（虚线 --）
w_tl = tip_norm(tl2025_filter_weights(z_prime, rho_arr))

# 本文方法：ρ=1 均匀土对称基线（实线 -） / ρ=2 软层非对称示例（虚线 --）
w_prop_base = proposed_kernel(z_prime, rho=1.0, normalize="tip")
w_prop_soft = proposed_kernel(z_prime, rho=2.0, normalize="tip")


fig, ax = plt.subplots(figsize=(6, 6))

apply_base_style(
    ax,
    xlabel=r"归一化权重 $w(z)/w(z_{\mathrm{tip}})$",
    ylabel=r"归一化深度 $h$",
    invert_y=True,         # 深度向下增大（z'>0 落于轴底）
    add_tip_label=False,   # 不标注参数，仅保留 z'=0 参考线
)

# 原始线形
ax.plot(w_beg, z_prime, linestyle="--", linewidth=1.5,
        color="#303F9F", label="Begemann (1969)")
ax.plot(w_bd, z_prime, linestyle="-.", linewidth=1.5,
        color="#2B6CB0", label="B&D 2018")
ax.plot(w_tl, z_prime, linestyle="--", linewidth=1.5,
        color="#DC3C22", label="T&L 2025")
ax.plot(w_prop_base, z_prime, linestyle="-", linewidth=1.8,
        color="#1C4D8D", label="Proposed method, $\\rho=1$ (homogeneous)")
ax.plot(w_prop_soft, z_prime, linestyle="--", linewidth=1.5,
        color="#1C4D8D", label="Proposed method, $\\rho=2$ (soft layer)")

# z'=0 参考线（仅作原点参考）
ax.axhline(0, color="black", linestyle=":", linewidth=1.0)

# 纵轴：归一化深度，z'=0 居中，向下(z'>0)增大；刻度以 0/5 结尾
ax.set_ylim(-15, 15)
ax.set_yticks(np.arange(-15, 16, 5))      # -15, -10, -5, 0, 5, 10, 15
# 横轴：峰值=1，刻度步长 1（0 与 1）
ax.set_xlim(0, 1.05)
ax.set_xticks([0, 1])

# 图例：全英文，单独指定 Times New Roman（TNR 不含中文字形，故标签不写中文）
font_en_legend = FontProperties(family="Times New Roman", size=11)
legend = ax.legend(loc="lower right", frameon=True, fancybox=False,
                   edgecolor="black", prop=font_en_legend)
legend.get_frame().set_linewidth(1.5)

fig.tight_layout()

save_path = paths.output("Proposed_method", "1_Fig1_Kernel_Comparison_Continuous.svg")
save(fig, save_path)
print(f"✓ 图 1 已生成：{save_path}")
plt.close(fig)
