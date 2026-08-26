"""
proposed_kernel_comparison.py — 四种方法核函数对比图。
核函数来自 methods（单一真相源）；绘图格式来自 methods.plot_style。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

from methods.plot_style import set_style, apply_base_style, save
from methods.proposed import proposed_kernel
from methods.bd2018 import bd2018_filter_weights
from methods.tl2025 import tl2025_filter_weights
from methods.begemann import begemann_filter
import paths

set_style()

# 统一配色（蓝色系为主，适合论文）
custom_colors = ["#1C4D8D", "#2B6CB0", "#088395", "#6B4C9A", "#9B5DE0"]

z_prime = np.linspace(-25, 25, 3001)
idx_tip = np.argmin(np.abs(z_prime))   # 桩尖处(z'=0)索引，用于锥尖归一

fig, ax = plt.subplots(figsize=(6, 6))

apply_base_style(
    ax,
    xlabel=r"归一化权重 $w(z)/w(z_{tip})$",
    ylabel=r"归一化深度 $h$"
)

# --- Begemann ---
w_begemann = begemann_filter(z_prime)
ax.plot(w_begemann, z_prime, linestyle="--", linewidth=1.5,
        color="#303F9F", label=r"$\mathrm{Begemann}$法")

# --- B&D 2018 ---（filter_weights 内部为求和归一，这里统一锥尖归一以与另三者可比）
w_bd2018 = bd2018_filter_weights(z_prime, rho=1.0)
w_bd2018 = w_bd2018 / w_bd2018[idx_tip]
ax.plot(w_bd2018, z_prime, linestyle="-.", linewidth=1.5,
        color="#2B6CB0", label=r"$\mathrm{B&D2018}$法")

# --- T&L 2025 ---（同上，统一锥尖归一）
w_tl2025 = tl2025_filter_weights(z_prime, rho=1.0)
w_tl2025 = w_tl2025 / w_tl2025[idx_tip]
ax.plot(w_tl2025, z_prime, linestyle="--", linewidth=1.5,
        color="#DC3C22", label=r"$\mathrm{T&L2025}$法")

# --- Proposed (本文方法) ---（核形状对比图统一锥尖归一，与另三者同框可比；
#                    预测管线上已改为求和归一，此处仅对比图用 tip 归一）
#   基线：ρ=1（均匀土，λ=0，对称）→ 与三方法基线公平对比形状
#   示例：ρ=2（软尖，λ>0 ⇒ d_d>d_s，非对称）→ 展示本文方法非对称能力
w_prop_base = proposed_kernel(z_prime, rho=1.0, normalize="tip")
ax.plot(w_prop_base, z_prime, linestyle="-", linewidth=1.8,
        color=custom_colors[0], label="本文方法 (均匀土 ρ=1)")
w_prop_soft = proposed_kernel(z_prime, rho=2.0, normalize="tip")
ax.plot(w_prop_soft, z_prime, linestyle="--", linewidth=1.5,
        color=custom_colors[0], label="本文方法 (软层 ρ=2)")

ax.set_ylim(12, -12)
ax.set_yticks(np.arange(12, -13, -4))
ax.set_xlim(0, 1.05)

font_cn_legend = FontProperties(family="SimSun", size=12)
legend = ax.legend(loc="lower right", frameon=True, fancybox=False,
                   edgecolor="black", prop=font_cn_legend)
legend.get_frame().set_linewidth(1.5)

fig.tight_layout()

save_path = paths.output("Proposed_method", "1_Fig1_Kernel_Comparison_Continuous.svg")
save(fig, save_path)
print(f"✓ 图 1 已生成：{save_path}")
plt.close(fig)
