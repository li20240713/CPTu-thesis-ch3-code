"""
proposed_kernel_comparison.py — 本文方法（Proposed）单一核形状图。
核函数来自 methods（单一真相源）；绘图格式来自 methods.plot_style。

仅绘制本文方法核形状，**锥尖归一**（峰值 = 1）：
  - 本文方法 (Proposed)        软土/高比强度 ρ=5 非对称核（实线 -）

纵轴刻度以 0/5 结尾、深度向下反转；
x 刻度步长 1（0 与 1）；刻度数字走 Times New Roman（全局 serif = [TNR, SimSun] 前置）。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt

from methods.plot_style import set_style, apply_base_style, save
from methods.proposed import proposed_kernel
import paths

set_style()

z_prime = np.linspace(-15, 15, 3001)
center = np.argmin(np.abs(z_prime))


# ---- 本文方法核（锥尖归一，仅 ρ=5 一条曲线）----
w_prop = proposed_kernel(z_prime, rho=5.0, normalize="tip")


fig, ax = plt.subplots(figsize=(6, 6))

apply_base_style(
    ax,
    xlabel=r"归一化权重 $w(z)/w(z_{\mathrm{tip}})$",
    ylabel=r"归一化深度 $h$",
    invert_y=False,        # 此处先不反转，ylim 设定后再反转（避免 set_ylim 覆盖方向）
    add_tip_label=False,   # 不标注参数，仅保留 z'=0 参考线
)

# 本文方法：ρ=5 高比强度非对称核（实线 -）
ax.plot(w_prop, z_prime, linestyle="-", linewidth=1.8,
        color="#1C4D8D", label="Proposed method, $\\rho=5$")

# z'=0 参考线（仅作原点参考）
ax.axhline(0, color="black", linestyle=":", linewidth=1.0)

# 纵轴：归一化深度，z'=0 居中，向下(z'>0)增大；刻度以 0/5 结尾
ax.set_ylim(-15, 15)
ax.set_yticks(np.arange(-15, 16, 5))      # -15, -10, -5, 0, 5, 10, 15
# 横轴：峰值=1，刻度步长 1（0 与 1）
ax.set_xlim(0, 1.05)
ax.set_xticks([0, 1])

# 必须在 set_ylim 之后反转，否则 matplotlib 会把方向重置为正向
ax.invert_yaxis()

fig.tight_layout()

save_path = paths.output("Proposed_method", "1_Fig1_Kernel_Comparison_Continuous.svg")
save(fig, save_path)
print(f"✓ 图 1 已生成：{save_path}")
plt.close(fig)
