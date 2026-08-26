"""
proposed_kernel_comparison.py — 本文方法非对称核函数形状图。
核函数来自 methods（单一真相源）；绘图格式来自 methods.plot_style。
仅绘制一条非对称核曲线（软尖示例 ρ=2 ⇒ λ>0 ⇒ 下方 d_d 长于上方 d_s），
不标注任何参数；纵轴为归一化深度（z'=0 居中、向下增大），刻度以 0/5 结尾。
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

fig, ax = plt.subplots(figsize=(5.5, 6))

apply_base_style(
    ax,
    xlabel=r"归一化权重 $w(z)/w(z_{\mathrm{tip}})$",
    ylabel=r"归一化深度 $h$",
    invert_y=False,        # 下方在绘图后显式反转，保证 z'=0 居中、z' 向下增大
    add_tip_label=False,   # 不标注参数，仅保留 z'=0 参考线
)

# 单一非对称核：软尖 ρ=2 ⇒ λ>0 ⇒ 下方(z'≥0, d_d) 比上方(z'<0, d_s) 长
w_prop = proposed_kernel(z_prime, rho=2.0, normalize="tip")
ax.plot(w_prop, z_prime, linestyle="-", linewidth=1.8, color="#0C2C55")

# z'=0 参考线（不标注参数，仅作原点参考）
ax.axhline(0, color="black", linestyle=":", linewidth=1.0)

# 纵轴：归一化深度，z'=0 居中，向下(z'>0)增大；刻度以 0/5 结尾
ax.set_ylim(-12, 12)
ax.set_yticks(np.arange(-10, 11, 5))      # -10, -5, 0, 5, 10
ax.set_xlim(0, 1.05)
ax.set_xticks(np.arange(0, 1.01, 0.2))    # 0, 0.2, ..., 1.0
ax.invert_yaxis()                         # 深度向下增大（下方更长侧落于轴底）

fig.tight_layout()

save_path = paths.output("Proposed_method", "1_Fig1_Kernel_Comparison_Continuous.svg")
save(fig, save_path)
print(f"✓ 图 1 已生成：{save_path}")
plt.close(fig)
