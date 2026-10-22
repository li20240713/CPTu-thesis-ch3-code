"""
case_layered_soil.py — 分层土中不对称卷积核对比（Case1/Case2 合并）。

对比：本文方法 / T&L2025 / B&D2018 / 解析解。
本文方法核用几何平均代表强度比（rho_interface_rule='geomean'），
B&D2018/T&L2025 用 methods 包规范版。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

from methods.plot_style import set_style, apply_base_style, save, label_panel
from methods.proposed_legacy import proposed_kernel
from methods.bd2018 import bd2018_filter_weights
from methods.tl2025 import tl2025_filter_weights
import paths

set_style()


# ==================== 解析解（分层土界面）====================
def analytical_tanh(z, qc_max, qc_min):
    r = qc_min / qc_max
    aS = 0.7 * r ** 2 + 0.15
    aW = min(aS + 0.4 * r, 0.99)
    eta = 0.96 * r ** 0.64
    qc0 = qc_max * eta
    qc = np.zeros_like(z)
    mask_s = z < 0
    mask_w = z >= 0
    qc[mask_s] = qc0 + np.tanh(aS * np.abs(z[mask_s])) * (qc_max - qc0)
    qc[mask_w] = qc0 - np.tanh(aW * z[mask_w]) * (qc0 - qc_min)
    return qc


# ==================== 主程序：理想分层土 ====================
z = np.linspace(-20, 20, 200)
zp = np.linspace(-20, 20, 200)
qc_max = 200
qc_min = 100
qc_true = np.where(z < 0, qc_max, qc_min)

qc_prop_tl, qc_tl, qc_prop_bd, qc_bd = [], [], [], []
for tip in z:
    z_local = tip + zp
    qc_local = np.where(z_local < 0, qc_max, qc_min)
    qc_tip = qc_local[np.argmin(np.abs(zp))]
    rho = qc_local / qc_tip

    # 本文方法：统一几何平均代表强度比，固定 lam=0.5（与两个子图保持一致）
    w_prop = proposed_kernel(zp, rho, lam=0.5, rho_interface_rule="geomean")
    # T&L2025 / B&D2018
    w_tl = tl2025_filter_weights(zp, rho)
    w_bd = bd2018_filter_weights(zp, rho)

    qc_prop_tl.append(np.sum(qc_local * w_prop) / np.sum(w_prop))
    qc_tl.append(np.sum(qc_local * w_tl))
    qc_prop_bd.append(np.sum(qc_local * w_prop) / np.sum(w_prop))
    qc_bd.append(np.sum(qc_local * w_bd))

qc_ana = analytical_tanh(z, qc_max, qc_min)
qc_prop_tl = np.array(qc_prop_tl)
qc_tl = np.array(qc_tl)
qc_prop_bd = np.array(qc_prop_bd)
qc_bd = np.array(qc_bd)


# ==================== 绘图：1×2 子图 ====================
fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)

# 通用图例元素
line_kwargs = dict(lw=1.5)
common_lines = [
    (qc_true, "真实锥尖阻力 $q^t_{c}$", "black", "-"),
    (qc_ana, "解析解", "red", "-"),
    (qc_prop_tl, "本文方法", "#1C4D8D", "-"),   # proposed 方法在两图一致
]

# ---- (a) Case 1：T&L2025 对比 ----
ax = axes[0]
for q, lab, col, ls in common_lines:
    ax.plot(q, z, ls, color=col, **line_kwargs, label=lab)
ax.plot(qc_tl, z, "-", color="#BB8ED0", **line_kwargs, label=r"$\mathrm{T&L2025}$法")
ax.set_xlim(50, qc_max + 50)
ax.set_ylim(-10, 10)
apply_base_style(ax, xlabel=r"锥尖阻力 $q_c\ \mathrm{(kPa)}$",
                 ylabel=r"归一化深度 $z\prime$",
                 add_tip_label=True, invert_y=True)
label_panel(ax, "(a)", loc="tl")
font_cn_legend = FontProperties(family="SimSun", size=11)
ax.legend(loc="best", frameon=True, fancybox=False, edgecolor="black",
          prop=font_cn_legend).get_frame().set_linewidth(1.5)

# ---- (b) Case 2：B&D2018 对比 ----
ax = axes[1]
for q, lab, col, ls in common_lines:
    ax.plot(q, z, ls, color=col, **line_kwargs, label=lab)
ax.plot(qc_bd, z, "-", color="#BB8ED0", **line_kwargs, label=r"$\mathrm{B&D2018}$法")
ax.set_xlim(50, qc_max + 50)
apply_base_style(ax, xlabel=r"锥尖阻力 $q_c\ \mathrm{(kPa)}$",
                 add_tip_label=True, invert_y=False)
label_panel(ax, "(b)", loc="tl")
ax.legend(loc="best", frameon=True, fancybox=False, edgecolor="black",
          prop=font_cn_legend).get_frame().set_linewidth(1.5)

plt.tight_layout()
save_path = paths.output("05_工程应用", "Fig16_17_case_comparison.svg")
save(fig, save_path, dpi=300)
print(f"✓ 合并图已生成：{save_path}")
plt.close(fig)
