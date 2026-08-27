"""
case_layered_soil.py — 分层土中不对称卷积核对比（原 Case2.py）。
对比：本文方法 / B&D2018 / 解析解。
注：本文方法核用几何平均代表强度比（rho_interface_rule='geomean'），
B&D2018 用 methods.bd2018 规范版（与 Case2 原 log-mean 写法略有差异，属演示图）。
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
import paths

set_style()


# ==================== 解析解（Case2 专用）====================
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


# ==================== 主程序 ====================
z = np.linspace(-20, 20, 200)
zp = np.linspace(-20, 20, 200)
qc_max = 200
qc_min = 100
qc_true = np.where(z < 0, qc_max, qc_min)

qc_prop, qc_bd = [], []
for tip in z:
    z_local = tip + zp
    qc_local = np.where(z_local < 0, qc_max, qc_min)
    qc_tip = qc_local[np.argmin(np.abs(zp))]
    rho = qc_local / qc_tip

    w_prop = proposed_kernel(zp, rho, lam=0.5, rho_interface_rule="geomean")
    w_bd = bd2018_filter_weights(zp, rho)

    qc_prop.append(np.sum(qc_local * w_prop) / np.sum(w_prop))
    qc_bd.append(np.sum(qc_local * w_bd) / np.sum(w_bd))

qc_ana = analytical_tanh(z, qc_max, qc_min)
qc_bd = np.array(qc_bd)
qc_prop = np.array(qc_prop)

# ==================== 绘图 ====================
fig, ax = plt.subplots(figsize=(6, 6))

ax.plot(qc_true, z, "-", color="black", lw=1.5, label=r"真实锥尖阻力 $q^t_{c}$")
ax.plot(qc_prop, z, "-", color="#1C4D8D", lw=1.5, label="本文方法")
ax.plot(qc_bd, z, "-", color="#BB8ED0", lw=1.5, label=r"$\mathrm{B&D2018}$法")
ax.plot(qc_ana, z, "-", color="red", lw=1.5, label="解析解")

ax.set_xlim(50, qc_max + 50)
ax.set_ylim(-10, 10)

apply_base_style(ax, xlabel=r"锥尖阻力 $q_c\ \mathrm{(kPa)}$", ylabel=r"归一化深度 $z\prime$")

font_cn_legend = FontProperties(family="SimSun", size=12)
ax.legend(loc="best", frameon=True, fancybox=False, edgecolor="black",
          fontsize=12, prop=font_cn_legend).get_frame().set_linewidth(1.5)

plt.tight_layout()
save_path = paths.output("05_工程应用", "Fig17_Case2_lambda.svg")
save(fig, save_path, dpi=300)
print(f"✓ 图 1 已生成：{save_path}")
plt.close(fig)
