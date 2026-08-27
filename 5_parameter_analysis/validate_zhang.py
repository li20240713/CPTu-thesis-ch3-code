"""
validate_zhang.py — 验证本文方法对 Zhang(2020) 变 ρ 桩端阻力数据的适用性。

核函数与公式全部统一来自 methods.proposed，禁止在脚本内重复定义。
扫描 λ∈{-0.5, 0, 0.5, 2}，输出预测区间与实测对比。
输出：2Output/5_parameter_analysis/validation/zhang_lambda_combined.svg
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

from methods.plot_style import set_style, apply_base_style, save
from methods.proposed import proposed_kernel
import paths

# numpy>=2.0 将 np.trapz 重命名为 np.trapezoid，这里做向后兼容
trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

set_style()

# ==================== 1. 读取数据 ====================
df = pd.read_excel(paths.data("2020_zhang", "data.xlsx"))

qc = df['qc_Mpa'].values
depth_qc = df['depth_m_1'].values

qp_measured = df['qp_Mpa'].values
depth_qp = df['depth_m_2'].values

D = 0.4

# ==================== 2. 卷积核（变 ρ，积分归一化）====================
def compute_qp_variable_rho(depth, qc_arr, D=0.4, lam=1.0, window=12):
    """沿深度滑动卷积；ρ = qc/qc_tip 随深度变化；权重采用积分归一化（与原文一致）。"""
    qp = np.zeros_like(qc_arr)
    for i in range(len(depth)):
        z_tip = depth[i]
        qc_tip = qc_arr[i]

        mask = (depth >= z_tip - window * D) & (depth <= z_tip + window * D)
        depth_win = depth[mask]
        qc_win = qc_arr[mask]

        if len(depth_win) < 3:
            qp[i] = qc_tip
            continue

        z_prime = (depth_win - z_tip) / D
        rho = qc_win / max(qc_tip, 1e-6)

        # 核函数（原始 k1·k2），再按原文方式做积分归一化
        w = proposed_kernel(z_prime, rho, lam=lam, D=D, normalize="none")
        dz = np.mean(np.diff(depth_win))
        area = trapz(w, dx=dz)
        if area > 1e-10:
            w = w / area

        qp[i] = np.sum(qc_win * w) * dz

    return qp


# ==================== 3. 不同 λ → 预测区间 ====================
lambda_values = [-0.5, 0, 0.5, 2.0]

qp_all = []
for lam in lambda_values:
    qp_pred = compute_qp_variable_rho(depth_qc, qc, D=D, lam=lam, window=12)
    qp_all.append(qp_pred)

qp_all = np.array(qp_all)

qp_min = np.min(qp_all, axis=0)
qp_max = np.max(qp_all, axis=0)
qp_mean = np.mean(qp_all, axis=0)

# ==================== 4. 合并绘图 ====================
fig, (ax2, ax) = plt.subplots(1, 2, figsize=(10, 6), sharey=True)

# 左图：预测区间
ax.fill_betweenx(depth_qc, qp_min, qp_max, color='#BDBDBD99')
ax.plot(qp_mean, depth_qc, color='#1F78B4', linewidth=1.5, label='预测平均值曲线')

target_colors = ['#0AC4E0', '#088395', '#6AECE1']
target_markers = ['o', '^', 's']
P_cols = ['P1', 'P2', 'P3']
Z_cols = ['DEPTH1', 'DEPTH2', 'DEPTH3']

for i, (p_col, z_col) in enumerate(zip(P_cols, Z_cols)):
    if p_col in df.columns and z_col in df.columns:
        p_val = df[p_col].values
        z_val = df[z_col].values
        mask = np.isfinite(p_val) & np.isfinite(z_val)
        ax.scatter(p_val[mask], z_val[mask],
                   marker=target_markers[i],
                   facecolor='none',
                   edgecolor=target_colors[i],
                   s=15, linewidth=1.5,
                   label=rf'传感器 $\mathrm{{{p_col}}}$')

ax.set_xlim(0, 5)
ax.set_ylim(16, 0)
apply_base_style(ax, xlabel=r'桩端阻力 $q_p\ \mathrm{(MPa)}$',
                 ylabel=None, invert_y=False, add_tip_label=False, grid=False)
ax.invert_yaxis()
ax.text(0.05, 0.95, "Pile Tip ($z'=0$)", transform=ax.get_yaxis_transform(),
        fontsize=12, style='italic', color='black', verticalalignment='top',
        bbox=dict(facecolor='white', edgecolor='none', alpha=0.7))

font_cn_legend = FontProperties(family='SimSun', size=12)
legend = ax.legend(loc='lower right', frameon=True, fancybox=False,
                   edgecolor='black', facecolor='white', prop=font_cn_legend)
legend.get_frame().set_linewidth(1.5)

# 右图：qc + qp 实测
ax2.scatter(qp_measured, depth_qp, facecolor='none', edgecolor='#6AECE1',
            s=15, linewidth=1.5, label='实测 $q_p$')
ax2.plot(qc, depth_qc, linewidth=1.5, color='#234C6A', label='实测 $q_c$')
ax2.set_xlim(0, 5)
apply_base_style(ax2, xlabel=r'桩端阻力和锥尖阻力 $\mathrm{(MPa)}$',
                 ylabel=r'深度 $\mathrm{(m)}$',
                 invert_y=False, add_tip_label=False, grid=False)
ax2.invert_yaxis()

legend2 = ax2.legend(loc='lower right', frameon=True, fancybox=False,
                     edgecolor='black', facecolor='white', prop=font_cn_legend)
legend2.get_frame().set_linewidth(1.5)

plt.tight_layout()
save(fig, paths.output("5_parameter_analysis", "validation", "zhang_lambda_combined.svg"), dpi=300)
plt.close(fig)

print("Zhang(2020) 验证图绘制完成。")
