"""
validate_lehane.py — 验证本文方法对 Lehane(1994) 黏土场地锥/桩端阻力数据的适用性。

核函数与公式全部统一来自 methods.proposed / methods.utils，禁止在脚本内重复定义。
输出：2Output/5_parameter_analysis/validation/lehane_qp_convolution_analysis.svg
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

from methods.plot_style import set_style, apply_base_style, label_panel, save
from methods.proposed_legacy import (
    calculate_lambda_from_rho,
    proposed_kernel,
)
from methods.utils import smooth_series
import paths

set_style()

# 卷积窗口统一为「直径倍数」约定：window = WINDOW_DIAMETERS × 桩径(锥径)
# Lehane 用锥径 D_CONST=0.102 m，Zhang 用桩径 D=0.4 m，两脚本统一取 15× 直径。
WINDOW_DIAMETERS = 15

# ==================== 1. 数据读取 ====================
file_path = paths.data("Lehane_1994", "Lehane1994.xlsx")
df = pd.read_excel(file_path)

qc = df[['depth3', 'qc']].dropna().rename(columns={'depth3': 'Depth'})
u2 = df[['depth4', 'u2']].dropna().rename(columns={'depth4': 'Depth'})

qc_u2 = pd.merge(qc, u2, on='Depth', how='outer').sort_values('Depth')
qc_u2[['qc', 'u2']] = qc_u2[['qc', 'u2']].interpolate()

# ==================== 2. su 计算（Nke 法）====================
a_ratio, M, delta_c_deg = 0.632, 1.17, 28.5

qc_u2['qt'] = qc_u2['qc'] + (1 - a_ratio) * qc_u2['u2']
Nke = (2 / M + 4 / 3) * (1 + np.sqrt(3) * np.tan(np.radians(delta_c_deg)))
qc_u2['su_calc'] = (qc_u2['qt'] - qc_u2['u2']) / Nke

# ==================== 3. 数据平滑 ====================
for col in ['qc', 'u2', 'qt', 'su_calc']:
    qc_u2[col] = smooth_series(qc_u2[col].values)

depth_arr = qc_u2['Depth'].values
qc_arr = qc_u2['qc'].values
su_arr = qc_u2['su_calc'].values

# ==================== 4. 卷积计算（本文方法核）====================
D_CONST = 0.102
qp_pred = np.zeros_like(qc_arr)
lam_recorded = np.zeros_like(qc_arr)
rho_recorded = np.zeros_like(qc_arr)
quality_flag = np.ones_like(qc_arr)

for i in range(len(depth_arr)):
    z_tip = depth_arr[i]
    qc_tip = qc_arr[i]

    window_size = max(WINDOW_DIAMETERS * D_CONST, 1.0)
    mask = (depth_arr >= z_tip - window_size) & (depth_arr <= z_tip + window_size)

    z_win = depth_arr[mask]
    qc_win = qc_arr[mask]

    if len(z_win) < 5:
        qp_pred[i] = qc_tip
        quality_flag[i] = 0
        continue

    z_prime = (z_win - z_tip) / D_CONST
    rho = qc_win / max(qc_tip, 1e-6)

    rho_mean = np.mean(rho)
    rho_recorded[i] = rho_mean

    # λ 改为逐点：由局部 ρ 在每个窗口深度点各自推导（见 proposed_kernel）；
    # 此处仅记录逐点 λ 的均值作为代表值。
    lam_repr = float(np.mean(calculate_lambda_from_rho(rho)))
    lam_recorded[i] = lam_repr

    # 核函数（原始 k1·k2，未归一化），与原文卷积循环内 ∑w 归一化一致；
    # lam=None → 核内部按逐点 ρ 推导 λ
    w = proposed_kernel(z_prime, rho, lam=None, D=D_CONST, normalize="none")

    if np.sum(w) > 1e-10:
        qp_pred[i] = np.sum(qc_win * w) / np.sum(w)
    else:
        qp_pred[i] = qc_tip
        quality_flag[i] = 0

# 二次平滑 qp（与原文一致）
qp_pred = smooth_series(qp_pred)

qc_u2['qp_pred'] = qp_pred
qc_u2['rho'] = rho_recorded
qc_u2['lam'] = lam_recorded


# ==================== 5. 实验数据 ====================
qb1 = df[['depth1', 'qb1']].dropna().rename(columns={'depth1': 'Depth'})
qb2 = df[['depth2', 'qb2']].dropna().rename(columns={'depth2': 'Depth'})
qb_range_df = pd.merge(qb1, qb2, on='Depth', how='outer').sort_values('Depth')
qb_range_df[['qb1', 'qb2']] = qb_range_df[['qb1', 'qb2']].interpolate()

su1 = df[['depth5', 'su1']].dropna().rename(columns={'depth5': 'Depth'})
su3 = df[['depth7', 'su3']].dropna().rename(columns={'depth7': 'Depth'})
su_range_df = pd.merge(su1, su3, on='Depth', how='outer').sort_values('Depth')
su_range_df[['su1', 'su3']] = su_range_df[['su1', 'su3']].interpolate()

# ==================== 5.5 定量误差指标（预测 qp vs 实测 qb 区间）====================
# 将预测 qp_pred 插值到实测 qb 深度，与区间中线 qb_center 比对；
# 同时统计预测落入实测区间 [qb1, qb2] 的覆盖率（coverage）。
qb_center = (qb_range_df['qb1'].values + qb_range_df['qb2'].values) / 2.0
qb_depths = qb_range_df['Depth'].values
qp_on_qb = np.interp(qb_depths, depth_arr, qp_pred)        # depth_arr 已升序
qb1_v = qb_range_df['qb1'].values
qb2_v = qb_range_df['qb2'].values
valid = np.isfinite(qp_on_qb) & np.isfinite(qb_center)
yt = qb_center[valid]
yp = qp_on_qb[valid]
rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
mae = float(np.mean(np.abs(yp - yt)))
# R² 采用 Pearson 相关系数平方（趋势一致性）；朴素 1-SS_res/SS_tot 在有系统性偏置时会为负，
# 此处预测 qp 相对实测 qb 存在约 85 kPa 系统偏置，故改用趋势 R² 更诚实。
r = float(np.corrcoef(yp, yt)[0, 1]) if yp.size > 2 else float('nan')
r2 = r * r
bias = float(np.mean(yp - yt))          # 系统偏置（预测 − 实测），kPa
nrmse = rmse / (float(yt.max() - yt.min())) if (yt.max() - yt.min()) > 1e-9 else float('nan')
coverage = float(np.mean((yp >= qb1_v[valid]) & (yp <= qb2_v[valid])))
print(f"[Lehane] NRMSE={nrmse:.3f}  R²(trend)={r2:.3f}  MAE={mae:.1f} kPa  "
      f"Bias={bias:.1f} kPa  Coverage={coverage:.1%}")

# ==================== 6. 绘图 ====================
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10, 5), sharey=True)

main_blue = '#2F5597'
soft_blue = '#6C8EBF'
exp_color = '#BDBDBD'

# (a) qt / u2
ax1.plot(qc_u2['qt'], qc_u2['Depth'], color=main_blue, lw=1.5, label=r'$q_t$')
ax1.plot(qc_u2['u2'], qc_u2['Depth'], color=soft_blue, lw=1.5, ls='--', label=r'$u_2$')
ax1.set_xlim(50, 550)
ax1.set_xticks(np.arange(50, 551, 100))
ax1.set_ylim(6, 0)
apply_base_style(ax1,
                 xlabel=r'锥尖阻力和孔压 $\mathrm{(kPa)}$',
                 ylabel=r'深度 $\mathrm{(m)}$',
                 invert_y=False, add_tip_label=False, grid=False)
label_panel(ax1, "(a)", loc="tl")

# (b) su
ax2.plot(qc_u2['su_calc'], qc_u2['Depth'], color=main_blue, lw=1.5, label=r'$N_{ke}$法')
ax2.fill_betweenx(su_range_df['Depth'], su_range_df['su1'], su_range_df['su3'],
                  color=exp_color, alpha=0.8, label='室内实验')
ax2.set_xlim(0, 40)
apply_base_style(ax2,
                 xlabel=r'不排水抗剪强度 $\mathrm{(kPa)}$',
                 invert_y=False, add_tip_label=False, grid=False)
label_panel(ax2, "(b)", loc="tl")

# (c) qc / qp vs 实验
ax3.plot(qc_u2['qc'], qc_u2['Depth'], color='gray', lw=1.5, label=r'原始值 $q_c$')
ax3.plot(qc_u2['qp_pred'], qc_u2['Depth'], color='red', lw=1.5, label=r'预测值 $q_p$')
ax3.fill_betweenx(qb_range_df['Depth'], qb_range_df['qb1'], qb_range_df['qb2'],
                  color=exp_color, alpha=0.8, label='现场实验')
ax3.set_xlim(100, 500)
apply_base_style(ax3,
                 xlabel=r'锥尖阻力与桩端阻力 $\mathrm{(kPa)}$',
                 invert_y=False, add_tip_label=False, grid=False)
label_panel(ax3, "(c)", loc="tl")

# 定量误差指标文本框（英文/数字，避免中文缺字）
metrics_text = (f"NRMSE = {nrmse:.2f}\n"
                f"R$^2$ (trend) = {r2:.2f}\n"
                f"MAE = {mae:.0f} kPa\n"
                f"Bias = {bias:.0f} kPa\n"
                f"Coverage = {coverage:.0%}")
ax3.text(0.04, 0.96, metrics_text, transform=ax3.transAxes,
         ha='left', va='top', fontsize=10,
         fontproperties=FontProperties(family='Times New Roman'),
         bbox=dict(facecolor='white', edgecolor='black', linewidth=1.0, alpha=0.85))

font_cn_legend = FontProperties(family='SimSun', size=12)
for ax in (ax1, ax2, ax3):
    legend = ax.legend(loc='lower left', frameon=True, fancybox=False,
                       edgecolor='black', prop=font_cn_legend)
    legend.get_frame().set_linewidth(1.5)

plt.tight_layout()
save(fig, paths.output("04_标定与验证", "Fig11_Lehane_validation.svg"), dpi=300)
plt.close(fig)

print("Lehane(1994) 验证图绘制完成。")
