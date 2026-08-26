import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import rcParams
from scipy.signal import savgol_filter
import os

# ==================== 1. 全局配置 ====================
config = {
    "font.family": 'serif',
    "font.serif": ['Times New Roman'],
    "mathtext.fontset": 'stix',
    "axes.unicode_minus": False,
}
rcParams.update(config)

OUTPUT_DIR = '../2Output/5.parameter_analysis/lam'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================== 2. 平滑函数 ====================
def smooth_series(y, window=11, poly=2):
    if len(y) < window:
        return y
    return savgol_filter(y, window_length=window, polyorder=poly)

# ==================== 3. 核函数 ====================
def calculate_z50(rho):
    rho_safe = np.clip(rho, 0.05, 20.0)
    return 2 + 7.5 * rho_safe / np.sqrt(35 + (rho_safe - 4) ** 2)

def calculate_k2(rho):
    rho_safe = np.clip(rho, 0.05, 20.0)
    k2 = np.zeros_like(rho_safe, dtype=float)

    mask_strong = rho_safe >= 1.0
    k2[mask_strong] = 2.0 / (1.0 + rho_safe[mask_strong] ** 2.0)

    mask_weak = rho_safe < 1.0
    k2[mask_weak] = 1.0 + 2.0 * np.abs(np.log(rho_safe[mask_weak]))

    return k2

def calculate_lambda_from_rho(rho):
    rho_safe = np.clip(np.asarray(rho, dtype=float), 0.05, 20.0)
    return -2 + 6 * np.exp(-3 * (rho_safe - 1.0) ** 3)

def calculate_kernel(z_prime, rho, lam):
    rho_safe = np.clip(np.asarray(rho, dtype=float), 0.05, 20.0)

    rho_interface = np.max(rho_safe) if np.max(rho_safe) > 1 else np.min(rho_safe)
    z50_val = calculate_z50(rho_interface)

    z_abs = np.abs(z_prime)
    z_eff = np.zeros_like(z_prime, dtype=float)

    mask_up = z_prime < 0
    mask_down = z_prime >= 0

    z_eff[mask_up] = z_abs[mask_up] * (1 + lam)
    z_eff[mask_down] = z_abs[mask_down] / (1 + lam)

    term = (3.5 * z_eff / (z50_val + 5)) ** 3 + 1
    k1 = (1.0 / term) ** 2.5

    k2 = calculate_k2(rho_safe)

    return np.maximum(k1 * k2, 0)

# ==================== 4. 数据读取 ====================
file_path = '../0Data/Lehane_1994/Lehane1994.xlsx'
df = pd.read_excel(file_path)

qc = df[['depth3', 'qc']].dropna().rename(columns={'depth3': 'Depth'})
u2 = df[['depth4', 'u2']].dropna().rename(columns={'depth4': 'Depth'})

qc_u2 = pd.merge(qc, u2, on='Depth', how='outer').sort_values('Depth')
qc_u2[['qc', 'u2']] = qc_u2[['qc', 'u2']].interpolate()

# ==================== 5. su计算 ====================
a_ratio, M, delta_c_deg = 0.632, 1.17, 28.5

qc_u2['qt'] = qc_u2['qc'] + (1 - a_ratio) * qc_u2['u2']
Nke = (2 / M + 4 / 3) * (1 + np.sqrt(3) * np.tan(np.radians(delta_c_deg)))
qc_u2['su_calc'] = (qc_u2['qt'] - qc_u2['u2']) / Nke

# ==================== 6. 数据平滑 ====================
for col in ['qc', 'u2', 'qt', 'su_calc']:
    qc_u2[col] = smooth_series(qc_u2[col].values)

depth_arr = qc_u2['Depth'].values
qc_arr = qc_u2['qc'].values
su_arr = qc_u2['su_calc'].values

# ==================== 7. 卷积计算 ====================
D_CONST = 0.102
qp_pred = np.zeros_like(qc_arr)
lam_recorded = np.zeros_like(qc_arr)
rho_recorded = np.zeros_like(qc_arr)
quality_flag = np.ones_like(qc_arr)

for i in range(len(depth_arr)):
    z_tip = depth_arr[i]
    qc_tip = qc_arr[i]

    window_size = max(15 * D_CONST, 1.0)
    mask = (depth_arr >= z_tip - window_size) & (depth_arr <= z_tip + window_size)

    z_win = depth_arr[mask]
    qc_win = qc_arr[mask]
    su_win = su_arr[mask]

    if len(z_win) < 5:
        qp_pred[i] = qc_tip
        quality_flag[i] = 0
        continue

    z_prime = (z_win - z_tip) / D_CONST
    rho = qc_win / max(qc_tip, 1e-6)

    rho_mean = np.mean(rho)
    rho_recorded[i] = rho_mean

    lam = calculate_lambda_from_rho(rho_mean)
    lam_recorded[i] = lam

    w = calculate_kernel(z_prime, rho, lam)

    if np.sum(w) > 1e-10:
        qp_pred[i] = np.sum(qc_win * w) / np.sum(w)
    else:
        qp_pred[i] = qc_tip
        quality_flag[i] = 0

# 平滑 qp
qp_pred = smooth_series(qp_pred)

qc_u2['qp_pred'] = qp_pred
qc_u2['rho'] = rho_recorded
qc_u2['lam'] = lam_recorded

# ==================== 8. 实验数据 ====================
qb1 = df[['depth1', 'qb1']].dropna().rename(columns={'depth1': 'Depth'})
qb2 = df[['depth2', 'qb2']].dropna().rename(columns={'depth2': 'Depth'})
qb_range_df = pd.merge(qb1, qb2, on='Depth', how='outer').sort_values('Depth')
qb_range_df[['qb1', 'qb2']] = qb_range_df[['qb1', 'qb2']].interpolate()

su1 = df[['depth5', 'su1']].dropna().rename(columns={'depth5': 'Depth'})
su3 = df[['depth7', 'su3']].dropna().rename(columns={'depth7': 'Depth'})
su_range_df = pd.merge(su1, su3, on='Depth', how='outer').sort_values('Depth')
su_range_df[['su1', 'su3']] = su_range_df[['su1', 'su3']].interpolate()

# ==================== 9. 绘图 ====================
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10, 5), sharey=True)

main_blue = '#2F5597'
soft_blue = '#6C8EBF'
exp_color = '#BDBDBD'

# (a)
ax1.plot(qc_u2['qt'], qc_u2['Depth'], color=main_blue, lw=1.5, label=r'$q_t$')
ax1.plot(qc_u2['u2'], qc_u2['Depth'], color=soft_blue, lw=1.5, ls='--', label=r'$u_2$')
ax1.set_xlim(50, 550)
ax1.set_xticks(np.arange(50, 551, 100))
ax1.set_ylim(6, 0)
ax1.set_xlabel(r'锥尖阻力和孔压 $\mathrm{(kPa)}$', fontname='SimSun')
ax1.set_ylabel(r'深度 $\mathrm{(m)}$', fontname='SimSun')

ax1.text(0.03, 0.97, '(a)', transform=ax1.transAxes, va='top')
ax1.grid(False)

# (b)
ax2.plot(qc_u2['su_calc'], qc_u2['Depth'], color=main_blue, lw=1.5, label=r'$N_{ke}$法')
ax2.fill_betweenx(su_range_df['Depth'], su_range_df['su1'], su_range_df['su3'],
                  color=exp_color, alpha=0.8, label='室内实验')
ax2.set_xlim(0, 40)
ax2.set_xlabel(r'不排水抗剪强度 $\mathrm{(kPa)}$', fontname='SimSun')

ax2.text(0.03, 0.97, '(b)', transform=ax2.transAxes, va='top')
ax2.grid(False)

# (c)
ax3.plot(qc_u2['qc'], qc_u2['Depth'], color='gray', lw=1.5, label=r'原始值 $q_c$')
ax3.plot(qc_u2['qp_pred'], qc_u2['Depth'], color='red', lw=1.5, label=r'预测值 $q_p$')


ax3.fill_betweenx(qb_range_df['Depth'], qb_range_df['qb1'], qb_range_df['qb2'],
                  color=exp_color, alpha=0.8, label='现场实验')

ax3.set_xlim(100, 500)
ax3.set_xlabel(r'锥尖阻力与桩端阻力 $\mathrm{(kPa)}$', fontname='SimSun')

ax3.text(0.03, 0.97, '(c)', transform=ax3.transAxes, va='top')
ax3.grid(False)

from matplotlib.font_manager import FontProperties
font_cn_legend = FontProperties(family='SimSun', size=12)

for ax in (ax1, ax2, ax3):
    ax.tick_params(axis='both', which='major', labelsize=12, pad=8, direction='out', width=1.5, length=6)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    legend = ax.legend(loc='lower left', frameon=True, fancybox=False, edgecolor='black', prop=font_cn_legend)
    legend.get_frame().set_linewidth(1.5)


plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'qp_convolution_analysis.svg'), dpi=300)
plt.show()