import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import rcParams
import os

# ==================== 1. 全局配置 ====================
config = {
    "font.family": 'serif',
    "font.serif": ['Times New Roman'],
    "mathtext.fontset": 'stix',
    "mathtext.rm": 'Times New Roman',
    "mathtext.it": 'Times New Roman:italic',
    "mathtext.bf": 'Times New Roman:bold',
    "axes.unicode_minus": False,
}
rcParams.update(config)

# 输出目录
OUTPUT_DIR = '../2Output/5.parameter_analysis/lam'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================== 2. 读取数据 ====================
df = pd.read_excel('../0Data/2020_zhang/data.xlsx')

qc = df['qc_Mpa'].values
depth_qc = df['depth_m_1'].values

qp_measured = df['qp_Mpa'].values
depth_qp = df['depth_m_2'].values

# 桩径
D = 0.4

# ==================== 美化配置函数 ====================
def apply_base_style(ax, xlabel=None, ylabel=None, title=None, invert_y=True, add_tip_label=True):
    """
    应用基础学术风格美化
    :param ax: matplotlib axes object
    :param xlabel: X轴标签
    :param ylabel: Y轴标签
    :param title: 标题
    :param invert_y: 是否反转Y轴 (深度方向)
    :param add_tip_label: 是否添加桩尖标注
    """
    # 刻度设置
    ax.tick_params(axis='both', which='major', labelsize=12, pad=8, direction='out', width=1.5, length=6)

    ax.grid(False)

    # 设置脊柱 (边框) 线宽
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    # Y轴反转 (深度向下为正)
    if invert_y:
        ax.invert_yaxis()
        # 标注桩尖
        if add_tip_label:
            ax.text(0.05, 0.95, "Pile Tip ($z'=0$)", transform=ax.get_yaxis_transform(),
                    fontsize=12, style='italic', color='black', verticalalignment='top',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.7))

    # # 绘制 z'=0 参考线 (仅在反转Y轴或需要强调0点时绘制)
    # if invert_y:
    #     ax.axhline(0, color='black', linestyle='-', linewidth=1.0)

    # 设置标签和标题
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=12, labelpad=10, fontname='SimSun')
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=12, labelpad=10, fontname='SimSun')
    if title:
        ax.set_title(title, fontsize=12, pad=10)

# ==================== 3. 卷积核函数 ====================
def calculate_z50(rho):
    rho_safe = np.clip(rho, 0.05, 20.0)
    return 2 + 7.5 * rho_safe / np.sqrt(35 + (rho_safe - 4) ** 2)


def calculate_k2(rho):
    rho_safe = np.clip(rho, 0.05, 20.0)
    k2 = np.zeros_like(rho_safe)

    mask_strong = rho_safe >= 1.0
    k2[mask_strong] = 2.0 / (1.0 + rho_safe[mask_strong] ** 2.0)

    mask_weak = rho_safe < 1.0
    k2[mask_weak] = 1.0 + 2.0 * np.abs(np.log(rho_safe[mask_weak]))

    return k2


def calculate_proposed_kernel_continuous(z_prime, rho=1.0, lam=1.0, D=1.0):
    if np.isscalar(rho):
        rho_profile = np.full_like(z_prime, rho, dtype=float)
    else:
        rho_profile = rho

    rho_safe = np.clip(rho_profile, 0.05, 20.0)

    if np.ndim(rho_safe) == 0:
        rho_interface = rho_safe
    else:
        rho_interface = np.max(rho_safe) if np.max(rho_safe) > 1 else np.min(rho_safe)

    z50_val = calculate_z50(rho_interface)

    z_abs = np.abs(z_prime)
    z_eff = np.zeros_like(z_prime)

    # 非对称影响区
    z_eff[z_prime < 0] = z_abs[z_prime < 0] * (1 + lam)
    z_eff[z_prime >= 0] = z_abs[z_prime >= 0] / (1 + lam)

    term = (3.5 * z_eff / (z50_val + 5)) ** 3 + 1
    k1 = (1 / term) ** 2.5

    k2 = calculate_k2(rho_safe)

    w = k1 * k2

    # 在桩端归一化
    idx_tip = np.argmin(np.abs(z_prime))
    if w[idx_tip] != 0:
        w = w / w[idx_tip]
    else:
        w = np.zeros_like(w)

    return np.maximum(w, 0)


# ==================== 4. 计算 qp（ρ 随 qc 变化） ====================
def compute_qp_variable_rho(depth, qc, D=0.4, lam=1.0, window=12):
    qp = np.zeros_like(qc)

    for i in range(len(depth)):
        z_tip = depth[i]
        qc_tip = qc[i]

        # 卷积窗口 ± window*D
        mask = (depth >= z_tip - window * D) & (depth <= z_tip + window * D)
        depth_win = depth[mask]
        qc_win = qc[mask]

        if len(depth_win) < 3:
            qp[i] = qc_tip
            continue

        # 相对坐标
        z_prime = (depth_win - z_tip) / D

        # rho = qc / qc_tip
        rho = qc_win / max(qc_tip, 1e-6)

        # 权重
        w = calculate_proposed_kernel_continuous(
            z_prime=z_prime,
            rho=rho,
            lam=lam,
            D=D
        )

        # 归一化
        dz = np.mean(np.diff(depth_win))
        area = np.trapz(w, dx=dz)
        if area > 1e-10:
            w = w / area

        # 卷积
        qp[i] = np.sum(qc_win * w) * dz

    return qp


# ==================== 5. 不同 λ → 预测区间（不使用 alpha） ====================
lambda_values = [-0.5, 0, 0.5, 2.0]

qp_all = []

for lam in lambda_values:
    qp_pred = compute_qp_variable_rho(depth_qc, qc, D=D, lam=lam, window=12)
    qp_all.append(qp_pred)

qp_all = np.array(qp_all)

# 预测区间
qp_min = np.min(qp_all, axis=0)
qp_max = np.max(qp_all, axis=0)
qp_mean = np.mean(qp_all, axis=0)

# ==================== 合并绘图 ====================
fig, (ax2, ax) = plt.subplots(1, 2, figsize=(10, 6), sharey=True)

# ==================== 左图（预测区间） ====================
ax.fill_betweenx(depth_qc, qp_min, qp_max,
                 color='#BDBDBD99')

ax.plot(qp_mean, depth_qc,
        color='#1F78B4',
        linewidth=1.5,
        label='预测平均值曲线')

# 三组现场数据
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
                   s=15,
                   linewidth=1.5,
                   label=f'传感器 $\mathrm{{{p_col}}}$')

ax.set_xlim(0, 5)
ax.set_ylim(16, 0)

apply_base_style(ax,
                 xlabel=r'桩端阻力 $q_p\ \mathrm{(MPa)}$',
                 ylabel=False,
                 invert_y=True,
                 add_tip_label=False)

# 图例（左图）
from matplotlib.font_manager import FontProperties
font_cn_legend = FontProperties(family='SimSun', size=12)

legend = ax.legend(loc='lower right',
                   frameon=True,
                   fancybox=False,
                   edgecolor='black',
                   facecolor='white',
                   prop=font_cn_legend)

legend.get_frame().set_linewidth(1.5)

# ==================== 右图（qc + qp） ====================
ax2.scatter(qp_measured, depth_qp,
            facecolor='none',
            edgecolor='#6AECE1',
            s=15,
            linewidth=1.5,
            label='实测 $q_p$')

ax2.plot(qc, depth_qc,
         linewidth=1.5,
         color='#234C6A',
         label='实测 $q_c$')

ax2.set_xlim(0, 5)

apply_base_style(ax2,
                 xlabel=r'桩端阻力和锥尖阻力 $\mathrm{(MPa)}$',
                 ylabel=r'深度 $\mathrm{(m)}$',  # 右图不重复Y轴标签
                 invert_y=True,
                 add_tip_label=False)

# 图例（右图）
legend2 = ax2.legend(loc='lower right',
                     frameon=True,
                     fancybox=False,
                     edgecolor='black',
                     facecolor='white',
                     prop=font_cn_legend)

legend2.get_frame().set_linewidth(1.5)

# ==================== 布局与保存 ====================
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'lambda_combined.svg'))

plt.show()