import numpy as np
import matplotlib.pyplot as plt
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

# 创建输出目录

OUTPUT_DIR = '../2Output/5.parameter_analysis/rho'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 配色方案
custom_colors = ['#1C4D8D', '#2B6CB0', '#088395', '#6B4C9A', '#9B5DE0']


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
            ax.text(0.04, 0.95, "桩尖 ($z'=0$)", transform=ax.get_yaxis_transform(),
                    fontsize=12, style='italic', fontname='SimSun', color='black', verticalalignment='top',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0))

    # 绘制 z'=0 参考线 (仅在反转Y轴或需要强调0点时绘制)
    if invert_y:
        ax.axhline(0, color='black', linestyle='-', linewidth=1.0)

    # 设置标签和标题
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=12, fontname='SimSun', labelpad=10)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=12, fontname='SimSun', labelpad=10)
    if title:
        ax.set_title(title, fontsize=12, pad=10)


# ==================== 2. 函数定义 ====================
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

    rho_safe = np.clip(rho_profile, 0.05, 20.0)  # 比强度的范围在0.05到20

    # 防止 rho_safe 全为标量时 max/min 出错
    if np.ndim(rho_safe) == 0:
        rho_interface = rho_safe
    else:
        rho_interface = np.max(rho_safe) if np.max(rho_safe) > 1 else np.min(rho_safe)

    z50_val = calculate_z50(rho_interface)

    z_abs = np.abs(z_prime)
    z_eff = np.zeros_like(z_prime)

    # 设定不对称性 通过lam
    z_eff[z_prime < 0] = z_abs[z_prime < 0] * (1 + lam)
    z_eff[z_prime >= 0] = z_abs[z_prime >= 0] / (1 + lam)

    term = (3.5 * z_eff / (z50_val + 5)) ** 3 + 1
    k1 = (1 / term) ** 2.5

    k2 = calculate_k2(rho_safe)

    w = k1 * k2  # 总的权重

    # 权重归一化
    idx_tip = np.argmin(np.abs(z_prime))
    if w[idx_tip] != 0:
        w = w / w[idx_tip]
    else:
        w = np.zeros_like(w)

    return np.maximum(w, 0)


# ==================== 3. 参数设置 ====================
z_prime = np.linspace(-15, 15, 800)  # 卷积窗口区间
rho_list = [1.0, 2.0, 4.0, 6.0, 8.0] # 设定的比强度列
lam_val = 0  # 设定的不对称系数

# ==================== 图1：核函数 ====================
fig1, ax1 = plt.subplots(figsize=(6, 6))

for i, rho in enumerate(rho_list):
    color = custom_colors[i % len(custom_colors)]
    w = calculate_proposed_kernel_continuous(z_prime, rho=rho, lam=lam_val)
    ax1.plot(w, z_prime, color=color, linewidth=1.5, label=rf"$\rho={rho}$")

# 应用美化样式
apply_base_style(ax1,
                 xlabel=r"归一化权重 $w(z)/w(z_{tip})$",
                 ylabel=r"归一化深度 $z' = (z - z_{tip})/D$",
                 invert_y=True, add_tip_label=True)

# 设定图1范围
ax1.set_xlim(0, 1)
ax1.set_ylim(12, -12)
ax1.set_yticks(np.arange(12, -13, -4))

# 图例调整
legend1 = ax1.legend(frameon=True, fancybox=False, edgecolor='black', loc='best')
if legend1:
    legend1.get_frame().set_linewidth(1.5)
    legend1.get_frame().set_facecolor('white')
    legend1.get_frame().set_alpha(0.9)

plt.tight_layout()
save_path_1 = os.path.join(OUTPUT_DIR, '1_figure1_kernel.svg')
plt.savefig(save_path_1, bbox_inches='tight')

# ==================== 图2：rho - z50 ====================
rho_vals = np.linspace(0.05, 20, 400)
z50_vals = calculate_z50(rho_vals)  # 特征距离

fig2, ax2 = plt.subplots(figsize=(6, 5))

# 设定坐标轴范围
ax2.set_xlim(0, 20)
ax2.set_ylim(0, 20)

ax2.grid(False)
lam = 0.5
ax2.plot(rho_vals, z50_vals, color=custom_colors[0], linewidth=1.5, linestyle='-', label=r'$h_{50}$')
ax2.plot(rho_vals, z50_vals/(1 + lam), color=custom_colors[2], linewidth=1.5, linestyle='--', label=r'$h^+$')
ax2.plot(rho_vals, z50_vals*(1 + lam), color=custom_colors[3], linewidth=1.5, linestyle='--', label=r'$h^-$')

ax2.legend(
    loc='best',
    frameon=True,  # 显示外框
    fancybox=False,  # 变成方框
    edgecolor='black',  # 边框颜色
    fontsize =12
).get_frame().set_linewidth(1.5)

# 应用美化样式
apply_base_style(ax2,
                 xlabel=r"比强度 $\rho$",
                 ylabel="归一化的影响区域范围",
                 invert_y=False,
                 add_tip_label=False)

plt.tight_layout()
save_path_2 = os.path.join(OUTPUT_DIR, '2_figure2_Z50.svg')
plt.savefig(save_path_2, bbox_inches='tight')

# ==================== 图3：rho - k2 ====================
k2_vals = calculate_k2(rho_vals)  # 强度调整项

fig3, ax3 = plt.subplots(figsize=(6, 5))
ax3.plot(rho_vals, k2_vals, color=custom_colors[2], linewidth=1.5)

ax3.set_xlim(0, 10)
ax3.set_ylim(0, 5)

# ax3.axvline(1, color='black', linestyle='--', linewidth=1.0)

# 应用美化样式
apply_base_style(ax3,
                 xlabel=r"比强度 $\rho$",
                 ylabel=r"强度修正项 $k_2$",
                 invert_y=False,
                 add_tip_label=False)

# 无网格
ax3.grid(False)

plt.tight_layout()
save_path_3 = os.path.join(OUTPUT_DIR, '3_figure3_k2.svg')
plt.savefig(save_path_3, bbox_inches='tight')

# ==================== 最后统一显示所有图片 ====================
plt.close()

print("绘图完成！已保存以下SVG文件：")
print("- 1_figure1_kernel.svg (带桩尖标注和深度反转)")
print("- 2_figure2_z50.svg (标准坐标系)")
print("- 3_figure3_k2.svg (标准坐标系)")