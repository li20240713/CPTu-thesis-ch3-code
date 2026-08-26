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

OUTPUT_DIR = '../2Output/5.parameter_analysis/lam'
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
            ax.text(0.05, 0.95, "Pile Tip ($z'=0$)", transform=ax.get_yaxis_transform(),
                    fontsize=12, style='italic', color='black', verticalalignment='top',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.7))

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
    z_eff[z_prime < 0] = z_abs[z_prime < 0] * (1 + lam)  # lam取1.0
    z_eff[z_prime >= 0] = z_abs[z_prime >= 0] / (1 + lam)

    term = (3.5 * z_eff / (z50_val + 5)) ** 3 + 1
    k1 = (1 / term) ** 2.5

    k2 = calculate_k2(rho_safe)

    w = k1 * k2 # 总的权重

    # 权重归一化
    idx_tip = np.argmin(np.abs(z_prime))
    if w[idx_tip] != 0:
        w = w / w[idx_tip]
    else:
        w = np.zeros_like(w)

    return np.maximum(w, 0)


# ==================== 3. 参数设置 ====================
z_prime = np.linspace(-15, 15, 800)  # 卷积窗口区间
lam_list = [0.0, 0.5, 1.0, 1.5, 2.0]  # 设定的不对称性
rho_val = 1  # 设定的比强度

# ==================== 图1：核函数 ====================
fig1, ax1 = plt.subplots(figsize=(6, 6))

for i, lam in enumerate(lam_list):
    color = custom_colors[i % len(custom_colors)]
    w = calculate_proposed_kernel_continuous(z_prime, rho=rho_val, lam=lam)
    ax1.plot(w, z_prime, color=color, linewidth=1.5, label=rf"$\lambda={lam}$")

# 应用美化样式
apply_base_style(ax1,
                 xlabel=r"归一化权重 $w(z)/w(z_{tip})$",
                 ylabel=r"归一化深度 $z' = (z - z_{tip})/D$",
                 invert_y=True, add_tip_label=True)

# 设定图1范围
ax1.set_xlim(0, 1)
ax1.set_ylim(15, -5)

# 图例调整
legend1 = ax1.legend(frameon=True, fancybox=False, edgecolor='black', loc='best')
if legend1:
    legend1.get_frame().set_linewidth(1.5)
    legend1.get_frame().set_facecolor('white')
    legend1.get_frame().set_alpha(0.9)

plt.tight_layout()
save_path_1 = os.path.join(OUTPUT_DIR, '1_figure1_kernel.svg')
plt.savefig(save_path_1, bbox_inches='tight')


print("绘图完成！已保存以下SVG文件：")
print("- 1_figure1_kernel.svg (带桩尖标注和深度反转)")
