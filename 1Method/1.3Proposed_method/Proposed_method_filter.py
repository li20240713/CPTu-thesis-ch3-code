import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import matplotlib.ticker as ticker
import os

# ============================================================
# 1. 全局绘图配置（论文风格）
# ============================================================
config = {
    "font.family": 'serif',                  # 使用衬线字体（论文标准）
    "font.serif": ['Times New Roman'],       # 主字体
    "mathtext.fontset": 'stix',              # 数学公式字体（与Times兼容）
    "mathtext.rm": 'Times New Roman',
    "mathtext.it": 'Times New Roman:italic',
    "mathtext.bf": 'Times New Roman:bold',
    "axes.unicode_minus": False,             # 负号正常显示
}
rcParams.update(config)

# 统一配色（蓝色系为主，适合论文）
custom_colors = ['#1C4D8D', '#2B6CB0', '#088395', '#6B4C9A', '#9B5DE0']


# ============================================================
# 2. 输出路径配置
# ============================================================
output_dir = '../../2Output/Proposed_method'
os.makedirs(output_dir, exist_ok=True)
print(f"图片将保存至：{os.path.abspath(output_dir)}")


# ============================================================
# 3. 基础绘图风格函数（统一所有图的外观）
# ============================================================
def apply_base_style(ax, xlabel=None, ylabel=None, title=None):
    """
    统一坐标轴风格：
    - 轴线加粗
    - 刻度向外
    - 无网格（论文更简洁）
    - 深度方向向下（岩土习惯）
    """

    # 刻度设置
    ax.tick_params(axis='both', which='major',
                   labelsize=12, pad=8,
                   direction='out', width=1.5, length=6)

    ax.grid(False)

    # 坐标轴边框加粗
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    # 深度方向：向下为正
    ax.invert_yaxis()

    # 标注桩尖位置
    ax.axhline(0, color='black', linestyle='-', linewidth=1.0)

    # 标签设置
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=12, labelpad=10, fontname='SimSun')
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=12, labelpad=10, fontname='SimSun')
    if title:
        ax.set_title(title, fontsize=12, pad=10)

    # 在左上角标注桩尖
    ax.text(0.02, 0.95, "桩尖 ($z'=0$)",
            transform=ax.get_yaxis_transform(),
            fontsize=12, fontname='SimSun',
            verticalalignment='top')


# ============================================================
# 4. Proposed 方法核心函数
# ============================================================
def calculate_z50(rho_interface):
    """
    计算特征长度 z50
    物理意义：卷积核影响范围的尺度控制参数
    """
    return 2 + 7.5 * rho_interface / np.sqrt(35 + (rho_interface - 4) ** 2)


def calculate_proposed_kernel_continuous(z_prime, rho=1.0, lam=0, D=1.0):
    """
    Proposed Method 卷积核

    主要步骤：
    1. 确定代表强度比 rho_interface
    2. 计算特征长度 z50
    3. 构建几何核 k1（含非对称项 λ）
    4. 构建强度修正 k2
    5. 在锥尖处归一化（w(z'=0)=1）
    """

    # ---------- 1. 处理 rho 输入 ----------
    if np.isscalar(rho):
        rho_profile = np.full_like(z_prime, rho, dtype=float)
    else:
        rho_profile = np.asarray(rho, dtype=float)

    rho_safe = np.clip(rho_profile, 0.05, 20.0)

    # ---------- 2. 确定代表强度比 ----------
    rho_max = np.max(rho_safe)
    rho_min = np.min(rho_safe)
    rho_interface = rho_max if rho_max > 1 else rho_min

    if rho_interface <= 0:
        rho_interface = 1.0

    # ---------- 3. 特征长度 ----------
    z50_val = calculate_z50(rho_interface)
    L_eff = z50_val * D

    print(f"rho={rho}, lambda={lam} -> z50={z50_val:.2f}, L_eff={L_eff:.2f}")

    # ---------- 4. 非对称距离修正 ----------
    # 上方：拉长（衰减更快）
    # 下方：压缩（衰减更慢）
    z_abs = np.abs(z_prime)
    z_effective = np.zeros_like(z_prime)

    mask_up = z_prime < 0
    mask_down = z_prime >= 0

    z_effective[mask_up] = z_abs[mask_up] * (1 + lam)
    z_effective[mask_down] = z_abs[mask_down] / (1 + lam)

    # ---------- 5. 几何核 k1 ----------
    term = (3.5 * z_effective / (z50_val + 5.0)) ** 3 + 1.0
    k1 = (1.0 / term) ** 2.5

    # ---------- 6. 强度修正 k2 ----------
    k2 = np.ones_like(z_prime)

    # 强层（ρ ≥ 1）
    mask_strong = rho_safe >= 1.0
    if np.any(mask_strong):
        k2[mask_strong] = 2.0 / (1.0 + rho_safe[mask_strong] ** 2.0)

    # 弱层（ρ < 1）
    mask_weak = rho_safe < 1.0
    if np.any(mask_weak):
        k2[mask_weak] = 1.0 + 2.0 * np.abs(np.log(rho_safe[mask_weak]))

    # ---------- 7. 合成权重 ----------
    weights = k1 * k2

    # ---------- 8. 锥尖归一化 ----------
    idx_tip = np.argmin(np.abs(z_prime))
    w_tip = weights[idx_tip]

    if w_tip > 1e-10:
        weights_norm = weights / w_tip
    else:
        # 防止数值异常
        max_w = np.max(weights)
        weights_norm = weights / max_w if max_w > 1e-10 else weights

    return np.maximum(weights_norm, 0)


# ============================================================
# 5. 经典方法（用于对比）
# ============================================================

def begemann_filter(z_prime):
    """
    Begemann (1969)：
    简单截断模型（硬边界）
    上部 8D，下部 3.5D
    """
    w = np.zeros_like(z_prime)

    mask_up = (z_prime >= -8.0) & (z_prime < 0)
    mask_down = (z_prime >= 0) & (z_prime <= 3.5)

    w[mask_up] = 1.0
    w[mask_down] = 1.0

    return w


def tl2025_filter_weights(z_prime, rho=1.0):
    """
    Tian & Lehane (2025)：
    连续衰减模型（但存在界面不连续问题）
    """
    rho_safe = np.clip(rho, 1e-6, 1e6)

    z50_val = 4.0 * np.exp(rho_safe / 2.0) - 2.5 * rho_safe ** 4.0
    z50_val = np.maximum(z50_val, 4.0)

    w1 = (1.0 / (1.0 + (np.abs(z_prime) / z50_val) ** 2.0)) ** 2.0

    w2 = np.where(
        rho_safe >= 1.0,
        np.sqrt(2.0 / (1.0 + rho_safe ** 2.0)),
        1.0 - 2.0 * np.log(rho_safe)
    )

    wc = w1 * w2

    # 锥尖归一化
    idx_tip = np.argmin(np.abs(z_prime))
    w_tip = wc[idx_tip]
    if w_tip > 1e-10:
        wc = wc / w_tip

    return wc

def bd2018_filter_weights(z_prime, rho,
                          z50_ref=4.2,
                          mz=3.0,
                          m50=0.5,
                          mq=2.0):
    """
    Boulanger & DeJong (2018) 卷积核

    特点：
    - 分段函数（C1, C2）体现上下不对称
    - z50随ρ变化（通过A控制）
    - 最终采用积分归一化（∑w=1）
    """

    # ---------- 1. 分段系数 C1 ----------
    C1 = np.where(
        z_prime >= 0,
        1.0,
        np.where(
            z_prime >= -4.0,
            1.0 + z_prime / 8.0,
            0.5
        )
    )

    # ---------- 2. 分段系数 C2 ----------
    C2 = np.where(z_prime >= 0, 1.0, 0.8)

    # ---------- 3. 强度比 ----------
    rho_safe = np.clip(rho, 1e-6, 1e6)

    # ---------- 4. A参数（控制z50变化） ----------
    A = 1.0 - 1.0 / (1.0 + rho_safe ** (-m50))

    # ---------- 5. 动态 z50 ----------
    z50_dynamic = 1.0 + A * (2.0 * z50_ref * C2 - 2.0)
    z50_dynamic = np.maximum(z50_dynamic, 1e-6)

    # ---------- 6. 几何核 ----------
    w1 = C1 / (1.0 + (np.abs(z_prime) / z50_dynamic) ** mz)

    # ---------- 7. 强度修正 ----------
    w2 = np.sqrt(2.0 / (1.0 + rho_safe ** mq))

    # ---------- 8. 合成 ----------
    wc = w1 * w2

    # ---------- 9. 归一化（积分=1） ----------
    idx_tip = np.argmin(np.abs(z_prime))
    w_tip = wc[idx_tip]

    if w_tip > 1e-10:
        wc_norm = wc / w_tip
    else:
        wc_norm = wc

    return wc_norm

# ============================================================
# 6. 数据准备
# ============================================================

z_prime = np.linspace(-25, 25, 3001)  # 归一化深度范围

# ============================================================
# 7. 绘图
# ============================================================
fig, ax = plt.subplots(figsize=(6, 6))

apply_base_style(
    ax,
    xlabel=r"归一化权重 $w(z)/w(z_{tip})$",
    ylabel=r"归一化深度 $h$"
)

# --- Begemann ---
w_begemann = begemann_filter(z_prime)
ax.plot(w_begemann, z_prime,
        linestyle='--', linewidth=1.5,
        color='#303F9F',
        label="$\mathrm{Begemann}$法")

# --- B&D 2018 ---
w_bd2018 = bd2018_filter_weights(z_prime, rho=1.0)
ax.plot(w_bd2018, z_prime,
        linestyle='-.', linewidth=1.5,
        color='#2B6CB0',
        label="$\mathrm{B&D2018}$法")


# --- T&L 2025 ---
w_tl2025 = tl2025_filter_weights(z_prime, rho=1.0)
ax.plot(w_tl2025, z_prime,
        linestyle='--', linewidth=1.5,
        color='#DC3C22',
        label="$\mathrm{T&L2025}$法")

# --- Proposed ---
rho_val = 1
lam_val = 0.5
w_proposed = calculate_proposed_kernel_continuous(
    z_prime,
    rho=rho_val,
    lam=lam_val,
    D=1.0
)

ax.plot(w_proposed, z_prime,
        linestyle='-', linewidth=1.5,
        color=custom_colors[0],
        label="本文方法")

# 坐标轴范围
ax.set_ylim(12, -12)
ax.set_yticks(np.arange(12, -13, -4))
ax.set_xlim(0, 1.05)

from matplotlib.font_manager import FontProperties

font_cn_legend = FontProperties(family='SimSun', size=12)
# 图例
legend = ax.legend(
    loc='lower right',
    frameon=True,
    fancybox=False,
    edgecolor='black',
    prop=font_cn_legend
)
legend.get_frame().set_linewidth(1.5)

fig.tight_layout(pad=1)

# ============================================================
# 8. 保存图像
# ============================================================
save_path = os.path.join(output_dir, '1_Fig1_Kernel_Comparison_Continuous.svg')

plt.show()

fig.savefig(save_path, dpi=300, bbox_inches='tight', format='svg')
print(f"✓ 图 1 已生成：{save_path}")

plt.close(fig)