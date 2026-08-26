import numpy as np
import matplotlib.pyplot as plt
import os

# ========== 字体与样式配置 ==========
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'stix'


# ===================================
# 模型 1: 2TL2025 convolution kernel
# ===================================
def tl2025_filter_weights(z_prime, rho, mz=2.0, mq=2.0):
    rho_safe = np.clip(rho, 1e-6, 1e6)
    # 计算 z50 动态参数
    z50 = 4.0 * np.exp(rho_safe / 2.0) - 2.5 * rho_safe ** 4.0
    z50 = np.maximum(z50, 4.0)

    w1 = (1.0 / (1.0 + (np.abs(z_prime) / z50) ** mz)) ** 2.0
    w2 = np.where(
        rho_safe >= 1.0,
        np.sqrt(2.0 / (1.0 + rho_safe ** mq)),
        1.0 - 2.0 * np.log(rho_safe)
    )
    wc = w1 * w2
    wc_sum = np.sum(wc)
    return wc / wc_sum if wc_sum > 1e-10 else wc


# ===================================
# 模型 2: 1BD2018 convolution kernel
# ===================================
def bd2018_filter_weights(z_prime, rho, z50_ref=4.2, mz=3.0, m50=0.5, mq=2.0):
    C1 = np.where(z_prime >= 0, 1.0, np.where(z_prime >= -4.0, 1.0 + z_prime / 8.0, 0.5))
    C2 = np.where(z_prime >= 0, 1.0, 0.8)
    rho_safe = np.clip(rho, 1e-6, 1e6)

    A = 1.0 - 1.0 / (1.0 + rho_safe ** (-m50))
    z50_dynamic = 1.0 + A * (2.0 * z50_ref * C2 - 2.0)
    z50_dynamic = np.maximum(z50_dynamic, 1e-6)

    w1 = C1 / (1.0 + (np.abs(z_prime) / z50_dynamic) ** mz)
    w2 = np.sqrt(2.0 / (1.0 + rho_safe ** mq))

    wc = w1 * w2
    wc_sum = np.sum(wc)
    return wc / wc_sum if wc_sum > 1e-10 else wc


# ===================================
# 主绘图程序
# ===================================
def main():
    # 准备数据
    z_prime = np.linspace(-15, 15, 2001)
    rho_val = 1.0

    # 计算两个模型的权重
    wc_tl = tl2025_filter_weights(z_prime, rho_val)
    wc_bd = bd2018_filter_weights(z_prime, rho_val)

    # 找到 z'=0 的索引用于归一化 (w_tip)
    idx_tip = np.argmin(np.abs(z_prime))

    # 归一化：wc / w_tip
    wc_tl_norm = wc_tl / wc_tl[idx_tip]
    wc_bd_norm = wc_bd / wc_bd[idx_tip]

    # 创建画布
    fig, ax = plt.subplots(figsize=(5, 6))

    # 绘制曲线
    ax.plot(wc_tl_norm, z_prime, color='#00796B', linewidth=1.5,
            label=r"$\mathrm{T&L2025}$法")
    ax.plot(wc_bd_norm, z_prime, color='#448AFF', linewidth=1.5, linestyle='--',
            label=r"$\mathrm{B&D2018}$法")

    ax.axhline(0, color='black', linewidth=1.0, linestyle='-', alpha=0.5)

    # 图表设置
    ax.set_xlabel(r"归一化权重 $w_c / w_{tip}$", fontsize=12, fontname='SimSun')
    ax.set_ylabel(r"归一化深度 $z'$", fontsize=12, fontname='SimSun')


    ax.set_xlim(0, 1.0)
    ax.set_ylim(-15, 15)
    ax.invert_yaxis()  # 深度轴反转，符合地质习惯

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    ax.tick_params(axis='both', which='major', labelsize=12, width=1.5)

    from matplotlib.font_manager import FontProperties

    font_cn_legend = FontProperties(family='SimSun', size=12)


    # 图例设置
    legend = ax.legend(
        loc='upper right',
        frameon=True,
        fancybox=False,
        edgecolor='black',
        facecolor='white',
        prop=font_cn_legend
    )

    legend.get_frame().set_linewidth(1.2)

    plt.tight_layout()

    # 保存与显示
    output_dir = "../../2Output/2TL2025"
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, "Comparison_Kernel.svg")

    plt.savefig(save_path, format='svg', dpi=300, bbox_inches='tight')
    print(f"✓ 对比图已保存至: {save_path}")
    plt.show()


if __name__ == "__main__":
    main()