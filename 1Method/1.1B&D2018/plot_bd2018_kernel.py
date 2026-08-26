"""
plot_BD2018_engineering_kernel.py
Engineering version of B&D 2018 convolution kernel
"""

import numpy as np
import matplotlib.pyplot as plt
import os


# ========== 字体配置 ==========
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['mathtext.rm'] = 'Times New Roman'
plt.rcParams['mathtext.it'] = 'Times New Roman:italic'
plt.rcParams['mathtext.bf'] = 'Times New Roman:bold'


# ==============================
# Engineering B&D 2018 kernel
# ==============================

def bd2018_filter_weights(z_prime, rho,
                          z50_ref=4.2,
                          mz=3.0,
                          m50=0.5,
                          mq=2.0):

    # ---- C1 ----
    C1 = np.where(
        z_prime >= 0,
        1.0,
        np.where(z_prime >= -4.0,
                 1.0 + z_prime / 8.0,
                 0.5)
    )

    # ---- C2 ----
    C2 = np.where(z_prime >= 0, 1.0, 0.8)

    # ---- rho ----
    rho_safe = np.clip(rho, 1e-6, 1e6)

    # ---- A ----
    A = 1.0 - 1.0 / (1.0 + rho_safe ** (-m50))

    # ---- dynamic z50 ----
    z50_dynamic = 1.0 + A * (2.0 * z50_ref * C2 - 2.0)
    z50_dynamic = np.maximum(z50_dynamic, 1e-6)

    # ---- w1 ----
    w1 = C1 / (1.0 + (np.abs(z_prime) / z50_dynamic) ** mz)

    # ---- w2 ----
    w2 = np.sqrt(2.0 / (1.0 + rho_safe ** mq))

    # ---- raw weight ----
    wc = w1 * w2

    # ---- normalized convolution kernel ----
    wc_sum = np.sum(wc)

    if wc_sum < 1e-10:
        wc_norm = np.zeros_like(wc)
        wc_norm[len(wc) // 2] = 1.0
    else:
        wc_norm = wc / wc_sum

    return wc_norm


# ==============================
# Plotting
# ==============================

def main():

    z_prime = np.linspace(-10, 20, 2001)
    rhos = [0.01, 0.1, 1, 10, 100]

    fig, ax = plt.subplots(figsize=(5, 6))

    for rho in rhos:

        wc = bd2018_filter_weights(z_prime, rho)

        # 按锥尖处归一化
        idx_tip = np.argmin(np.abs(z_prime))
        wc_plot = wc / wc[idx_tip]

        ax.plot(wc_plot, z_prime,
                linewidth=1.5,
                color='#00796B'
                # label=f"$\\rho$ = {rho}"
        )

    ax.set_xlabel(r"归一化权重 $w_c / w_{tip}$", fontsize=12, fontname='SimSun')
    ax.set_ylabel(r"归一化深度 $z'$", fontsize=12, fontname='SimSun')

    ax.set_xlim(0, 1.0)
    ax.set_ylim(-10, 20)
    ax.invert_yaxis()

    # legend = ax.legend(fontsize=12, loc='upper right', frameon=True,
    #                    framealpha=1.0, edgecolor='black', facecolor='white',
    #                    handlelength=2.0, borderpad=0.4, labelspacing=0.4,
    #                    handletextpad=0.5)
    # legend.get_frame().set_linewidth(1.5)
    # legend.get_frame().set_boxstyle('square', pad=0.2)

    ax.tick_params(axis='both',
                   which='major',
                   labelsize=12,
                   pad=8,
                   direction='out',
                   width=1.5)

    ax.grid(False)

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    plt.tight_layout()

    output_dir = "../../2Output/1BD2018"
    os.makedirs(output_dir, exist_ok=True)

    save_path = os.path.join(output_dir,
                             "1_Fig_BD2018_engineering_kernel.svg")

    plt.savefig(save_path,
                format='svg',
                dpi=300,
                bbox_inches='tight')

    print(f"BD2018 卷积核已保存至: {save_path}")

    plt.close()


if __name__ == "__main__":
    main()