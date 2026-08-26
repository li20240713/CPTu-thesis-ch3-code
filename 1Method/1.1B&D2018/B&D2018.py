"""
B&D 2018 Inverse Filtering + Forward Check + Plot
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# 字体与绘图配置
# =========================================================

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['mathtext.rm'] = 'Times New Roman'
plt.rcParams['mathtext.it'] = 'Times New Roman:italic'
plt.rcParams['mathtext.bf'] = 'Times New Roman:bold'


# =========================================================
# B&D 2018 Convolution Kernel
# =========================================================

def bd2018_filter_weights(z_prime, rho,
                          z50_ref=4.2,
                          mz=3.0,
                          m50=0.5,
                          mq=2.0):

    C1 = np.where(
        z_prime >= 0,
        1.0,
        np.where(z_prime >= -4.0, 1.0 + z_prime / 8.0, 0.5)
    )

    C2 = np.where(z_prime >= 0, 1.0, 0.8)

    rho_safe = np.clip(rho, 1e-6, 1e6)

    A = 1.0 - 1.0 / (1.0 + rho_safe ** (-m50))

    z50_dynamic = 1.0 + A * (2.0 * z50_ref * C2 - 2.0)
    z50_dynamic = np.maximum(z50_dynamic, 1e-6)

    w1 = C1 / (1.0 + (np.abs(z_prime) / z50_dynamic) ** mz)
    w2 = np.sqrt(2.0 / (1.0 + rho_safe ** mq))

    wc = w1 * w2
    wc_sum = np.sum(wc)

    if wc_sum < 1e-10:
        wc_norm = np.zeros_like(wc)
        wc_norm[len(wc)//2] = 1.0
    else:
        wc_norm = wc / wc_sum

    return wc_norm


# =========================================================
# Forward Filter
# =========================================================

def bd2018_forward_filter(qt, depth,
                          dc=0.036,
                          n_win=30,
                          z50_ref=4.2):

    qt = np.asarray(qt)
    depth = np.asarray(depth)

    N = len(depth)
    qm_est = np.zeros(N)

    for i in range(N):

        z_tip = depth[i]
        z_min = z_tip - n_win * dc
        z_max = z_tip + n_win * dc

        idx = np.where((depth >= z_min) & (depth <= z_max))[0]

        if len(idx) == 0:
            qm_est[i] = qt[i]
            continue

        z_prime = (depth[idx] - z_tip) / dc
        rho = qt[idx] / max(qt[i], 1e-6)
        rho = np.clip(rho, 0.05, 20.0)

        wc = bd2018_filter_weights(z_prime, rho,
                                   z50_ref=z50_ref)

        qm_est[i] = np.sum(qt[idx] * wc)

    return qm_est


# =========================================================
# Inverse Filter
# =========================================================

def bd2018_inverse_filter(qm_measured,
                          depth,
                          dc=0.036,
                          max_iter=100,
                          tol=6e-6,
                          n_win=30,
                          z50_ref=4.2):

    qt_inv = qm_measured.copy()
    depth = np.asarray(depth)

    N = len(depth)

    for iteration in range(max_iter):

        qt_new = np.zeros(N)

        for i in range(N):

            z_tip = depth[i]
            z_min = z_tip - n_win * dc
            z_max = z_tip + n_win * dc

            idx = np.where((depth >= z_min) & (depth <= z_max))[0]

            if len(idx) == 0:
                qt_new[i] = qt_inv[i]
                continue

            z_prime = (depth[idx] - z_tip) / dc
            rho = qt_inv[idx] / max(qt_inv[i], 1e-6)
            rho = np.clip(rho, 0.05, 20.0)

            wc = bd2018_filter_weights(z_prime, rho,
                                       z50_ref=z50_ref)

            qm_est = np.sum(qt_inv[idx] * wc)

            qt_new[i] = qm_measured[i] + (qt_inv[i] - qm_est)

        error = (
            np.sum(np.abs(qt_new - qt_inv)) /
            (np.sum(np.abs(qm_measured)) + 1e-10)
        )

        qt_inv = qt_new

        if error < tol:
            print(f"Converged in {iteration+1} iterations")
            break

    return qt_inv


# =========================================================
# 主程序
# =========================================================

if __name__ == "__main__":

    # 读取数据
    data_path = "../../0Data/qc_raw.xlsx"
    df = pd.read_excel(data_path)

    depth = df["depth_m"].values
    qm_measured = df["qc_MPa"].values

    # 反滤波
    qt_inverse = bd2018_inverse_filter(qm_measured, depth)

    # 正向重卷积
    qct_forward = bd2018_forward_filter(qt_inverse, depth)

    # 保存结果
    output_df = pd.DataFrame({
        "depth_m": depth,
        "qc_measured_MPa": qm_measured,
        "qc_inverse_MPa": qt_inverse,
        "qc_forward_reconvolved_MPa": qct_forward
    })

    output_df.to_excel("qc_inverse_output.xlsx", index=False)

    # =====================================================
    # 绘图
    # =====================================================

    fig, ax = plt.subplots(figsize=(6, 8))

    ax.plot(qm_measured, depth, label="Measured qc")
    ax.plot(qt_inverse, depth, label="Inverse qc")
    ax.plot(qct_forward, depth, linestyle="--",
            label="Forward reconvolved qc")

    ax.invert_yaxis()

    ax.set_xlabel("Cone resistance (MPa)", fontsize=12)
    ax.set_ylabel("Depth (m)", fontsize=12)

    ax.tick_params(axis='both',
                   which='major',
                   labelsize=12,
                   pad=8,
                   direction='out',
                   width=1.5)

    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    legend = ax.legend(fontsize=12,
                       loc='best',
                       frameon=True,
                       framealpha=1.0,
                       edgecolor='black',
                       facecolor='white',
                       handlelength=2.0,
                       borderpad=0.4,
                       labelspacing=0.4,
                       handletextpad=0.5)

    legend.get_frame().set_linewidth(1)
    legend.get_frame().set_boxstyle('square', pad=0.2)

    plt.tight_layout()
    plt.savefig("qc_inverse_plot.svg", dpi=300, bbox_inches='tight')
    plt.show()

    print("B&D 2018 inverse filtering completed.")
    print("Results saved to qc_inverse_output.xlsx")
    print("Figure saved to qc_inverse_plot.svg")