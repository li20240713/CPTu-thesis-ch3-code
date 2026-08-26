'''
文献来源：
The Maximum Pulling Force on a Single Tension Pile
Calculated on the Basis of Results of the Adhesion Jacket Cone

左图：Begemann 折减系数图
右图：fs - qc 图解法
'''

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
from scipy.signal import savgol_filter

# ================= 字体配置 =================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'stix'

# ================= 曲线样式 =================
CURVE_COLORS = ['#4A70A9', '#AED6CF', '#000000', '#5B5B5B']
CURVE_STYLES = ['-', '--', '-.', ':']

# 中文图例
CURVE_LABELS = [
    '锥形木桩',
    '$\mathrm{45°}$桩尖预制混凝土桩',
    '预制混凝土桩',
    '开口钢管桩和工字钢桩'
]

# ================= 数据读取 =================
def parse_begemann_data(filepath):
    df = pd.read_excel(filepath)
    curves = []
    col_pairs = [(0, 1), (3, 4), (6, 7), (9, 10)]

    for idx, (y_col, x_col) in enumerate(col_pairs):
        y = df.iloc[:, y_col].values
        x = df.iloc[:, x_col].values

        mask = ~np.isnan(x) & ~np.isnan(y)
        x_clean = x[mask]
        y_clean = y[mask]

        sort_idx = np.argsort(x_clean)[::-1]

        curves.append({
            'x': x_clean[sort_idx],
            'y': y_clean[sort_idx],
            'label': CURVE_LABELS[idx]
        })

    return curves

# ================= 绘图 =================
def plot_begemann_combined(curves, dpi=300):

    fig = plt.figure(figsize=(9, 5), dpi=dpi)
    gs = fig.add_gridspec(1, 2, width_ratios=[2, 1.0])

    ax_left = fig.add_subplot(gs[0, 0])   # fs-qc 图
    ax_right = fig.add_subplot(gs[0, 1])  # reduction chart

    # ================= 右图：折减系数图 =================
    for idx, curve in enumerate(curves):
        x = curve['x']
        y = curve['y']

        if len(y) > 7:
            y_smooth = savgol_filter(y, 7, 2)
        else:
            y_smooth = y

        ax_right.plot(
            y_smooth, x,
            color=CURVE_COLORS[idx],
            linestyle=CURVE_STYLES[idx],
            linewidth=1.2,
            label=curve['label']
        )

    ax_right.set_xlabel('折减系数 $\mathrm{(\%)}$', labelpad=10, fontname='SimSun')

    ax_right.set_xlim(0, 100)
    ax_right.set_xticks([0, 20, 40, 60, 80, 100])
    ax_right.invert_xaxis()

    ax_right.set_ylim(0, 20)
    ax_right.set_yticks(np.arange(0, 21, 2.5))

    for spine in ax_right.spines.values():
        spine.set_linewidth(1.5)

    ax_right.tick_params(axis='both', which='major', labelsize=12, width=1.5, pad=8)

    from matplotlib.font_manager import FontProperties

    font_cn_legend = FontProperties(family='SimSun', size=10)

    legend = ax_right.legend(
        loc='upper left',
        frameon=True,
        fancybox=False,
        edgecolor='black',
        facecolor='white',
        prop=font_cn_legend
    )

    legend.get_frame().set_linewidth(1.5)

    # ================= 左图：fs - qc 图 =================
    fs = np.linspace(0, 200, 200)

    N = 13
    k_min = 2 / 140
    k_max = 16 / 200

    for i in range(N):
        k = k_min + (k_max - k_min) * (i / (N - 1))**1.5
        qc = k * fs
        ax_left.plot(fs, qc, color='black', linewidth=0.8)

    # 主虚线
    qc_main = 0.05 * fs
    ax_left.plot(fs, qc_main, linestyle='--', color='#C2185B', linewidth=2)

    # 点 A
    fs_A = 130
    qc_A = 0.05 * fs_A
    ax_left.vlines(fs_A, 0, qc_A, colors='black', linestyles='--', linewidth=1)
    ax_left.hlines(qc_A, 0, fs_A, colors='black', linestyles='--', linewidth=1)
    ax_left.plot(fs_A, qc_A, 'o', color='#1f77b4')
    ax_left.text(fs_A + 5, qc_A + 0.3, 'A', fontsize=12, weight='bold')

    # 点 B
    fs_B = 190
    qc_B = 0.05 * fs_B
    ax_left.text(fs_B + 5, qc_B + 0.3, 'B', fontsize=12, weight='bold')

    # 原点 O
    ax_left.text(2, 0.5, 'O', fontsize=12, weight='bold')

    ax_left.set_xlabel(r'侧摩阻力 $f_s\,(\mathrm{kPa})$', labelpad=10 ,fontname='SimSun')

    ax_left.set_ylabel(r'锥尖阻力 $q_c\, (\mathrm{MPa})$', labelpad=10,  fontname='SimSun')

    ax_left.set_xlim(0, 200)
    ax_left.set_ylim(0, 20)

    for spine in ax_left.spines.values():
        spine.set_linewidth(1.5)

    ax_left.tick_params(direction='out', length=4, width=1.5, pad=8, labelsize=12)

    # ================= 保存 =================
    plt.tight_layout()
    fig.savefig('Begemann_combined.svg', format='svg', bbox_inches='tight')

    print("✓ 图已保存为 Begemann_combined.svg / png")

# ================= 主程序 =================
if __name__ == '__main__':

    data_file = 'Begemann.xlsx'

    if not os.path.exists(data_file):
        print("未找到 Begemann.xlsx，使用模拟数据")
        curves = []
        for i in range(4):
            x_sim = np.linspace(0, 100, 50)
            y_sim = 2 + 3 * i + 8 * np.exp(-x_sim / 30) + np.random.normal(0, 0.2, 50)
            curves.append({'x': x_sim, 'y': y_sim, 'label': CURVE_LABELS[i]})
    else:
        curves = parse_begemann_data(data_file)

    plot_begemann_combined(curves)
    plt.show()