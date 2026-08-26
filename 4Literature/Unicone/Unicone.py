"""
Unicone Method
Source: Eslami and Fellenius (1997)
Soil type: clay, silt, sand
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams

# ================= 字体配置 =================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']  # 中文宋体 + 英文TNR
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'stix'


# =========================
# 1. 全局参数设置
# =========================
ZONE_COEFFICIENTS = {
    1: 0.08,   # Collapsive-Sensitive soil
    2: 0.05,   # Soft clay-Soft silt
    3: 0.025,  # Silty clay-Stiff clay
    4: 0.01,   # Silty sand-Silty silt
    5: 0.004   # Sand-Gravel
}

# 曲线方程（对数坐标直线）
def curve_y3(x):
    k, b = np.polyfit(np.log10([1, 1000]), np.log10([1, 30]), 1)
    return 10 ** (k * np.log10(x) + b)

def curve_y4(x):
    k, b = np.polyfit(np.log10([7, 1000]), np.log10([1, 10]), 1)
    return 10 ** (k * np.log10(x) + b)

def curve_y5(x):
    k, b = np.polyfit(np.log10([20, 1000]), np.log10([1, 3]), 1)
    return 10 ** (k * np.log10(x) + b)

# =========================
# 2. 绘制 Unicone 分类图
# =========================
def plot_unicone_chart(fs_data=None, qe_data=None):
    rcParams['font.family'] = 'Times New Roman'
    rcParams['font.size'] = 12

    fig, ax = plt.subplots(figsize=(7, 6))

    # 对数坐标
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(1, 1000)
    ax.set_ylim(0.1, 100)

    # ===== 分类边界线（全部黑色）=====
    # 1: y = 1
    x1 = np.linspace(1, 20, 100)
    y1 = np.ones_like(x1)
    ax.plot(x1, y1, color='black', linewidth=1.5)

    # 2: x = 20
    y2 = np.linspace(0.1, 1, 100)
    x2 = np.ones_like(y2) * 20
    ax.plot(x2, y2, color='black', linewidth=1.5)

    # 3,4,5: 对数直线
    # 曲线3: (1,1) → (1000,30)
    x3 = np.logspace(np.log10(1), np.log10(1000), 200)
    ax.plot(x3, curve_y3(x3), color='black', linewidth=1.5)

    # 曲线4: (7,1) → (1000,10)
    x4 = np.logspace(np.log10(7), np.log10(1000), 200)
    ax.plot(x4, curve_y4(x4), color='black', linewidth=1.5)

    # 曲线5: (20,1) → (1000,3)
    x5 = np.logspace(np.log10(20), np.log10(1000), 200)
    ax.plot(x5, curve_y5(x5), color='black', linewidth=1.5)


    ax.text(2, 0.25, 'Zone 1')
    ax.text(50, 0.25, 'Zone 2')
    ax.text(200, 3, 'Zone 3')
    ax.text(100, 6, 'Zone 4')
    ax.text(40, 10, 'Zone 5')

    # 左上角说明（加粗边框）
    text_content = (
        "$\mathrm{1 - }$湿陷性-敏感性土, $C_{se}=0.08$\n"
        "$\mathrm{2 -}$软黏土-软粉土, $C_{se}=0.05$\n"
        "$\mathrm{3 - }$粉质黏土-硬黏土, $C_{se}=0.025$\n"
        "$\mathrm{4 - }$粉砂-粉土, $C_{se}=0.01$\n"
        "$\mathrm{5 - }$砂-砾石, $C_{se}=0.004$"
    )

    ax.text(1.2, 85, text_content,
            fontsize=12,
            fontname='SimSun',  # 宋体
            ha='left',
            va='top',
            bbox=dict(facecolor='white', edgecolor='black', linewidth=1.5))

    # ===== 坐标轴外观 =====
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    # 刻度
    ax.set_xticks([1, 10, 100, 1000])
    ax.set_yticks([0.1, 1, 10, 100])

    ax.set_xlabel(r'侧摩阻力 $f_s\  \mathrm{(kPa)}$', fontname='SimSun')
    ax.set_ylabel(r'净锥尖阻力 $q_E\  \mathrm{(MPa)}$', fontname='SimSun')

    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.get_yaxis().set_major_formatter(plt.ScalarFormatter())

    # ax.set_aspect('equal', adjustable='box')

    # 论文风
    ax.tick_params(which='major', direction='in', length=7, width=1.5)
    ax.tick_params(which='minor', direction='in', length=4, width=1.2)

    plt.tight_layout()

    # ===== 保存为 SVG =====
    plt.savefig("Unicone_chart.svg", format="svg", bbox_inches='tight')
    print("图已保存为 Unicone_chart.svg")

    plt.show()


# =========================
# 3. 判断土层 Zone
# =========================
def get_zone(fs, qe):

    fs = pd.Series(fs)
    qe = pd.Series(qe)

    y3 = curve_y3(fs)
    y4 = curve_y4(fs)
    y5 = curve_y5(fs)

    zone = pd.Series(index=fs.index, dtype='float')

    zone[(fs >= 1) & (fs <= 20) & (qe <= 1)] = 1
    zone[(fs >= 20) & (qe >= 0.1) & (qe < y5)] = 2
    zone[qe >= y3] = 5
    zone[qe > y4] = 4
    zone[qe > y5] = 3

    return zone


# =========================
# 4. 计算桩侧摩阻力 fp
# =========================
def calculate_fp(fs, qe):

    fs = pd.Series(fs)
    qe = pd.Series(qe)

    zones = get_zone(fs, qe)
    fp = pd.Series(index=qe.index, dtype='float')

    for z, coef in ZONE_COEFFICIENTS.items():
        mask = (zones == z)
        fp[mask] = qe[mask] * coef

    return fp


# =========================
# 5. 计算桩端 qEg（几何平均）
# =========================
def calculate_qEg(depth, qe, pile_length, pile_diameter):

    depth = pd.Series(depth)
    qe = pd.Series(qe)

    mask = (
        (depth >= pile_length - 4 * pile_diameter) &
        (depth <= pile_length + 2 * pile_diameter)
    )

    influence_zone = qe[mask]

    # 几何平均
    qEg = np.exp(np.mean(np.log(influence_zone)))

    return qEg


# =========================
# 6. 主程序示例
# =========================
if __name__ == "__main__":

    # 示例数据
    fs = np.array([10, 30, 100, 300])
    qe = np.array([0.5, 0.8, 5, 20])

    # 画分类图
    plot_unicone_chart(fs, qe)

    # 计算侧摩阻力
    fp = calculate_fp(fs, qe)
    print("fp = ")
    print(fp)