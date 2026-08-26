import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter
import os
import logging

# ==================== 1. 全局配置与绘图风格 ====================
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 全局绘图配置（论文风格）
config = {
    "font.family": 'serif',
    "font.serif": ['Times New Roman'],
    "mathtext.fontset": 'stix',
    "mathtext.rm": 'Times New Roman',
    "mathtext.it": 'Times New Roman:italic',
    "mathtext.bf": 'Times New Roman:bold',
    "axes.unicode_minus": False,
    "axes.linewidth": 1.2,
    "xtick.direction": 'in',
    "ytick.direction": 'in',
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
}
rcParams.update(config)

# 统一配色方案
colors = ['#1C4D8D', '#088395', '#6B4C9A', '#7f7f7f']  # 深蓝, 青色, 紫色, 灰色（Begemann）

# 物理常量
DC_STANDARD = 0.357
OUTPUT_DIR = '../2Output/3Apply'
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==================== 2. 核心数学函数 ====================

def smooth_data(data, window_length=15, polyorder=1):
    """数据平滑处理"""
    if len(data) < window_length: return data
    df = pd.Series(data).interpolate(method='linear').bfill().ffill()
    if window_length % 2 == 0: window_length += 1
    return savgol_filter(df.values, window_length, polyorder)


def calculate_z50(rho_interface):
    """计算特征长度 z50"""
    return 2 + 7.5 * rho_interface / np.sqrt(35 + (rho_interface - 4) ** 2)


# ==================== 3. 卷积核函数库 ====================

def tl2018_filter_weights(z_prime, rho):
    """T&L 2018 卷积核"""
    rho_safe = np.clip(rho, 0.05, 20.0)
    rho_interface = np.max(rho_safe) if np.max(rho_safe) > 1 else np.min(rho_safe)
    z50 = np.maximum(4.0 * np.exp(rho_interface / 2.0) - 2.5 * rho_interface ** 4.0, 4.0)
    w1 = (1.0 / (1.0 + (np.abs(z_prime) / z50) ** 2.0)) ** 2.0
    w2 = np.where(rho_safe >= 1.0, np.sqrt(2.0 / (1.0 + rho_safe ** 2.0)), 1.0 - 2.0 * np.log(rho_safe))
    wc = w1 * w2
    dz = (z_prime[1] - z_prime[0]) * DC_STANDARD if len(z_prime) > 1 else 1.0
    area = np.trapz(wc, dx=dz)
    return wc / area if area > 1e-10 else wc


def bd2018_filter_weights(z_prime, rho, z50_ref=4.2):
    """B&D 2018 卷积核"""
    C1 = np.where(z_prime >= 0, 1.0, np.where(z_prime >= -4.0, 1.0 + z_prime / 8.0, 0.5))
    C2 = np.where(z_prime >= 0, 1.0, 0.8)
    rho_safe = np.clip(rho, 1e-6, 1e6)
    A = 1.0 - 1.0 / (1.0 + rho_safe ** (-0.5))
    z50 = np.maximum(1.0 + A * (2.0 * z50_ref * C2 - 2.0), 1e-6)
    w1 = C1 / (1.0 + (np.abs(z_prime) / z50) ** 3.0)
    w2 = np.sqrt(2.0 / (1.0 + rho_safe ** 2.0))
    wc = w1 * w2
    idx_tip = np.argmin(np.abs(z_prime))
    return wc / wc[idx_tip] if wc[idx_tip] > 1e-10 else wc


def proposed_kernel(z_prime, rho, lam=0.5, D=1.0):
    """本文方法卷积核"""
    rho_safe = np.clip(rho, 0.05, 20.0)
    rho_interface = np.max(rho_safe) if np.max(rho_safe) > 1 else np.min(rho_safe)
    z50_val = calculate_z50(rho_interface)
    z_abs = np.abs(z_prime)
    z_eff = np.zeros_like(z_prime)
    z_eff[z_prime < 0] = z_abs[z_prime < 0] * (1 + lam)
    z_eff[z_prime >= 0] = z_abs[z_prime >= 0] / (1 + lam)
    k1 = (1.0 / ((3.5 * z_eff / (z50_val + 5.0)) ** 3 + 1.0)) ** 2.5
    k2 = np.ones_like(z_prime)
    k2[rho_safe >= 1.0] = 2.0 / (1.0 + rho_safe[rho_safe >= 1.0] ** 2.0)
    k2[rho_safe < 1.0] = 1.0 + 2.0 * np.abs(np.log(rho_safe[rho_safe < 1.0]))
    weights = k1 * k2
    idx_tip = np.argmin(np.abs(z_prime))
    return weights / weights[idx_tip] if weights[idx_tip] > 1e-10 else weights


# ==================== 4. 预测与计算引擎 ====================

def get_weights(depth_win, qc_win, z_tip, qc_tip, D, method):
    dist = depth_win - z_tip
    z_prime = dist / DC_STANDARD
    rho = qc_win / max(qc_tip, 1e-6)
    if method == 'begemann':
        w = np.where((dist >= -8.0 * D) & (dist <= 3.5 * D), 1.0, 0.0)
        area = np.trapz(w, x=depth_win)
        return w / area if area > 0 else w
    elif method == 'tl2018':
        return tl2018_filter_weights(z_prime, rho)
    elif method == 'bd2018':
        return bd2018_filter_weights(z_prime, rho)
    elif method == 'proposed':
        return proposed_kernel(z_prime, rho, D=D)
    return np.zeros_like(dist)


def predict_qp(qc, depths, D, method, z_range=(3.0, 4.9)):
    target_zs = np.arange(z_range[0], z_range[1] + 0.005, 0.01)
    preds = []
    search_limit = 10.0 * D
    for z_t in target_zs:
        mask = (depths >= z_t - search_limit) & (depths <= z_t + search_limit)
        if np.sum(mask) < 5:
            preds.append(np.nan);
            continue
        qc_tip = qc[np.argmin(np.abs(depths - z_t))]
        w = get_weights(depths[mask], qc[mask], z_t, qc_tip, D, method)
        if method in ['proposed', 'bd2018']:
            preds.append(np.trapz(qc[mask] * w, depths[mask]) / np.trapz(w, depths[mask]))
        else:
            preds.append(np.trapz(qc[mask] * w, depths[mask]))
    return target_zs, np.array(preds)


# ==================== 5. 绘图主逻辑 ====================

def run_visual_analysis(cases, qc_all, depth_all, k, n):
    fig, axes = plt.subplots(2, 2, figsize=(10, 10), sharey=True)

    configs = [
        (0, 0, 0, ['begemann', 'proposed', 'bd2018']),
        (0, 1, 1, ['begemann', 'proposed', 'bd2018']),
        (1, 0, 0, ['begemann', 'proposed', 'tl2018']),
        (1, 1, 1, ['begemann', 'proposed', 'tl2018'])
    ]

    m_styles = {
        'begemann': {'label': '$\mathrm{Begemann}$法', 'color': colors[3], 'ls': '--'},
        'proposed': {'label': '本文方法', 'color': colors[0], 'ls': '-'},
        'bd2018': {'label': '$\mathrm{B&D2018}$法', 'color': colors[2], 'ls': ':'},
        'tl2018': {'label': '$\mathrm{T&L2025}$法', 'color': colors[1], 'ls': '-.'}
    }

    from matplotlib.font_manager import FontProperties
    font_cn_legend = FontProperties(family='SimSun', size=12)

    for r, c, c_idx, m_list in configs:
        ax = axes[r, c]
        case = cases[c_idx]
        D = case['D']

        m_z, m_qp = case['df_meas']['depth_m'].values, case['df_meas'][case['col']].values
        mask = (m_z >= 3.0) & (m_z <= 4.9)

        if D == 0.1:
            ax.scatter(m_qp[mask][::2], m_z[mask][::2], marker='^', facecolor='none',
                       edgecolor='red', s=40, alpha=0.8, label='$\mathrm{D=100\ mm}$')
        else:
            ax.scatter(m_qp[mask][::2], m_z[mask][::2], marker='o', facecolor='none',
                       edgecolor='black', s=40, alpha=0.8, label='$\mathrm{D=65\ mm}$')

        for mid in m_list:
            gz, gqp = predict_qp(qc_all, depth_all, D, mid)
            alpha = k * (D ** n) if mid == 'proposed' else 1.0
            ax.plot(gqp, gz, color=m_styles[mid]['color'], linestyle=m_styles[mid]['ls'],
                    linewidth=1.5, label=m_styles[mid]['label'])

        ax.set_ylim(3.0, 5.0)
        ax.set_yticks(np.arange(3.0, 5.1, 0.25))
        ax.invert_yaxis()

        if c == 1:
            ax.set_xlim(0, 50)
            ax.set_xticks(np.arange(0, 51, 10))
        else:
            ax.set_xlim(0, 60)
            ax.set_xticks(np.arange(0, 61, 10))

        ax.set_xlabel("桩端阻力 $q_p \ \mathrm{(MPa)}$", fontname='SimSun', fontsize=12)
        if c == 0: ax.set_ylabel("深度 $z\ \mathrm{(m)}$", fontname='SimSun', fontsize=12)

        ax.tick_params(axis='both', which='major', labelsize=12, pad=8, direction='out', width=1.5, length=6)

        for spine in ax.spines.values():
            spine.set_linewidth(1.5)

        legend = ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black', prop=font_cn_legend)
        legend.get_frame().set_linewidth(1.5)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '65mm_100mm_pre.svg'), dpi=300)
    plt.show()


# ==================== 6. 主程序入口 ====================

def main():
    logger.info("开始论文风格预测分析...")

    # 模拟数据读取（请确保路径正确）
    path = "../0Data"
    try:
        df_cpt = pd.read_excel(os.path.join(path, "qc_raw.xlsx"))
        df_65 = pd.read_excel(os.path.join(path, "qp_65mm_raw.xlsx"))
        df_100 = pd.read_excel(os.path.join(path, "qp_100mm_raw.xlsx"))
    except FileNotFoundError:
        logger.error("未找到数据文件，请检查 ../0Data 目录。")
        return

    qc_all = smooth_data(df_cpt["qc_MPa"].values)
    depth_all = df_cpt["depth_m"].values

    cases = [
        {'name': '65mm', 'df_meas': df_65, 'col': 'qp_65mm_MPa', 'D': 0.065},
        {'name': '100mm', 'df_meas': df_100, 'col': 'qp_100mm_MPa', 'D': 0.100}
    ]

    # α 拟合（针对本文方法）
    logger.info("拟合本文方法的 alpha 参数...")
    diameters, alphas = [], []
    for case in cases:
        gz, gqp = predict_qp(qc_all, depth_all, case['D'], 'proposed')
        f = interp1d(gz, gqp, bounds_error=False, fill_value=np.nan)
        m_z, m_qp = case['df_meas']['depth_m'].values, case['df_meas'][case['col']].values
        mask = (m_z >= 3.0) & (m_z <= 4.9)
        pred = f(m_z[mask])
        v = np.isfinite(pred)
        alpha = np.dot(pred[v], m_qp[mask][v]) / np.dot(pred[v], pred[v])
        diameters.append(case['D']);
        alphas.append(alpha)

    k, n = curve_fit(lambda D, k, n: k * (D ** n), diameters, alphas)[0]
    logger.info(f"拟合结果: alpha = {k:.4f} * D^{n:.4f}")

    # 执行绘图
    run_visual_analysis(cases, qc_all, depth_all, k, n)


if __name__ == "__main__":
    main()