import numpy as np
import matplotlib.pyplot as plt
import os

'''
    主要内容：对比不对称卷积核在分层土中的效果；
    主要对比方法：
    B&D2018法
    本文方法
    解析解

'''
# ==================== 全局配置 ====================
config = {
    "font.family": 'serif',
    "font.serif": ['Times New Roman'],
    "mathtext.fontset": 'stix',
    "mathtext.rm": 'Times New Roman',
    "mathtext.it": 'Times New Roman:italic',
    "mathtext.bf": 'Times New Roman:bold',
    "axes.unicode_minus": False,
}
plt.rcParams.update(config)
# ============================================================
# 输出路径配置
# ============================================================
output_dir = '../2Output/3Apply'
os.makedirs(output_dir, exist_ok=True)
print(f"图片将保存至：{os.path.abspath(output_dir)}")

# ==================== 绘图风格 ====================
def apply_base_style(ax, xlabel=None, ylabel=None, title=None):
    ax.tick_params(axis='both', which='major',
                   labelsize=12, pad=8,
                   direction='out', width=1.5, length=6)

    ax.grid(False)

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    ax.invert_yaxis()

    # 设置标签和标题
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=12, fontname='SimSun', labelpad=10)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=12, fontname='SimSun', labelpad=10)
    if title:
        ax.set_title(title, fontsize=12, pad=10)


# ==================== Proposed 方法 ====================
def calculate_z50(rho):
    return 2 + 7.5 * rho / np.sqrt(35 + (rho - 4) ** 2)


def proposed_kernel(z_prime, rho, lam=0.0, D=1.0):
    rho = np.clip(rho, 0.05, 20.0)

    # 代表强度比
    rho_interface = np.sqrt(np.min(rho) * np.max(rho))

    # 特征长度
    z50_val = calculate_z50(rho_interface)

    # ================= 非对称处理 =================
    z_abs = np.abs(z_prime)
    z_effective = np.zeros_like(z_prime)

    mask_up = z_prime < 0
    mask_down = z_prime >= 0

    z_effective[mask_up] = z_abs[mask_up] * (1 + lam)
    z_effective[mask_down] = z_abs[mask_down] / (1 + lam)

    # ================= 几何核 =================
    term = (3.5 * z_effective / (z50_val + 5)) ** 3 + 1.0
    k1 = (1.0 / term) ** 2.5

    # ================= 强度修正 =================
    k2 = np.where(
        rho >= 1,
        2 / (1 + rho ** 2),
        1 + 2 * np.abs(np.log(rho))
    )

    w = k1 * k2
    return w / np.max(w)


# ==================== T&L2025====================
def bd2018_kernel(z_prime, qc_local):
    qc_local = np.clip(qc_local, 1e-6, 1e6)

    # ⭐ 用窗口代表值（避免突变）
    qc_ref = np.exp(np.mean(np.log(qc_local)))
    rho = qc_local / qc_ref

    rho_safe = np.clip(rho, 1e-6, 1e6)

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

    # ---- A ----
    A = 1.0 - 1.0 / (1.0 + rho_safe ** (-0.5))

    # ---- dynamic z50 ----
    z50_dynamic = 1.0 + A * (2.0 * 4.2 * C2 - 2.0)
    z50_dynamic = np.maximum(z50_dynamic, 1e-6)

    # ---- w1 ----
    w1 = C1 / (1.0 + (np.abs(z_prime) / z50_dynamic) ** 3.0)

    # ---- w2 ----
    w2 = np.sqrt(2.0 / (1.0 + rho_safe ** 2.0))

    wc = w1 * w2

    # ⭐ 用积分归一化（比 max 更物理）
    wc_sum = np.sum(wc)
    if wc_sum < 1e-10:
        wc_norm = np.zeros_like(wc)
        wc_norm[len(wc)//2] = 1.0
    else:
        wc_norm = wc / wc_sum

    return wc_norm


# ==================== 解析解 ====================
def analytical_tanh(z, qc_max, qc_min):

    r = qc_min/qc_max # 弱层与强层锥尖阻力比

    aS = 0.7 * r ** 2 + 0.15
    aW = min(aS + 0.4 * r, 0.99)

    eta = 0.96*r ** 0.64

    qc0 = qc_max * eta

    qc = np.zeros_like(z)

    # 这里定义强层位于弱层之上
    mask_s = z < 0
    mask_w = z >= 0

    qc[mask_s] = qc0 + np.tanh(aS * np.abs(z[mask_s])) * (qc_max - qc0)
    qc[mask_w] = qc0 - np.tanh(aW * z[mask_w]) * (qc0 - qc_min)

    return qc


# ==================== 主程序 ====================
z = np.linspace(-20, 20, 200)
zp = np.linspace(-20, 20, 200)

qc_max = 200
qc_min = 100

qc_true = np.where(z < 0, qc_max, qc_min)

qc_prop = []
qc_bd = []

for tip in z:
    z_local = tip + zp
    qc_local = np.where(z_local < 0, qc_max, qc_min)

    qc_tip = qc_local[np.argmin(np.abs(zp))]

    rho = qc_local / qc_tip

    w_prop = proposed_kernel(zp, rho, lam=0.5)
    w_bd = bd2018_kernel(zp, qc_local)

    qc_prop.append(np.sum(qc_local * w_prop) / np.sum(w_prop))
    qc_bd.append(np.sum(qc_local * w_bd) / np.sum(w_bd))


qc_ana = analytical_tanh(z, qc_max, qc_min)
qc_bd = np.array(qc_bd)
qc_prop = np.array(qc_prop)


# ==================== 绘图 ====================
fig, ax = plt.subplots(figsize=(6, 6))

ax.plot(qc_true, z, '-', color='black', lw=1.5, label=r'真实锥尖阻力 $q^t_{c}$')
ax.plot(qc_prop, z, '-', color='#1C4D8D', lw=1.5, label='本文方法')
ax.plot(qc_bd, z, '-', color='#BB8ED0', lw=1.5, label='$\mathrm{B&D2018}$法')
ax.plot(qc_ana, z, '-', color='red', lw=1.5, label='解析解')

ax.set_xlim(50, qc_max+50)
ax.set_ylim(-10, 10)

apply_base_style(
    ax,
    xlabel=r'锥尖阻力 $q_c\ \mathrm{(kPa)}$',
    ylabel=r'归一化深度 $z\prime$'
)

from matplotlib.font_manager import FontProperties

font_cn_legend = FontProperties(family='SimSun', size=12)

ax.legend(
    loc='best',
    frameon=True,  # 显示外框
    fancybox=False,  # 变成方框
    edgecolor='black',  # 边框颜色
    fontsize =12,
    prop=font_cn_legend
).get_frame().set_linewidth(1.5)


plt.tight_layout()
save_path = os.path.join(output_dir, 'Case_2_lam.svg')

plt.show()

fig.savefig(save_path, dpi=300, bbox_inches='tight', format='svg')
print(f"✓ 图 1 已生成：{save_path}")