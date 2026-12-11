"""
hammer_2022_sensing_developing_distance.py — 感知距离 d_s 与发展距离 d_d 示意图（据 Hammer et al., 2022）。

(1) 计算部分: compute_m / get_transition_points / sensing_developing
(2) 绘图部分: plot_schematic_Hammer2022
    用 matplotlib 精确复刻 sensing_developing_distance_Hammer2022.svg
    （qc + m 两条曲线、三条竖向虚线标过渡带、d_s/d_d 阴影带与括号标注、
     可见 x/y 坐标轴（左=深度、下=x），无文字说明、边距紧贴）。

参考: Hammer H.B., Nordal S., L'Heureux J.-S., Skrede H. (2022).
      Thin-layer detection from the cone resistance rate of change.
      Cone Penetration Testing 2022. DOI: 10.1201/9781003308829-61
m 参数源自 Boulanger & DeJong (2018) 的"锥尖阻力变化率"。

统一绘图风格与输出路径接入：methods.plot_style（set_style / save）+ paths.output。
运行: python 2_literature/hammer_2022_sensing_developing_distance.py
输出: 5_Output/01_literature_classification/hammer_2022/Fig04_Hammer_sensing_developing_distance.svg
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

from methods.m00_format.plot_style import set_style, save
import paths

set_style()
plt.rcParams["axes.unicode_minus"] = False


# ========================= 计算部分 =========================
def compute_m(z, q, d_c):
    """逐相邻测点对计算 m。

        m_i = (dq/dzN) / q_avg
            = 2*(q[i+1]-q[i]) / ((q[i+1]+q[i]) * (z[i+1]-z[i])/d_c)
        dzN = (z[i+1]-z[i]) / d_c
    """
    z = np.asarray(z, dtype=float)
    q = np.asarray(q, dtype=float)
    if z.shape != q.shape or z.size < 2:
        raise ValueError("z 与 q 须等长且点数 >= 2")
    n = len(z) - 1
    z_mid = np.zeros(n)
    m = np.zeros(n)
    for i in range(n):
        dz = z[i + 1] - z[i]
        dzN = dz / d_c
        dq = q[i + 1] - q[i]
        q_avg = 0.5 * (q[i + 1] + q[i])
        m[i] = (dq / dzN) / q_avg
        z_mid[i] = 0.5 * (z[i] + z[i + 1])
    return z_mid, m


def get_transition_points(z, q, d_c, z_int, tol=0.02):
    """过渡带上下边缘深度 z_before(界面之上)、z_after(界面之下)。"""
    z_mid, m = compute_m(z, q, d_c)
    mask = np.abs(m) > tol
    if not np.any(mask):
        raise ValueError("未检测到 m 的非零过渡带, 请检查数据与 z_int")
    idx = np.where(mask)[0]
    runs = []
    start = idx[0]
    for k in range(1, len(idx)):
        if idx[k] != idx[k - 1] + 1:
            runs.append((start, idx[k - 1]))
            start = idx[k]
    runs.append((start, idx[-1]))
    best = min(runs, key=lambda r: abs(0.5 * (z_mid[r[0]] + z_mid[r[1]]) - z_int))
    return z_mid[best[0]], z_mid[best[1]]


def sensing_developing(z, q, d_c, z_int, tol=0.02):
    """感知距离 d_s 与发展距离 d_d(以锥径 d_c 归一化)。"""
    z_before, z_after = get_transition_points(z, q, d_c, z_int, tol=tol)
    return (z_int - z_before) / d_c, (z_after - z_int) / d_c


# ========================= 绘图部分 =========================
def _cubic_bezier(p0, p1, p2, p3, n=80):
    """三次贝塞尔采样, 返回 (x[], y[])。"""
    t = np.linspace(0.0, 1.0, n)
    mt = 1.0 - t
    x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
    y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
    return x, y


def plot_schematic_Hammer2022(save_path=None):
    """精确复刻 sensing_developing_distance_Hammer2022.svg (viewBox 680x480)。

    坐标系统: x 向右、y 向上递增(不反转)。无文字说明, 显示 x、y 坐标轴与刻度。
    """
    fig, ax = plt.subplots(figsize=(6.8, 4.8), dpi=300)
    ax.set_xlim(85, 615)          # 收紧贴图像
    ax.set_ylim(78, 408)          # 不反转, y 向上递增

    C_QC = "#E07B39"
    C_M = "#1F5FA8"
    C_AX = "#333333"
    C_REF = "#9AA0A6"
    C_TITLE = "#26215C"

    # x、y 坐标轴（左 = 深度 y 轴，下 = x 轴）
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.spines["bottom"].set_visible(True)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(1.3)
        ax.spines[sp].set_color(C_AX)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("深度", fontsize=12, color=C_AX, labelpad=6)
    ax.set_ylabel("锥尖阻力/锥尖阻力变化率", fontsize=12, color=C_AX, labelpad=6)
    # x、y 轴末端箭头
    ax.annotate("", xy=(620, 78), xytext=(598, 78),
                arrowprops=dict(arrowstyle="-|>", color=C_AX, lw=1.6),
                annotation_clip=False)
    ax.annotate("", xy=(85, 413), xytext=(85, 393),
                arrowprops=dict(arrowstyle="-|>", color=C_AX, lw=1.6),
                annotation_clip=False)

    # ---- 过渡带阴影 (d_s 感知距离 / d_d 发展距离) ----
    ax.add_patch(Rectangle((310, 80), 80, 310, facecolor="#FBE3C9", alpha=0.50,
                           edgecolor=C_QC, lw=0.6, ls=(0, (2, 2))))
    ax.add_patch(Rectangle((390, 80), 100, 310, facecolor="#D6E8F7", alpha=0.50,
                           edgecolor=C_M, lw=0.6, ls=(0, (2, 2))))

    # (外框 / 深度轴 已由下方 x、y 坐标轴替代)

    # ---- m = 0 基线 ----
    ax.plot([90, 610], [235, 235], color="#B0B4B8", lw=0.7, ls=(0, (4, 4)))

    # ---- qc 特征值水平虚线 ----
    ax.plot([90, 310], [130, 130], color=C_QC, lw=0.9, ls=(0, (5, 4)))
    ax.plot([490, 610], [310, 310], color=C_QC, lw=0.9, ls=(0, (5, 4)))

    # ---- qc 曲线 ----
    xq, yq = [90.0], [130.0]
    x1, y1 = _cubic_bezier((310, 130), (345, 132), (360, 308), (390, 310))
    x2, y2 = _cubic_bezier((390, 310), (420, 312), (455, 308), (490, 310))
    xq += list(x1) + list(x2) + [610.0]
    yq += list(y1) + list(y2) + [310.0]
    ax.plot(xq, yq, color=C_QC, lw=2.4, zorder=3)

    # ---- m 曲线 ----
    xm, ym = [90.0], [235.0]
    xm += [310.0]; ym += [235.0]
    x3, y3 = _cubic_bezier((310, 235), (330, 235), (355, 355), (390, 355))
    x4, y4 = _cubic_bezier((390, 355), (425, 355), (450, 235), (490, 235))
    xm += list(x3) + list(x4) + [610.0]
    ym += list(y3) + list(y4) + [235.0]
    ax.plot(xm, ym, color=C_M, lw=2.4, zorder=3)

    # ---- 三条竖向参考线 (m变号 / 层界面 / m回零) ----
    ax.plot([310, 310], [80, 390], color=C_REF, lw=1.0, ls=(0, (6, 4)), zorder=2)
    ax.plot([390, 390], [80, 390], color=C_AX, lw=1.5, ls="-", zorder=2)   # 层界面: 实线突出
    ax.plot([490, 490], [80, 390], color=C_REF, lw=1.0, ls=(0, (6, 4)), zorder=2)

    # ---- ds / dd 括号与标注 ----
    ax.plot([310, 390], [92, 92], color=C_QC, lw=1.4, zorder=4)
    ax.plot([310, 310], [88, 96], color=C_QC, lw=1.4, zorder=4)
    ax.plot([390, 390], [88, 96], color=C_QC, lw=1.4, zorder=4)

    ax.plot([390, 490], [402, 402], color=C_M, lw=1.4, zorder=4)
    ax.plot([390, 390], [398, 406], color=C_M, lw=1.4, zorder=4)
    ax.plot([490, 490], [398, 406], color=C_M, lw=1.4, zorder=4)

    # ---- (已按需求移除: 图名 / 题注) ----
    # ---- 图例 (右上角) ----
    leg = ax.legend(handles=[Line2D([0], [0], color=C_QC, lw=2.4, label=r"$q_c$ 锥尖阻力"),
                       Line2D([0], [0], color=C_M, lw=2.4, label=r"$m$ 锥尖阻力变化率")],
              loc="upper right", bbox_to_anchor=(0.97, 0.95), frameon=True, framealpha=0.9, edgecolor="#000000",
              fancybox=False, fontsize=12, handlelength=1.6, handletextpad=0.6,
              labelspacing=0.5, borderaxespad=0.7, prop={"family": "SimSun"})
    leg.get_frame().set_linewidth(1.5)

    plt.tight_layout()
    if save_path:
        save(fig, save_path, dpi=300)
        print(f"已保存图片: {save_path}")
    return fig


if __name__ == "__main__":
    save_path = paths.output("01_literature_classification", "hammer_2022", "Fig04_Hammer_sensing_developing_distance.svg")
    plot_schematic_Hammer2022(save_path)
