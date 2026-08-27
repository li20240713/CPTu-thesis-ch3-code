"""
hammer_2022_sensing_developing_distance.py — 感知距离 d_s 与发展距离 d_d 的来源示意图。

参考: Hammer H.B., Nordal S., L'Heureux J.-S., Skrede H. (2022).
      Thin-layer detection from the cone resistance rate of change.
      Cone Penetration Testing 2022. DOI: 10.1201/9781003308829-61

用一条合成的 CPTu 剖面 (上软下硬, 黏→砂) 展示:
  - 锥尖阻力 qc(z)       在层界面附近的 S 形过渡;
  - 锥尖阻力相对变化率 m(z) = (Δq/Δz_N) / q_avg,  Δz_N = Δz/d_c;
  - 由 m 在界面之上 / 之下回落到 ~0 的位置, 引出感知距离 d_s 与发展距离 d_d。

横轴取以锥径 d_c 归一化的深度 u = (z - z_int)/d_c, 使 d_s、d_d 直接以 d_c 倍数呈现。
脚本仅用于方法解释/示意图, 数据为合成剖面。
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

from methods.plot_style import set_style, save
import paths

set_style()

# ===================== 参数 =====================
DC = 0.0357                 # 锥径 d_c (m)
Z_INT = 10.0                # 层界面深度 (m), 仅作物理参考
QC_LO, QC_HI = 5.0, 25.0    # 上软层 / 下硬层 特征锥尖阻力 (MPa)
SIGMA_S, SIGMA_D = 0.35, 2.0  # 过渡半宽(以 d_c 计): 上侧陡->短感知, 下侧缓->长发展

# ===================== 归一化深度网格 =====================
u = np.arange(-15, 15.0001, 0.02)
# 不对称 S 形过渡 (上软下硬, 黏→砂): 界面之上陡、之下缓
G = np.where(u <= 0,
             0.5 * (1.0 + np.tanh(u / SIGMA_S)),
             0.5 * (1.0 + np.tanh(u / SIGMA_D)))
qc = QC_LO + (QC_HI - QC_LO) * G

# ===================== m = (Δq/Δz_N) / q_avg, Δz_N = Δu = Δz/d_c =====================
du = np.diff(u)
dq = np.diff(qc)
qavg = (qc[:-1] + qc[1:]) / 2.0
m = (dq / du) / qavg
u_mid = (u[:-1] + u[1:]) / 2.0

# ===================== 由 m 回落到阈值处确定 d_s, d_d =====================
# Hammer 操作定义: 取界面两侧各自的 m 局部峰值 (界面处最陡) 向外回落到 ~0,
# 而不是取全局峰值 (不对称 m 时全局峰值偏在陡侧, 会使缓侧被误判为"已回零")。
THR_FRAC = 0.05           # 取局部峰值 5% 作为"回到 ~0"的工程阈值

# 左侧 (u<0): 感知起点
left_ok = u_mid < 0
il = int(np.argmax(np.where(left_ok, m, -np.inf)))
m_s_peak = m[il]
thr_s = THR_FRAC * m_s_peak
k = il
while k > 0 and m[k] > thr_s:
    k -= 1
u_s = (u_mid[0] if k == 0
       else u_mid[k] + (thr_s - m[k]) * (u_mid[k + 1] - u_mid[k]) / (m[k + 1] - m[k]))
d_s = abs(u_s)             # 感知距离, 以 d_c 倍数计

# 右侧 (u>0): 发展到位
right_ok = u_mid > 0
ir = int(np.argmax(np.where(right_ok, m, -np.inf)))
m_d_peak = m[ir]
thr_d = THR_FRAC * m_d_peak
k = ir
while k < len(m) - 1 and m[k] > thr_d:
    k += 1
u_d = (u_mid[-1] if k == len(m) - 1
       else u_mid[k - 1] + (thr_d - m[k - 1]) * (u_mid[k] - u_mid[k - 1]) / (m[k] - m[k - 1]))
d_d = u_d                  # 发展距离, 以 d_c 倍数计

print(f"左侧 m 峰值 = {m_s_peak:.3f} @ u = {u_mid[il]:.2f}")
print(f"右侧 m 峰值 = {m_d_peak:.3f} @ u = {u_mid[ir]:.2f}")
print(f"感知距离 d_s ≈ {d_s:.2f} d_c  ({d_s * DC * 1000:.1f} mm)")
print(f"发展距离 d_d ≈ {d_d:.2f} d_c  ({d_d * DC * 1000:.1f} mm)")

# ===================== 绘图 =====================
fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=300)

l_qc, = ax.plot(u, qc, color="#1C4D8D", linewidth=2.2)
ax.set_xlabel(r"归一化深度 $u=(z-z_{\mathrm{int}})/d_c$", fontname="SimSun", labelpad=10)
ax.set_ylabel(r"锥尖阻力 $q_c\;(\mathrm{MPa})$", fontname="SimSun", labelpad=10, color="#1C4D8D")
ax.set_xlim(-15, 15)
ax.set_ylim(0, 30)
ax.set_xticks(np.arange(-15, 16, 5))
ax.set_yticks(np.arange(0, 31, 5))
ax.tick_params(axis="both", direction="out", width=1.5, labelsize=12, colors="black")
for spine in ax.spines.values():
    spine.set_linewidth(1.5)

# 右轴: m
ax2 = ax.twinx()
l_m, = ax2.plot(u_mid, m, color="#C2185B", linewidth=2.2)
ax2.set_ylabel(r"阻力变化率 $m$", fontname="SimSun", labelpad=10, color="#C2185B")
ax2.tick_params(axis="y", colors="#C2185B", width=1.5, labelsize=12)
ax2.set_ylim(0, np.max(m) * 1.18)
ax2.set_yticks(np.linspace(0, np.max(m) * 1.18, 6))

# 层界面 (点线)
ax.axvline(0, color="black", linestyle=":", linewidth=1.3)
ax.text(0.25, 28.0, "层界面 $z_{\mathrm{int}}$", fontname="SimSun", fontsize=11, color="black")

# d_s / d_d 竖向虚线
ax.axvline(u_s, color="#444444", linestyle="--", linewidth=1.3)
ax.axvline(u_d, color="#444444", linestyle="--", linewidth=1.3)

# 标注 d_s、d_d
ax.text(u_s / 2, 25.5, f"感知距离 $d_s$\n≈ {d_s:.1f} $d_c$", fontname="SimSun",
        ha="center", va="top", fontsize=11)
ax.text(u_d / 2, 25.5, f"发展距离 $d_d$\n≈ {d_d:.1f} $d_c$", fontname="SimSun",
        ha="center", va="top", fontsize=11)

# 图例 (英文, 顶部)
ax.legend([l_qc, l_m], [r"$q_c$", r"$m$"], loc="upper left",
          frameon=True, fancybox=False, edgecolor="black",
          prop=FontProperties(family="Times New Roman", size=11))
ax.get_legend().get_frame().set_linewidth(1.5)

fig.tight_layout()
save_path = paths.output("literature", "hammer_2022_sensing_developing_distance.svg")
save(fig, save_path, dpi=300)
print(f"✓ 图已保存: {save_path}")
plt.close(fig)
