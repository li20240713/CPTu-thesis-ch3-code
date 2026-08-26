from matplotlib import pyplot as plt
import pandas as pd
import numpy as np
import matplotlib as mpl

# ================= 全局样式设置（符合您的偏好）=================

# 字体设置：英文使用Times New Roman，中文使用合适字体
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']  # 中文宋体 + 英文TNR
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 12


# ================= 数据读取 =================
df = pd.read_excel('UWA-05.xlsx')

# 提取三组数据
x1, y1 = df['d50_1'], df['Psi_1']
x2, y2 = df['d50_2'], df['Psi_2']
x3, y3 = df['d50_3'], df['Psi_3']

# ================= 绘图美化 =================
fig, ax = plt.subplots()

# 绘制三条曲线：线宽=1，不同线型，指定颜色
ax.plot(x1, y1, color='#4A70A9', linewidth=1.5, linestyle='-', label='Jardine et al. (1992)')
ax.plot(x2, y2, color='#AED6CF', linewidth=1.5, linestyle='-', label='Shell UK Ltd database')
ax.plot(x3, y3, color='#D32F2F', linewidth=1.5, linestyle='-', label='CUR (2001)')

# 坐标轴标签（请根据实际物理意义修改）
ax.set_xlabel(r'平均粒径 $d_{50}\ \mathrm{(mm)}$', fontname='SimSun')
ax.set_ylabel(r'桩土临界摩擦角 $\delta_f\prime$', fontname='SimSun')

ax.tick_params(which='major', direction='in', length=5, width=1.5)
ax.tick_params(which='minor', direction='in', length=3, width=1.2)

for spine in ax.spines.values():
    spine.set_linewidth(1.5)

from matplotlib.ticker import ScalarFormatter

# 创建格式化器并禁用科学计数法
formatter = ScalarFormatter(useMathText=False)
formatter.set_scientific(False)  # 关键：禁用科学计数法
formatter.set_useOffset(False)   # 禁用偏移量

ax.set_xscale('log')
ax.set_xticks([0.01, 0.1, 1, 10])
ax.xaxis.set_major_formatter(formatter)


ax.set_ylim(20, 40)
ax.set_yticks(np.arange(20, 41, 4))

# 添加图例
legend = ax.legend(
    loc='upper right',
    frameon=True,
    fancybox=False,
    edgecolor='black',
    facecolor='white'
)

# 布局优化，防止标签被截断
plt.tight_layout()

# ================= 导出保存 =================
# 按您偏好保存为SVG矢量格式
plt.savefig('lnterface friction angle in sand.svg', format='svg', bbox_inches='tight')

plt.show()