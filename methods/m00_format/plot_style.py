"""
methods/m00_format/plot_style.py — 统一绘图格式库
========================================
目标：让第三章所有图（方法对比 / 应用验证 / 文献复现 / 参数分析）的
字体、配色、分格（子图）、刻度、标注、导出格式保持一致。

使用方法（在每个脚本开头）：
    from methods.m00_format.plot_style import set_style, new_figure, label_panel, save
    set_style()                        # 应用全局格式
    fig, ax = new_figure()             # 创建统一画布
    ... 绘图 ...
    label_panel(ax, "(a)")             # 子图标注
    save(fig, "5_Output/.../fig.svg")   # 300 DPI + tight 导出

规范来源（用户绘图约定）：
- 字体：英文/数字 Times New Roman，中文 SimSun
- 坐标轴刻度以 0/2/5 结尾
- 深度图 y 轴反转（向下为深度增大）
- 拟合曲线：虚线 + ☆（空心星）
- 密度曲线：虚线 + ○（空心圆）
- 直方图：黑边 + rwidth=0.7
- 导出 SVG，300 DPI，bbox_inches='tight'
- 配色 palette：#0C2C55 #303F9F #009688 ...
- 子图标注 (a)(b) 置于左上或右下
"""

from __future__ import annotations

import os
import warnings

import matplotlib
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib import rcParams

# ----------------------------------------------------------------------
# 1. 配色（来自用户规范）
# ----------------------------------------------------------------------
PALETTE = {
    "navy":  "#0C2C55",
    "blue":  "#303F9F",
    "teal":  "#009688",
    "amber": "#FF6F00",
    "red":   "#C62828",
    "grey":  "#616161",
}
COLOR_CYCLE = ["#0C2C55", "#303F9F", "#009688", "#FF6F00", "#C62828", "#616161"]

FONT_EN = "Times New Roman"
FONT_CN = "SimSun"

# 默认画布尺寸（英寸），保证各图分格一致
DEFAULT_FIGSIZE = (10, 5.0)

# 检查关键字体是否存在（只警告一次，不阻断）
_AVAILABLE_FONTS = {f.name for f in fm.fontManager.ttflist}

def _check_fonts() -> None:
    missing = []
    if FONT_EN not in _AVAILABLE_FONTS:
        missing.append(FONT_EN)
    if FONT_CN not in _AVAILABLE_FONTS:
        missing.append(FONT_CN)
    if missing:
        warnings.warn(
            f"[plot_style] 找不到字体 {missing}；中文可能显示为方块。"
            f"当前可用字体示例: {sorted(_AVAILABLE_FONTS & {'Arial','DejaVu Sans','SimSun','SimHei','Microsoft YaHei','Times New Roman'})}",
            UserWarning,
            stacklevel=2,
        )

# 线条/标记样式预设（按用户约定）
FIT_STYLE = dict(        # 拟合曲线：虚线 + 空心星 ☆
    linestyle="--", linewidth=1.6,
    marker="*", markersize=9,
    markerfacecolor="none", markeredgewidth=1.2,
)
DENSITY_STYLE = dict(    # 密度曲线：虚线 + 空心圆 ○
    linestyle="--", linewidth=1.5,
    marker="o", markersize=7,
    markerfacecolor="none", markeredgewidth=1.2,
)
HIST_STYLE = dict(       # 直方图：黑边 + rwidth=0.7
    edgecolor="black", linewidth=1.0, rwidth=0.7, alpha=0.85,
)


# ----------------------------------------------------------------------
# 2. 全局格式
# ----------------------------------------------------------------------
def set_style() -> None:
    """应用全局 matplotlib 格式。每个脚本开头调用一次即可。"""
    _check_fonts()
    # 全局字体配置（2026-10-23 用户定）：英文 Times New Roman 优先，中文回退宋体；
    # 公式（$...$）用 STIX；关闭 unicode 负号转义避免负号显示为方块。
    # TNR 排首位：未显式指定字体的拉丁字母/数字走 TNR，中文因 TNR 无字形回退宋体；
    # 中文文本（轴标签/图例）在各绘制处显式指定 fontname=FONT_CN(=SimSun)。
    rcParams["font.family"] = "sans-serif"
    rcParams["font.sans-serif"] = [FONT_EN, FONT_CN]
    # 关闭 unicode 负号转义，避免负号显示为方块
    rcParams["axes.unicode_minus"] = False
    # 公式（$...$ 内的内容）使用 STIX 字体
    rcParams["mathtext.fontset"] = "stix"
    rcParams["font.size"] = 11
    rcParams["axes.titlesize"] = 12
    rcParams["axes.labelsize"] = 11
    rcParams["xtick.labelsize"] = 10
    rcParams["ytick.labelsize"] = 10
    rcParams["legend.fontsize"] = 10
    rcParams["legend.frameon"] = False
    rcParams["figure.dpi"] = 150            # 屏幕显示
    rcParams["savefig.dpi"] = 300           # 导出
    rcParams["savefig.format"] = "svg"
    rcParams["savefig.bbox"] = "tight"
    # 文字转矢量路径导出：中/英文字符均嵌入为 outline，与查看端字体无关（根治 SVG 中文变豆腐块）
    rcParams["svg.fonttype"] = "path"
    rcParams["axes.grid"] = False      # 统一关闭网格线（如需局部开启，调用 ax.grid(True)）
    rcParams["grid.alpha"] = 0.3
    rcParams["grid.linestyle"] = "--"
    rcParams["grid.linewidth"] = 0.6
    rcParams["axes.linewidth"] = 1.0
    rcParams["xtick.direction"] = "in"
    rcParams["ytick.direction"] = "in"
    rcParams["axes.axisbelow"] = True        # 网格线在图形下方


# ----------------------------------------------------------------------
# 3. 画布 / 子图
# ----------------------------------------------------------------------
def new_figure(width: float = DEFAULT_FIGSIZE[0],
               height: float = DEFAULT_FIGSIZE[1],
               nrows: int = 1, ncols: int = 1):
    """创建统一格式的画布，返回 (fig, ax) 或 (fig, axs)。"""
    set_style()
    fig, axs = plt.subplots(nrows, ncols, figsize=(width, height))
    return fig, axs


def label_panel(ax, text: str = "(a)", loc: str = "tl") -> None:
    """子图标注 (a)(b)：loc='tl' 左上 / 'br' 右下。"""
    if loc == "tl":
        ax.text(0.02, 0.98, text, transform=ax.transAxes,
                va="top", ha="left", fontsize=11)
    else:  # 'br'
        ax.text(0.98, 0.02, text, transform=ax.transAxes,
                va="bottom", ha="right", fontsize=11)


# ----------------------------------------------------------------------
# 3.5 统一子图基础风格（替代各脚本内重复的 apply_base_style）
# ----------------------------------------------------------------------
def apply_base_style(ax, xlabel=None, ylabel=None, title=None,
                     invert_y=True, add_tip_label=True,
                     tip_text="桩尖 ($z'=0$)", grid=False) -> None:
    """
    统一子图外观：刻度向外、边框加粗、深度轴反转、可选桩尖标注与 z'=0 参考线。
    用法与原各脚本的 apply_base_style 完全一致。
    """
    ax.tick_params(axis='both', which='major',
                   labelsize=12, pad=8,
                   direction='out', width=1.5, length=6)
    ax.grid(grid)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    if invert_y:
        ax.invert_yaxis()
    if add_tip_label:
        ax.text(0.04, 0.95, tip_text,
                transform=ax.get_yaxis_transform(),
                fontsize=12, fontname=FONT_CN,
                verticalalignment='top')
        ax.axhline(0, color='black', linestyle='-', linewidth=1.0)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=12, fontname=FONT_CN, labelpad=10)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=12, fontname=FONT_CN, labelpad=10)
    if title:
        ax.set_title(title, fontsize=12, fontname=FONT_CN, pad=10)
    for _lbl in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        _lbl.set_fontname(FONT_EN)


# ----------------------------------------------------------------------
# 4. 坐标轴格式
# ----------------------------------------------------------------------
def set_depth_axis(ax) -> None:
    """深度图：反转 y 轴（深度向下增大）。"""
    ax.invert_yaxis()


def ticks_025(ax, axis: str = "both", step: float = 10.0) -> None:
    """
    坐标轴刻度以 0/2/5 结尾（如 0, 2, 5, 10, 12, 15, 20, 22, 25 ...）。
    step: 每个大格跨度（默认 10），其内部标 0/2/5 三个位置。
    注意：须在绘图后调用，以读取当前坐标轴范围。
    """
    def _nice(vmin, vmax):
        ticks = []
        base = step * int(vmin // step)
        while base <= vmax + 1e-9:
            for off in (0.0, 2.0, 5.0):
                t = base + off
                if vmin - 1e-9 <= t <= vmax + 1e-9:
                    ticks.append(t)
            base += step
        return ticks

    if axis in ("x", "both"):
        lo, hi = ax.get_xlim()
        ax.set_xticks(_nice(lo, hi))
    if axis in ("y", "both"):
        lo, hi = ax.get_ylim()
        ax.set_yticks(_nice(lo, hi))


# ----------------------------------------------------------------------
# 5. 导出
# ----------------------------------------------------------------------
def _has_cjk(text: str) -> bool:
    """判断字符串是否含中日韩字符（含全角标点）。"""
    return any("\u2e80" <= ch <= "\u9fff" or "\uff00" <= ch <= "\uffef"
               for ch in text)


def save(fig, path: str, dpi: int = 300, bbox: str | None = "tight") -> None:
    """导出 SVG（300 DPI）。自动创建父目录。

    bbox='tight' 按内容裁剪边界（默认，与历史行为一致）；
    bbox=None 保留画布原始尺寸（如需严格 8×6 英寸输出时使用）。"""
    # 强制所有坐标轴刻度标签字体为 Times New Roman——不依赖字体回退链顺序，
    # 保证每张图（无论由哪个脚本生成）的刻度数字均为新罗马。
    # 例外：含中文的刻度标签（如「本文」）保留自身字体，否则会变豆腐块。
    fig.canvas.draw()
    for ax in fig.axes:
        for lbl in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            if _has_cjk(lbl.get_text()):
                continue
            lbl.set_fontname(FONT_EN)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    # 用 rc_context 强制 svg.fonttype='path'，避免外部代码/其他 import 覆盖 rcParams 导致豆腐块
    with plt.rc_context({
        "svg.fonttype": "path",
        "font.family": [FONT_EN, FONT_CN],
        "font.serif": [FONT_EN, FONT_CN],
        # 注：mathtext.fontset 由各脚本自行决定（set_style 默认 stix；
        # 若脚本改为 custom 以支持 \text{} 中文混排，此处不强制覆盖）。
        "savefig.dpi": dpi,
        "savefig.bbox": bbox,
    }):
        fig.savefig(path, dpi=dpi, bbox_inches=bbox, format="svg")
    # 校验：若 SVG 中仍出现 <text> 元素，说明 path 转换失效，立即告警
    try:
        with open(path, "r", encoding="utf-8") as f:
            svg_src = f.read()
        if "<text" in svg_src:
            warnings.warn(
                f"[plot_style] {path} 中仍包含 <text> 元素，"
                f"SVG 中文可能在无 SimSun 的查看端显示为方块。请检查 svg.fonttype。",
                UserWarning,
                stacklevel=2,
            )
    except Exception:
        pass
    print(f"[plot_style] 已保存: {path}")
