"""按正文显示宽度布图的画布与原语。

画布宽 720，一个坐标单位等于正文里的一个像素，y 轴向下；字号也按像素给出。
布图时因此可以直接判断：小于 12 的字在正文里偏小，高度超过 900 的图一屏放不下。
配色沿用 `_diagram.py` 的角色约定：蓝＝数据，橙＝权重，青绿＝新加入，紫＝强调，
灰＝中性。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

from _diagram import DATA_EDGE, INK, KINDS, MASK_FACE, MUTED

WIDTH = 720
DPI = 150
SCALE = 2                       # 输出像素 = 坐标单位 × 2，高分屏下仍清晰
PX = SCALE * 72 / DPI           # 1 像素对应多少磅

TITLE, NAME, TEXT, SMALL = 16, 14, 13, 12   # 常用字号（像素）

# 0 到 1 的权重用同一条蓝色渐变；深色格里改用白字。
BLUES = LinearSegmentedColormap.from_list(
    "book_blues", ["#ffffff", "#dbe9fa", "#8db9ee", "#2a78d6", "#1a559c"])


def canvas(height: float, width: float = WIDTH):
    size = (width * SCALE / DPI, height * SCALE / DPI)
    fig = plt.figure(figsize=size)
    fig.page_size = size
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    return fig, ax


def text(ax, x, y, s, size=TEXT, color=INK, ha="center", va="center", bold=False,
         spacing=1.35, zorder=6, **kwargs):
    return ax.text(x, y, s, fontsize=size * PX, color=color, ha=ha, va=va,
                   fontweight="bold" if bold else "normal", linespacing=spacing,
                   zorder=zorder, **kwargs)


def card(ax, x, y, w, h, s="", kind="neutral", size=TEXT, *, bold=False, color=INK,
         lw=1.4, radius=5, dashed=False, zorder=2, spacing=1.35, face=None, edge=None):
    """左上角在 (x, y) 的圆角方框；返回中心坐标。radius=0 时画直角。"""
    fc, ec = KINDS[kind]
    style = dict(facecolor=face or fc, edgecolor=edge or ec, linewidth=lw, zorder=zorder,
                 linestyle=(0, (4, 3)) if dashed else "-")
    if radius:
        ax.add_patch(FancyBboxPatch((x, y), w, h, mutation_aspect=1,
                                    boxstyle=f"round,pad=0,rounding_size={radius}", **style))
    else:
        ax.add_patch(Rectangle((x, y), w, h, **style))
    if s:
        text(ax, x + w / 2, y + h / 2, s, size, color, bold=bold, spacing=spacing,
             zorder=zorder + 1)
    return x + w / 2, y + h / 2


def arrow(ax, *points, color=MUTED, lw=1.4, head=11, both=False, rad=0.0, dashed=False,
          zorder=3):
    """依次经过各点的折线，箭头画在最后一段的末端。"""
    points = [tuple(p) for p in points]
    dash = (0, (4, 3)) if dashed else "-"
    if len(points) > 2:
        xs, ys = zip(*points[:-1])
        ax.plot(xs, ys, color=color, lw=lw, ls=dash, zorder=zorder,
                solid_joinstyle="round", solid_capstyle="butt")
    ax.annotate("", xy=points[-1], xytext=points[-2], zorder=zorder,
                arrowprops=dict(arrowstyle="<|-|>" if both else "-|>", color=color, lw=lw,
                                linestyle=dash, shrinkA=0, shrinkB=0, mutation_scale=head,
                                connectionstyle=f"arc3,rad={rad}"))


def line(ax, *points, color=MUTED, lw=1.2, dashed=False, zorder=1):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, lw=lw, ls=(0, (4, 3)) if dashed else "-", zorder=zorder,
            solid_joinstyle="round")


def cells(ax, x, y, values, cw, ch, kind="data", size=SMALL, *, fmt=str, rows=None,
          marks=None, zorder=2):
    """写着数值的矩阵，左上角在 (x, y)。

    rows 按行指定配色，marks 按 (行, 列) 指定配色；值为 None 的格子留空。
    返回 (右边界, 下边界)。
    """
    n_rows, n_cols = len(values), len(values[0])
    for i, row in enumerate(values):
        for j, v in enumerate(row):
            face, edge = KINDS[(marks or {}).get((i, j), (rows or {}).get(i, kind))]
            ax.add_patch(Rectangle((x + j * cw, y + i * ch), cw, ch, facecolor=face,
                                   edgecolor=edge, linewidth=0.8, zorder=zorder))
            if v is not None:
                text(ax, x + (j + 0.5) * cw, y + (i + 0.5) * ch, fmt(v), size,
                     zorder=zorder + 1)
    ax.add_patch(Rectangle((x, y), n_cols * cw, n_rows * ch, fill=False,
                           edgecolor=KINDS[kind][1], linewidth=1.5, zorder=zorder + 2))
    return x + n_cols * cw, y + n_rows * ch


def heat(ax, x, y, values, cw, ch, size=TEXT, *, fmt="{:.2f}".format, masked=()):
    """0 到 1 的权重热力图：颜色越深权重越高；masked 里的格子涂灰并写 0。"""
    n_rows, n_cols = len(values), len(values[0])
    for i, row in enumerate(values):
        for j, v in enumerate(row):
            hidden = (i, j) in masked
            ax.add_patch(Rectangle((x + j * cw, y + i * ch), cw, ch, edgecolor="white",
                                   facecolor=MASK_FACE if hidden else BLUES(v),
                                   linewidth=1.6, zorder=2))
            text(ax, x + (j + 0.5) * cw, y + (i + 0.5) * ch, "0" if hidden else fmt(v), size,
                 MUTED if hidden else ("white" if v > 0.55 else INK))
    ax.add_patch(Rectangle((x, y), n_cols * cw, n_rows * ch, fill=False,
                           edgecolor=DATA_EDGE, linewidth=1.4, zorder=3))


def plus(ax, x, y, r=9, symbol="+", color=INK):
    ax.add_patch(Circle((x, y), r, facecolor="white", edgecolor=color, linewidth=1.4,
                        zorder=5))
    text(ax, x, y, symbol, 15, color, zorder=6)


def dots(ax, x, y, *, vertical=False, color=MUTED, gap=6, r=1.7):
    """手工画三个点当省略号，不依赖字体里有没有对应字形。"""
    for k in (-1, 0, 1):
        dx, dy = (0, k * gap) if vertical else (k * gap, 0)
        ax.add_patch(Circle((x + dx, y + dy), r, facecolor=color, edgecolor="none", zorder=6))


def chart_axes(fig, x, y, w, h, *, size=SMALL):
    """在画布上按像素位置放一个坐标系，去掉上、右两条边框。"""
    fig_w, fig_h = (v * DPI / SCALE for v in fig.page_size)
    ax = fig.add_axes((x / fig_w, 1 - (y + h) / fig_h, w / fig_w, h / fig_h))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(labelsize=size * PX, colors=MUTED, labelcolor=INK, length=3)
    return ax


def save(fig, output):
    # 带窗口的后端会把图高取整到屏幕像素，存盘前改回原尺寸，各平台输出才一致。
    fig.set_size_inches(fig.page_size, forward=False)
    fig.savefig(output, dpi=DPI, facecolor="white")
    print(f"已写入 {output}")
