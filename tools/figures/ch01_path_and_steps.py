"""生成 1.4 节插图：同一段长度为 n 的序列，三种层把首尾连起来各要走几跳。

正文位置：01_introduction/1.4_transformer_idea.md
输出：01_introduction/_images/ch01_path_and_steps.png

三幅共用一套坐标：横向是位置，纵向是跳数，每上一格走一跳。序列长度固定为 8，
卷积核宽 k = 3，粗线是位置 1 的信息走到位置 8 的一条最短路径：
- 循环层：要经过中间每一个位置，路径长 n - 1，且各步必须依次执行。
- 卷积层：每层把感受野扩大 k - 1，堆到覆盖全序列要 ceil((n-1)/(k-1)) 层；同层
  各位置可并行。
- 自注意力：位置 8 一次读到全部位置，路径长 1，顺序步数 1，代价是 n x n 张分数表。
图中的层数与跳数由脚本按 n、k 算出，运行时打印。
"""

from __future__ import annotations

import math

from _canvas import SMALL, TITLE, arrow, canvas, card, line, save, text
from _diagram import INK, MUTED, NEW_EDGE
from _style import image_path, use_cjk_font

OUTPUT = image_path("01_introduction", "ch01_path_and_steps.png")

N = 8
K = 3
CONV_LAYERS = math.ceil((N - 1) / (K - 1))

CELL, CELL_H, PITCH = 22, 20, 26
LEVEL = 34                 # 一跳对应的高度
BASE = 356                 # 第 0 跳那一行的上沿
PANELS = (34, 268, 502)    # 三幅的左边界
PANEL_W = (N - 1) * PITCH + CELL


def spot(x0, i, level):
    """第 level 行位置 i（从 0 起）方格的左上角。"""
    return x0 + i * PITCH, BASE - level * LEVEL


def cell(ax, x0, i, level, on):
    x, y = spot(x0, i, level)
    card(ax, x, y, CELL, CELL_H, str(i + 1), "new" if on else "data", SMALL, lw=1.1,
         radius=3, zorder=4)


def hop(ax, x0, src, dst, bold):
    """从下一行的方格顶边连到上一行的方格底边；src、dst 都是 (位置, 行)。"""
    (xa, ya), (xb, yb) = spot(x0, *src), spot(x0, *dst)
    a, b = (xa + CELL / 2, ya), (xb + CELL / 2, yb + CELL_H)
    if bold:
        arrow(ax, a, b, color=NEW_EDGE, lw=2.4, head=9, zorder=3)
    else:
        line(ax, a, b, color="#8fcfb8", lw=0.9)


def heading(ax, x0, name, hops, note):
    cx = x0 + PANEL_W / 2
    text(ax, cx, 62, f"{name}：{hops} 跳", 15, INK, bold=True)
    text(ax, cx, 410, note, SMALL, MUTED, spacing=1.5)


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(440)
    text(ax, 360, 24, "位置 1 的信息要走几跳才到位置 8", TITLE, bold=True)

    # 循环层：每一步只前进一个位置，八个状态依次算出。
    x0 = PANELS[0]
    heading(ax, x0, "循环层", N - 1, f"{N} 步依次计算，不可并行\n路径长 O(n)")
    for i in range(N):
        cell(ax, x0, i, i, True)
        if i:
            hop(ax, x0, (i - 1, i - 1), (i, i), True)

    # 卷积层：自顶向下算感受野，顶层只看位置 8，每往下一层向左扩 k - 1 个位置。
    x0 = PANELS[1]
    heading(ax, x0, "卷积层", CONV_LAYERS, f"k = {K}，每层向左扩 {K - 1} 个位置\n路径长 O(n/k)，同层可并行")
    cone = [set(range(max(0, N - 1 - (CONV_LAYERS - lv) * (K - 1)), N))
            for lv in range(CONV_LAYERS + 1)]
    path = [min(N - 1, lv * (K - 1)) for lv in range(CONV_LAYERS + 1)]
    for lv in range(CONV_LAYERS + 1):
        for i in range(N):
            cell(ax, x0, i, lv, i in cone[lv])
        if lv == CONV_LAYERS:
            break
        for dst in cone[lv + 1]:
            for src in range(dst - (K - 1), dst + 1):
                if src in cone[lv]:
                    hop(ax, x0, (src, lv), (dst, lv + 1),
                        src == path[lv] and dst == path[lv + 1])

    # 自注意力：位置 8 一次读到全部位置。
    x0 = PANELS[2]
    heading(ax, x0, "自注意力层", 1, f"全部位置并行，路径长 O(1)\n代价是 {N}×{N} 张分数表")
    for i in range(N):
        cell(ax, x0, i, 0, True)
        cell(ax, x0, i, 1, i == N - 1)
        hop(ax, x0, (i, 0), (N - 1, 1), i == 0)

    # 公用的纵轴：只在最左侧标一次。
    arrow(ax, (18, BASE + CELL_H), (18, BASE - 7 * LEVEL), color=MUTED, lw=1.1)
    text(ax, 18, BASE - 7 * LEVEL - 10, "跳数", SMALL, MUTED)
    save(fig, OUTPUT)
    print(f"n = {N}, k = {K}")
    print(f"循环层路径长 = n - 1 = {N - 1}，顺序步数 = {N}")
    print(f"卷积层层数 = ceil((n-1)/(k-1)) = {CONV_LAYERS}，感受野 = 1+L(k-1) = "
          f"{1 + CONV_LAYERS * (K - 1)}，顺序步数 = 1")
    print(f"自注意力路径长 = 1，顺序步数 = 1，分数表 {N}x{N} = {N * N} 格")


if __name__ == "__main__":
    main()
