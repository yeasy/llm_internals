"""生成 11.5 节插图：前缀树的匹配、拆分节点与从叶子淘汰。

正文位置：11_serving/11.5_prefix_reuse.md
输出：11_serving/_images/ch11_5_radix_tree_ops.png

三个时刻自上而下排列，根在左、叶在右，同一个节点在三行里横坐标相同：① 请求 A（14 个
词元）结束，整条序列是一条边；② 请求 B 与 A 共享前 10 个词元，匹配停在边的中间，节点
拆成两段，B 的后缀挂成新叶子，B 经过的路径引用计数加 1；③ 又来过一个不相干的请求 C
之后显存不足，只在引用计数为 0 的叶子里挑最久未用的淘汰。
词元与 ch11_5_block_hash_chain.py 用同一组，便于对照两种做法的命中长度（8 与 10）。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from _diagram import (ACCENT, FS_NAME, FS_SMALL, FS_TEXT, MASK_EDGE, MASK_FACE, MUTED, arrow,
                      box, finish, label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("11_serving", "ch11_5_radix_tree_ops.png")

WIDTH = 60.0
ROOT_X, ROOT_W = 13.6, 3.2
L1_X, L1_W = 20.0, 13.0
L2_X, L2_W = 37.0, 9.0
NOTE_X = L2_X + L2_W + 1.0
NODE_H = 4.0


def heading(ax, y, title, note):
    label(ax, 0.0, y + 1.5, title, ha="left", fontsize=FS_NAME, bold=True)
    label(ax, 0.0, y + 0.1, note, ha="left", va="top", fontsize=FS_SMALL, color=MUTED)


def root(ax, cy):
    box(ax, ROOT_X, cy - 1.2, ROOT_W, 2.4, "根", "plain", fontsize=FS_SMALL)


def node(ax, x, w, cy, tokens, meta, kind="data", evicted=False):
    """画一个节点：上一行是这条边上的词元，下一行是引用计数与最近访问时刻。"""
    y = cy - NODE_H / 2
    if evicted:
        ax.add_patch(Rectangle((x, y), w, NODE_H, facecolor=MASK_FACE, edgecolor=MASK_EDGE,
                               linewidth=1.5, linestyle="--", zorder=2))
    else:
        box(ax, x, y, w, NODE_H, "", kind)
    color = MUTED if evicted else "#141413"
    label(ax, x + w / 2, cy + 0.85, tokens, fontsize=FS_TEXT, bold=True, color=color)
    label(ax, x + w / 2, cy - 0.95, meta, fontsize=FS_SMALL, color=color)


def main():
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(11.0, 7.0))

    # ---------- ① ----------
    y1 = 34.0
    heading(ax, y1, "① 请求 A 结束", "整条序列是一条边")
    root(ax, y1)
    node(ax, L1_X, L1_W, y1, "ABCDEFGHIJKLMN", "引用 0，t=1")
    arrow(ax, (ROOT_X + ROOT_W, y1), (L1_X, y1), color=MUTED)

    # ---------- ② ----------
    y2, dy = 24.0, 2.8
    heading(ax, y2, "② 请求 B 到达", "命中 10 个词元，\n节点一分为二")
    root(ax, y2)
    node(ax, L1_X, L1_W, y2, "ABCDEFGHIJ", "引用 1，t=2")
    node(ax, L2_X, L2_W, y2 + dy, "KLMN", "引用 0，t=2")
    node(ax, L2_X, L2_W, y2 - dy, "wxyz", "引用 1，t=2", kind="new")
    arrow(ax, (ROOT_X + ROOT_W, y2), (L1_X, y2), color=MUTED)
    for s in (1, -1):
        arrow(ax, (L1_X + L1_W, y2 + 0.6 * s), (L2_X, y2 + dy * s), color=MUTED)
    label(ax, NOTE_X, y2 + dy, "A 的旧后缀", ha="left", fontsize=FS_SMALL, color=MUTED)
    label(ax, NOTE_X, y2 - dy, "B 的后缀：只需\nPrefill 这 4 个词元", ha="left",
          fontsize=FS_SMALL, color=ACCENT)

    # ---------- ③ ----------
    y3, yq = 11.0, 2.4
    heading(ax, y3 - 2.0, "③ 显存不足", "请求 C 也已结束，\n要腾出 4 个词元")
    root(ax, y3 - 2.0)
    node(ax, L1_X, L1_W, y3, "ABCDEFGHIJ", "引用 1，t=2")
    node(ax, L1_X, L1_W, yq, "PQRSTU", "引用 0，t=3")
    node(ax, L2_X, L2_W, y3 + dy, "KLMN", "引用 0，t=2", evicted=True)
    node(ax, L2_X, L2_W, y3 - dy, "wxyz", "引用 1，t=2", kind="new")
    arrow(ax, (ROOT_X + ROOT_W, y3 - 1.6), (L1_X, y3 - 0.4), color=MUTED)
    arrow(ax, (ROOT_X + ROOT_W, y3 - 2.6), (L1_X, yq + 1.0), color=MUTED)
    for s in (1, -1):
        arrow(ax, (L1_X + L1_W, y3 + 0.6 * s), (L2_X, y3 + dy * s), color=MUTED)
    label(ax, NOTE_X, y3 + dy, "淘汰：叶子、无人引用、\n最久未用", ha="left",
          fontsize=FS_SMALL, color=ACCENT)
    label(ax, NOTE_X, y3 - dy, "B 还在运行，不可淘汰", ha="left", fontsize=FS_SMALL, color=MUTED)
    label(ax, L1_X + L1_W + 1.0, yq, "无人引用，但比 KLMN 新，保留", ha="left",
          fontsize=FS_SMALL, color=MUTED)

    for y in (30.6, 17.6):
        ax.plot([0.0, WIDTH], [y, y], color="#d9d8d3", lw=1.0, zorder=0)

    finish(fig, ax, OUTPUT, xlim=(-0.3, WIDTH + 0.3), ylim=(-0.2, 36.8))


if __name__ == "__main__":
    main()
