"""生成 12.3 节插图：四种注意力模式在同一张 [n, n] 矩阵上的形状。

正文位置：12_encoder_models/12.3_longformer_bigbird.md
输出：12_encoder_models/_images/ch12_sparse_patterns.png

取 n = 36（真实配置里 n 是 4,096，格子画不下），行是 Query 位置、列是 Key 位置，
蓝色格表示这一对要算分数。窗口每侧取 3 个位置，加自身共 7 个；全局词元取位置 1 和 2。
BigBird 取块大小 3：普通查询块看左中右窗口块、1 个全局块、1 个随机块，
第 0 个全局查询块读取全部位置。这是缩小的模式示意，不是正文的完整配置。
每幅下方给出被算到的格子数与占满阵的比例，由脚本自己数出。
"""

from __future__ import annotations

import random

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from _diagram import (ACCENT, DATA_EDGE, FS_SMALL, FS_TEXT, INK, MASK_FACE, MUTED, finish,
                      label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("12_encoder_models", "ch12_sparse_patterns.png")

N = 36
CELL = 0.38
HALF = 3          # 窗口每侧 3 个位置，加自身共 7 个
GLOBAL = (1, 2)   # 全局词元所在的位置
BLOCK = 3         # BigBird 的块大小
RANDOM_BLOCKS = 1
SEED = 12


def full(i, j):
    return True


def window(i, j):
    return abs(i - j) <= HALF


def window_global(i, j):
    return window(i, j) or i in GLOBAL or j in GLOBAL


def build_bigbird():
    """全局块双向可见；普通查询块读取窗口、全局与随机块。"""
    rng = random.Random(SEED)
    n_blocks = N // BLOCK
    chosen = {}
    for bi in range(n_blocks):
        if bi == 0:
            chosen[bi] = set(range(n_blocks))
            continue
        picked = {0}
        picked |= {b for b in (bi - 1, bi, bi + 1) if 0 <= b < n_blocks}
        pool = [b for b in range(n_blocks) if b not in picked]
        picked |= set(rng.sample(pool, min(RANDOM_BLOCKS, len(pool))))
        chosen[bi] = picked
    return lambda i, j: (j // BLOCK) in chosen[i // BLOCK]


PANELS = [
    ("全注意力", full, "BERT / RoBERTa"),
    ("滑动窗口", window, "每侧 3 个，加自身共 7"),
    ("窗口 + 全局词元", window_global, "位置 1、2 双向可见"),
    ("BigBird 块稀疏", build_bigbird(), "块大小 3，第 0 块全局"),
]


def panel(ax, x0, y0, title, visible, note):
    hits = 0
    for i in range(N):
        for j in range(N):
            ok = visible(i, j)
            hits += ok
            face, edge = (DATA_EDGE, "white") if ok else (MASK_FACE, "white")
            ax.add_patch(Rectangle((x0 + j * CELL, y0 - (i + 1) * CELL), CELL, CELL,
                                   facecolor=face, edgecolor=edge, linewidth=0.3,
                                   zorder=2))
    side = N * CELL
    ax.add_patch(Rectangle((x0, y0 - side), side, side, fill=False, edgecolor=INK,
                           linewidth=1.2, zorder=3))
    label(ax, x0 + side / 2, y0 + 1.1, title, fontsize=FS_TEXT, bold=True)
    label(ax, x0 + side / 2, y0 - side - 1.2, note, fontsize=FS_SMALL, color=MUTED)
    label(ax, x0 + side / 2, y0 - side - 2.8,
          f"算 {hits:,} 格，占 {hits / N / N:.0%}", fontsize=FS_SMALL, color=ACCENT,
          bold=True)
    return hits


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(11.2, 4.0))
    side = N * CELL
    gx = side + 1.9
    counts = [panel(ax, k * gx, 0.0, *item) for k, item in enumerate(PANELS)]
    right = 3 * gx + side
    label(ax, right / 2, 3.0, "每幅都是一张 [n, n] 矩阵：行是 Query 位置，列是 Key 位置",
          fontsize=FS_SMALL, color=MUTED)
    finish(fig, ax, OUTPUT, xlim=(-0.4, right + 0.4), ylim=(-side - 3.7, 3.8))
    print("各幅的格子数：", counts, " 满阵 =", N * N)


if __name__ == "__main__":
    main()
