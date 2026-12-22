"""生成 2.4 节的图：五种掩码都是同一张 [T, T] 的 0/−∞ 矩阵。

正文位置：02_attention/2.4_self_cross_causal.md
输出：02_attention/_images/ch02_mask_family.png

每幅都取 T = 8：行是 Query 位置，列是 Key 位置，灰色格表示该位置被屏蔽。
滑动窗口取 w = 4（含自身），块对角取 3 + 5 两篇文档，前缀 LM 取前 3 个位置为前缀。
"""

from __future__ import annotations

from matplotlib.patches import Rectangle

from _canvas import NAME, SMALL, TITLE, canvas, card, save, text
from _diagram import DATA_EDGE, DATA_STRONG, INK, MASK_FACE, MUTED
from _style import image_path, use_cjk_font

OUTPUT = image_path("02_attention", "ch02_mask_family.png")

T = 8
CELL = 15
GAP = 25            # 相邻两幅之间的空白
PREFIX = 3          # 前缀 LM 的前缀长度
WINDOW = 4          # 滑动窗口可见的位置数（含自身）
DOCS = (3, 5)       # 块对角：两篇文档的长度


def doc_of(i: int) -> int:
    return 0 if i < DOCS[0] else 1


MASKS = (
    ("双向", "仅编码器模型", lambda i, j: True),
    ("因果", "仅解码器模型", lambda i, j: j <= i),
    ("前缀 LM", "前 3 个位置互相可见",
     lambda i, j: j <= i or (i < PREFIX and j < PREFIX)),
    ("滑动窗口", "窗口 4，含自身", lambda i, j: i - WINDOW < j <= i),
    ("块对角因果", "两篇文档，3 + 5",
     lambda i, j: j <= i and doc_of(i) == doc_of(j)),
)


def panel(ax, x0, y0, title, detail, visible):
    n_vis = 0
    for i in range(T):
        n_vis = 0
        for j in range(T):
            ok = visible(i, j)
            n_vis += ok
            ax.add_patch(Rectangle((x0 + j * CELL, y0 + i * CELL), CELL, CELL,
                                   facecolor=DATA_STRONG if ok else MASK_FACE,
                                   edgecolor="white", linewidth=0.9, zorder=2))
    size = T * CELL
    ax.add_patch(Rectangle((x0, y0), size, size, fill=False, edgecolor=DATA_EDGE,
                           linewidth=1.3, zorder=3))
    text(ax, x0 + size / 2, y0 - 36, title, NAME, bold=True)
    text(ax, x0 + size / 2, y0 - 15, detail, SMALL, MUTED)
    text(ax, x0 + size / 2, y0 + size + 15, f"末行可见 {n_vis} 个", SMALL, INK)


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(282)
    text(ax, 360, 24, "同一张 [T, T] 矩阵，区别只在哪些格子被屏蔽", TITLE, bold=True)
    left = (720 - 5 * T * CELL - 4 * GAP) / 2
    for k, (title, detail, fn) in enumerate(MASKS):
        panel(ax, left + k * (T * CELL + GAP), 100, title, detail, fn)

    y = 254
    text(ax, left, y + 7, "行：Query 位置 1 到 8，列：Key 位置 1 到 8", SMALL, MUTED, ha="left")
    for x, face, s in ((430, DATA_STRONG, "可见：分数加 0"), (564, MASK_FACE, "屏蔽：分数加 −∞")):
        card(ax, x, y, 14, 14, radius=0, lw=0.8, face=face, edge=MUTED)
        text(ax, x + 21, y + 7, s, SMALL, INK, ha="left")
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
