"""生成图 5-3：三种注意力掩码形状。

正文位置：05_pretraining/5.3_encoder_decoder.md
输出：05_pretraining/_images/ch05_mask_shapes.png

同一张 T x T 的可见性方阵，三种掩码只差形状：
全可见（编码器）、因果（仅解码器）、前缀（前缀语言模型，前 4 个位置互相可见）。
配色与图 2-5 一致：蓝色格可读，灰色格的分数被置为 -inf。
"""

from __future__ import annotations

from matplotlib.patches import Rectangle

from _canvas import NAME, SMALL, TITLE, canvas, card, save, text
from _diagram import ACCENT, DATA_EDGE, DATA_STRONG, INK, MASK_FACE, MUTED
from _style import image_path, use_cjk_font

OUTPUT = image_path("05_pretraining", "ch05_mask_shapes.png")

T = 8
PREFIX = 4
CELL, TOP = 22, 104

MASKS = (
    ("全可见（编码器）", "BERT、T5 的编码器一侧", lambda i, j: True),
    ("因果（仅解码器）", "GPT 式，只读自己和左边", lambda i, j: j <= i),
    ("前缀（前缀语言模型）", f"UL2，前 {PREFIX} 个位置互相可见",
     lambda i, j: j <= i or (i < PREFIX and j < PREFIX)),
)


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(342)
    text(ax, 360, 24, "三种掩码的区别只在可见性方阵的形状", TITLE, bold=True)
    size = T * CELL
    for k, (title, note, visible) in enumerate(MASKS):
        x = 40 + k * (size + 56)
        for i in range(T):
            for j in range(T):
                ax.add_patch(Rectangle((x + j * CELL, TOP + i * CELL), CELL, CELL,
                                       facecolor=DATA_STRONG if visible(i, j) else MASK_FACE,
                                       edgecolor="white", linewidth=1.0, zorder=2))
        card(ax, x, TOP, size, size, kind="plain", radius=0, face="none", edge=DATA_EDGE, zorder=3)
        if k == 2:
            card(ax, x, TOP, PREFIX * CELL, PREFIX * CELL, kind="plain", radius=0, face="none",
                 edge=ACCENT, lw=2.4, dashed=True, zorder=4)
        text(ax, x + size / 2, 62, title, NAME, bold=True)
        text(ax, x + size / 2, 84, note, SMALL, MUTED)

    text(ax, 40, 308, "行：正在计算的位置；列：被读取的位置", SMALL, MUTED, ha="left")
    for x, face, s in ((400, DATA_STRONG, "可读"), (470, MASK_FACE, "屏蔽，分数置为 −∞")):
        card(ax, x, 301, 14, 14, radius=0, lw=0.8, face=face, edge=MUTED)
        text(ax, x + 21, 308, s, SMALL, INK, ha="left")
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
