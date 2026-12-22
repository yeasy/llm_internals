"""生成图 1-2：RNN 沿时间展开，每一步用同一组参数，步与步之间只能依次计算。

正文位置：01_introduction/1.2_rnn_cnn_limits.md
输出：01_introduction/_images/ch01_rnn_unroll.png
"""

from __future__ import annotations

from _canvas import NAME, SMALL, TEXT, TITLE, arrow, canvas, card, dots, save, text
from _diagram import ACCENT, DATA_EDGE, MUTED, WEIGHT_EDGE
from _style import image_path, use_cjk_font

OUTPUT = image_path("01_introduction", "ch01_rnn_unroll.png")

CELL_Y, CELL_W, CELL_H = 112, 74, 54


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(282)
    text(ax, 360, 24, "每一步都要等上一步的隐藏状态", TITLE, bold=True)

    cy = CELL_Y + CELL_H / 2
    card(ax, 20, CELL_Y + 8, 56, CELL_H - 16, "$h_0$", "neutral", 15)
    text(ax, 48, CELL_Y + CELL_H + 6, "零向量", SMALL, MUTED)
    cells = [(136, "1"), (276, "2"), (416, "3"), (600, "n")]
    for x, t in cells:
        card(ax, x, CELL_Y, CELL_W, CELL_H, "RNN", "weight", NAME, bold=True)
        card(ax, x + 9, 212, 56, 34, f"$x_{t}$", "data", 15)
        arrow(ax, (x + CELL_W / 2, 212), (x + CELL_W / 2, CELL_Y + CELL_H), color=DATA_EDGE)
        # 每一步的隐藏状态既向右传，也可在本步取用。
        card(ax, x + 9, 50, 56, 34, f"$h_{t}$", "data", 15)
        arrow(ax, (x + CELL_W / 2, CELL_Y), (x + CELL_W / 2, 84), color=DATA_EDGE)
    arrow(ax, (76, cy), (136, cy), color=ACCENT, lw=2)
    for (x0, t), (x1, _) in zip(cells[:2], cells[1:3]):
        arrow(ax, (x0 + CELL_W, cy), (x1, cy), color=ACCENT, lw=2)
        text(ax, (x0 + CELL_W + x1) / 2 - 3, cy - 13, f"$h_{t}$", 14, ACCENT)
    arrow(ax, (490, cy), (526, cy), color=ACCENT, lw=2)
    dots(ax, 545, cy, color=ACCENT)
    arrow(ax, (564, cy), (600, cy), color=ACCENT, lw=2)
    text(ax, 507, cy - 13, "$h_3$", 14, ACCENT)
    text(ax, 577, cy - 13, "$h_{n-1}$", 14, ACCENT)

    text(ax, 360, 266, "所有 RNN 方框是同一组参数 $(W_h, W_x, b)$，换的只是输入与隐藏状态", TEXT,
         WEIGHT_EDGE)
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
