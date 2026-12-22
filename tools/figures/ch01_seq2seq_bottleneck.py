"""生成图 1-5：Seq2Seq 的编码器与解码器之间只有一个固定大小的上下文向量。

正文位置：01_introduction/1.3_attention_birth.md
输出：01_introduction/_images/ch01_seq2seq_bottleneck.png
"""

from __future__ import annotations

from _canvas import NAME, SMALL, TEXT, TITLE, arrow, canvas, card, save, text
from _diagram import ACCENT, DATA_EDGE, MUTED, NEW_EDGE
from _style import image_path, use_cjk_font

OUTPUT = image_path("01_introduction", "ch01_seq2seq_bottleneck.png")

RNN_Y, W, H = 142, 62, 44


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(274)
    text(ax, 360, 24, "源句的全部信息都要压进一个固定大小的向量", TITLE, bold=True)
    mid = RNN_Y + H / 2

    # 编码器：逐词读入，只有末状态交给解码器。
    text(ax, 131, 66, "编码器：逐词读入", NAME, bold=True)
    enc = (20, 100, 180)
    for x, word in zip(enc, ("我", "爱", "学习")):
        card(ax, x, RNN_Y, W, H, "RNN", "weight", TEXT)
        card(ax, x, 224, W, 32, word, "data", TEXT)
        arrow(ax, (x + W / 2, 224), (x + W / 2, RNN_Y + H), color=DATA_EDGE)
    for a, b in zip(enc, enc[1:]):
        arrow(ax, (a + W, mid), (b, mid), color=DATA_EDGE)

    # 唯一的通道。
    card(ax, 288, RNN_Y - 14, 110, H + 28, "上下文向量\n固定大小", "plain", NAME, bold=True,
         color=ACCENT, edge=ACCENT, lw=2.4)
    arrow(ax, (242, mid), (288, mid), color=ACCENT, lw=2.4)
    arrow(ax, (398, mid), (446, mid), color=ACCENT, lw=2.4)
    text(ax, 343, 226, "两侧之间\n唯一的通道", SMALL, ACCENT)

    # 解码器：每步输出一个词，并作为下一步的输入。
    text(ax, 573, 66, "解码器：逐词生成", NAME, bold=True)
    dec = (446, 542, 638)
    for x, word in zip(dec, ("I", "love", "learning")):
        card(ax, x, RNN_Y, W, H, "RNN", "weight", TEXT)
        card(ax, x, 86, W, 32, word, "new", TEXT)
        arrow(ax, (x + W / 2, RNN_Y), (x + W / 2, 118), color=NEW_EDGE)
    for a, b in zip(dec, dec[1:]):
        arrow(ax, (a + W, mid), (b, mid), color=DATA_EDGE)
        arrow(ax, (a + W, 108), (b + 10, RNN_Y), color=NEW_EDGE, dashed=True)
    text(ax, 573, 212, "虚线：上一步的输出作下一步的输入", SMALL, MUTED)

    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
