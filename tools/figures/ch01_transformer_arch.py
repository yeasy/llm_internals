"""生成图 1-7：Transformer 的编码器层与解码器层，以及两者之间的交叉注意力。

正文位置：01_introduction/1.4_transformer_idea.md
输出：01_introduction/_images/ch01_transformer_arch.png

按原论文的 Post-Norm 画：每个子层的输入绕过子层，与子层输出相加后再做层归一化。
"""

from __future__ import annotations

from _canvas import NAME, SMALL, TEXT, TITLE, arrow, canvas, card, save, text
from _diagram import ACCENT, DATA_EDGE, MUTED
from _style import image_path, use_cjk_font

OUTPUT = image_path("01_introduction", "ch01_transformer_arch.png")

W, SUB_H, NORM_H, GAP = 176, 34, 28, 14
TOP = 150            # 第一个子层的上沿


def stack(ax, cx, names, side):
    """自上而下排列若干子层，每个子层后跟“残差相加 + 层归一化”；返回各子层上沿。"""
    tops, y = [], TOP
    for k, name in enumerate(names):
        tops.append(y)
        card(ax, cx - W / 2, y, W, SUB_H, name, "weight", TEXT)
        norm_y = y + SUB_H + GAP
        arrow(ax, (cx, y + SUB_H), (cx, norm_y))
        card(ax, cx - W / 2, norm_y, W, NORM_H, "残差相加 + 层归一化", "neutral", SMALL)
        # 残差旁路：从子层之前分叉，绕过子层回到相加处。
        fork, edge = y - 17, cx + side * W / 2
        out = edge + side * 22
        ax.plot(cx, fork, "o", color=ACCENT, markersize=3.5, zorder=4)
        arrow(ax, (cx, fork), (out, fork), (out, norm_y + NORM_H / 2),
              (edge, norm_y + NORM_H / 2), color=ACCENT)
        y = norm_y + NORM_H
        if k < len(names) - 1:
            arrow(ax, (cx, y), (cx, y + 30))
            y += 30
    return tops, y


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(592)
    text(ax, 360, 24, "解码器比编码器多一个子层：读编码器输出的交叉注意力", TITLE, bold=True)
    enc_x, dec_x = 172, 548

    for cx, name in ((enc_x, "源序列：词嵌入 + 位置编码"), (dec_x, "目标序列：词嵌入 + 位置编码")):
        card(ax, cx - 100, 52, 200, 34, name, "data", TEXT)
        arrow(ax, (cx, 86), (cx, TOP))

    card(ax, 24, 102, 286, 238, kind="plain", edge="#c8c6c0", lw=1.1, radius=8, zorder=0)
    card(ax, 410, 102, 286, 344, kind="plain", edge="#c8c6c0", lw=1.1, radius=8, zorder=0)
    text(ax, 36, 120, "编码器层 × N", NAME, bold=True, ha="left")
    text(ax, 684, 120, "解码器层 × N", NAME, bold=True, ha="right")

    enc, enc_end = stack(ax, enc_x, ["多头自注意力", "前馈网络"], -1)
    dec, dec_end = stack(ax, dec_x, ["掩码多头自注意力", "多头交叉注意力", "前馈网络"], 1)

    # 编码器末层的输出作为交叉注意力的 K、V；Q 来自解码器自己。
    out_y, in_y = enc_end - NORM_H / 2, dec[1] + SUB_H / 2
    arrow(ax, (enc_x + W / 2, out_y), (360, out_y), (360, in_y), (dec_x - W / 2, in_y),
          color=DATA_EDGE, lw=2.2)
    text(ax, 360, out_y + 26, "编码器末层输出\n提供 K 与 V", SMALL, DATA_EDGE)

    card(ax, dec_x - W / 2, dec_end + 42, W, 34, "线性层 + Softmax", "weight", TEXT)
    arrow(ax, (dec_x, dec_end), (dec_x, dec_end + 42))
    card(ax, dec_x - W / 2, dec_end + 98, W, 34, "下一个词元的概率", "data", TEXT)
    arrow(ax, (dec_x, dec_end + 76), (dec_x, dec_end + 98))

    # 图例：只解释紫色旁路。
    arrow(ax, (36, 490), (76, 490), color=ACCENT)
    text(ax, 86, 490, "残差旁路：子层的输入直接加到输出上", SMALL, ACCENT, ha="left")
    text(ax, 36, 514, "掩码：每个位置只看自己和左边", SMALL, MUTED, ha="left")
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
