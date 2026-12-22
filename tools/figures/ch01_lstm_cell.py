"""生成图 1-3：LSTM 单元。上方是记忆单元通路，下方四个部件读同样的输入。

正文位置：01_introduction/1.2_rnn_cnn_limits.md
输出：01_introduction/_images/ch01_lstm_cell.png

式子与正文一致：c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t，h_t = o_t ⊙ tanh(c_t)。
"""

from __future__ import annotations

from _canvas import SMALL, TEXT, TITLE, arrow, canvas, card, line, plus, save, text
from _diagram import DATA_EDGE, INK, MUTED, NEW_EDGE
from _style import image_path, use_cjk_font

OUTPUT = image_path("01_introduction", "ch01_lstm_cell.png")

C_Y = 100            # 记忆单元通路
GATE_Y, GATE_H = 226, 56
BUS_Y = 326          # h_{t-1} 与 x_t 汇成的输入
GATES = [(182, "遗忘门 $f_t$", "Sigmoid"), (292, "输入门 $i_t$", "Sigmoid"),
         (402, "候选记忆 $\\tilde{c}_t$", "tanh"), (524, "输出门 $o_t$", "Sigmoid")]
GATE_W = 98


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(400)
    text(ax, 360, 24, "记忆单元 $c$ 只经过一次逐元素乘和一次加", TITLE, bold=True)

    # 记忆单元通路：只有 ⊗ 与 ⊕，没有权重矩阵，也没有激活函数。
    f_x, i_x, c_x, o_x = (x for x, _, _ in GATES)
    add_x = c_x
    card(ax, 20, C_Y - 19, 62, 38, "$c_{t-1}$", "new", 15)
    card(ax, 638, C_Y - 19, 62, 38, "$c_t$", "new", 15)
    arrow(ax, (82, C_Y), (f_x - 11, C_Y), color=NEW_EDGE, lw=3)
    arrow(ax, (f_x + 11, C_Y), (add_x - 11, C_Y), color=NEW_EDGE, lw=3)
    arrow(ax, (add_x + 11, C_Y), (638, C_Y), color=NEW_EDGE, lw=3)
    plus(ax, f_x, C_Y, 11, "×", NEW_EDGE)
    plus(ax, add_x, C_Y, 11, "+", NEW_EDGE)
    text(ax, (f_x + add_x) / 2, C_Y - 16, "旧记忆保留多少，由遗忘门定", SMALL, NEW_EDGE)

    # 四个部件的输入都是 h_{t-1} 与 x_t。
    card(ax, 20, BUS_Y - 19, 62, 38, "$h_{t-1}$", "data", 15)
    card(ax, 20, BUS_Y + 32, 62, 34, "$x_t$", "data", 15)
    arrow(ax, (82, BUS_Y), (o_x, BUS_Y), (o_x, GATE_Y + GATE_H), color=DATA_EDGE)
    line(ax, (82, BUS_Y + 49), (112, BUS_Y + 49), (112, BUS_Y), color=DATA_EDGE, lw=1.4)
    for x in (f_x, i_x, c_x):
        arrow(ax, (x, BUS_Y), (x, GATE_Y + GATE_H), color=DATA_EDGE)
    ax.plot([112, f_x, i_x, c_x], [BUS_Y] * 4, "o", color=DATA_EDGE, markersize=3.5, zorder=4)
    text(ax, 350, BUS_Y + 20, "四个部件读同样的输入，各有自己的权重", SMALL, DATA_EDGE)
    for x, name, act in GATES:
        card(ax, x - GATE_W / 2, GATE_Y, GATE_W, GATE_H, f"{name}\n{act}", "weight", TEXT)

    # 遗忘门 → 乘；输入门与候选记忆先相乘再相加。
    arrow(ax, (f_x, GATE_Y), (f_x, C_Y + 11), color=MUTED)
    write_y = 172
    arrow(ax, (c_x, GATE_Y), (c_x, write_y + 11), color=MUTED)
    arrow(ax, (i_x, GATE_Y), (i_x, write_y), (c_x - 11, write_y), color=MUTED)
    plus(ax, c_x, write_y, 11, "×")
    arrow(ax, (c_x, write_y - 11), (c_x, C_Y + 11), color=MUTED)
    text(ax, c_x - 10, 136, "写入的新内容", SMALL, MUTED, ha="right")

    # 输出：c_t 过 tanh，再乘输出门。
    out_y = 172
    line(ax, (o_x + 66, C_Y), (o_x + 66, 122), color=NEW_EDGE, lw=1.6)
    card(ax, o_x + 40, 122, 52, 26, "tanh", "neutral", SMALL)
    arrow(ax, (o_x + 66, 148), (o_x + 66, out_y - 11), color=MUTED)
    arrow(ax, (o_x, GATE_Y), (o_x, out_y), (o_x + 55, out_y), color=MUTED)
    plus(ax, o_x + 66, out_y, 11, "×")
    card(ax, 638, BUS_Y - 19, 62, 38, "$h_t$", "data", 15)
    arrow(ax, (o_x + 77, out_y), (669, out_y), (669, BUS_Y - 19), color=DATA_EDGE)
    text(ax, 678, 240, "对外\n暴露", SMALL, INK, ha="left")

    text(ax, 700, 386, "圆圈都是逐元素运算", SMALL, MUTED, ha="right")
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
