"""生成 1.2 节插图：梯度沿 h 通路与沿 c 通路的两种衰减。

正文位置：01_introduction/1.2_rnn_cnn_limits.md
输出：01_introduction/_images/ch01_gradient_paths.png

左：一步回传的雅可比。h 通路每步要乘 diag(tanh') W_h，c 通路每步只乘 diag(f_t)。
右：把两种通路的连乘画成对数纵轴的衰减曲线，代入正文用到的四个系数；颜色与左图一致。
    0.5 一条对应 Jozefowicz 等 2015 指出的默认初始化：遗忘门初值约 0.5。
"""

from __future__ import annotations

import numpy as np

from _canvas import (NAME, PX, SMALL, TITLE, arrow, canvas, card, chart_axes, save, text)
from _diagram import DATA_EDGE, INK, MUTED, NEW_EDGE
from _style import image_path, use_cjk_font

OUTPUT = image_path("01_introduction", "ch01_gradient_paths.png")

C_Y, H_Y, CARD_W, CARD_H = 122, 226, 62, 38


def draw_paths(ax) -> None:
    """左图：相邻两个时间步之间的两条通路。"""
    text(ax, 137, 58, "一步回传各要乘什么", NAME, bold=True)
    for x, name in ((14, "t-1"), (198, "t")):
        card(ax, x, C_Y, CARD_W, CARD_H, f"$c_{{{name}}}$", "new", 15)
        card(ax, x, H_Y, CARD_W, CARD_H, f"$h_{{{name}}}$", "data", 15)

    # c 通路：只乘一个门向量，逐元素；h 通路：乘权重矩阵再过激活。
    arrow(ax, (76, C_Y + 19), (198, C_Y + 19), color=NEW_EDGE, lw=2.6)
    text(ax, 137, C_Y - 14, "c 通路：乘 $\\mathrm{diag}(f_t)$，逐元素", SMALL, NEW_EDGE)
    arrow(ax, (76, H_Y + 19), (198, H_Y + 19), color=DATA_EDGE, lw=2.6)
    text(ax, 137, H_Y + CARD_H + 15, "h 通路：乘 $\\mathrm{diag}(\\tanh')\\,W_h$，满矩阵",
         SMALL, DATA_EDGE)

    # 两条通路的耦合：h 由 c 读出，门由 h 算出。
    # 门作用在 c_{t-1} 到 c_t 这一步上，箭头因此指向那条边，不指向 c_{t-1}。
    arrow(ax, (62, H_Y), (110, C_Y + 23), color=MUTED, lw=1.2)
    text(ax, 98, 193, "与 $x_t$ 算出\n三个门", SMALL, MUTED, ha="left")
    arrow(ax, (229, C_Y + CARD_H), (229, H_Y), color=MUTED, lw=1.2)
    text(ax, 237, 193, "$h_t=o_t\\odot\\tanh(c_t)$", SMALL, MUTED, ha="left")


def draw_decay(fig, page) -> None:
    """右图：连乘若干次之后还剩多少。横轴是连乘次数，与正文 1.2.3、1.2.4 同口径。"""
    text(page, 535, 58, "连乘若干次之后还剩多少", NAME, bold=True)
    ax = chart_axes(fig, 420, 82, 222, 200)
    steps = np.arange(1, 1001)
    for rho, color, ls in ((0.5, NEW_EDGE, (0, (1, 1.4))), (0.9, DATA_EDGE, "-"),
                           (0.99, NEW_EDGE, "-"), (0.999, NEW_EDGE, (0, (5, 2)))):
        ax.plot(steps, rho ** steps, color=color, lw=2.2, ls=ls)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 1000)
    ax.set_ylim(1e-12, 3)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.set_yticks([1, 1e-3, 1e-6, 1e-9, 1e-12], ["1", "1e-3", "1e-6", "1e-9", "1e-12"])
    ax.minorticks_off()
    ax.set_xlabel("连乘次数（对数）", fontsize=SMALL * PX, color=INK, labelpad=5)
    ax.set_ylabel("剩余的梯度倍率（对数）", fontsize=SMALL * PX, color=INK, labelpad=3)

    # 曲线就近标注；圆点在连乘 99 次处，对应正文“回传 100 步”。
    for rho, color, y, s in ((0.9, DATA_EDGE, 3e-5, "剩 3.0e-5"),
                             (0.99, NEW_EDGE, 1.2e-2, "剩 0.37")):
        ax.plot([99], [rho ** 99], "o", color=color, ms=7, mec="white", mew=1.2, zorder=5)
        text(ax, 125 if rho < 0.95 else 92, y, s, SMALL, color, ha="left")
    text(ax, 1130, 0.75, "f = 0.999", SMALL, NEW_EDGE, ha="left")
    text(ax, 1130, 4.3e-5, "f = 0.99", SMALL, NEW_EDGE, ha="left")
    text(ax, 235, 1e-9, "h 通路，每步 0.9", SMALL, DATA_EDGE, ha="left")
    text(ax, 1.5, 3e-10, "c 通路\nf = 0.5\n默认初始化", SMALL, NEW_EDGE, ha="left")


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(330)
    text(ax, 360, 24, "遗忘门接近 1 时，c 通路的梯度才传得远", TITLE, bold=True)
    draw_paths(ax)
    draw_decay(fig, ax)
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
