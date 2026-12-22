"""生成图 3-16：串行 Pre-Norm 的两条计算分支与两条残差旁路。

正文位置：03_components/3.8_gpt_inference_flow.md
输出：03_components/_images/transformer_layer_blocks.png

上下两行各是一个子层：上行由 X 得到 U，下行由 U 得到 Y。紫色旁路从归一化之前的主干
分叉，绕过整个分支再加回来。
"""

from __future__ import annotations

import matplotlib.pyplot as plt                    # 测试经由 plt.gca() 读取图中文字

from _canvas import SMALL, TEXT, TITLE, arrow, canvas, card, line, text
from _canvas import save as finish
from _diagram import ACCENT, MUTED
from _style import image_path, use_cjk_font

OUTPUT = image_path("03_components", "transformer_layer_blocks.png")

WIDTHS, GAP, LEFT, H = (100, 118, 146, 126, 100), 27, 11, 50
XS = [LEFT + sum(WIDTHS[:k]) + k * GAP for k in range(5)]


def row(ax, y, blocks, kept):
    """一个子层：输入 → 归一化 → 计算 → 相加 → 输出，紫色旁路画在上方。"""
    mid = y + H / 2
    for x, w, (s, kind) in zip(XS, WIDTHS, blocks):
        card(ax, x, y, w, H, s, kind, SMALL if "\n" in s else TEXT, spacing=1.5)
    for k in range(4):
        arrow(ax, (XS[k] + WIDTHS[k], mid), (XS[k + 1], mid))
    fork, back = XS[0] + WIDTHS[0] + 9, XS[3] + WIDTHS[3] / 2
    ax.plot(fork, mid, "o", color=ACCENT, markersize=5, zorder=5)
    arrow(ax, (fork, mid), (fork, y - 24), (back, y - 24), (back, y), color=ACCENT, lw=2.2)
    text(ax, (fork + back) / 2, y - 36, kept, SMALL, ACCENT)


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(364)
    text(ax, 360, 24, "分支先归一化再计算，算完加回归一化之前的输入", TITLE, bold=True)

    top, low = 92, 232
    row(ax, top, (("层输入 X\n[n, d_model]", "data"), ("Norm ①", "weight"),
                  ("多头注意力\n+ 输出投影", "weight"), ("X + 注意力输出", "plain"),
                  ("中间结果 U\n[n, d_model]", "data")),
        "保留 X：[n, d_model]，不经过 Norm")
    row(ax, low, (("中间结果 U\n[n, d_model]", "data"), ("Norm ②", "weight"),
                  ("MLP\n投回原宽度", "weight"), ("U + MLP 输出", "plain"),
                  ("本层输出 Y\n[n, d_model]", "data")),
        "保留 U：第二次加回的是 U，不是层输入 X")
    # 上一行的 U 就是下一行的输入。
    turn = (top + H + low) / 2 - 22
    line(ax, (XS[4] + 50, top + H), (XS[4] + 50, turn), (XS[0] + 50, turn), color=MUTED, lw=1.4)
    arrow(ax, (XS[0] + 50, turn), (XS[0] + 50, low))

    text(ax, 360, 310, "Y 成为下一层的 X；全部 L 层结束后：最终 Norm → 取最后一行 → LM head", TEXT)
    text(ax, 360, 336, "n 是本轮输入的位置数；最终 Norm 处不另加残差", SMALL, MUTED)
    finish(fig, OUTPUT)


if __name__ == "__main__":
    main()
    plt.close("all")
