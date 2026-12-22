"""生成 9.4 节的图：字符级自动机与词元级转移的对照。

正文位置：09_decoding/9.4_constrained.md
输出：09_decoding/_images/ch09_token_vs_char.png

正则 [0-9]+\\.[0-9]{2}（两位小数的金额）编译成 5 个状态的字符级 DFA；
下半幅画出几个多字符词元怎样一次跨过多个状态，与正文 9.4.3 的例子一致。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from _diagram import (ACCENT, DATA_EDGE, DATA_FACE, FS_TEXT, FS_TITLE, MASK_EDGE, MUTED,
                      NEW_EDGE, NEW_FACE, arrow, finish, label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("09_decoding", "ch09_token_vs_char.png")

XS = [1.9, 6.7, 11.5, 16.3, 21.1]
Y = 8.6
R = 0.95


def state(ax, i, *, accept=False):
    face, edge = (NEW_FACE, NEW_EDGE) if accept else (DATA_FACE, DATA_EDGE)
    ax.add_patch(Circle((XS[i], Y), R, facecolor=face, edgecolor=edge, linewidth=1.8, zorder=3))
    if accept:
        ax.add_patch(Circle((XS[i], Y), R - 0.2, facecolor="none", edgecolor=edge, linewidth=1.2,
                            zorder=4))
    label(ax, XS[i], Y, f"s{i}", fontsize=FS_TEXT)


def jump(ax, i, j, text, *, above=False, depth=2.1, dx0=0.0, dx1=0.0):
    """画一条词元级转移：从 s_i 到 s_j，走状态的上方或下方。"""
    sign = 1 if above else -1
    y = Y + sign * (R + 0.15)
    yb = Y + sign * depth
    x0, x1 = XS[i] + dx0, XS[j] + dx1
    ax.plot([x0, x0], [y, yb], color=ACCENT, lw=1.8, zorder=2)
    ax.plot([x0, x1], [yb, yb], color=ACCENT, lw=1.8, zorder=2)
    arrow(ax, (x1, yb), (x1, y), color=ACCENT, lw=1.8)
    label(ax, (x0 + x1) / 2, yb + sign * 0.35, text, color=ACCENT, va="bottom" if above else "top")


def main():
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(10.2, 6.0))
    label(ax, -1.0, 15.3, "语法写在字符上，模型选的是词元：一个词元可以跨过几个状态",
          fontsize=FS_TITLE, bold=True, ha="left")
    label(ax, -1.0, 14.35, "黑色：字符级自动机，每条边读一个字符；紫色：一个词元走过的路",
          color=MUTED, ha="left")

    for i in range(5):
        state(ax, i, accept=(i == 4))
    edges = ["0-9", "“ . ”", "0-9", "0-9"]
    for i, text in enumerate(edges):
        arrow(ax, (XS[i] + R, Y), (XS[i + 1] - R, Y))
        label(ax, (XS[i] + XS[i + 1]) / 2, Y + 0.45, text)
    arrow(ax, (XS[0] - 2.6, Y), (XS[0] - R, Y))
    label(ax, XS[0] - 2.7, Y + 0.45, "起点", color=MUTED, ha="left")
    # s1 上的自环
    arrow(ax, (XS[1] - 0.5, Y + R - 0.12), (XS[1] + 0.5, Y + R - 0.12), rad=-2.2)
    label(ax, XS[1] + 1.15, Y + 1.75, "0-9", ha="left")
    label(ax, XS[4] - 0.35, Y + 2.0, "接受状态：\n此时才允许 EOS", color=NEW_EDGE, ha="right")

    jump(ax, 0, 2, "词元 1.：整数位加小数点", above=True, depth=3.9, dx1=-0.3)
    jump(ax, 2, 4, "词元 50：一次填满两位小数", above=True, depth=3.9, dx0=0.3)
    jump(ax, 0, 1, "词元 12：\n两个字符，停在 s1", dx1=-0.3)
    jump(ax, 1, 3, "词元 .5：\n小数点加第一位小数", dx0=0.3, dx1=-0.3)

    # 同一个词元在另一个状态不合法
    y, x0, x1 = Y - 2.1, XS[3] + 0.3, XS[4] + 0.6
    ax.plot([x0, x0], [Y - R - 0.15, y], color=MASK_EDGE, lw=1.8, linestyle=(0, (4, 2)))
    ax.plot([x0, x1], [y, y], color=MASK_EDGE, lw=1.8, linestyle=(0, (4, 2)))
    ax.plot([x1 + 0.25], [y], marker="x", markersize=10, markeredgewidth=2.4, color=MASK_EDGE)
    label(ax, (x0 + x1) / 2 + 0.3, y - 0.35, "词元 50 从 s3 出发不合法：\n5 到 s4，0 没有出边",
          color=MUTED, va="top")

    finish(fig, ax, OUTPUT, xlim=(-1.2, 23.2), ylim=(4.2, 15.9))


if __name__ == "__main__":
    main()
