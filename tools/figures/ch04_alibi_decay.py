"""生成图 4-4：ALiBi 的 8 个头各自把注意力压平在多远之外。

正文位置：04_position_encoding/4.4_alibi_others.md
输出：04_position_encoding/_images/ch04_alibi_decay.png

ALiBi 给第 h 个头的分数加上 -r_h*(m-n)。Softmax 之前加一个负偏置，等价于把该键
的权重乘上 exp(-r_h*(m-n))。把这个乘子对距离画出来，就能看到每个头实际上是一扇
多宽的软窗：斜率 1/2 的头十几个词元之外已经乘上 1e-4，最平缓的 1/256 头到两千
词元之外也只剩 1e-4。斜率取自 ALiBi 论文的几何级数 r_h = 2^(-8h/n)。
"""

from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from _canvas import PX, SMALL, TEXT, TITLE, canvas, chart_axes, save, text
from _diagram import ACCENT, INK
from _style import image_path, use_cjk_font

OUTPUT = image_path("04_position_encoding", "ch04_alibi_decay.png")

N_HEAD = 8
# 斜率是有次序的量，用同一蓝色由深到浅表示由陡到缓。
SLOPES = LinearSegmentedColormap.from_list("slopes", ["#10386b", "#2a78d6", "#8db9ee"])


def main() -> None:
    use_cjk_font()
    dist = np.geomspace(1, 16384, 1200)
    fig, page = canvas(384)
    text(page, 360, 24, "斜率减半，有效窗口加倍：8 个头从 9 到 1,179 个词元", TITLE, bold=True)
    ax = chart_axes(fig, 62, 54, 640, 272)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axhline(1e-2, color=ACCENT, ls=(0, (5, 3)), lw=1.4)
    text(ax, 1.1, 6.2e-3, "权重乘子降到 1%", SMALL, ACCENT, ha="left", va="top")

    # 1% 线上标距离 d = ln(100)/r，曲线下端标斜率。
    for h in range(1, N_HEAD + 1):
        r, color = 2.0 ** (-h), SLOPES((h - 1) / (N_HEAD - 1))
        ax.plot(dist, np.exp(-r * dist), color=color, lw=2.2)
        d = np.log(100) / r
        ax.plot([d], [1e-2], "o", color=color, ms=6.5, mec="white", mew=1.0, zorder=5)
        text(ax, d * 1.09, 2.3e-2, f"{d:,.0f}", SMALL, INK, ha="left")
        text(ax, np.log(3e6) / r * 1.09, 3e-7, f"1/{2 ** h}", SMALL, INK, ha="left")
    text(ax, 26, 3e-7, "斜率 r =", SMALL, INK, ha="right")

    ax.set_xlim(1, 16384)
    ax.set_ylim(1e-8, 2)
    ax.set_yticks([1e0, 1e-2, 1e-4, 1e-6, 1e-8], ["1", "1e-2", "1e-4", "1e-6", "1e-8"])
    ax.set_xticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
    ax.minorticks_off()
    ax.set_xlabel("查询与键的距离 m − n（词元，对数）", fontsize=TEXT * PX, color=INK)
    ax.set_ylabel("权重乘子 exp(−r × 距离)，对数", fontsize=TEXT * PX, color=INK)
    save(fig, OUTPUT)
    for h in range(1, N_HEAD + 1):
        r = 2.0 ** (-h)
        print(f"  r = 1/{2 ** h:<4d} 降到 1% 的距离 {np.log(100) / r:8,.0f}；"
              f"距离 2,048 处乘子 {np.exp(-r * 2048):.3e}")


if __name__ == "__main__":
    main()
