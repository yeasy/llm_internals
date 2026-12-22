"""生成 2.5 节插图：一层 Transformer 中，线性项与平方项各占多少。

正文位置：02_attention/2.5_complexity_limits.md
输出：02_attention/_images/ch02_flops_crossover.png

口径与 3.8.7 一致：一层约 24nd^2（与权重相乘）加 4n^2 d（双向的打分与读取），
因果掩码下平方项折半为 2n^2 d。取 d = 4096（GPT-3 6.7B 与 Llama 3 8B 的宽度），
两条交点分别在 n = 6d = 24,576 与 n = 12d = 49,152。
"""

from __future__ import annotations

import numpy as np

from _canvas import PX, SMALL, TEXT, TITLE, canvas, chart_axes, save, text
from _diagram import ACCENT, DATA_EDGE, INK, WEIGHT_EDGE
from _style import image_path, use_cjk_font

OUTPUT = image_path("02_attention", "ch02_flops_crossover.png")

D = 4096
MARKS = (2048, 8192, 32768, 131072, 524288)


def main() -> None:
    use_cjk_font()
    n = np.logspace(np.log10(1024), np.log10(1 << 20), 400)
    linear = 24 * n * D * D
    quad_bi = 4 * n * n * D
    quad_causal = 2 * n * n * D

    fig, page = canvas(370)
    text(page, 360, 24, "平方项要到几万词元才追上线性项（d = 4096）", TITLE, bold=True)
    ax = chart_axes(fig, 66, 54, 504, 258)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.plot(n, linear / 1e12, color=WEIGHT_EDGE, lw=2.4)
    ax.plot(n, quad_bi / 1e12, color=DATA_EDGE, lw=2.4)
    ax.plot(n, quad_causal / 1e12, color=DATA_EDGE, lw=2.2, linestyle=(0, (5, 2)))

    # 曲线在右端就近标注，不另设图例。
    end = 1 << 20
    for y, s, color in ((3.2e4, "双向打分与读取\n$4n^2d$", DATA_EDGE),
                        (4.6e3, "因果打分与读取\n$2n^2d$（虚线）", DATA_EDGE),
                        (24 * end * D * D / 1e12, "与权重相乘\n$24nd^2$", WEIGHT_EDGE)):
        text(ax, end * 1.12, y, s, SMALL, color, ha="left", spacing=1.3)

    for x, s, tx, ty, ha in ((6 * D, "双向交点\nn = 6d = 24,576", 0.75, 7.0, "right"),
                             (12 * D, "因果交点\nn = 12d = 49,152", 1.25, 0.16, "left")):
        y = 24 * x * D * D / 1e12
        ax.scatter([x], [y], s=64, color=ACCENT, zorder=5, edgecolor="white", linewidth=1.4)
        ax.annotate(s, xy=(x, y), xytext=(x * tx, y * ty), fontsize=TEXT * PX, color=ACCENT,
                    ha=ha, va="center", linespacing=1.35, zorder=6,
                    arrowprops=dict(arrowstyle="-", color=ACCENT, lw=1.0, shrinkB=5))

    ax.set_xlim(1024, end)
    ax.set_ylim(0.15, 6e4)
    ax.set_xticks(MARKS, ["2K", "8K", "32K", "128K", "512K"])
    ax.set_yticks([1e0, 1e1, 1e2, 1e3, 1e4], ["1", "10", "100", "1,000", "10,000"])
    ax.minorticks_off()
    ax.grid(True, color="#e4e4e1", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("序列长度 n（词元，对数）", fontsize=TEXT * PX, color=INK)
    ax.set_ylabel("一层的计算量（TFLOPs，对数）", fontsize=TEXT * PX, color=INK)
    save(fig, OUTPUT)
    ratios = {int(x): round(4 * x * x * D / (24 * x * D * D) * 100, 1) for x in MARKS}
    print(f"双向平方项占线性项百分比={ratios}")


if __name__ == "__main__":
    main()
