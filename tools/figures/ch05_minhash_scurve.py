"""生成 5.5 节插图：MinHash-LSH 的分带曲线，以及调 (b, r) 就是调阈值。

正文位置：05_pretraining/5.5_data_pipeline.md
输出：05_pretraining/_images/ch05_minhash_scurve.png

两篇文档的 Jaccard 相似度为 s 时，成为候选对的概率是 1 - (1 - s^r)^b，
其中签名切成 b 个带、每带 r 行。拐点约在 (1/b)^(1/r)。
实线是 FineWeb 公开的配置（112 个哈希切成 14 x 8），虚线是另外两组对照。
"""

from __future__ import annotations

import numpy as np

from _canvas import PX, SMALL, TEXT, TITLE, canvas, chart_axes, save, text
from _diagram import DATA_EDGE, INK, NEW_EDGE, WEIGHT_EDGE
from _style import image_path, use_cjk_font

OUTPUT = image_path("05_pretraining", "ch05_minhash_scurve.png")

# (带数, 每带行数, 颜色, 线型, 说明, 说明的位置, 拐点数值的位置)
CONFIGS = (
    (14, 8, DATA_EDGE, "-", "14 带 × 8 行\nFineWeb，共 112 个", (0.575, 0.30), (0.735, 0.59)),
    (9, 13, NEW_EDGE, (0, (5, 2)), "9 带 × 13 行\n共 117 个，更严", (0.905, 0.30), (0.86, 0.60)),
    (40, 3, WEIGHT_EDGE, (0, (1, 1.4)), "40 带 × 3 行\n共 120 个，更松", (0.375, 0.72), (0.31, 0.60)),
)
MARKS = (0.70, 0.75, 0.80, 0.85)


def prob(s, b, r):
    return 1 - (1 - s ** r) ** b


def main() -> None:
    use_cjk_font()
    fig, page = canvas(388)
    text(page, 360, 24, "哈希总数都在 120 上下，切法不同，阈值相差很大", TITLE, bold=True)
    ax = chart_axes(fig, 62, 54, 610, 274)
    s = np.linspace(0, 1, 600)
    for b, r, color, ls, name, (nx, ny), (kx, ky) in CONFIGS:
        ax.plot(s, prob(s, b, r), color=color, lw=2.4, ls=ls)
        text(ax, nx, ny, name, SMALL, color, ha="right" if b == 14 else "left")
        knee = (1 / b) ** (1 / r)
        ax.plot([knee], [prob(knee, b, r)], "o", color=color, ms=8, mec="white", mew=1.3, zorder=5)
        text(ax, kx, ky, f"拐点 {knee:.2f}", SMALL, color, ha="left")

    # 实线上四个相似度对应的候选概率，与正文列出的数值一致。
    for m in MARKS:
        p = prob(m, 14, 8)
        ax.plot([m], [p], "o", color="white", mec=DATA_EDGE, ms=5.5, mew=1.5, zorder=4)
        label = f"{p:.1%}" if p > 0.95 else f"{p:.0%}"
        if m < 0.85:
            text(ax, m - 0.012, p + 0.012, f"s = {m:.2f}：{label}", SMALL, DATA_EDGE, ha="right")
        else:
            text(ax, m, 1.065, f"s = {m:.2f}：{label}", SMALL, DATA_EDGE)

    ax.set_xlim(0.25, 1.0)
    ax.set_ylim(0, 1.13)
    ax.set_xlabel("两篇文档的 n-gram 相似度 s", fontsize=TEXT * PX, color=INK)
    ax.set_ylabel("被判为候选重复对的概率", fontsize=TEXT * PX, color=INK)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25%", "50%", "75%", "100%"])
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
