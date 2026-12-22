"""生成 6.4 节的图：批量在「步数」与「词元数」之间的取舍曲线。

正文位置：06_training_techniques/6.4_batch_sequence.md
输出：06_training_techniques/_images/ch06_batch_tradeoff.png

曲线是 McCandlish 等人的取舍式 (S/S_min - 1)(E/E_min - 1) = 1，
参数化为 B/B_crit = r 时 S/S_min = 1 + 1/r、E/E_min = 1 + r。
横轴是达到同一损失所需的优化步数（串行时间），纵轴是所需的词元数（算力）。
图上标出 r = 1/4、1、4 三个点：越过临界批量后，步数几乎不再下降，
词元数却按 r 线性上涨。
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from _diagram import ACCENT, DATA_EDGE, FS_SMALL, FS_TEXT, INK, MASK_EDGE, MUTED
from _style import image_path, use_cjk_font

OUTPUT = image_path("06_training_techniques", "ch06_batch_tradeoff.png")

MARKS = [
    (0.25, "$\\mathcal{B}_{\\mathrm{crit}}/4$：步数 5 倍，词元 1.25 倍", (4.55, 2.05), INK),
    (1.0, "临界批量 $\\mathcal{B}_{\\mathrm{crit}}$：步数、词元各 2 倍", (2.45, 3.0), ACCENT),
    (4.0, "$4\\,\\mathcal{B}_{\\mathrm{crit}}$：步数 1.25 倍，词元 5 倍", (1.75, 5.25), INK),
]


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(7.6, 4.6))

    rs = [0.06 + 0.01 * k for k in range(3000)]
    xs = [1 + 1 / r for r in rs]
    ys = [1 + r for r in rs]
    ax.plot(xs, ys, color=DATA_EDGE, linewidth=2.2, zorder=2)

    ax.axhline(1.0, color=MASK_EDGE, linestyle="--", linewidth=1.1, zorder=1)
    ax.axvline(1.0, color=MASK_EDGE, linestyle="--", linewidth=1.1, zorder=1)
    ax.text(6.15, 0.90, "词元数下界 $E_{\\mathrm{min}}$（批量趋近 0）", fontsize=FS_SMALL, color=MUTED,
            ha="right", va="top")
    ax.text(0.93, 6.3, "步数下界 $S_{\\mathrm{min}}$（批量趋于无穷）", fontsize=FS_SMALL,
            color=MUTED, rotation=90, ha="right", va="top")

    for r, text, textpos, color in MARKS:
        x, y = 1 + 1 / r, 1 + r
        focus = color == ACCENT
        ax.plot([x, textpos[0]], [y, textpos[1]], color=color, linewidth=1.0, zorder=3)
        ax.plot([x], [y], marker="o", markersize=10 if focus else 8, color=color,
                markeredgecolor="white", markeredgewidth=1.4, zorder=4)
        ax.text(textpos[0] + 0.06, textpos[1], text, fontsize=FS_SMALL, color=color,
                ha="left" if x < 4 else "center", va="center" if x < 4 else "bottom")

    ax.set_xlabel("达到同一损失所需的优化步数 $S / S_{\\mathrm{min}}$（串行时间）",
                  fontsize=FS_TEXT, color=INK)
    ax.set_ylabel("所需的词元数 $E / E_{\\mathrm{min}}$（算力）", fontsize=FS_TEXT, color=INK)
    ax.set_xlim(0.6, 6.2)
    ax.set_ylim(0.45, 6.4)
    ax.tick_params(labelsize=FS_SMALL, colors=MUTED)
    ax.grid(True, color="#e4e4e1", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUTPUT, dpi=150, facecolor="white")
    print(f"已写入 {OUTPUT}")
    for r, _, _, _ in MARKS:
        print(f"  B/B_crit = {r}: S/S_min = {1 + 1 / r:.4g}, E/E_min = {1 + r:.4g}")


if __name__ == "__main__":
    main()
