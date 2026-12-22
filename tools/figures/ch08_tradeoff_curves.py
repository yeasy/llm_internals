"""生成 8.5 节的示意图：目标域收益与通用能力损失的双曲线，以及停点。

正文位置：08_alignment/8.5_practice.md
输出：08_alignment/_images/ch08_tradeoff_curves.png

数值与正文表格一致，都是教学示意数据，不来自任何公开实验。上图两条曲线
共用一根准确率纵轴，涨跌幅度可以直接比较；柱子是每轮的交换比
（回归集每掉几个百分点，换来目标域涨一个百分点）。
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from _diagram import (ACCENT, DATA_EDGE, DATA_STRONG, FS_SMALL, FS_TEXT, INK, MUTED, NEW_EDGE,
                      WEIGHT_EDGE)
from _style import image_path, use_cjk_font

OUTPUT = image_path("08_alignment", "ch08_tradeoff_curves.png")

EPOCH = [0, 1, 2, 3, 4]
TARGET = [35.0, 41.0, 47.5, 50.5, 51.5]
GENERAL = [68.8, 68.2, 67.0, 64.6, 60.6]
RATIO = [0.10, 0.18, 0.80, 4.00]
LIMIT = 0.5                     # 正文约定的交换比上限


STOP = 2                        # 按上限应选的检查点


def main() -> None:
    use_cjk_font()
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(7.6, 5.8), height_ratios=[1.7, 1.0], sharex=True)

    for ys, color, name, dy in ((GENERAL, DATA_EDGE, "通用能力回归集", 2.6),
                                (TARGET, NEW_EDGE, "目标域验证集", -4.6)):
        ax.plot(EPOCH, ys, "-o", color=color, lw=2.2, ms=6, zorder=3)
        for e, y in zip(EPOCH, ys):
            ax.text(e, y + dy, f"{y:.1f}", ha="center", fontsize=FS_SMALL, color=color,
                    zorder=5, bbox=dict(boxstyle="square,pad=0.1", facecolor="white",
                                        edgecolor="none"))
        ax.text(4.2, ys[-1], name, va="center", fontsize=FS_TEXT, color=color)
    ax.set_ylabel("准确率（%）", fontsize=FS_TEXT, color=INK)
    ax.set_ylim(28, 80)
    ax.set_yticks([30, 40, 50, 60, 70])

    # 停点贯穿上下两图。
    for a in (ax, bx):
        a.axvline(STOP, color=ACCENT, lw=1.4, ls=":", zorder=1)
    ax.text(STOP + 0.06, 77.5, "选第 2 轮的检查点", va="center", fontsize=FS_TEXT, color=ACCENT)

    for e, r in zip(EPOCH[1:], RATIO):
        over = r > LIMIT
        bx.bar(e, r, width=0.36, color=WEIGHT_EDGE if over else DATA_STRONG, zorder=2)
        # 低于上限的柱子，数值标在虚线之上，避免压线。
        bx.text(e, max(r, LIMIT) + 0.16, f"{r:.2f}", ha="center", fontsize=FS_SMALL, color=INK,
                zorder=5, bbox=dict(boxstyle="square,pad=0.1", facecolor="white",
                                    edgecolor="none"))
    bx.axhline(LIMIT, color=MUTED, lw=1.0, ls="--", zorder=3)
    bx.text(-0.2, LIMIT + 0.18, "约定上限 0.5", fontsize=FS_SMALL, color=MUTED)
    bx.set_ylabel("交换比（点/点）", fontsize=FS_TEXT, color=INK)
    bx.set_xlabel("训练轮次", fontsize=FS_TEXT, color=INK)
    bx.set_xticks(EPOCH)
    bx.set_xlim(-0.25, 5.35)
    bx.set_ylim(0, 4.9)
    for a in (ax, bx):
        a.tick_params(labelsize=FS_SMALL, colors=MUTED)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.align_ylabels((ax, bx))

    fig.tight_layout()
    fig.savefig(OUTPUT, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"已写入 {OUTPUT}")


if __name__ == "__main__":
    main()
