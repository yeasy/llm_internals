"""生成 9.3 节的图：同一组 logits 在三种温度下的分布，以及 Top-p 与 Min-p 各截在哪里。

正文位置：09_decoding/9.3_sampling.md
输出：09_decoding/_images/ch09_temperature_truncation.png

logits 固定为 [2, 1, 0, -1, -2]；Top-p 取 0.9，Min-p 取 0.1。数值与正文表 9-7 一致。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from _diagram import (ACCENT, DATA_EDGE, DATA_FACE, FS_NAME, FS_SMALL, INK, MASK_EDGE, MASK_FACE,
                      MUTED)
from _style import image_path, use_cjk_font

OUTPUT = image_path("09_decoding", "ch09_temperature_truncation.png")

LOGITS = np.array([2.0, 1.0, 0.0, -1.0, -2.0])
TOP_P, MIN_P = 0.9, 0.1
FS_LABEL = 10.6                 # 柱顶数字：再大就会与相邻柱子的数字相碰


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def main():
    use_cjk_font()
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 4.7), sharey=True)
    for ax, t in zip(axes, (0.5, 1.0, 2.0)):
        p = softmax(LOGITS / t)
        m = int(np.searchsorted(np.cumsum(p), TOP_P) + 1)        # Top-p 保留的个数
        entropy = float(-(p * np.log2(p)).sum())
        thr = MIN_P * p.max()
        for i, v in enumerate(p):
            keep = i < m
            ax.bar(i + 1, v, width=0.72, color=DATA_FACE if keep else MASK_FACE,
                   edgecolor=DATA_EDGE if keep else MASK_EDGE, linewidth=1.3, zorder=2)
            y_text = max(v, thr) + 0.02 if abs(v - thr) < 0.09 else v + 0.02   # 让数字避开阈值虚线
            text = f"{v:.3f}" if v >= 0.0005 else f"{v:.4f}"
            ax.text(i + 1, y_text, text, ha="center", va="bottom", fontsize=FS_LABEL,
                    color=INK if keep else MUTED)
        ax.axhline(thr, color=ACCENT, lw=1.4, linestyle=(0, (4, 2)), zorder=3)
        n_minp = int((p >= thr).sum())
        # 每幅图的三行读数：熵，以及两种截断各保留几个。
        for k, (text, color) in enumerate(((f"熵 {entropy:.3f} bit", INK),
                                           (f"Top-p 0.9 保留 {m} 个", DATA_EDGE),
                                           (f"Min-p 阈值 {thr:.3f}，保留 {n_minp} 个", ACCENT))):
            ax.text(0.55, 1.36 - 0.1 * k, text, ha="left", va="top", fontsize=FS_SMALL, color=color)
        ax.set_title(f"T = {t:g}", fontsize=FS_NAME, fontweight="bold", color=INK)
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("词元（按 logit 从高到低）", fontsize=FS_SMALL, color=INK)
        ax.set_ylim(0, 1.38)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlim(0.4, 5.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=FS_LABEL, colors=MUTED)
    axes[0].set_ylabel("概率", fontsize=FS_SMALL, color=INK)
    fig.suptitle("logits = [2, 1, 0, -1, -2]：温度越高，分布越平，保留的词元越多",
                 fontsize=FS_NAME, fontweight="bold", color=INK, x=0.012, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    fig.savefig(OUTPUT, dpi=150, facecolor="white")
    print(f"已写入 {OUTPUT}")


if __name__ == "__main__":
    main()
