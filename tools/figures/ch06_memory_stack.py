"""生成 6.4 节的图：训练显存里模型状态与激活各占多少。

正文位置：06_training_techniques/6.4_batch_sequence.md
输出：06_training_techniques/_images/ch06_memory_stack.png

算例是 GPT-3 6.7B（L = 32、h = 4096、a = 32，micro-batch 1），与 3.8.6 的表 3-25 同一配置。
模型状态按混合精度 AdamW 的 16 字节/参数：16 x 6.7e9 = 107 GB，与序列长度无关。
激活按 Korthikanti 等人的每层 sbh(34 + 5as/h) 字节：
- 朴素：两项都留；
- FlashAttention：不物化 [s, s] 的分数矩阵，去掉 5as/h 这一项；
- 全量重计算：每层只留输入 2sbh。
横条从 0 起、按线性刻度画，并拆成线性项与平方项：两种手段各去掉哪一段，长度可以直接比较。
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from _diagram import (DATA_EDGE, DATA_FACE, DATA_STRONG, FS_SMALL, FS_TEXT, INK, MASK_EDGE, MUTED,
                      WEIGHT_EDGE)
from _style import image_path, use_cjk_font

OUTPUT = image_path("06_training_techniques", "ch06_memory_stack.png")

GB = 1e9
N_PARAM, LAYERS, H, A = 6.7e9, 32, 4096, 32
MODEL_STATE = 16 * N_PARAM / GB
CARD = 80.0        # 一张 80 GB 的 H100，见 7.1 节的集群设定

SEQS = (2048, 8192)
STRATEGIES = ("朴素实现", "FlashAttention", "全量重计算")
NOTES = ("", "去掉平方项", "每层只留输入")


def activation_gb(s: int, mode: int) -> tuple[float, float]:
    """返回 (线性项, 平方项) 的激活显存，单位 GB。"""
    linear = 34 * s * H
    quad = 5 * A * s * s
    if mode == 1:
        quad = 0
    elif mode == 2:
        linear, quad = 2 * s * H, 0
    return linear * LAYERS / GB, quad * LAYERS / GB


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(7.8, 4.7))

    ys, labels, rows = [], [], []
    for gi, s in enumerate(SEQS):
        base = -gi * 4.3
        ax.text(-5, base + 0.85, f"序列长度 s = {s:,}", ha="right", va="center", fontsize=FS_TEXT,
                color=INK, fontweight="bold")
        for mi, name in enumerate(STRATEGIES):
            y = base - mi
            linear, quad = activation_gb(s, mi)
            ax.barh(y, linear, height=0.62, color=DATA_FACE, edgecolor=DATA_EDGE, linewidth=1.2,
                    zorder=3)
            if quad:
                ax.barh(y, quad, left=linear, height=0.62, color=DATA_STRONG, edgecolor=DATA_EDGE,
                        linewidth=1.2, zorder=3)
            total = linear + quad
            ax.text(total + 4, y, f"{total:,.1f} GB", ha="left", va="center", fontsize=FS_SMALL,
                    color=INK, zorder=5,
                    bbox=dict(boxstyle="square,pad=0.25", facecolor="white", edgecolor="none"))
            ax.text(MODEL_STATE + 6, y, NOTES[mi], ha="left", va="center", fontsize=FS_SMALL,
                    color=MUTED, zorder=5)
            ys.append(y)
            labels.append(name)
            rows.append((s, name, linear, quad))

    # 两条参照线：单卡容量与模型状态，都与序列长度无关。
    top, bottom = 1.75, -4.3 - 2.55
    ax.plot([CARD, CARD], [bottom, top], color=MASK_EDGE, linestyle=":", linewidth=1.4, zorder=2)
    ax.plot([MODEL_STATE, MODEL_STATE], [bottom, top], color=WEIGHT_EDGE, linestyle="--",
            linewidth=1.6, zorder=2)
    ax.text(CARD - 3, top, "单卡 80 GB", fontsize=FS_SMALL, color=MUTED, ha="right", va="center")
    ax.text(MODEL_STATE + 4, top, f"模型状态 {MODEL_STATE:.0f} GB（16 字节/参数，与序列长度无关）",
            fontsize=FS_SMALL, color=INK, ha="left", va="center")

    # 图例放在右侧空白处。
    for k, (face, text) in enumerate(((DATA_FACE, "线性项：随 s 增长"),
                                      (DATA_STRONG, "平方项：注意力矩阵，随 s² 增长"))):
        y = -0.55 - k * 0.8
        ax.barh(y, 14, left=228, height=0.42, color=face, edgecolor=DATA_EDGE, linewidth=1.0,
                zorder=3)
        ax.text(248, y, text, fontsize=FS_SMALL, color=INK, va="center")

    ax.set_xlim(0, 435)
    ax.set_ylim(bottom, 2.15)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=FS_SMALL, color=INK)
    ax.set_xticks([0, 100, 200, 300, 400])
    ax.tick_params(axis="x", labelsize=FS_SMALL, colors=MUTED)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("激活显存（GB）", fontsize=FS_TEXT, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUTPUT, dpi=150, facecolor="white")
    print(f"已写入 {OUTPUT}")
    print(f"模型状态 {MODEL_STATE:.1f} GB")
    for s, name, linear, quad in rows:
        print(f"  s={s} {name}: 线性 {linear:,.2f} + 平方 {quad:,.2f} = {linear + quad:,.2f} GB")


if __name__ == "__main__":
    main()
