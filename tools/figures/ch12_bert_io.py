"""生成 12.1 节插图：BERT 的输入怎样构造、四类任务头从哪里取向量。

正文位置：12_encoder_models/12.1_bert.md
输出：12_encoder_models/_images/ch12_bert_io.png

上半幅：`[CLS] A [SEP] B [SEP]` 的三张嵌入表逐元素相加，得到 X(0)[T, 768]。
下半幅：编码器交出 X(L)[T, 768] 之后，四类任务头各自从哪些位置取向量。
数值与正文 12.1.1、12.1.4 一致。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from _diagram import (ACCENT, DATA_EDGE, DATA_STRONG, FS_NAME, FS_SMALL, FS_TEXT, FS_TITLE,
                      MASK_EDGE, MUTED, NEW_EDGE, WEIGHT_EDGE, arrow, box, finish, label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("12_encoder_models", "ch12_bert_io.png")

TOKENS = ["[CLS]", "the", "cat", "[SEP]", "a", "pet", "[SEP]"]
SEGMENT = [0, 0, 0, 0, 1, 1, 1]
N = len(TOKENS)

X0, CW, PITCH = 12.6, 4.9, 5.2        # 词元网格：左边界、格宽、列距
CH, ROW = 1.8, 2.3                    # 格高、行距
WIDTH = N * PITCH - (PITCH - CW)

# 任务头：名称、读取的位置、做法
HEADS = [
    ("句级分类", [0], "只取 h0，过 pooler\n再乘 [768, C]"),
    ("词元级标注", list(range(N)), "取每个 h_i\n共用一个 [768, C]"),
    ("抽取式问答", list(range(N)), "S、E 与每个 h 点积\n取 i ≤ j 的最大一对"),
    ("句对任务", [0], "仍只取 h0\n两句靠段嵌入区分"),
]


def row(ax, y, name, cells, kind, op=""):
    label(ax, X0 - 1.9, y + CH / 2, name, fontsize=FS_SMALL, color=MUTED, ha="right")
    label(ax, X0 - 0.95, y + CH / 2, op, fontsize=FS_TITLE, color=MUTED)
    for i, text in enumerate(cells):
        box(ax, X0 + i * PITCH, y, CW, CH, text, kind=kind, fontsize=FS_SMALL)


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(11.0, 6.7))
    xc, right = X0 + WIDTH / 2, X0 + WIDTH + 1.0

    # ---------- 上半幅：三张嵌入表相加 ----------
    y = 32.0
    row(ax, y, "词元", TOKENS, "data")
    row(ax, y - 1.2 * ROW, "词嵌入 E", ["[768]"] * N, "weight")
    row(ax, y - 2.2 * ROW, "段嵌入 S", [f"S{s}" for s in SEGMENT], "weight", "+")
    row(ax, y - 3.2 * ROW, "位置嵌入 P", [f"P{i}" for i in range(N)], "weight", "+")
    label(ax, right, y - 2.2 * ROW + CH / 2, "三张表同宽 768\n逐元素相加，\n不拼接",
          fontsize=FS_SMALL, color=WEIGHT_EDGE, ha="left")
    y_sum = y - 4.5 * ROW
    row(ax, y_sum, "三者相加\n再 LayerNorm", [r"$x^{(0)}$"] * N, "new", "=")
    label(ax, right, y_sum + CH / 2, r"$X^{(0)}$[7, 768]", fontsize=FS_TEXT, color=NEW_EDGE,
          ha="left")

    # ---------- 中间：编码器 ----------
    y_enc = y_sum - 3.4
    box(ax, X0, y_enc, WIDTH, 2.1, "12 层双向编码器（无因果掩码）", kind="data", fontsize=FS_TEXT,
        bold=True)
    arrow(ax, (xc, y_sum), (xc, y_enc + 2.1), color=DATA_EDGE, lw=1.6)
    y_out = y_enc - 3.1
    row(ax, y_out, "最终隐状态", [f"h{i}" for i in range(N)], "data")
    arrow(ax, (xc, y_enc), (xc, y_out + CH), color=DATA_EDGE, lw=1.6)
    label(ax, right, y_out + CH / 2, r"$X^{(L)}$[7, 768]", fontsize=FS_TEXT, color=DATA_EDGE,
          ha="left")

    # ---------- 下半幅：四类任务头 ----------
    y_cap = y_out - 2.0
    arrow(ax, (xc, y_out), (xc, y_cap + 0.8), color=ACCENT, lw=1.6)
    label(ax, xc, y_cap, "四类任务头各读哪些位置（蓝格）", fontsize=FS_TEXT, color=ACCENT,
          bold=True)
    gap, hh = 0.9, 8.4
    hw = (60.0 - 3 * gap) / 4
    cell = 1.65
    y_head = y_cap - 1.2 - hh
    for k, (name, picks, note) in enumerate(HEADS):
        x = k * (hw + gap)
        box(ax, x, y_head, hw, hh, "", kind="plain", lw=1.2)
        label(ax, x + hw / 2, y_head + hh - 1.3, name, fontsize=FS_NAME, bold=True)
        x_strip = x + (hw - N * cell) / 2
        for i in range(N):
            hit = i in picks
            ax.add_patch(Rectangle((x_strip + i * cell, y_head + 3.8), cell, 1.5, zorder=3,
                                   facecolor=DATA_STRONG if hit else "white",
                                   edgecolor=DATA_EDGE if hit else MASK_EDGE, lw=1.0))
        label(ax, x + hw / 2, y_head + 1.85, note, fontsize=FS_SMALL)

    finish(fig, ax, OUTPUT, xlim=(-0.3, 60.3), ylim=(y_head - 0.3, y + CH + 0.3))


if __name__ == "__main__":
    main()
