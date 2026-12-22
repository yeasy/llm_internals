"""生成 8.1 节的示意图：一条 SFT 样本怎样变成带掩码的损失。

正文位置：08_alignment/8.1_sft.md
输出：08_alignment/_images/ch08_sft_loss_mask.png

三行对齐：输入词元、该位置要预测的目标词元、掩码 m。掩码对齐的是被预测的
词元而不是输入词元，所以最后一个提示词位置 ⟨assistant⟩ 的 m 已经是 1。
词元序列沿用 3.8 节的教学模板。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from _diagram import (ACCENT, FS_SMALL, FS_TEXT, FS_TITLE, INK, MASK_EDGE, MUTED, arrow, box, finish,
                      label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("08_alignment", "ch08_sft_loss_mask.png")

TOKENS = ["〈user〉", "2", "+", "3", "=", "〈assistant〉", "5", "。", "EOS"]
TARGET = ["2", "+", "3", "=", "〈assistant〉", "5", "。", "EOS", "—"]
MASK = [0, 0, 0, 0, 0, 1, 1, 1, None]
NLL = {5: "0.36", 6: "0.11", 7: "0.92"}

# 第 5、6 列要写下角色标记 〈assistant〉，列宽单独放大。
WIDTHS = [2.1, 1.35, 1.35, 1.35, 3.1, 3.1, 1.35, 1.35, 1.5]
X0, CH, GAP, STEP = 2.95, 0.95, 0.1, 1.6
LEFT = [X0 + sum(WIDTHS[:j]) for j in range(len(WIDTHS))]
FOCUS = 5                       # 位置 6：输入是提示词，目标是回答


def cell(ax, j, y, text, kind, **kw):
    box(ax, LEFT[j], y, WIDTHS[j] - GAP, CH, text, kind=kind, rounded=False, **kw)


def center(j):
    return LEFT[j] + (WIDTHS[j] - GAP) / 2


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    right = LEFT[-1] + WIDTHS[-1] - GAP

    top = 8.2
    label(ax, 0.0, top + 2.05, "掩码跟着预测目标走：9 个位置里只有 3 个计入损失", ha="left",
          fontsize=FS_TITLE, bold=True)
    for j in range(9):
        label(ax, center(j), top + 0.4, f"{j + 1}", fontsize=FS_SMALL, color=MUTED)

    ys = [top - CH - k * STEP for k in range(4)]
    for y, name in zip([top + 0.4 - CH / 2] + ys,
                       ("位置", "输入词元", "要预测的目标", "掩码 m", "本位的 -log p")):
        label(ax, X0 - 0.25, y + CH / 2, name, fontsize=FS_TEXT, ha="right",
              color=MUTED if name == "位置" else INK)

    for j in range(9):
        # 输入：前 6 个是提示词，后 3 个是回答；目标比输入错开一位。
        cell(ax, j, ys[0], TOKENS[j], "data" if j < 6 else "new")
        cell(ax, j, ys[1], TARGET[j], "data" if j < 5 else "new" if MASK[j] else "neutral")
        arrow(ax, (center(j), ys[0]), (center(j), ys[1] + CH), color=MASK_EDGE, lw=1.0)
        m = MASK[j]
        cell(ax, j, ys[2], "—" if m is None else str(m), "new" if m else "neutral",
             bold=bool(m), color=INK if m else MUTED)
        cell(ax, j, ys[3], NLL.get(j, "—"), "new" if j in NLL else "neutral",
             color=INK if j in NLL else MUTED)

    # 紫框标出最容易标错的一列。
    pad = 0.12
    ax.add_patch(Rectangle((LEFT[FOCUS] - pad, ys[3] - pad), WIDTHS[FOCUS] - GAP + 2 * pad,
                           ys[0] + CH - ys[3] + 2 * pad, fill=False, edgecolor=ACCENT,
                           linewidth=2.0, zorder=5))
    label(ax, 0.0, ys[3] - 0.85, "位置 6 的输入仍是提示词，但它预测回答的第一个词元，所以 m = 1",
          ha="left", fontsize=FS_TEXT, color=ACCENT)
    label(ax, 0.0, ys[3] - 1.65,
          "损失 = (0.36 + 0.11 + 0.92) / 3 = 0.463，分母是 m 之和，不是序列长度",
          ha="left", fontsize=FS_TEXT)

    finish(fig, ax, OUTPUT, xlim=(-0.2, right + 0.25), ylim=(ys[3] - 2.15, top + 2.6))


if __name__ == "__main__":
    main()
