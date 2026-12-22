"""生成图 5-1：一条序列怎样错一位变成 T-1 个训练样本。

正文位置：05_pretraining/5.1_autoregressive.md
输出：05_pretraining/_images/ch05_shift_labels.png

口径沿用 3.8 节的教学序列：`〈user〉 2 + 3 = 〈assistant〉 5 。 EOS` 共 9 个位置。
输入取前 8 个位置，标签取后 8 个位置；位置 6、7、8 的损失数值取自 3.8 节
给出的概率（0.462、0.477、0.313）。
"""

from __future__ import annotations

import math

from _canvas import SMALL, TEXT, TITLE, arrow, canvas, card, save, text
from _diagram import ACCENT, INK, MUTED
from _style import image_path, use_cjk_font

OUTPUT = image_path("05_pretraining", "ch05_shift_labels.png")

TOKENS = ["〈user〉", "2", "+", "3", "=", "〈assistant〉", "5", "“。”", "EOS"]
PROBS = {6: 0.462, 7: 0.477, 8: 0.313}

WIDTHS = (56, 50, 50, 50, 82, 82, 50, 50, 56)      # 长标记所在的两列加宽
LEFT, GAP, H = 134, 5, 30
XS = [LEFT + sum(WIDTHS[:k]) + k * GAP for k in range(9)]
Y_SEQ, Y_IN, Y_LAB, Y_LOSS = 78, 146, 206, 266


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(340)
    text(ax, 360, 24, "一次前向，8 个位置各得到一个损失", TITLE, bold=True)
    for y, s in ((Y_SEQ, "整条序列\n9 个位置"), (Y_IN, "输入\ninput_ids[:, :-1]"),
                 (Y_LAB, "标签\ninput_ids[:, 1:]"), (Y_LOSS, "本位置的损失\n-ln p(标签)")):
        text(ax, LEFT - 14, y + H / 2, s, SMALL, MUTED, ha="right")

    centers = [x + w / 2 for x, w in zip(XS, WIDTHS)]
    for i, (x, w, cx, tok) in enumerate(zip(XS, WIDTHS, centers, TOKENS)):
        text(ax, cx, Y_SEQ - 13, str(i + 1), SMALL, MUTED)
        card(ax, x, Y_SEQ, w, H, tok, "data", SMALL, lw=1.2)
        if i == 8:
            continue
        card(ax, x, Y_IN, w, H, tok, "data", SMALL, lw=1.2)
        card(ax, x, Y_LAB, w, H, TOKENS[i + 1], "new", SMALL, lw=1.2)
        arrow(ax, (cx, Y_IN + H), (cx, Y_LAB), color=ACCENT)
        arrow(ax, (cx, Y_LAB + H), (cx, Y_LOSS))
        p = PROBS.get(i + 1)
        card(ax, x, Y_LOSS, w, H, f"{-math.log(p):.3f}" if p else "?",
             "plain" if p else "neutral", TEXT if p else SMALL, lw=1.2, bold=bool(p))
    text(ax, centers[0], Y_SEQ + H + 13, "只当输入", SMALL, MUTED)
    text(ax, centers[8], Y_SEQ + H + 13, "只当标签", SMALL, MUTED)
    text(ax, centers[8], Y_IN + H / 2, "无输入", SMALL, MUTED)

    mean = sum(-math.log(p) for p in PROBS.values()) / len(PROBS)
    text(ax, XS[8] - GAP, 318, f"3.8 节算出了后三个位置的概率，这三个损失的平均是 {mean:.3f}", SMALL, INK,
         ha="right")
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
