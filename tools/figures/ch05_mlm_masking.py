"""生成图 5-2：一条句子经 80/10/10 改写后，哪些位置计损失。

正文位置：05_pretraining/5.2_masked_lm.md
输出：05_pretraining/_images/ch05_mlm_masking.png

12 个词元的序列，选中 2 个位置（约 15%），一个换成 [MASK]、一个保持原样；
未选中的 10 个位置照常前向但不计损失。
"""

from __future__ import annotations

from _canvas import SMALL, TITLE, arrow, canvas, card, save, text
from _diagram import ACCENT, INK, MUTED, NEW_EDGE
from _style import image_path, use_cjk_font

OUTPUT = image_path("05_pretraining", "ch05_mlm_masking.png")

ORIG = ["[CLS]", "the", "man", "went", "to", "the", "store", "to", "buy", "a", "hat", "[SEP]"]
# 选中 2 个位置作为预测目标（索引从 0 起）：6 号换 [MASK]，10 号保持原样。
REPLACED = {6: "[MASK]"}
SELECTED = {6, 10}

LEFT, CW, GAP, H = 92, 49, 3, 30
Y_ORIG, Y_IN, Y_OUT = 88, 150, 212


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(290)
    text(ax, 360, 24, "12 个位置都参与前向，只有选中的 2 个计损失", TITLE, bold=True)
    for y, s in ((Y_ORIG, "原文"), (Y_IN, "送进编码器\n的输入"), (Y_OUT, "每个位置\n都有输出")):
        text(ax, LEFT - 12, y + H / 2, s, SMALL, MUTED, ha="right")

    for i, tok in enumerate(ORIG):
        x = LEFT + i * (CW + GAP)
        cx, hit = x + CW / 2, i in SELECTED
        card(ax, x, Y_ORIG, CW, H, tok, "new" if hit else "data", SMALL, lw=1.2)
        card(ax, x, Y_IN, CW, H, REPLACED.get(i, tok),
             "neutral" if i in REPLACED else "new" if hit else "data", SMALL, lw=1.2)
        card(ax, x, Y_OUT, CW, H, "计损失" if hit else "丢弃", "new" if hit else "plain", SMALL,
             lw=1.2, color=INK if hit else MUTED, edge=None if hit else "#c8c6c0", bold=hit)
        arrow(ax, (cx, Y_ORIG + H), (cx, Y_IN), color=ACCENT if hit else MUTED,
              lw=2 if hit else 1.1)
        arrow(ax, (cx, Y_IN + H), (cx, Y_OUT), color=ACCENT if hit else MUTED,
              lw=2 if hit else 1.1)
    for i, s in ((6, "选中：80% 的概率换成 [MASK]"), (10, "选中：10% 保持原样")):
        text(ax, LEFT + i * (CW + GAP) + CW / 2, Y_ORIG - 16, s, SMALL, NEW_EDGE)
    text(ax, 360, 268, "注意力没有因果掩码，每个位置可读全序列；同样长度的序列，自回归有 11 个位置计损失",
         SMALL, MUTED)
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
