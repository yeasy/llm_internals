"""生成 12.2 节插图：ELECTRA 的生成器 → 采样 → 判别器数据流。

正文位置：12_encoder_models/12.2_roberta_albert.md
输出：12_encoder_models/_images/ch12_electra_flow.png

四行分别是原始序列、遮盖后送进生成器的序列、采样填回后送进判别器的序列、
判别器的二分类标签。右侧标出两处损失各覆盖多少个位置，与正文 12.2.3 的算例一致。
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from _diagram import (ACCENT, DATA_EDGE, FS_SMALL, FS_TEXT, INK, MUTED, NEW_EDGE,
                      WEIGHT_EDGE, arrow, box, finish, label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("12_encoder_models", "ch12_electra_flow.png")

ORIG = ["the", "chef", "cooked", "the", "meal", "."]
MASKED_AT = (2, 3)
SAMPLED = {2: "ate", 3: "the"}   # 位置 3 恰好采样回原词，标签因此是 original

X0, CW, PITCH, CH = 11.6, 5.4, 6.0, 2.0
Y1, Y2, YG, Y3, Y4 = 22.0, 17.6, 13.2, 8.8, 4.2      # 四行词格与生成器的下边界


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(11.0, 5.1))
    n = len(ORIG)
    width = n * PITCH - (PITCH - CW)

    def mid(i):
        return X0 + i * PITCH + CW / 2

    def row(y, texts, kinds, name):
        label(ax, X0 - 0.9, y + CH / 2, name, fontsize=FS_SMALL, color=MUTED, ha="right")
        for i, (t, k) in enumerate(zip(texts, kinds)):
            changed = t == "replaced"
            box(ax, X0 + i * PITCH, y, CW, CH, t, kind=k, fontsize=FS_SMALL, bold=changed,
                color=ACCENT if changed else INK)

    masked = [("[MASK]" if i in MASKED_AT else t) for i, t in enumerate(ORIG)]
    corrupted = [SAMPLED.get(i, t) for i, t in enumerate(ORIG)]
    labels = ["replaced" if corrupted[i] != ORIG[i] else "original" for i in range(n)]
    row(Y1, ORIG, ["data"] * n, "原始序列 x")
    row(Y2, masked, ["neutral" if i in MASKED_AT else "data" for i in range(n)],
        "遮 15%\n→ 生成器输入")
    row(Y3, corrupted, ["new" if i in MASKED_AT else "data" for i in range(n)],
        "采样填回\n→ 判别器输入")
    row(Y4, labels, ["plain"] * n, "判别器标签")

    # 生成器只管两个被遮的位置，其余位置原样往下传
    box(ax, X0 + MASKED_AT[0] * PITCH - 0.2, YG, 2 * PITCH - (PITCH - CW) + 0.4, CH + 0.2,
        "小生成器 MLM + 采样", kind="weight", fontsize=FS_SMALL, bold=True)
    for i in range(n):
        x = mid(i)
        arrow(ax, (x, Y1), (x, Y2 + CH), color=DATA_EDGE, lw=1.3)
        if i in MASKED_AT:
            arrow(ax, (x, Y2), (x, YG + CH + 0.2), color=WEIGHT_EDGE, lw=1.3)
            arrow(ax, (x, YG), (x, Y3 + CH), color=NEW_EDGE, lw=1.3)
        else:
            arrow(ax, (x, Y2), (x, Y3 + CH), color=DATA_EDGE, lw=1.3)
        arrow(ax, (x, Y3), (x, Y4 + CH), color=ACCENT, lw=1.3)

    # 右侧注解
    right = X0 + width + 1.1
    for y, text, color in ((Y2 + CH / 2, "生成器损失\n只算 2 个被遮位置", WEIGHT_EDGE),
                           (YG + CH / 2, "采样，不取 argmax\n梯度不回传生成器", MUTED),
                           (Y3 + CH / 2, "判别器读全部\n6 个位置", MUTED),
                           (Y4 + CH / 2, "判别器损失\n铺满 6 个位置", ACCENT)):
        label(ax, right, y, text, fontsize=FS_SMALL, color=color, ha="left")
    label(ax, mid(MASKED_AT[1]) - CW / 2, Y4 - 1.0, "采样恰好回到原词，标 original", fontsize=FS_SMALL,
          color=MUTED, ha="left")
    label(ax, 30.0, 0.8,
          r"总损失 $\mathcal{L}=\mathcal{L}_{MLM}(\theta_G)+50\cdot\mathcal{L}_{Disc}(\theta_D)$；"
          "下游只保留判别器", fontsize=FS_TEXT)
    finish(fig, ax, OUTPUT, xlim=(0, 60), ylim=(-0.3, Y1 + CH + 0.3))


if __name__ == "__main__":
    main()
