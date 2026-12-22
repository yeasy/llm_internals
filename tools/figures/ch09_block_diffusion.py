"""生成 9.6 节的图：画布内并行去噪，画布间自回归。

正文位置：09_decoding/9.6_diffusion_lm.md
输出：09_decoding/_images/ch09_block_diffusion.png

上半幅是正文表 9-14 的 8 位置教学例：4 步，每步解开置信度最高的 2 个位置。
下半幅按 DiffusionGemma 模型卡描述的结构画出块间流程：编码器写 KV 缓存，
解码器在画布上做双向注意力并经交叉注意力读缓存；画布长 256，去噪步数上限 48。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from _diagram import (ACCENT, FS_SMALL, FS_TEXT, INK, KINDS, MASK_EDGE, MASK_FACE, MUTED, arrow, box,
                      dots, finish, label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("09_decoding", "ch09_block_diffusion.png")

TOKENS = ["今天", "天气", "很", "好", "，", "适合", "出门", "。"]
COMMIT = [(8, 5), (1, 3), (2, 4), (6, 7)]          # 每步解开的位置（从 1 计）
CW, CH = 1.9, 1.0


def canvas_row(ax, x0, y, done, new):
    for k, tok in enumerate(TOKENS, start=1):
        if k in new:
            face, edge = KINDS["new"]
            text = tok
        elif k in done:
            face, edge = KINDS["data"]
            text = tok
        else:
            face, edge = MASK_FACE, MASK_EDGE
            text = "M"
        ax.add_patch(Rectangle((x0 + (k - 1) * CW, y), CW, CH, facecolor=face, edgecolor=edge,
                               linewidth=1.0, zorder=2))
        ax.text(x0 + (k - 0.5) * CW, y + CH / 2, text, ha="center", va="center",
                fontsize=FS_SMALL, color=INK if text != "M" else MUTED, zorder=3)


def legend(ax, x, y, items):
    """一行色块图例；返回最后一项文字的起点。"""
    for (face, edge), text, width in items:
        ax.add_patch(Rectangle((x, y - 0.27), 0.8, 0.54, facecolor=face, edgecolor=edge,
                               linewidth=1.0))
        label(ax, x + 1.0, y, text, ha="left", color=MUTED)
        x += width


def main():
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(11.0, 9.4))
    label(ax, 0.0, 19.9, "(a) 画布之内：每步预测全部掩码位，只留最有把握的，4 次前向写出 8 个词元",
          fontsize=FS_TEXT, bold=True, ha="left")
    x0, top = 4.3, 17.4
    for k in range(1, 9):
        label(ax, x0 + (k - 0.5) * CW, top + 1.35, f"位置 {k}", fontsize=FS_SMALL, color=MUTED)
    done = set()
    canvas_row(ax, x0, top, done, set())
    label(ax, x0 - 0.3, top + CH / 2, "起点：全掩码", ha="right")
    for s, pair in enumerate(COMMIT, start=1):
        y = top - s * (CH + 0.35)
        canvas_row(ax, x0, y, done, set(pair))
        done |= set(pair)
        label(ax, x0 - 0.3, y + CH / 2, f"第 {s} 次前向后", ha="right")
    legend(ax, x0, top - 4 * (CH + 0.35) - 0.75,
           (((MASK_FACE, MASK_EDGE), "仍是掩码 M", 4.9), (KINDS["new"], "本步解开", 4.3),
            (KINDS["data"], "此前已解开", 4.0)))

    # (b) 画布之间：上排是处理步骤，下排是一条连续的 KV 缓存
    label(ax, 0.0, 9.3, "(b) 画布之间：从左到右，已定稿的画布写入 KV 缓存，供后面的画布读取",
          fontsize=FS_TEXT, bold=True, ha="left")
    y, h, gap = 6.0, 2.3, 0.8
    steps = (("Prompt\n编码器 Prefill", "data", 3.6), ("画布 1 去噪\n256 个位置并行\n至多 48 次前向", "new", 4.5),
             ("编码器处理\n定稿的画布 1", "data", 3.6), ("画布 2 去噪\n256 个位置并行\n至多 48 次前向", "new", 4.5))
    x, spans = 0.0, []
    for text, kind, w in steps:
        box(ax, x, y, w, h, text, kind)
        arrow(ax, (x + w, y + h / 2), (x + w + gap, y + h / 2))
        spans.append((x, x + w))
        x += w + gap
    dots(ax, x + 0.5, y + h / 2)

    yk, hk = 2.5, 1.1
    split, end = spans[2][0] - gap / 2, spans[2][1]
    for a, b, kind, text in ((0.0, split, "data", "KV 缓存：Prompt 的 K/V"),
                             (split, end, "new", "追加 256 行")):
        box(ax, a, yk, b - a, hk, text, kind, rounded=False)
    # 写入：编码器的两次处理；读取：两次去噪
    for k in (0, 2):
        xc = sum(spans[k]) / 2
        arrow(ax, (xc, y), (xc, yk + hk))
        label(ax, xc + 0.25, (y + yk + hk) / 2, "写入", ha="left")
    xc = sum(spans[1]) / 2
    arrow(ax, (xc, yk + hk), (xc, y), color=ACCENT)
    label(ax, xc + 0.25, (y + yk + hk) / 2, "交叉注意力\n读取", ha="left", color=ACCENT)
    xc = sum(spans[3]) / 2
    ax.plot([0.0, 0.0, xc, xc], [yk - 0.15, yk - 0.45, yk - 0.45, yk], color=ACCENT, lw=1.5, zorder=1)
    arrow(ax, (xc, yk), (xc, y), color=ACCENT)
    label(ax, xc + 0.25, (y + yk + hk) / 2, "两段都读", ha="left", color=ACCENT)

    label(ax, 0.0, 1.2, "当前画布的内容每步都在变，它自身的 K/V 每次前向重算，不写入缓存", ha="left")

    finish(fig, ax, OUTPUT, xlim=(-0.2, 20.4), ylim=(0.6, 20.5))


if __name__ == "__main__":
    main()
