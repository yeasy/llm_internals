"""生成 14.4 节的图：一张图怎样变成视觉词元，再排进 LLM 的输入序列。

正文位置：14_future_trends/14.4_multimodal.md
输出：14_future_trends/_images/ch14a_visual_tokens.png

数值全部由除法得到，口径取 LLaVA-1.5：CLIP ViT-L/14 @336，(336/14)^2 = 576 个
patch；投影器是 1024 -> 4096 -> 4096 的两层 MLP（liuhaotian/llava-v1.5-7b 的
config.json：mm_hidden_size=1024、hidden_size=4096、mm_projector_type=mlp2x_gelu）。
下半幅说明占位符替换：文本侧的一个 <image> 位置，在嵌入层被换成 576 行。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from _diagram import (ACCENT, DATA_EDGE, DATA_FACE, FS_SMALL, FS_TEXT, FS_TITLE, MUTED,
                      NEW_EDGE, NEW_FACE, arrow, box, dots, finish, label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("14_future_trends", "ch14a_visual_tokens.png")

BH = 5.0                                 # 上半幅方框高
CW, CH = 3.5, 2.2                        # 词元格的宽高
BEFORE, AFTER = ("这", "张", "图"), ("里", "有", "什", "么")


def cells(ax, x, y, texts, kind="data", width=CW):
    for text in texts:
        box(ax, x, y, width, CH, text, kind, fontsize=FS_SMALL, rounded=False)
        x += width
    return x


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(11.0, 6.2))

    # ---------- 上半幅：形状链 ----------
    label(ax, 0, 31.6, "一张 336×336 的图怎样变成 576 行，再排进序列", ha="left",
          fontsize=FS_TITLE, bold=True)
    y = 24.4
    g, cell = 6, BH / 6
    for i in range(g):
        for j in range(g):
            ax.add_patch(Rectangle((j * cell, y + i * cell), cell, cell, facecolor=DATA_FACE,
                                   edgecolor=DATA_EDGE, lw=0.9))
    label(ax, 0, y - 0.6, "14×14 像素一块，\n共 24×24 块", ha="left", va="top",
          fontsize=FS_SMALL, color=MUTED)
    w, gap = 15.0, 3.3
    x = BH + gap
    for name, note, kind in (("ViT-L/14 编码", "576 个 patch\n[576, 1024]", "data"),
                             ("两层 MLP 投影", "1024 → 4096 → 4096\n共 2098 万参数", "weight"),
                             ("视觉词元", "[576, 4096]\n与词嵌入同宽", "new")):
        arrow(ax, (x - gap + 0.2, y + BH / 2), (x, y + BH / 2), color=MUTED, lw=1.6)
        box(ax, x, y, w, BH, "", kind)
        label(ax, x + w / 2, y + BH - 1.1, name, fontsize=FS_TEXT, bold=True)
        label(ax, x + w / 2, y + 1.8, note, fontsize=FS_SMALL)
        x += w + gap
    label(ax, x - gap - w / 2, y - 1.2, "不经过分词器，也没有词表 ID", fontsize=FS_SMALL, color=ACCENT)

    # ---------- 下半幅：占位符替换 ----------
    ax.plot([0, 60], [20.0, 20.0], color="#d9d8d3", lw=1.0, zorder=0)
    label(ax, 0, 18.1, "嵌入层里的一次替换：一个占位符换成 576 行", ha="left",
          fontsize=FS_TITLE, bold=True)
    y1, y2 = 13.6, 7.6
    x = cells(ax, 0, y1, BEFORE)
    img_w, vis_w = 6.4, 17.6
    cells(ax, x, y1, ["<image>"], "new", img_w)
    end = cells(ax, x + img_w, y1, AFTER)
    label(ax, end + 1.0, y1 + CH / 2, "文本侧：8 个词元", ha="left", fontsize=FS_TEXT)

    # 占位符那一格展开成 576 行，其余词元原样保留
    cells(ax, 0, y2, BEFORE)
    ax.add_patch(Rectangle((x, y2), vis_w, CH, facecolor=NEW_FACE, edgecolor=NEW_EDGE, lw=1.5))
    cells(ax, x, y2, ["v1", "v2", "v3"], "new")
    dots(ax, x + (3 * CW + vis_w - 1.3 * CW) / 2, y2 + CH / 2, spread=0.7, r=0.16, color=NEW_EDGE)
    cells(ax, x + vis_w - 1.3 * CW, y2, ["v576"], "new", 1.3 * CW)
    end = cells(ax, x + vis_w, y2, AFTER)
    for a, b in ((x, x), (x + img_w, x + vis_w)):
        ax.plot([a, b], [y1, y2 + CH], color=NEW_EDGE, lw=1.4, ls=(0, (4, 3)), zorder=1)
    label(ax, x + img_w + 9.0, (y1 + y2 + CH) / 2, "换成 576 行视觉向量", ha="left", fontsize=FS_SMALL,
          color=NEW_EDGE)
    label(ax, end + 1.0, y2 + CH / 2, "送进 LLM：[583, 4096]", ha="left", fontsize=FS_TEXT)

    label(ax, 0, 5.2, "视觉词元占 583 行里的 576 行，即 98.8%；此后的因果掩码、位置编码、KV 缓存都按 583 个位置算。",
          ha="left", fontsize=FS_SMALL, color=ACCENT)
    label(ax, 0, 3.4, "InternVL 1.5 切 12 块再加缩略图时，一张图是 3328 行；1 fps 的 10 分钟视频是 15.36 万行。",
          ha="left", fontsize=FS_SMALL, color=MUTED)
    finish(fig, ax, OUTPUT, xlim=(-0.3, 60.3), ylim=(2.4, 32.8))


if __name__ == "__main__":
    main()
