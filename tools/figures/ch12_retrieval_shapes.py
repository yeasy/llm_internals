"""生成 12.4 节插图：三种检索结构的形状与在线前向次数。

正文位置：12_encoder_models/12.4_modern_retrieval.md
输出：12_encoder_models/_images/ch12_retrieval_shapes.png

自上而下是交叉编码器、双编码器、迟交互（ColBERT）。橙色是可以离线算好、存进索引
的部分，蓝色是每次查询都要现算的部分。形状与前向次数同正文 12.4.3 的算例
（N = 1,000,000 段落，查询 32 个词元、段落 256 个词元）。
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from _diagram import (ACCENT, DATA_EDGE, FS_NAME, FS_SMALL, INK, WEIGHT_EDGE, arrow, box,
                      finish, label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("12_encoder_models", "ch12_retrieval_shapes.png")

BH, ROW = 2.0, 2.8                  # 方框高度、同一幅里两条链的行距
XS = (0.0, 14.8, 30.8, 43.6)        # 输入、编码器、向量、打分四列的左边界
WS = (12.6, 13.8, 10.0, 16.4)

PANELS = [
    ("交叉编码器", "在线前向 100 万次：查询与段落在第 1 层就相互读取",
     [("查询 + 段落，288 词元", "编码器", "h0 → 相关度", "data")],
     None),
    ("双编码器", "在线前向 1 次：段落向量与查询无关，可离线建索引",
     [("查询 32 词元", "查询编码器", "u[1, 768]", "data"),
      ("段落 256 词元", "段落编码器（离线）", "v[1, 768]", "weight")],
     r"分数 = u $\cdot$ v"),
    ("迟交互", "在线前向 1 次：索引存每个词元一个向量，大得多",
     [("查询 32 词元", "查询编码器", "Q[32, 128]", "data"),
      ("段落 256 词元", "段落编码器（离线）", "D[256, 128]", "weight")],
     "$QD^{T}$[32, 256]\n逐行取最大再求和"),
]


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(11.0, 5.2))
    top = 0.0
    for k, (title, note, chains, score) in enumerate(PANELS):
        if k:
            ax.plot([0, 60], [top + 1.3, top + 1.3], color="#d9d8d3", lw=1.0, zorder=0)
        label(ax, 0.0, top - 0.6, title, fontsize=FS_NAME, bold=True, ha="left")
        label(ax, XS[1], top - 0.6, note, fontsize=FS_SMALL, color=ACCENT, ha="left")
        y = top - 2.0 - BH
        rows = []
        for *texts, kind in chains:
            edge = DATA_EDGE if kind == "data" else WEIGHT_EDGE
            for c, text in enumerate(texts):
                box(ax, XS[c], y, WS[c], BH, text, kind=kind, fontsize=FS_SMALL)
                if c:
                    arrow(ax, (XS[c - 1] + WS[c - 1], y + BH / 2), (XS[c], y + BH / 2),
                          color=edge, lw=1.6)
            rows.append(y + BH / 2)
            y -= ROW
        if score:
            mid = sum(rows) / len(rows)
            box(ax, XS[3], mid - 1.6, WS[3], 3.2, score, kind="new", fontsize=FS_SMALL)
            for ry, dy in zip(rows, (0.7, -0.7)):
                arrow(ax, (XS[2] + WS[2], ry), (XS[3], mid + dy), color=INK, lw=1.4)
        top = y + ROW - 2.6

    y = top - 0.3
    for x, kind, text in ((0.0, "data", "每次查询现算"),
                          (14.8, "weight", "可离线算好，存进索引")):
        box(ax, x, y, 1.6, 1.1, "", kind, rounded=False, lw=1.2)
        label(ax, x + 2.2, y + 0.55, text, fontsize=FS_SMALL, ha="left")
    finish(fig, ax, OUTPUT, xlim=(-0.3, 60.3), ylim=(y - 0.3, 0.6))


if __name__ == "__main__":
    main()
