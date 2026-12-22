"""生成 11.6 节的示意图：同一批里不同适配器怎样一起算。

正文位置：11_serving/11.6_multi_lora_serving.md
输出：11_serving/_images/ch11_6_segmented_lora_batch.png

一批 8 个 Decode 词元，分属 3 个秩不同的适配器（a: r=16，b: r=8，c: r=64），
另有 1 个词元不用适配器。基座的 X × W 对整批只做一次；低秩增量按段分别算，
中间结果的宽度等于各自的秩，不必填充到最大秩。形状按 Llama 3 8B 的 W_Q 标注。
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from _diagram import (ACCENT, DATA_EDGE, FS_OP, FS_SMALL, FS_TEXT, INK, MUTED, arrow,
                      box, finish, grid, label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("11_serving", "ch11_6_segmented_lora_batch.png")

ROW_H = 2.7
TOP = 8 * ROW_H                              # 下边界为 0
X_IN, IN_W = 4.0, 5.6                        # 输入 X
X_A, X_B, FW = 14.0, 37.6, 9.6               # A、B 两列与列宽
X_MID, X_OUT, OUT_W = 26.6, 50.6, 6.4        # 中间结果、输出两列
X_Y, Y_W = 61.0, 7.6
# (适配器名, 秩, 起始行, 行数)
SEGMENTS = (("a", 16, 0, 3), ("b", 8, 3, 2), ("c", 64, 5, 2))
MID_W = {8: 4.2, 16: 5.4, 64: 7.4}           # 中间结果的框宽随秩变化，仅作示意


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(11.2, 6.6))

    # 左侧：输入矩阵 X[8, 4096]，每行一个词元，按适配器排好序
    names = ["a", "a", "a", "b", "b", "c", "c", "无"]
    grid(ax, X_IN, TOP, [[None]] * 8, cell_w=IN_W, cell_h=ROW_H)
    for i, n in enumerate(names):
        label(ax, X_IN - 1.6, TOP - (i + 0.5) * ROW_H, n, fontsize=FS_TEXT,
              color=ACCENT if n != "无" else MUTED, bold=n != "无")
    label(ax, X_IN + IN_W / 2, -1.3, "X[8, 4096]", fontsize=FS_SMALL)
    label(ax, X_IN - 1.6, TOP + 1.2, "适配器", fontsize=FS_SMALL, color=MUTED)

    # 上方一路：基座权重，整批一次矩阵乘
    y_b, h_b = TOP + 2.6, 4.6
    yc = y_b + h_b / 2
    xc = X_IN + IN_W / 2
    ax.plot([xc, xc], [TOP, yc], color=INK, lw=1.5)
    arrow(ax, (xc, yc), (X_A - 2.4, yc))
    label(ax, X_A - 1.3, yc, "×", fontsize=FS_OP)
    box(ax, X_A, y_b, X_B + FW - X_A, h_b, "基座权重 W[4096, 4096]\n整批共用，只乘一次", "weight",
        fontsize=FS_TEXT)
    arrow(ax, (X_B + FW, yc), (X_OUT, yc))
    box(ax, X_OUT, y_b, OUT_W, h_b, "XW\n[8, 4096]", "data", fontsize=FS_SMALL)

    # 下方一路：按适配器分段
    for name, rank, start, n_rows in SEGMENTS:
        top, h = TOP - start * ROW_H, n_rows * ROW_H
        ym, bh = top - h / 2, min(h - 0.8, 4.6)
        ax.plot([X_IN + IN_W + 0.5, X_IN + IN_W + 1.1, X_IN + IN_W + 1.1, X_IN + IN_W + 0.5],
                [top - 0.3, top - 0.3, top - h + 0.3, top - h + 0.3], color=ACCENT, lw=1.6)
        label(ax, X_A - 1.3, ym, "×", fontsize=FS_OP)
        box(ax, X_A, ym - bh / 2, FW, bh, f"$A_{name}$[4096, {rank}]", "weight",
            fontsize=FS_SMALL)
        arrow(ax, (X_A + FW, ym), (X_MID, ym))
        box(ax, X_MID, ym - bh / 2, MID_W[rank], bh, f"[{n_rows}, {rank}]", "data",
            fontsize=FS_TEXT, bold=True)
        label(ax, X_B - 1.6, ym, "×", fontsize=FS_OP)
        box(ax, X_B, ym - bh / 2, FW, bh, f"$B_{name}$[{rank}, 4096]", "weight",
            fontsize=FS_SMALL)
        arrow(ax, (X_B + FW, ym), (X_OUT, ym))
        box(ax, X_OUT, top - h, OUT_W, h, f"[{n_rows}, 4096]", "data", fontsize=FS_SMALL,
            rounded=False)

    # 第 8 行：不用适配器，跳过
    ax.plot([X_IN + IN_W + 0.5, X_OUT - 0.4], [ROW_H / 2] * 2, color=MUTED, lw=1.2,
            ls=(0, (4, 3)), zorder=1)
    ax.text((X_A + X_B + FW) / 2, ROW_H / 2, "不用适配器：跳过，增量为 0", fontsize=FS_SMALL,
            color=MUTED, ha="center", va="center", zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", pad=3))
    box(ax, X_OUT, 0, OUT_W, ROW_H, "0", "neutral", fontsize=FS_SMALL, rounded=False)

    # 右侧：逐行相加
    xy = X_Y + Y_W / 2
    ax.plot([X_OUT + OUT_W, xy], [yc, yc], color=INK, lw=1.5)
    arrow(ax, (xy, yc), (xy, TOP / 2 + 3.6))
    arrow(ax, (X_OUT + OUT_W, TOP / 2), (X_Y, TOP / 2))
    box(ax, X_Y, TOP / 2 - 3.6, Y_W, 7.2, "逐行相加\nY\n[8, 4096]", "data", fontsize=FS_TEXT,
        lw=2.0)
    label(ax, X_OUT + OUT_W / 2, -1.3, "增量", fontsize=FS_SMALL, color=MUTED)
    label(ax, X_MID + 2.7, -1.3, "列数 = 秩，不填充", fontsize=FS_SMALL, color=DATA_EDGE)

    # 底部：内核需要的索引
    yi, c = -5.0, 2.3
    label(ax, 0.0, yi - c / 2, "内核用的索引", ha="left", fontsize=FS_TEXT, bold=True)
    for x, text, cells in ((16.4, "适配器号", names), (42.6, "各段边界", [0, 3, 5, 7]),
                           (61.7, "各段词元数", [3, 2, 2])):
        label(ax, x - 0.8, yi - c / 2, text, ha="right", fontsize=FS_SMALL, color=MUTED)
        grid(ax, x, yi, [cells], kind="plain", cell_w=c, cell_h=c, fontsize=FS_SMALL)

    finish(fig, ax, OUTPUT, xlim=(-0.4, 69.2), ylim=(yi - c - 0.4, y_b + h_b + 0.4))


if __name__ == "__main__":
    main()
