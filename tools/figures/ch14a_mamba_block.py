"""生成 14.3 节的图：Mamba 块的形状流，以及选择性为什么逼出并行扫描。

正文位置：14_future_trends/14.3_ssm_hybrid.md
输出：14_future_trends/_images/ch14a_mamba_block.png

上半幅按 Mamba 论文 3.4 节的块结构画形状，取值 d_model = 4096、E = 2（论文固定）、
N = d_state = 16（论文 4.5 节的基准取值），故 d_inner = 8192，状态 [8192, 16]。
下半幅画 8 个时间步的关联扫描：结合律算子 (a1,b1)∘(a2,b2) = (a1a2, a2b1+b2)
把串行深度 8 降到树形深度 3（上行）加 3（下行）。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from _diagram import (ACCENT, DATA_EDGE, FS_SMALL, FS_TITLE, INK, MUTED,
                      NEW_EDGE, arrow, box, finish, label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("14_future_trends", "ch14a_mamba_block.png")

BH = 3.4                      # 上半幅方框高
YC, YM, YG = 33.0, 36.4, 29.6     # 中线、主支、门控支的中心高度
STEPS = 8                     # 下半幅的时间步数


def part(ax, x, w, yc, name, note, kind):
    box(ax, x, yc - BH / 2, w, BH, "", kind)
    label(ax, x + w / 2, yc + 0.75, name, fontsize=FS_SMALL, bold=True)
    label(ax, x + w / 2, yc - 0.8, note, fontsize=FS_SMALL)


def line(ax, *pts, head=True, color=MUTED):
    """折线，最后一段带箭头。"""
    for k, (p, q) in enumerate(zip(pts, pts[1:])):
        last = head and k == len(pts) - 2
        arrow(ax, p, q, color=color, lw=1.6, style="-|>" if last else "-")


def block(ax) -> None:
    label(ax, 0, 41.6, "Mamba 块：一支走 SSM，一支做门控，逐格相乘后收回", ha="left",
          fontsize=FS_TITLE, bold=True)
    label(ax, 0, 39.7, "d_model = 4096，E = 2，N = 16", ha="left", fontsize=FS_SMALL, color=MUTED)

    part(ax, 0.0, 5.8, YC, "输入 x", "[T, 4096]", "data")
    part(ax, 7.2, 8.0, YC, "in_proj", "[4096, 16384]", "weight")
    line(ax, (5.8, YC), (7.2, YC))
    # 一分为二，各 [T, 8192]
    line(ax, (15.2, YC), (16.2, YC), (16.2, YM), (17.4, YM))
    line(ax, (16.2, YC), (16.2, YG), (25.6, YG))
    part(ax, 17.4, 6.8, YM, "因果 conv1d", "d_conv = 4", "weight")
    part(ax, 25.6, 5.2, YM, "SiLU", "[T, 8192]", "neutral")
    part(ax, 32.2, 8.4, YM, "选择性 SSM", "状态 [8192, 16]", "new")
    line(ax, (24.2, YM), (25.6, YM))
    line(ax, (30.8, YM), (32.2, YM))
    part(ax, 25.6, 5.2, YG, "SiLU", "[T, 8192]", "neutral")
    label(ax, 20.9, YG + 0.9, "门控支", fontsize=FS_SMALL, color=MUTED)
    label(ax, 20.8, YM + 2.6, "主支", fontsize=FS_SMALL, color=MUTED)

    # 两支在 ⊙ 处汇合
    xm = 42.8
    line(ax, (40.6, YM), (xm, YM), (xm, YC + 1.0))
    line(ax, (30.8, YG), (xm, YG), (xm, YC - 1.0))
    ax.add_patch(Circle((xm, YC), 1.0, facecolor="white", edgecolor=INK, lw=1.5, zorder=3))
    ax.add_patch(Circle((xm, YC), 0.22, facecolor=INK, edgecolor="none", zorder=4))
    label(ax, xm - 1.6, YC, "逐格相乘", fontsize=FS_SMALL, color=MUTED, ha="right")
    line(ax, (xm + 1.0, YC), (45.4, YC))
    part(ax, 45.4, 7.2, YC, "out_proj", "[8192, 4096]", "weight")
    line(ax, (52.6, YC), (54.0, YC))
    part(ax, 54.0, 5.8, YC, "输出", "[T, 4096]", "data")
    label(ax, 0, 26.2, "解码时只保留两块状态：SSM 的 [8192, 16] 与卷积的 3 列 [3, 8192]，"
          "都与已生成多少词元无关。", ha="left", fontsize=FS_SMALL, color=ACCENT)


def scan(ax) -> float:
    ax.plot([0, 60], [24.5, 24.5], color="#d9d8d3", lw=1.0, zorder=0)
    label(ax, 0, 22.6, "选择性破坏了卷积形式，只能靠关联扫描把串行变并行", ha="left",
          fontsize=FS_TITLE, bold=True)
    x0, cw, pitch, ch, drop = 10.0, 5.6, 6.3, 1.8, 3.1
    y = 18.6
    label(ax, 0, y + ch / 2, "8 个时间步", ha="left", fontsize=FS_SMALL, color=MUTED)
    for i in range(STEPS):
        box(ax, x0 + i * pitch, y, cw, ch, f"t{i + 1}", "data", fontsize=FS_SMALL, rounded=False)
    span, level = 1, 1
    while span < STEPS:                     # 每层把相邻两段并成一段
        y -= drop
        for i in range(0, STEPS, 2 * span):
            left = x0 + i * pitch
            width = (2 * span - 1) * pitch + cw
            box(ax, left, y, width, ch, f"t{i + 1}…t{min(i + 2 * span, STEPS)}", "new",
                fontsize=FS_SMALL, rounded=False)
            for j in (i, i + span):         # 两个子段各自的中心
                cx = x0 + j * pitch + ((span - 1) * pitch + cw) / 2
                arrow(ax, (cx, y + drop), (cx, y + ch),
                      color=DATA_EDGE if span == 1 else NEW_EDGE, lw=1.4)
        label(ax, 0, y + ch / 2, f"第 {level} 层归并", ha="left", fontsize=FS_SMALL, color=MUTED)
        span *= 2
        level += 1
    label(ax, 0, y - 1.5,
          "每个青绿框做一次 $(a_1,b_1) \\circ (a_2,b_2) = (a_1 a_2,\\ a_2 b_1 + b_2)$："
          "8 步的串行链被压成 3 层。", ha="left", fontsize=FS_SMALL, color=ACCENT)
    label(ax, 0, y - 3.2, "n = 100 万时串行深度 100 万，树形深度只有 20 层（上行）加 20 层（下行）。",
          ha="left", fontsize=FS_SMALL, color=ACCENT)
    return y - 4.1


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(11.0, 7.6))
    block(ax)
    bottom = scan(ax)
    finish(fig, ax, OUTPUT, xlim=(-0.3, 60.3), ylim=(bottom, 42.8))


if __name__ == "__main__":
    main()
