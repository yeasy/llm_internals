"""生成 14.2 节的图：一次 MoE 前向的六步，以及每一步的张量形状。

正文位置：14_future_trends/14.2_moe.md
输出：14_future_trends/_images/ch14a_moe_forward.png

示意设定：批内 6 个词元、4 个路由专家、top-2，外加 1 个共享专家。每个词元选中的
两个专家是手工设定的，用来说明置换：dispatch 把同一专家的词元聚到一起，才能用一次
矩阵乘法算完；combine 再按原位置加权写回。形状一列按 DeepSeek-V3 的口径写：
d_model = 7168，专家中间层 2048（config.json 的 hidden_size 与 moe_intermediate_size）。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from _diagram import (ACCENT, DATA_EDGE, FS_NAME, FS_SMALL, FS_TEXT, INK, MUTED, arrow, box,
                      finish, label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("14_future_trends", "ch14a_moe_forward.png")

T = 6                                    # 词元数
CHOICE = [(0, 2), (2, 3), (0, 1), (2, 0), (1, 3), (2, 1)]   # 每个词元选中的两个专家
NE = 4
CW, CH = 2.6, 2.0                        # 词元格的宽高
X0 = 17.2                                # 右侧图形的左边界
YS = (33.0, 27.8, 22.6, 16.6, 11.2, 5.2)    # 六步图形的下边界


def step(ax, n, y, title, note):
    """左列：编号、步骤名、一两行说明。"""
    ax.add_patch(Circle((0.9, y + CH / 2 + 0.75), 0.9, facecolor=INK, edgecolor="none", zorder=5))
    ax.text(0.9, y + CH / 2 + 0.7, str(n), fontsize=FS_TEXT, color="white", fontweight="bold",
            ha="center", va="center", zorder=6)
    label(ax, 2.4, y + CH / 2 + 0.75, title, fontsize=FS_TEXT, bold=True, ha="left")
    label(ax, 2.4, y + CH / 2 - 0.25, note, fontsize=FS_SMALL, color=MUTED, ha="left", va="top")


def cells(ax, x, y, texts, kind):
    for i, text in enumerate(texts):
        box(ax, x + i * CW, y, CW, CH, text, kind, fontsize=FS_SMALL, rounded=False)


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(11.2, 7.1))
    y1, y2, y3, y4, y5, y6 = YS
    right = X0 + T * CW + 1.2            # 六个词元格右侧的说明

    step(ax, 1, y1, "输入", "6 个词元")
    cells(ax, X0, y1, [f"x{t + 1}" for t in range(T)], "data")
    label(ax, right, y1 + CH / 2, "X[6, 7168]", ha="left", fontsize=FS_TEXT)

    step(ax, 2, y2, "路由打分", "乘路由矩阵，\n逐格取 sigmoid")
    box(ax, X0, y2, T * CW, CH, "W_g[7168, 256]", "weight", fontsize=FS_SMALL)
    label(ax, right, y2 + CH / 2, "亲和度 s[6, 256]", ha="left", fontsize=FS_TEXT)

    step(ax, 3, y3, "选专家", "取 top-8，本图取 top-2；\n只在被选中的之间归一化")
    cells(ax, X0, y3, [f"{a}, {b}" for a, b in CHOICE], "new")
    label(ax, right, y3 + CH / 2, "选中的专家号[6, 2]：这一步不可导", ha="left", fontsize=FS_TEXT,
          color=ACCENT)
    xm = X0 + T * CW / 2
    for a, b in ((y1, y2), (y2, y3)):
        arrow(ax, (xm, a), (xm, b + CH), color=DATA_EDGE, lw=1.6)

    # 4 与 5：同一专家的词元聚成一组，下面正对着它的权重
    step(ax, 4, y4, "dispatch", "按专家号重排，同一\n专家的词元排成连续行")
    step(ax, 5, y5, "分组 GEMM", "每组一次矩阵乘法，\n行数与权重各不相同")
    x = X0
    for e in range(NE):
        rows = [t for t in range(T) if e in CHOICE[t]]
        cx = x + len(rows) * CW / 2
        label(ax, cx, y4 + CH + 0.8, f"专家 {e}：{len(rows)} 行", fontsize=FS_SMALL, color=MUTED)
        cells(ax, x, y4, [f"x{t + 1}" for t in rows], "data")
        arrow(ax, (cx, y4), (cx, y5 + CH + 0.5), color=DATA_EDGE, lw=1.6)
        box(ax, cx - 3.9, y5 - 0.5, 7.8, CH + 1.0, f"W_e{e}\n[7168, 2048]", "weight",
            fontsize=FS_SMALL)
        x += len(rows) * CW + 3.4

    step(ax, 6, y6, "combine", "按门控权重加权，写回\n原位置，再加共享专家")
    cells(ax, X0, y6, [f"y{t + 1}" for t in range(T)], "data")
    label(ax, right, y6 + CH / 2, "Y[6, 7168]", ha="left", fontsize=FS_TEXT)
    label(ax, right + 8.6, y6 + CH / 2, "+", fontsize=FS_NAME, color=MUTED)
    box(ax, right + 10.0, y6 - 0.1, 14.2, CH + 0.2, "共享专家：对每一行都算", "weight",
        fontsize=FS_SMALL)

    label(ax, 0, 1.4, "④ 与 ⑥ 是一对互逆的置换；专家并行下，两者各是一次 all-to-all。", ha="left",
          fontsize=FS_TEXT, color=ACCENT)
    finish(fig, ax, OUTPUT, xlim=(-0.3, 60.4), ylim=(0.4, y1 + CH + 0.8))


if __name__ == "__main__":
    main()
