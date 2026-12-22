"""生成图 3-6：归一化放在哪里——Post-Norm、Pre-Norm 与前后双归一化。

正文位置：03_components/3.6_layer_norm.md
输出：03_components/_images/ch03_norm_placement.png

三块并排，每块画一个子层，数据自下而上；紫色粗线是恒等路径（残差）。Post-Norm 的
恒等路径随后穿过归一化，另两种不穿过。
"""

from __future__ import annotations

from _canvas import NAME, SMALL, TEXT, TITLE, arrow, canvas, card, line, plus, save, text
from _diagram import ACCENT, DATA_EDGE, MUTED
from _style import image_path, use_cjk_font

OUTPUT = image_path("03_components", "ch03_norm_placement.png")

W, H, GAP = 118, 34, 20
BOTTOM, TOP = 356, 122            # 输入线的起点与输出线的终点
NORM, SUB = ("归一化", "neutral"), ("子层", "weight")


def panel(ax, cx, title, users, blocks, out):
    """blocks 自下而上列出主干上的元件，None 表示残差相加处。"""
    text(ax, cx, 62, title, NAME, bold=True)
    text(ax, cx, 84, users, SMALL, MUTED)
    text(ax, cx, BOTTOM + 14, "输入 x", TEXT)

    fork, side = BOTTOM - 14, cx - 78
    y, passed, prev = BOTTOM - 28, False, BOTTOM
    ax.plot(cx, fork, "o", color=ACCENT, markersize=5, zorder=5)
    for block in blocks:
        purple = passed               # 相加之后主干上带着恒等项
        if block is None:
            centre = y - 9
            arrow(ax, (cx, prev), (cx, centre + 9), color=DATA_EDGE, lw=1.6)
            plus(ax, cx, centre)
            arrow(ax, (cx, fork), (side, fork), (side, centre), (cx - 9, centre),
                  color=ACCENT, lw=2.4)
            text(ax, side - 6, (fork + centre) / 2, "恒等\n路径", SMALL, ACCENT, ha="right")
            prev, passed = centre - 9, True
        else:
            name, kind = block
            arrow(ax, (cx, prev), (cx, y), color=ACCENT if purple else DATA_EDGE,
                  lw=2.4 if purple else 1.6)
            card(ax, cx - W / 2, y - H, W, H, name, kind, TEXT,
                 edge=ACCENT if purple else None, lw=2.4 if purple else 1.4)
            prev = y - H
        y = prev - GAP
    arrow(ax, (cx, prev), (cx, TOP), color=ACCENT, lw=2.4)
    text(ax, cx, TOP - 12, out, SMALL, ACCENT)


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(388)
    text(ax, 360, 24, "归一化落在恒等路径上，还是只落在分支上", TITLE, bold=True)
    panel(ax, 130, "Post-Norm", "原始 Transformer、BERT", (SUB, None, NORM),
          "恒等路径也要过归一化")
    panel(ax, 370, "Pre-Norm", "GPT-2 起、Llama", (NORM, SUB, None),
          "恒等路径一路只有加法")
    panel(ax, 610, "前后双归一化", "Gemma 2；OLMo 2 只留后一次", (NORM, SUB, NORM, None),
          "相加前先限住分支幅度")
    for x in (236, 476):
        line(ax, (x, 56), (x, 374), color="#dcdbd6")
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
