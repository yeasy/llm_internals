"""生成图 3-4：残差流——各子层从同一条通路读、向同一条通路写。

正文位置：03_components/3.5_residual.md
输出：03_components/_images/ch03_residual_stream.png

横向一条粗带表示宽度固定为 d_model 的残差流；每个子层先从带上读一份并归一化，
再把自己的输出加回带上。右下角标出 h_out = h_0 + 各子层输出之和（共 2L 项）。
"""

from __future__ import annotations

from _canvas import NAME, SMALL, TEXT, TITLE, arrow, canvas, card, dots, plus, save, text
from _diagram import ACCENT, DATA_EDGE, INK, MUTED, NEW_EDGE
from _style import image_path, use_cjk_font

OUTPUT = image_path("03_components", "ch03_residual_stream.png")

SY, SH = 178, 40           # 残差流的上沿与高度
W, SUB_H, NORM_H, GAP = 118, 36, 28, 22
SUBS = ((84, "注意力", True), (216, "MLP", False), (348, "注意力", True), (480, "MLP", False))


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(384)
    text(ax, 360, 24, "每个子层从同一条通路读一次、写一次", TITLE, bold=True)
    mid = SY + SH / 2
    card(ax, 14, SY, 606, SH, kind="data", radius=0, zorder=1)
    text(ax, 40, mid, "$h_0$", 15)
    text(ax, 14, SY + SH + 18, "嵌入 + 位置", SMALL, MUTED, ha="left")

    for x, name, up in SUBS:
        read_x, write_x = x + 32, x + 96
        s = -1 if up else 1                      # 子层画在通路上方还是下方
        edge = SY if up else SY + SH
        norm_y = edge + s * GAP - (NORM_H if up else 0)
        sub_y = norm_y + s * GAP + (-SUB_H if up else NORM_H)
        near, far = (NORM_H, 0) if up else (0, NORM_H)
        sub_near = SUB_H if up else 0
        card(ax, x, norm_y, 64, NORM_H, "归一化", "neutral", SMALL)
        card(ax, x, sub_y, W, SUB_H, name, "weight", TEXT)
        arrow(ax, (read_x, edge), (read_x, norm_y + near), color=DATA_EDGE, lw=1.6)
        arrow(ax, (read_x, norm_y + far), (read_x, sub_y + sub_near), color=DATA_EDGE, lw=1.6)
        arrow(ax, (write_x, sub_y + sub_near), (write_x, mid + s * 9), color=NEW_EDGE, lw=1.8)
        plus(ax, write_x, mid)

    dots(ax, 604, mid, color=INK)
    arrow(ax, (620, mid), (644, mid), color=DATA_EDGE, lw=1.8)
    text(ax, 650, mid, "末端归一化\n→ LM head", SMALL, INK, ha="left")

    text(ax, 143, 58, "第 1 层", SMALL, MUTED)
    text(ax, 407, 58, "第 2 层", SMALL, MUTED)
    text(ax, 14, 356, "蓝色箭头：读，不改变通路", SMALL, DATA_EDGE, ha="left")
    text(ax, 196, 356, "青绿箭头：写，逐元素相加", SMALL, NEW_EDGE, ha="left")
    text(ax, 706, 350, "$h_{\\mathrm{out}} = h_0 + \\sum_{s=1}^{2L} F_s$", NAME, ACCENT, ha="right")
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
