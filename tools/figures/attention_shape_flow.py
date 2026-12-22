"""生成图 3-11 至图 3-15 与图 3-17：教学模型各步的矩阵形状。

正文位置：03_components/3.8_gpt_inference_flow.md
输出：03_components/_images/ 下的 attention_shape_flow、attention_scores_shape、
attention_weights_shape、attention_read_shape、attention_merge_shape 与
inference_lm_head_shape 六张图。

每个格子对应一个数；行数写在矩阵左侧，列数写在上方，紫色标出相乘时必须相等的维度。
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from _canvas import NAME, SMALL, TITLE, arrow, canvas, card, line, save, text
from _diagram import ACCENT, DATA_EDGE, INK, MASK_FACE, MUTED
from _style import image_path, use_cjk_font

OUTPUT = image_path("03_components", "attention_shape_flow.png")

CELL, TOP = 25, 104
DIM = 15                    # 行数、列数的字号


def matrix(ax, x, rows, cols, name, kind="data", *, row_match=False, col_match=False,
           lower_tri=False, cell_w=CELL):
    """画一个矩阵，左上角在 (x, TOP)；返回右边界。"""
    for i in range(rows):
        for j in range(cols):
            card(ax, x + j * cell_w, TOP + i * CELL, cell_w, CELL, kind=kind, radius=0, lw=0.7,
                 face=MASK_FACE if lower_tri and j > i else None)
    w, h = cols * cell_w, rows * CELL
    card(ax, x, TOP, w, h, kind=kind, radius=0, lw=1.6, zorder=4, face="none")
    text(ax, x + w / 2, TOP - 38, name, NAME, bold=True)
    text(ax, x + w / 2, TOP - 15, str(cols), DIM, ACCENT if col_match else INK, bold=col_match)
    text(ax, x - 9, TOP + h / 2, str(rows), DIM, ACCENT if row_match else INK, ha="right",
         bold=row_match)
    return x + w


def product(filename, title, left, right, result, *, weight=False, lower_tri=False, extra=None,
            note="", cell_w=CELL):
    """一次矩阵相乘：left × right = result，尺寸取教学模型的实际值。"""
    (lr, lc, lname), (rr, rc, rname), (ar, ac, aname) = left, right, result
    depth = max(lr, rr, ar) * CELL
    fig, ax = canvas(TOP + depth + (24 if not (note or extra) else 48))
    text(ax, 360, 24, title, TITLE, bold=True)
    gap = 92
    x = (720 - (lc + rc + ac) * cell_w - 2 * gap) / 2 + 6
    mid = TOP + depth / 2
    x_left = x
    x = matrix(ax, x, lr, lc, lname, col_match=True, lower_tri=lower_tri, cell_w=cell_w)
    text(ax, x + 36, mid, "×", 20)
    x = matrix(ax, x + gap, rr, rc, rname, "weight" if weight else "data", row_match=True,
               cell_w=cell_w)
    text(ax, x + 36, mid, "=", 20)
    x = matrix(ax, x + gap, ar, ac, aname, cell_w=cell_w)
    if extra:
        extra(ax, x_left, x - ac * cell_w)
    if note:
        text(ax, 360, TOP + depth + 26, note, SMALL, MUTED)
    save(fig, image_path("03_components", filename))
    plt.close(fig)


def head_blocks(ax, x, _):
    """拼接后的 C：前两列来自头 1，后两列来自头 2。"""
    line(ax, (x + 2 * CELL, TOP), (x + 2 * CELL, TOP + 6 * CELL), color=DATA_EDGE, lw=2.4, zorder=5)
    for k in (0, 1):
        text(ax, x + (2 * k + 1) * CELL, TOP + 6 * CELL + 15, f"头 {k + 1}", SMALL, MUTED)


def candidates(ax, _, x):
    """五个分数各对应词表里的一个候选词元。"""
    for j, name in enumerate(("5", "“。”", "EOS", "6", "其他")):
        text(ax, x + (j + 0.5) * 32, TOP + CELL + 14, name, SMALL, MUTED)


def weights_panel():
    """掩码与 Softmax 不改变形状，只把未来位置清零。"""
    fig, ax = canvas(TOP + 6 * CELL + 24)
    text(ax, 360, 24, "灰格是未来位置，权重为 0；其余格每行之和为 1", TITLE, bold=True)
    x = matrix(ax, 130, 6, 6, "缩放后的分数")
    mid = TOP + 3 * CELL
    arrow(ax, (x + 14, mid), (x + 130, mid), color=INK, lw=1.8)
    text(ax, x + 72, mid - 26, "加因果掩码\n逐行 Softmax")
    matrix(ax, x + 160, 6, 6, "注意力权重 A", lower_tri=True)
    save(fig, image_path("03_components", "attention_weights_shape.png"))
    plt.close(fig)


def main() -> None:
    use_cjk_font()
    product("attention_shape_flow.png", "每行一个位置：4 维输入投影成 2 维 Query",
            (6, 4, "输入 X"), (4, 2, "投影权重 $W_Q$"), (6, 2, "Query Q"), weight=True)
    product("attention_scores_shape.png", "第 i 行第 j 列：位置 i 的 Query 与位置 j 的 Key 的点积",
            (6, 2, "Query Q"), (2, 6, "Key 的转置 $K^T$"), (6, 6, "点积分数"),
            note="随后每格除以 $\\sqrt{2}$，形状仍为 [6, 6]")
    weights_panel()
    product("attention_read_shape.png", "A 的一行给出 6 个权重，对 V 的 6 行加权求和",
            (6, 6, "注意力权重 A"), (6, 2, "Value V"), (6, 2, "上下文 C"), lower_tri=True)
    product("attention_merge_shape.png", "两个头的 [6, 2] 沿列拼成 [6, 4]，再由输出投影混合",
            (6, 4, "拼接后的 C"), (4, 4, "输出投影 $W_O$"), (6, 4, "注意力输出"), weight=True,
            extra=head_blocks)
    product("inference_lm_head_shape.png", "最后一行与词表投影的每一列做点积，每个候选得一个分数",
            (1, 4, "末层最后一行"), (4, 5, "词表投影 $W_{vocab}$"), (1, 5, "词表分数 logits"),
            weight=True, extra=candidates, cell_w=32, note="选最大分数对应的词元")


if __name__ == "__main__":
    main()
