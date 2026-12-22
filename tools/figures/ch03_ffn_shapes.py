"""生成图 3-2：两矩阵 FFN 与三矩阵 SwiGLU 的形状对照。

正文位置：03_components/3.4_feedforward.md
输出：03_components/_images/ch03_ffn_shapes.png

左：GPT-3 Small 的两矩阵 FFN（d_ff = 4d）。右：Llama 3 8B 的三矩阵 SwiGLU
（gate 与 up 并行投影，逐元素相乘后过 down）。每个方框旁标形状，最下一行标参数量。
"""

from __future__ import annotations

from _canvas import NAME, SMALL, TEXT, TITLE, arrow, canvas, card, plus, save, text
from _diagram import ACCENT, MUTED
from _style import image_path, use_cjk_font

OUTPUT = image_path("03_components", "ch03_ffn_shapes.png")

H = 34
X_Y, UP_Y, ACT_Y, DOWN_Y, OUT_Y = 84, 146, 214, 314, 376    # 各行的上沿


def shape(ax, x, y, s, ha="left"):
    text(ax, x, y + H / 2, s, SMALL, MUTED, ha=ha)


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(462)
    text(ax, 360, 24, "两种 FFN 都先升维再降维，SwiGLU 多一个门控矩阵", TITLE, bold=True)

    # 左：两矩阵 FFN。
    cx, w = 140, 124
    text(ax, cx, 62, "两矩阵 FFN（GPT-3 Small）", NAME, bold=True)
    rows = ((X_Y, "x", "data", "[T, 768]"), (UP_Y, "$W_1$ 升维", "weight", "[768, 3072]"),
            (ACT_Y, "GELU 逐元素", "neutral", "[T, 3072]"),
            (DOWN_Y, "$W_2$ 降维", "weight", "[3072, 768]"), (OUT_Y, "输出", "data", "[T, 768]"))
    for (y, s, kind, dims), nxt in zip(rows, rows[1:] + (None,)):
        card(ax, cx - w / 2, y, w, H, s, kind)
        shape(ax, cx + w / 2 + 10, y, dims)
        if nxt:
            arrow(ax, (cx, y + H), (cx, nxt[0]))
    text(ax, cx, 436, "参数 $2d\\,d_{ff}=8d^2$", TEXT, ACCENT)

    # 右：三矩阵 SwiGLU。
    gate, up, cx = 410, 558, 484
    text(ax, cx, 62, "三矩阵 SwiGLU（Llama 3 8B）", NAME, bold=True)
    card(ax, cx - w / 2, X_Y, w, H, "x", "data")
    shape(ax, cx + w / 2 + 10, X_Y, "[T, 4096]")
    for x, name in ((gate, "$W_{gate}$ 升维"), (up, "$W_{up}$ 升维")):
        card(ax, x - w / 2, UP_Y, w, H, name, "weight")
        arrow(ax, (cx, X_Y + H), (cx, X_Y + H + 14), (x, X_Y + H + 14), (x, UP_Y))
    shape(ax, up + w / 2 + 10, UP_Y, "两个都是\n[4096, 14336]")
    card(ax, gate - w / 2, ACT_Y, w, H, "SiLU 逐元素", "neutral")
    arrow(ax, (gate, UP_Y + H), (gate, ACT_Y))
    mul = 278
    plus(ax, cx, mul, symbol="×")
    arrow(ax, (gate, ACT_Y + H), (gate, mul), (cx - 9, mul))
    arrow(ax, (up, UP_Y + H), (up, mul), (cx + 9, mul))
    text(ax, up + 10, mul, "逐元素相乘\n[T, 14336]", SMALL, MUTED, ha="left")
    card(ax, cx - w / 2, DOWN_Y, w, H, "$W_{down}$ 降维", "weight")
    shape(ax, cx + w / 2 + 10, DOWN_Y, "[14336, 4096]")
    arrow(ax, (cx, mul + 9), (cx, DOWN_Y))
    card(ax, cx - w / 2, OUT_Y, w, H, "输出", "data")
    shape(ax, cx + w / 2 + 10, OUT_Y, "[T, 4096]")
    arrow(ax, (cx, DOWN_Y + H), (cx, OUT_Y))
    text(ax, cx, 436, "参数 $3d\\,d_{ff}=10.5d^2$", TEXT, ACCENT)
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
