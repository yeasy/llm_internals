"""生成 2.3 节插图：多头注意力在实现里是“一次大投影，两次变形”。

正文位置：02_attention/2.3_multi_head.md
输出：02_attention/_images/ch02_multihead_reshape.png

形状写法与 3.8.3 的清单一致，省略 batch 维。算例用 GPT-3 6.7B 的 n_h = 32、
d_h = 128、d_model = 4096；32 个头只画出头 1、头 2 与头 32。
"""

from __future__ import annotations

from _canvas import NAME, SMALL, TEXT, TITLE, arrow, canvas, card, dots, save, text
from _diagram import ACCENT, INK, MUTED
from _style import image_path, use_cjk_font

OUTPUT = image_path("02_attention", "ch02_multihead_reshape.png")

H = 44
SEG, SKIP = 74, 48        # 一个头的宽度、省略号所占的宽度


def band(ax, x, y, names):
    """按头切开的一条数据：头 1、头 2、……、头 32；返回右边界。"""
    for k, name in enumerate(names):
        left = x + k * SEG + (SKIP if k == 2 else 0)
        card(ax, left, y, SEG, H, name, "data", TEXT, radius=0, lw=1.2)
    card(ax, x + 2 * SEG, y, SKIP, H, kind="data", radius=0, lw=1.2, face="white")
    dots(ax, x + 2 * SEG + SKIP / 2, y + H / 2)
    return x + 3 * SEG + SKIP


def heading(ax, y, step, title):
    text(ax, 16, y, step, NAME, ACCENT, ha="left", bold=True)
    text(ax, 74, y, title, NAME, ha="left", bold=True)


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(500)
    text(ax, 360, 24, "多头是一次大投影加两次变形，不是 32 次小投影", TITLE, bold=True)

    # 第 1 步：一次大投影，列方向按头分段。
    heading(ax, 62, "第 1 步", "一次矩阵乘法得到全部头的 Q，K 与 V 同理")
    y = 82
    card(ax, 16, y, 92, H, "$X$\n[T, 4096]", "data", TEXT)
    text(ax, 124, y + H / 2, "×", 17)
    card(ax, 140, y, 134, H, "$W_Q$\n[4096, 32×128]", "weight", TEXT)
    text(ax, 292, y + H / 2, "=", 17)
    left = 310
    right = band(ax, left, y, ("头 1", "头 2", "头 32"))
    text(ax, right + 10, y + H / 2, "$Q$\n[T, 32×128]", TEXT, ha="left")

    centre = (left + right) / 2
    arrow(ax, (centre, y + H + 4), (centre, y + H + 36), color=ACCENT, lw=1.8)
    text(ax, centre - 12, y + H + 20, "view 成 [T, 32, 128]，再 transpose 成 [32, T, 128]", SMALL,
         ACCENT, ha="right")

    # 第 2 步：各头独立计算。
    heading(ax, 184, "第 2 步", "每个头各自做一遍注意力，互不相干")
    y = 204
    for x, h in ((16, "1"), (236, "2"), (496, "{32}")):
        card(ax, x, y, 84, H, f"$Q_{h},K_{h},V_{h}$\n[T, 128]", "data", SMALL)
        card(ax, x + 100, y, 42, H, f"$A_{h}$\n[T, T]", "data", SMALL)
        card(ax, x + 158, y, 50, H, f"$C_{h}$\n[T, 128]", "data", SMALL)
        arrow(ax, (x + 84, y + H / 2), (x + 100, y + H / 2), head=8)
        arrow(ax, (x + 142, y + H / 2), (x + 158, y + H / 2), head=8)
    dots(ax, 470, y + H / 2)
    text(ax, 16, y + H + 18, "分数矩阵 $A$ 有 32 张，显存随头数增长；打分与读取的计算量与头数无关", SMALL,
         MUTED, ha="left")

    # 第 3 步：拼回一条，再混合。
    left = 16
    centre = 151
    arrow(ax, (centre, y + H + 34), (centre, y + H + 66), color=ACCENT, lw=1.8)
    text(ax, centre + 12, y + H + 50, "transpose 回 [T, 32, 128]，再 reshape 成 [T, 32×128]", SMALL,
         ACCENT, ha="left")
    heading(ax, 334, "第 3 步", "拼成一条，再由 $W_O$ 混合各头")
    y = 354
    right = band(ax, left, y, ("$C_1$", "$C_2$", "$C_{32}$"))
    text(ax, (left + right) / 2, y + H + 14, "Concat [T, 32×128]", SMALL, INK)
    text(ax, right + 18, y + H / 2, "×", 17)
    card(ax, right + 36, y, 134, H, "$W_O$\n[32×128, 4096]", "weight", TEXT)
    text(ax, right + 188, y + H / 2, "=", 17)
    card(ax, right + 206, y, 108, H, "注意力输出\n[T, 4096]", "data", TEXT)
    text(ax, 16, 446, "没有 $W_O$，头 h 只能写进输出向量的第 h 段；", SMALL, MUTED, ha="left")
    text(ax, 16, 466, "$W_O$ 的第 h 段行决定头 h 写到哪里。", SMALL, MUTED, ha="left")
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
