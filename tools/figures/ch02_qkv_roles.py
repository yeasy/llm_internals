"""生成 2.1 节插图：三路投影各自流向哪里。

正文位置：02_attention/2.1_qkv_intuition.md
输出：02_attention/_images/ch02_qkv_roles.png

图只画两个位置：正在提问的位置 i，和被读取的位置 j。要读出的一条是
K 只进打分、V 只进输出，两条路径在 Softmax 之后才汇合。
"""

from __future__ import annotations

from _canvas import NAME, SMALL, TEXT, TITLE, arrow, canvas, card, save, text
from _diagram import ACCENT, INK, MUTED
from _style import image_path, use_cjk_font

OUTPUT = image_path("02_attention", "ch02_qkv_roles.png")

H = 42
Q_Y, K_Y, V_Y = 92, 172, 276        # 三路投影的上沿


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(340)
    text(ax, 360, 24, "键只参与打分，值只进入输出", TITLE, bold=True)

    card(ax, 14, Q_Y, 86, H, "位置 $i$：$x_i$", "data", TEXT)
    card(ax, 14, (K_Y + V_Y) / 2, 86, H, "位置 $j$：$x_j$", "data", TEXT)
    text(ax, 57, Q_Y - 14, "提问的一方", SMALL, MUTED)
    text(ax, 57, (K_Y + V_Y) / 2 - 14, "被读的一方", SMALL, MUTED, bbox=dict(
        facecolor="white", edgecolor="none", pad=1))

    rows = [(Q_Y, "Q", "$q_i$", "找什么"), (K_Y, "K", "$k_j$", "怎样被找到"),
            (V_Y, "V", "$v_j$", "被读走什么")]
    for y, letter, name, role in rows:
        card(ax, 158, y, 62, H, f"$W_{letter}$", "weight", 15)
        card(ax, 262, y, 54, H, name, "data", 15)
        arrow(ax, (220, y + H / 2), (262, y + H / 2))
        text(ax, 237, y - 12, role, SMALL, MUTED)

    arrow(ax, (100, Q_Y + H / 2), (158, Q_Y + H / 2))
    mid = (K_Y + V_Y) / 2 + H / 2
    for y in (K_Y, V_Y):
        arrow(ax, (100, mid), (126, mid), (126, y + H / 2), (158, y + H / 2))

    # 打分：q 与 k 在这里相遇，k 到此为止。
    score_y = (Q_Y + K_Y) / 2
    card(ax, 372, score_y, 92, H, "点积\n除以 $\\sqrt{d_k}$", "plain", TEXT)
    card(ax, 500, score_y, 86, H, "Softmax\n沿 $j$ 归一", "plain", TEXT)
    card(ax, 622, score_y, 84, H, "权重 $a_{ij}$", "data", TEXT)
    for y, into in ((Q_Y, 13), (K_Y, H - 13)):
        arrow(ax, (316, y + H / 2), (344, y + H / 2), (344, score_y + into),
              (372, score_y + into))
    arrow(ax, (464, score_y + H / 2), (500, score_y + H / 2))
    arrow(ax, (586, score_y + H / 2), (622, score_y + H / 2))
    text(ax, 418, 196, "$k_j$ 到此为止", SMALL, INK)

    # 输出：v 不经过打分，按权重相加。
    card(ax, 622, V_Y, 84, H, "输出 $o_i$", "data", TEXT)
    arrow(ax, (316, V_Y + H / 2), (622, V_Y + H / 2))
    arrow(ax, (664, score_y + H), (664, V_Y), color=ACCENT, lw=2.2)
    text(ax, 656, 225, "按权重\n相加", SMALL, ACCENT, ha="right")
    text(ax, 469, V_Y + 8, "$v_j$ 直接进入输出，不参与打分", SMALL, INK)
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
