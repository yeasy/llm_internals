"""生成 1.3 节插图：Bahdanau 注意力里，解码一步的五个动作与它们的先后顺序。

正文位置：01_introduction/1.3_attention_birth.md
输出：01_introduction/_images/ch01_bahdanau_step.png

关键是时序：打分用的是**上一步**的解码状态 s_{t-1}，算出 c_t 之后才更新出 s_t。
柱状的注意力权重由本脚本里的五个分数经 Softmax 算出，运行时会打印。
"""

from __future__ import annotations

import math

from matplotlib.patches import Circle, Rectangle

from _canvas import SMALL, TEXT, TITLE, arrow, canvas, card, line, save, text
from _diagram import (ACCENT, DATA_EDGE, DATA_FACE, INK, MUTED, NEW_EDGE, WEIGHT_EDGE)
from _style import image_path, use_cjk_font

OUTPUT = image_path("01_introduction", "ch01_bahdanau_step.png")

SCORES = [0.4, 2.4, 1.1, 0.2, 0.3]
EXPS = [math.exp(v) for v in SCORES]
Z = sum(EXPS)
ALPHA = [v / Z for v in EXPS]

HX, HW, HGAP = 30, 66, 12        # 编码器状态的起点、宽与间隔
BUS_Y = 122                      # 五个 h_j 汇成的一条线
MID_X, MID_W = 164, 254          # 中间一列方框


def step(ax, x, y, n):
    ax.add_patch(Circle((x, y), 10, facecolor=ACCENT, edgecolor="white", linewidth=1.2,
                        zorder=8))
    text(ax, x, y, str(n), SMALL, "white", bold=True, zorder=9)


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(462)
    text(ax, 360, 24, "先用 $s_{t-1}$ 打分，算出 $c_t$ 之后才得到 $s_t$", TITLE, bold=True)

    # 编码器状态：双向 RNN 的前后向拼接，整句只算一次。
    for j in range(5):
        x = HX + j * (HW + HGAP)
        card(ax, x, 62, HW, 38, f"$h_{j + 1}$", "data", 15)
        line(ax, (x + HW / 2, 100), (x + HW / 2, BUS_Y), color=DATA_EDGE, lw=1.4)
    text(ax, 436, 81, "编码器状态 $h_j$，双向拼接，形状 $[2d_{hid}]$\n整句只算一次，此后不变",
         SMALL, MUTED, ha="left")
    line(ax, (HX + HW / 2, BUS_Y), (706, BUS_Y), color=DATA_EDGE, lw=1.4)

    # ① 用 s_{t-1} 与每个 h_j 打分。
    card(ax, 30, 160, 84, 46, "$s_{t-1}$", "data", 15)
    card(ax, MID_X, 150, MID_W, 66,
         "对齐网络\n$e_{tj}=v_a^{\\top}\\,\\tanh(W_a s_{t-1}+U_a h_j)$", "weight", TEXT, spacing=1.6)
    arrow(ax, (114, 183), (MID_X, 183), color=DATA_EDGE, lw=1.8)
    arrow(ax, (291, BUS_Y), (291, 150), color=DATA_EDGE, lw=1.8)
    step(ax, 139, 166, 1)
    text(ax, 291, 231, "$U_a h_j$ 与 $t$ 无关，可以预先算好", SMALL, WEIGHT_EDGE)

    # ② Softmax 得到本步的权重。
    arrow(ax, (418, 183), (486, 183), color=INK, lw=1.8)
    step(ax, 452, 166, 2)
    text(ax, 452, 199, "Softmax", SMALL)
    base, height, bw = 214, 84, 30
    text(ax, 588, 135, "权重 $\\alpha_{tj}$，和为 1", SMALL, DATA_EDGE)
    for j, a in enumerate(ALPHA):
        x = 502 + j * 36
        ax.add_patch(Rectangle((x, base - a * height), bw, a * height, facecolor=DATA_FACE,
                               edgecolor=DATA_EDGE, linewidth=1.2, zorder=3))
        text(ax, x + bw / 2, base - a * height - 9, f"{a:.2f}", SMALL, DATA_EDGE)
        text(ax, x + bw / 2, base + 10, f"$h_{j + 1}$", SMALL, MUTED)
    line(ax, (496, base), (682, base), color=MUTED)

    # ③ 按权重取走 h_j，得到 c_t：同时读权重与 h_j。
    card(ax, 494, 274, 188, 52, "$c_t=\\sum_j \\alpha_{tj}\\,h_j$", "new", 15)
    arrow(ax, (588, 236), (588, 274), color=DATA_EDGE, lw=1.8)
    arrow(ax, (706, BUS_Y), (706, 300), (682, 300), color=DATA_EDGE, lw=1.4)
    step(ax, 570, 255, 3)
    text(ax, 588, 341, "本步专属的上下文向量", SMALL, NEW_EDGE)

    # ④ 更新解码状态。
    card(ax, MID_X, 274, MID_W, 52, "$s_t=f(s_{t-1},\\,y_{t-1},\\,c_t)$", "new", 15)
    arrow(ax, (494, 300), (418, 300), color=NEW_EDGE, lw=1.8)
    step(ax, 456, 283, 4)
    arrow(ax, (72, 206), (72, 300), (MID_X, 300), color=DATA_EDGE, lw=1.4)
    text(ax, 82, 252, "上一步的\n解码状态", SMALL, MUTED, ha="left")

    # ⑤ 预测输出词。
    card(ax, MID_X, 366, MID_W, 46, "$p(y_t\\mid s_t,\\,y_{t-1},\\,c_t)$", "new", 15)
    arrow(ax, (291, 326), (291, 366), color=NEW_EDGE, lw=1.8)
    step(ax, 309, 346, 5)
    card(ax, 494, 366, 74, 46, "$y_t$", "new", 15)
    arrow(ax, (418, 389), (494, 389), color=NEW_EDGE, lw=1.8)

    text(ax, 360, 440, "下一步重来一遍：$h_j$ 不变，分数换成 $e_{t+1,j}=a(s_t,\\,h_j)$，得到新的 $c_{t+1}$",
         SMALL, MUTED)
    save(fig, OUTPUT)
    print("分数:", SCORES)
    print("指数:", [round(v, 3) for v in EXPS], "行和:", round(Z, 3))
    print("权重:", [round(a, 3) for a in ALPHA])


if __name__ == "__main__":
    main()
