"""生成 11.7 节的图：字符级自动机怎样变成词元级索引。

正文位置：11_serving/11.7_constrained_decoding.md
输出：11_serving/_images/ch11_7_token_index.png

上半幅是正则 \\{"age": (0|[1-9][0-9]*)\\} 的字符级 DFA（12 个状态），上方的弧线是
教学词表里的多字符词元：一个词元一次跨过几个字符状态。下半幅是预计算出的词元级
索引 [12, 16]：每个状态一行、每个词元一列，格内写的是接受该词元后到达的状态，灰格
是不合法的词元。索引由脚本现场算出，与正文表 11-17、表 11-18 的数据一致。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from _diagram import (ACCENT, DATA_EDGE, DATA_FACE, FS_NAME, FS_SMALL, FS_TEXT, INK, MASK_EDGE,
                      MASK_FACE, MUTED, arrow, finish, label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("11_serving", "ch11_7_token_index.png")

# ---------- 字符级 DFA ----------
DFA: dict[tuple[int, str], int] = {}
for i, c in enumerate('{"age": '):
    DFA[(i, c)] = i + 1
DFA[(8, "0")] = 9
for c in "123456789":
    DFA[(8, c)] = 10
for c in "0123456789":
    DFA[(10, c)] = 10
DFA[(9, "}")] = 11
DFA[(10, "}")] = 11
N_STATES, ACCEPT = 12, {11}

VOCAB = ["EOS", "{", '"', '{"', "a", "ge", "age", '":', ":", " ",
         "0", "1", "12", "01", "}", "2}"]


def walk(state, text):
    for c in text:
        state = DFA.get((state, c))
        if state is None:
            return None
    return state


def build_index():
    index = []
    for q in range(N_STATES):
        row = []
        for tid, tok in enumerate(VOCAB):
            if tid == 0:
                row.append(q if q in ACCEPT else None)
            else:
                row.append(walk(q, tok))
        index.append(row)
    return index


def show(tok):
    return tok.replace(" ", "空格")


# ---------- 上半幅 ----------
R = 1.75
DFA_Y = 34.6
POS = {i: (2.4 + 5.55 * i, DFA_Y) for i in range(9)}
POS[9] = (52.4, DFA_Y + 3.4)
POS[10] = (52.4, DFA_Y - 3.4)
POS[11] = (58.6, DFA_Y)


def node(ax, q):
    x, y = POS[q]
    ghost = q == 4                                  # 没有任何词元停在 q4
    ax.add_patch(Circle((x, y), R, facecolor="white" if ghost else DATA_FACE,
                        edgecolor=MASK_EDGE if ghost else DATA_EDGE, linewidth=1.6,
                        linestyle=(0, (3, 2)) if ghost else "-", zorder=3))
    if q in ACCEPT:
        ax.add_patch(Circle((x, y), R - 0.3, facecolor="none", edgecolor=DATA_EDGE,
                            linewidth=1.2, zorder=4))
    label(ax, x, y, f"q{q}", fontsize=FS_SMALL, color=MUTED if ghost else INK)


def edge(ax, a, b, text, *, dy=-1.5, dx=0.0):
    (x0, y0), (x1, y1) = POS[a], POS[b]
    d = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    ux, uy = (x1 - x0) / d, (y1 - y0) / d
    arrow(ax, (x0 + ux * R, y0 + uy * R), (x1 - ux * R, y1 - uy * R), lw=1.3)
    label(ax, (x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, text, fontsize=FS_TEXT)


def token_arc(ax, a, b, text, *, height):
    (x0, y0), (x1, _) = POS[a], POS[b]
    ax.annotate("", xy=(x1 - 0.4, y0 + R + 0.1), xytext=(x0 + 0.4, y0 + R + 0.1), zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.6, shrinkA=0, shrinkB=0,
                                connectionstyle="arc3,rad=-0.35"))
    ax.text((x0 + x1) / 2, y0 + height, text, ha="center", va="center", fontsize=FS_TEXT,
            color=ACCENT, zorder=6,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=ACCENT, lw=1.0))


def top_panel(ax):
    label(ax, 0.0, DFA_Y + 9.6, "字符级自动机：黑色箭头每次走一个字符", fontsize=FS_NAME,
          bold=True, ha="left")
    label(ax, 0.0, DFA_Y + 7.2, "紫色弧线：一个词元一次跨过多个字符", fontsize=FS_SMALL,
          color=ACCENT, ha="left")
    for q in range(N_STATES):
        node(ax, q)
    for i, c in enumerate(['{', '"', 'a', 'g', 'e', '"', ':', '空格']):
        edge(ax, i, i + 1, c, **({"dy": -2.3} if c == "空格" else {}))     # 字宽，往下让开圆圈
    edge(ax, 8, 9, "0", dy=1.3, dx=-0.7)
    edge(ax, 8, 10, "1-9", dy=-1.4, dx=-1.0)
    edge(ax, 9, 11, "}", dy=1.3, dx=0.7)
    edge(ax, 10, 11, "}", dy=-1.3, dx=0.7)
    x, y = POS[10]                                  # q10 的自环
    ax.annotate("", xy=(x + 0.8, y - R + 0.15), xytext=(x - 0.8, y - R + 0.15), zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3, shrinkA=0, shrinkB=0,
                                connectionstyle="arc3,rad=1.6"))
    label(ax, x + 2.8, y - R - 1.1, "0-9", fontsize=FS_TEXT)

    token_arc(ax, 0, 2, '{"', height=4.2)
    token_arc(ax, 2, 5, "age", height=5.0)
    token_arc(ax, 5, 7, '":', height=4.2)
    label(ax, POS[4][0], DFA_Y - 3.2, "没有词元停在 q4", fontsize=FS_SMALL, color=MUTED)
    label(ax, POS[11][0], DFA_Y + 3.0, "接受", fontsize=FS_SMALL, color=MUTED)


# ---------- 下半幅 ----------
CW, CH = 3.4, 1.8
X0, TOP = 6.0, 21.6


def bottom_panel(ax, index):
    label(ax, 0.0, TOP + 6.2, "词元级索引 [12, 16]：格内是接受该词元后到达的状态",
          fontsize=FS_NAME, bold=True, ha="left")
    label(ax, X0 - 0.6, TOP + 3.0, "ID", fontsize=FS_SMALL, color=MUTED, ha="right")
    label(ax, X0 - 0.6, TOP + 1.1, "词元", fontsize=FS_SMALL, color=MUTED, ha="right")
    for j, tok in enumerate(VOCAB):
        cx = X0 + (j + 0.5) * CW
        label(ax, cx, TOP + 3.0, str(j), fontsize=FS_SMALL, color=MUTED)
        label(ax, cx, TOP + 1.1, show(tok), fontsize=FS_TEXT, bold=True)
    for q, row in enumerate(index):
        y = TOP - (q + 1) * CH
        current = q == 8
        label(ax, X0 - 0.6, y + CH / 2, f"q{q}", fontsize=FS_TEXT if current else FS_SMALL,
              ha="right", color=ACCENT if current else INK, bold=current)
        for j, dst in enumerate(row):
            x = X0 + j * CW
            ok = dst is not None
            ax.add_patch(Rectangle((x, y), CW, CH, facecolor=DATA_FACE if ok else MASK_FACE,
                                   edgecolor=DATA_EDGE if ok else "white", linewidth=0.9,
                                   zorder=3 if ok else 2))
            if ok:
                label(ax, x + CW / 2, y + CH / 2, "结束" if j == 0 else f"q{dst}",
                      fontsize=FS_SMALL)
    # 高亮 q8 这一行
    y8 = TOP - 9 * CH
    ax.add_patch(Rectangle((X0 - 0.1, y8 - 0.05), 16 * CW + 0.2, CH + 0.1, fill=False,
                           edgecolor=ACCENT, linewidth=2.6, zorder=7))
    ax.text(X0 + 5 * CW, y8 + CH / 2, "当前状态 q8：这一行就是掩码", fontsize=FS_SMALL,
            color=ACCENT, ha="center", va="center", zorder=8,
            bbox=dict(boxstyle="square,pad=0.1", facecolor=MASK_FACE, edgecolor="none"))


def main():
    use_cjk_font()
    index = build_index()
    fig, ax = plt.subplots(figsize=(11.4, 8.6))
    top_panel(ax)
    bottom_panel(ax, index)
    finish(fig, ax, OUTPUT, xlim=(-0.2, 60.8), ylim=(-0.3, DFA_Y + 11.0))


if __name__ == "__main__":
    main()
