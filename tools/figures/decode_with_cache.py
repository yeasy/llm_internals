"""生成图 3-18：一轮 Decode 怎样对着 KV 缓存只算一行。

正文位置：03_components/3.8_gpt_inference_flow.md
输出：03_components/_images/decode_with_cache.png

上半幅用教学模型头 1 在第 1 轮 Decode（位置 7，词元 5）的真实数值：新位置只产生一行
q、k、v；k、v 追加到缓存第 7 行，q 与缓存的 7 行 K 逐行打分，Softmax 后按权重混合
7 行 V，得到 context。数值与正文第 1 轮 Decode 的算式一致。
下半幅示意真实模型：新位置自左向右穿过 L 层，每层读写的是本层自己的缓存。
"""

from __future__ import annotations

import math

from _canvas import (NAME, SMALL, TEXT, TITLE, arrow, canvas, card, cells, dots, line, save, text)
from _diagram import ACCENT, DATA_EDGE, INK, MUTED, NEW_EDGE
from _style import image_path, use_cjk_font

OUTPUT = image_path("03_components", "decode_with_cache.png")

TOKENS = ["〈user〉", "2", "+", "3", "=", "〈assistant〉", "5"]
K = [[0, 0], [0, 1], [1, 0], [1, 1], [0, 1], [0, 1], [1, 0]]  # 头 1：K 与 V 相同
Q = [1, 0]
SCORES = [(Q[0] * k[0] + Q[1] * k[1]) / math.sqrt(2) for k in K]
EXPS = [math.exp(s) for s in SCORES]
WEIGHTS = [e / sum(EXPS) for e in EXPS]
CONTEXT = [sum(w * k[j] for w, k in zip(WEIGHTS, K)) for j in (0, 1)]

TOP, CH = 168, 26            # 表格的上沿与行高
NEW_ROW = {6: "new"}         # 第 7 行是本轮新追加的


def f3(v):
    return "0" if abs(v) < 5e-4 else f"{v:.3f}"


def top_panel(ax):
    text(ax, 360, 56, "教学模型的头 1，第 1 轮 Decode：位置 7 的词元为“5”", NAME, bold=True)

    # 新位置的一行，以及它投影出的 q、k、v。
    text(ax, 14, 92, "新位置这一行\n[1, 4]", SMALL, MUTED, ha="left")
    cells(ax, 100, 79, [[0, 1, 1, 0]], 30, 26, "new", TEXT)
    arrow(ax, (226, 92), (356, 92), color=INK)
    text(ax, 291, 80, "乘头 1 的权重 [4, 2]", SMALL, MUTED)
    text(ax, 364, 92, "q = k = v =", TEXT, ha="left")
    cells(ax, 440, 79, [Q], 34, 26, "new", TEXT)
    text(ax, 520, 92, "只算这一行 [1, 2]，\n前 6 个位置不再重算", SMALL, ACCENT, ha="left")

    mid = TOP + 3.5 * CH
    for x, name, dims in ((191, "缓存的 K", "[7, 2]"), (358, "分数", "7 个"),
                          (492, "权重", "和为 1"), (598, "缓存的 V", "[7, 2]")):
        text(ax, x, TOP - 35, name, NAME, bold=True)
        text(ax, x, TOP - 14, dims, SMALL, MUTED)
    text(ax, 24, TOP - 14, "位置", SMALL, MUTED)
    text(ax, 90, TOP - 14, "词元", SMALL, MUTED)
    for i, tok in enumerate(TOKENS):
        text(ax, 24, TOP + (i + 0.5) * CH, str(i + 1), TEXT, MUTED)
        card(ax, 44, TOP + i * CH + 2, 92, CH - 4, tok, NEW_ROW.get(i, "data"), SMALL, lw=1.1,
             radius=3)

    cells(ax, 157, TOP, K, 34, CH, "data", TEXT, rows=NEW_ROW)
    text(ax, 278, mid, "q 与每行\n做点积，\n再除以 $\\sqrt{2}$", SMALL, MUTED)
    cells(ax, 328, TOP, [[s] for s in SCORES], 60, CH, "new", TEXT, fmt=f3)
    arrow(ax, (394, mid), (456, mid), color=INK)
    text(ax, 425, mid - 13, "Softmax", SMALL, MUTED)
    cells(ax, 462, TOP, [[w] for w in WEIGHTS], 60, CH, "new", TEXT, fmt=f3)
    text(ax, 543, mid, "×", 18)
    cells(ax, 564, TOP, K, 34, CH, "data", TEXT, rows=NEW_ROW)

    bottom = TOP + 7 * CH
    arrow(ax, (598, bottom), (598, bottom + 32), color=INK)
    text(ax, 607, bottom + 15, "按权重相加", SMALL, MUTED, ha="left")
    cells(ax, 538, bottom + 34, [CONTEXT], 60, 26, "new", TEXT, fmt=f3)
    text(ax, 528, bottom + 47, "context [1, 2]", TEXT, ha="right", bold=True)
    text(ax, 14, bottom + 22, "蓝色 6 行：Prefill 时写入缓存，本轮直接读取", SMALL, DATA_EDGE, ha="left")
    text(ax, 14, bottom + 44, "青绿：本轮新算出；K、V 的第 7 行追加进缓存", SMALL, NEW_EDGE, ha="left")


def bottom_panel(ax, top):
    """真实模型：新位置自左向右穿过 L 层，每层读写本层自己的缓存。"""
    text(ax, 360, top, "真实模型：新位置依次穿过 L 层，每层各有一份缓存", NAME, bold=True)
    y, h = top + 24, 44
    mid = y + h / 2
    boxes = ((14, 82, "新词元\n的向量", "new"), (126, 108, "第 1 层\n本层的权重", "weight"),
             (264, 108, "第 2 层\n本层的权重", "weight"), (438, 108, "第 L 层\n本层的权重", "weight"),
             (576, 130, "LM head\n→ 下一个词元", "weight"))
    for x, w, s, kind in boxes:
        card(ax, x, y, w, h, s, kind, SMALL)
        if "层" in s:
            cx = x + w / 2
            arrow(ax, (cx, y + h), (cx, y + h + 26), both=True)
            for c in range(7):
                card(ax, cx - 49 + c * 14, y + h + 26, 14, 20, kind=NEW_ROW.get(c, "data"), radius=0,
                     lw=0.9)
            text(ax, cx, y + h + 60, s.split("\n")[0] + "的 KV 缓存", SMALL, MUTED)
    for a, b in ((96, 126), (234, 264), (372, 392), (418, 438), (546, 576)):
        arrow(ax, (a, mid), (b, mid), color=INK)
    dots(ax, 405, mid, color=INK, gap=5)
    text(ax, 360, y + h + 86, "各层的缓存互不通用：第 2 层的 K、V 由第 2 层自己的权重算出", SMALL, ACCENT)


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(614)
    text(ax, 360, 24, "新位置只算一行，其余 6 行直接读缓存", TITLE, bold=True)
    top_panel(ax)
    line(ax, (14, 424), (706, 424), color="#c9c8c2", lw=1.0)
    bottom_panel(ax, 446)
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
