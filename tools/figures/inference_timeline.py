"""生成图 3-9：回答“5。”的三次前向计算。

正文位置：03_components/3.8_gpt_inference_flow.md
输出：03_components/_images/inference_timeline.png

三列对应三次前向：Prefill 一次送进 6 个 Prompt 词元，之后每轮 Decode 只送进上一轮
刚选出的那一个词元；KV 缓存从 6 行长到 7 行再到 8 行；选中 EOS 后停止。
"""

from __future__ import annotations

from _canvas import NAME, SMALL, TEXT, TITLE, arrow, canvas, card, save, text
from _diagram import MUTED, NEW_EDGE
from _style import image_path, use_cjk_font

OUTPUT = image_path("03_components", "inference_timeline.png")

COLUMNS = (30, 270, 510)         # 三列模型方框的左边界
MODEL_W, CHIP = 152, 34
Y_IN, Y_MODEL, Y_CACHE, Y_SEEN = 114, 184, 262, 318


def column(ax, x, *, order, title, subtitle, tokens, token_kind, in_note, cache_old, cache_new,
           cache_note, out_text, out_note, seen):
    cx = x + MODEL_W / 2
    text(ax, cx, 58, order, SMALL, MUTED)
    text(ax, cx, 77, title, NAME, bold=True)
    text(ax, cx, 96, subtitle, SMALL, MUTED)

    # 输入词元
    total = sum(w for _, w in tokens) + 3 * (len(tokens) - 1)
    left = cx - total / 2
    for name, w in tokens:
        card(ax, left, Y_IN, w, 24, name, token_kind, SMALL, lw=1.2, radius=3)
        left += w + 3
    text(ax, cx, Y_IN + 37, in_note, SMALL, MUTED)
    arrow(ax, (cx, Y_IN + 48), (cx, Y_MODEL))

    card(ax, x, Y_MODEL, MODEL_W, 44, "模型：全部 L 层\n三次用同一套权重", "weight", SMALL)

    # KV 缓存：蓝＝已有的行，青绿＝本轮写入的行
    arrow(ax, (cx, Y_MODEL + 44), (cx, Y_CACHE), both=True)
    n, cell = cache_old + cache_new, 18
    for i in range(n):
        card(ax, cx - n * cell / 2 + i * cell, Y_CACHE, cell, 22, str(i + 1),
             "new" if i >= cache_old else "data", SMALL, radius=0, lw=1.0)
    text(ax, cx, Y_CACHE + 36, cache_note, SMALL, MUTED)

    # 输出词元与用户看到的文本
    mid, chip = Y_MODEL + 22, x + MODEL_W + 16
    arrow(ax, (x + MODEL_W, mid), (chip, mid))
    card(ax, chip, mid - 14, CHIP, 28, out_text, "new", TEXT, bold=True, radius=3)
    text(ax, chip + CHIP / 2, mid + 21, out_note, SMALL, MUTED, va="top")
    card(ax, x, Y_SEEN, MODEL_W, 28, seen, "plain", TEXT)
    return chip + CHIP / 2, mid - 14


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(394)
    text(ax, 360, 24, "Prefill 一次读完 6 个词元，之后每轮只送进 1 个", TITLE, bold=True)

    prompt = [("〈user〉", 48), ("2", 16), ("+", 16), ("3", 16), ("=", 16), ("〈assistant〉", 76)]
    outs = [
        column(ax, COLUMNS[0], order="第 1 次前向", title="Prefill", subtitle="读完整个 Prompt",
               tokens=prompt, token_kind="data", in_note="送进模型：6 个词元",
               cache_old=0, cache_new=6, cache_note="KV 缓存：写入 6 行",
               out_text="5", out_note="选出 $y_1$", seen="用户看到：5"),
        column(ax, COLUMNS[1], order="第 2 次前向", title="Decode 第 1 轮",
               subtitle="只处理刚选出的词元", tokens=[("5", 26)], token_kind="new",
               in_note="送进模型：1 个词元", cache_old=6, cache_new=1,
               cache_note="读前 6 行，追加第 7 行", out_text="“。”", out_note="选出 $y_2$",
               seen="用户看到：5。"),
        column(ax, COLUMNS[2], order="第 3 次前向", title="Decode 第 2 轮",
               subtitle="只处理刚选出的词元", tokens=[("“。”", 34)], token_kind="new",
               in_note="送进模型：1 个词元", cache_old=7, cache_new=1,
               cache_note="读前 7 行，追加第 8 行", out_text="EOS", out_note="停止",
               seen="最终文本：5。"),
    ]
    # 上一次的输出成为下一次的输入。
    for (cx, top), nxt, half in zip(outs, COLUMNS[1:], (13, 17)):   # half：输入词元方格的半宽
        y = Y_IN + 12
        arrow(ax, (cx, top), (cx, y), (nxt + MODEL_W / 2 - half, y), color=NEW_EDGE, lw=2)
        text(ax, cx + 6, y + 21, "作下一轮\n的输入", SMALL, NEW_EDGE, ha="left")

    # 图例：颜色在本节所有图里含义一致。
    for x, kind, s in ((30, "data", "已有的词元与缓存行"), (202, "new", "本轮新选出的词元、新写入的行"),
                       (446, "weight", "模型权重")):
        card(ax, x, 366, 14, 14, kind=kind, radius=0, lw=1.0)
        text(ax, x + 21, 373, s, SMALL, ha="left")
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
