"""生成图 3-7：MHA、GQA 与 MQA 中 Query 头与 K/V 头的对应关系。

正文位置：03_components/3.7_full_architecture.md
输出：03_components/_images/ch03_gqa_heads.png

三块并排，各画 8 个 Query 头。上排是 Query 头，下排是它们共用的 K/V 头，
连线表示“哪些 Q 头读同一份 K/V”。最下一行给出每层要缓存的 K/V 组数。
"""

from __future__ import annotations

from _canvas import NAME, SMALL, TEXT, TITLE, canvas, card, line, save, text
from _diagram import ACCENT, MUTED, NEW_EDGE
from _style import image_path, use_cjk_font

OUTPUT = image_path("03_components", "ch03_gqa_heads.png")

NQ = 8
CELL, H, GAP = 21, 28, 3
PANEL_W = NQ * (CELL + GAP) - GAP
QY, KY = 104, 182


def panel(ax, x0, title, n_kv, note):
    cx = x0 + PANEL_W / 2
    text(ax, cx, 62, title, NAME, bold=True)
    text(ax, cx, 84, note, SMALL, MUTED)
    per = NQ // n_kv
    for g in range(n_kv):
        left = x0 + g * per * (CELL + GAP)
        w = per * (CELL + GAP) - GAP
        name = f"{g + 1}" if n_kv == NQ else f"K/V {g + 1}" if n_kv > 1 else "K/V 1"
        card(ax, left, KY, w, H, name, "new", SMALL, radius=0)
        for i in range(g * per, (g + 1) * per):
            x = x0 + i * (CELL + GAP)
            card(ax, x, QY, CELL, H, f"{i + 1}", "data", SMALL, radius=0)
            line(ax, (x + CELL / 2, QY + H), (left + w / 2, KY), color=NEW_EDGE, lw=1.3)
    text(ax, cx, KY + H + 22, f"每层缓存 {n_kv} 组 K/V", TEXT, ACCENT)


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(252)
    text(ax, 360, 24, "共用一份 K/V 的 Query 头越多，要缓存的就越少", TITLE, bold=True)
    text(ax, 66, QY + H / 2, "Query 头", SMALL, MUTED, ha="right")
    text(ax, 66, KY + H / 2, "K/V 头", SMALL, MUTED, ha="right")
    panel(ax, 78, "MHA", 8, "每个 Query 头各一份")
    panel(ax, 298, "GQA（4 组）", 4, "每 2 个 Query 头共用一份")
    panel(ax, 518, "MQA", 1, "全部 Query 头共用一份")
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
