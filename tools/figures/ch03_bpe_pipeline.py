"""生成图 3-1：一段文本怎样经预分词、字节化与合并变成词元 ID。

正文位置：03_components/3.1_tokenization.md
输出：03_components/_images/ch03_bpe_pipeline.png

四行自上而下：原始文本 → 预分词正则切出的片段 → 每个片段的 UTF-8 字节 →
按合并表逐次合并后的词元与 ID。片段与 ID 由 tiktoken 的 gpt2 编码实测得到。
"""

from __future__ import annotations

from _canvas import NAME, SMALL, TEXT, TITLE, arrow, canvas, card, save, text
from _diagram import ACCENT, MUTED
from _style import image_path, use_cjk_font

OUTPUT = image_path("03_components", "ch03_bpe_pipeline.png")

PIECES = ["I", "_love", "_模型", "_2024", "!"]
BYTES = ["73", "32 108 111\n118 101", "32 230 168 161\n229 158 139", "32 50 48\n50 52", "33"]
TOKENS = [["I"], ["_love"], ["_?", "?", "?", "?", "?", "?"], ["_2024"], ["!"]]
IDS = [["40"], ["1842"], ["10545", "101", "94", "161", "252", "233"], ["48609"], ["0"]]

WIDTHS = [42, 88, 276, 86, 42]
GAP, X0 = 14, 124
ROWS = (52, 116, 180, 252)      # 四行的上沿
H = 38
SPLIT_FACE = "#ece9f8"          # 紫色底：一个片段裂成多个词元


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(334)
    text(ax, 360, 24, "同样是一个片段，英文合成一个词元，中文裂成六个", TITLE, bold=True)

    xs = [X0 + sum(WIDTHS[:k]) + k * GAP for k in range(len(WIDTHS))]
    total = sum(WIDTHS) + (len(WIDTHS) - 1) * GAP
    for y, h, s in zip(ROWS, (H, H, H, H), ("原始文本", "预分词片段\n空格归后一片段",
                                            "UTF-8 字节\n基础词表 256 个", "合并后的词元\n与 ID")):
        text(ax, X0 - 14, y + h / 2, s, SMALL, MUTED, ha="right")

    card(ax, X0, ROWS[0], total, H, "I love 模型 2024!", "data", NAME)
    for x, w, piece, raw, toks, ids in zip(xs, WIDTHS, PIECES, BYTES, TOKENS, IDS):
        for a, b in zip(ROWS, ROWS[1:]):
            arrow(ax, (x + w / 2, a + H), (x + w / 2, b), lw=1.2, head=9)
        card(ax, x, ROWS[1], w, H, piece, "data", NAME)
        card(ax, x, ROWS[2], w, H, raw, "neutral", SMALL)
        cw = w / len(toks)
        split = len(toks) > 1
        for k, (tok, i) in enumerate(zip(toks, ids)):
            card(ax, x + k * cw, ROWS[3], cw, H, f"{tok}\n{i}", "data", SMALL, radius=0,
                 face=SPLIT_FACE if split else None, edge=ACCENT if split else None)

    text(ax, X0, 314, "5 个片段变成 10 个词元", TEXT, ACCENT, ha="left")
    text(ax, X0 + total, 314, "下划线代表空格，问号代表不完整的字符", SMALL, MUTED, ha="right")
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
