"""生成 5.5 节插图：一条公开数据管线的步骤顺序与逐步保留量。

正文位置：05_pretraining/5.5_data_pipeline.md
输出：05_pretraining/_images/ch05_data_pipeline.png

数值全部取自 FineWeb 论文（arXiv 2406.17557）对 96 个 Common Crawl 快照的自报口径：
基础过滤后约 36T 词元（GPT-2 分词器计）；按快照分别做 MinHash 近似去重后剩 20T；
再叠加 C4 过滤子集与自定义启发式过滤，得到 15T 的 FineWeb。
最下面一条是论文的反例：改成跨全部快照的全局去重只剩 4T；单看老快照 2013-48，留下的数据比被删掉的更差。
"""

from __future__ import annotations

from _canvas import SMALL, TEXT, TITLE, canvas, card, line, save, text
from _diagram import ACCENT, INK, MUTED
from _style import image_path, use_cjk_font

OUTPUT = image_path("05_pretraining", "ch05_data_pipeline.png")

SCALE = 9.6                 # 每万亿词元多宽
X0, H = 286, 30
STEPS = (
    ("URL 过滤 + 正文抽取 + 语言识别 + 启发式过滤", 36.0, "data"),
    ("按快照分别做 MinHash 近似去重", 20.0, "data"),
    ("C4 过滤子集 + 自定义启发式过滤", 15.0, "data"),
)
GLOBAL_DEDUP = 4.0          # 反例：跨全部快照做全局去重


def bar(ax, y, name, tokens, kind, note=""):
    text(ax, X0 - 12, y + H / 2, name, SMALL, INK, ha="right")
    card(ax, X0, y, tokens * SCALE, H, f"{tokens:.0f}T", kind, TEXT, radius=3)
    if note:
        text(ax, X0 + tokens * SCALE + 10, y + H / 2, note, SMALL, ACCENT, ha="left")


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(294)
    text(ax, 360, 24, "36T 词元经去重与再过滤，留下 15T", TITLE, bold=True)
    text(ax, X0, 60, "起点：96 个 Common Crawl 快照的原始 WARC 文件", SMALL, MUTED, ha="left")

    y, prev = 78, None
    for name, tokens, kind in STEPS:
        bar(ax, y, name, tokens, kind, f"保留 {tokens / prev:.0%}" if prev else "")
        y, prev = y + 42, tokens

    line(ax, (14, 212), (706, 212), color="#dcdbd6")
    first = STEPS[0][1]
    bar(ax, 228, "反例：同一份 36T，跨全部快照做全局去重", GLOBAL_DEDUP, "neutral",
        f"只保留 {GLOBAL_DEDUP / first:.0%}；老快照 2013-48 中，留下的比删掉的更差")
    text(ax, X0, 276, "条形长度与词元数成正比", SMALL, MUTED, ha="left")
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
