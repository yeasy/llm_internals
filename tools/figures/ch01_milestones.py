"""生成图 1-9：从 Transformer 到大语言模型的技术转折，按年份与三类来源排列。

正文位置：01_introduction/1.5_milestones.md
输出：01_introduction/_images/ch01_milestones.png

三列对应正文开头所说的三处进步来源：预训练、规模、用法与系统。
"""

from __future__ import annotations

from _canvas import NAME, SMALL, TITLE, canvas, card, line, save, text
from _diagram import ACCENT, INK, MUTED
from _style import image_path, use_cjk_font

OUTPUT = image_path("01_introduction", "ch01_milestones.png")

LANES = ((66, "预训练"), (286, "规模"), (506, "用法与系统"))
LANE_W, ROW, TOP = 204, 49, 92

EVENTS = {
    "2018": [(0, "预训练加微调：GPT、BERT", "标注数据不再是每个任务的前提")],
    "2019": [(1, "更大的模型：GPT-2", "零样本设置下已经可用")],
    "2020": [(1, "规模定律：变大的收益可外推", "少样本 GPT-3，跨模态 ViT")],
    "2022": [(1, "计算最优配比：Chinchilla", "修正只堆参数的做法"),
             (2, "指令对齐：让模型听懂意图", "InstructGPT、ChatGPT")],
    "2023": [(2, "开放权重：LLaMA 及后继", "可以复现，也可以私有部署")],
    "2024": [(2, "稀疏化（MoE）与长上下文", "成为前沿模型的常规配置")],
    "2025": [(2, "推理时计算扩展", "算力从训练侧挪到生成侧")],
    "2026": [(2, "智能体化", "从回答问题转向执行多步任务")],
}


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(546)
    text(ax, 360, 24, "2022 年之后，转折主要来自用法与系统", TITLE, bold=True)
    for x, name in LANES:
        card(ax, x, 48, LANE_W, 486, kind="neutral", lw=0, radius=6, zorder=0)
        text(ax, x + LANE_W / 2, 68, name, NAME, bold=True)

    # 2017 年的结构是三列共同的前提，所以横跨三列。
    text(ax, 34, TOP + 20, "2017", NAME, bold=True)
    card(ax, 72, TOP, 632, 40, "Transformer 拿掉循环，训练的顺序步数降到 O(1)", "plain", 13,
         lw=1.2)
    for k, (year, items) in enumerate(EVENTS.items(), 1):
        y = TOP + k * ROW
        line(ax, (12, y - 4.5), (710, y - 4.5), color="#dcdbd6", lw=0.8)
        text(ax, 34, y + 20, year, NAME, bold=True)
        for lane, head, effect in items:
            x = LANES[lane][0]
            card(ax, x + 6, y, LANE_W - 12, 40, kind="plain", lw=1.4 if lane == 2 else 1.1,
                 edge=ACCENT if lane == 2 else None)
            text(ax, x + LANE_W / 2, y + 12.5, head, SMALL, INK, bold=True)
            text(ax, x + LANE_W / 2, y + 28.5, effect, SMALL, MUTED)
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
