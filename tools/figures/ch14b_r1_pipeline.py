"""生成 14.6 节插图：DeepSeek-R1 的四阶段训练流程，以及每一阶段的输入与产出。

正文位置：14_future_trends/14.6_test_time_scaling.md
输出：14_future_trends/_images/ch14b_r1_pipeline.png

四段流程、样本量与奖励构成取自 DeepSeek-R1 论文（arXiv:2501.12948）的奖励设计与
数据配方两节。冷启动为 "thousands of cold-start data"；第三段为 "about 600k
reasoning related training samples" 加 "approximately 200k training samples that
are unrelated to reasoning"，合计 "about 800k samples"；该文 v2（Nature 版）的
超参数一节写 "we fine-tune DeepSeek-V3-Base for 2-3 epochs using the curated
dataset"（v1 此处写的是 two epochs）。R1-Zero 的奖励为 accuracy rewards 与
format rewards 两项，且不使用神经奖励模型。

蓝 = 数据，橙 = 模型权重，青绿 = 本阶段新产生的东西，紫 = 强调。
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from _diagram import (ACCENT, FS_SMALL, FS_TEXT, INK, MUTED, arrow, box, finish, label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("14_future_trends", "ch14b_r1_pipeline.png")

XZ, WZ = 0.0, 12.4         # 左：R1-Zero 的对照支线
XT, WT = 15.4, 13.6        # 中：四个阶段
XD, WD = 30.0, 26.4        # 右：这一阶段做了什么
XBACK = 58.4               # 紫色回线的位置
H, HM, GAP = 3.6, 2.2, 1.9     # 阶段框高、模型框高、竖直间距

STAGES = [
    ("阶段 1\n冷启动 SFT", "输入数千条长思维链数据，微调基座模型\n产出：可读的格式与起手能力"),
    ("阶段 2\n面向推理的 RL", "奖励 = 答案是否正确 + 格式是否合规\n另加一项语言一致性奖励"),
    ("阶段 3\n拒绝采样 + SFT", "从阶段 2 的检查点采样筛出 60 万条推理样本\n加 20 万条非推理样本，合计约 80 万条"),
    ("阶段 4\n全场景 RL", "推理题继续用规则奖励\n其余任务改用偏好奖励，对齐有用与无害"),
]


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(11.0, 6.0))

    # ---------- 主线：Base 经四个阶段到 R1 ----------
    top = 30.0
    box(ax, XT, top, WT, HM, "DeepSeek-V3-Base", "weight", fontsize=FS_TEXT, bold=True)
    xc, y = XT + WT / 2, top
    ys = []
    for title, body in STAGES:
        arrow(ax, (xc, y), (xc, y - GAP), color=INK, lw=1.8)
        y -= GAP + H
        ys.append(y)
        box(ax, XT, y, WT, H, title, "new", fontsize=FS_SMALL, bold=True)
        box(ax, XD, y, WD, H, body, "data", fontsize=FS_SMALL)
    arrow(ax, (xc, y), (xc, y - GAP), color=INK, lw=1.8)
    y_end = y - GAP - HM
    box(ax, XT, y_end, WT, HM, "DeepSeek-R1", "weight", fontsize=FS_TEXT, bold=True)

    # ---------- 阶段 3 的回线：重新从 Base 起训 ----------
    yb, y3 = top + HM / 2, ys[2] + H / 2
    ax.plot([XT + WT, XBACK, XBACK], [yb, yb, y3], color=ACCENT, lw=1.8, zorder=1)
    arrow(ax, (XBACK, y3), (XD + WD, y3), color=ACCENT, lw=1.8)
    label(ax, XD, yb + 1.9, "阶段 3 不在阶段 2 的检查点上续训，\n而是用这 80 万条重新微调 Base，训练 2–3 个 epoch",
          fontsize=FS_SMALL, color=ACCENT, ha="left")

    # ---------- 对照支线：R1-Zero ----------
    xz, ymid = XZ + WZ / 2, (ys[1] + ys[2] + H) / 2
    ax.plot([XT, xz], [yb, yb], color=MUTED, lw=1.8, zorder=1)
    arrow(ax, (xz, yb), (xz, ymid + 2.6), color=MUTED, lw=1.8)
    box(ax, XZ, ymid - 2.6, WZ, 5.2, "只做规则奖励的 RL\n跳过阶段 1、3、4", "neutral", fontsize=FS_SMALL)
    arrow(ax, (xz, ymid - 2.6), (xz, y_end + HM), color=MUTED, lw=1.8)
    box(ax, XZ, y_end, WZ, HM, "DeepSeek-R1-Zero", "weight", fontsize=FS_TEXT, bold=True)
    label(ax, xz, yb + 1.0, "对照支线", fontsize=FS_SMALL, color=MUTED)

    finish(fig, ax, OUTPUT, xlim=(-0.3, 59.0), ylim=(y_end - 0.3, yb + 3.9))


if __name__ == "__main__":
    main()
