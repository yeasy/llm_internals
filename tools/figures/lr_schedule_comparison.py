"""生成 6.2 节的图：三种学习率调度策略的曲线对比。

正文位置：06_training_techniques/6.2_lr_schedule.md
输出：06_training_techniques/_images/lr_schedule_comparison.png

三条曲线的公式与正文 6.2.1、6.2.4 一致，纵轴统一归一化为「占峰值学习率的比例」，
以便三种调度并排比较：

- 逆平方根：6.2.1 的原始公式，按同一个 warmup 归一化到自己的峰值；
- 余弦退火：衰减到峰值的 10%，取的是 GPT-3 的口径（该文说明余弦衰减到初值的 10%）；
- WSD：预热后保持峰值，最后 10% 的步数用余弦降到峰值的 10%，
  衰减段占比取 MiniCPM 的「10% 步数足够」结论。

图里不画具体的学习率数值：各模型的峰值差两个数量级，正文的表格给真实配置。
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt

from _diagram import (DATA_EDGE, FS_SMALL, FS_TEXT, INK, MASK_EDGE, MUTED, NEUTRAL_FACE,
                      NEW_EDGE, NEW_FACE)
from _style import image_path, use_cjk_font

OUTPUT = image_path("06_training_techniques", "lr_schedule_comparison.png")

TOTAL_STEPS = 20_000
WARMUP_STEPS = 2_000
FLOOR = 0.10           # 衰减终点占峰值的比例
DECAY_FRAC = 0.10      # WSD 衰减段占总步数的比例


def inverse_sqrt(step: int) -> float:
    """6.2.1 的原始调度，除以它自己的峰值后得到相对值。"""
    raw = min(step ** -0.5, step * WARMUP_STEPS ** -1.5)
    return raw / WARMUP_STEPS ** -0.5


def cosine(step: int) -> float:
    if step <= WARMUP_STEPS:
        return step / WARMUP_STEPS
    p = (step - WARMUP_STEPS) / (TOTAL_STEPS - WARMUP_STEPS)
    return FLOOR + 0.5 * (1 - FLOOR) * (1 + math.cos(math.pi * p))


def wsd(step: int) -> float:
    decay_start = int(TOTAL_STEPS * (1 - DECAY_FRAC))
    if step <= WARMUP_STEPS:
        return step / WARMUP_STEPS
    if step < decay_start:
        return 1.0
    p = (step - decay_start) / (TOTAL_STEPS - decay_start)
    return FLOOR + 0.5 * (1 - FLOOR) * (1 + math.cos(math.pi * p))


def main() -> None:
    use_cjk_font()
    steps = list(range(1, TOTAL_STEPS + 1))
    decay_start = int(TOTAL_STEPS * (1 - DECAY_FRAC))
    fig, ax = plt.subplots(figsize=(7.6, 4.2))

    # 两段变化区间用底色标出：开头的预热，以及 WSD 末尾的衰减段。
    ax.axvspan(0, WARMUP_STEPS, color=NEUTRAL_FACE, zorder=0)
    ax.axvspan(decay_start, TOTAL_STEPS, color=NEW_FACE, alpha=0.55, zorder=0)
    ax.text(WARMUP_STEPS / 2, 1.14, "预热", fontsize=FS_SMALL, color=MUTED, ha="center")
    ax.text((decay_start + TOTAL_STEPS) / 2, 1.14, "衰减段", fontsize=FS_SMALL, color=NEW_EDGE,
            ha="center")

    ax.axhline(FLOOR, color=MASK_EDGE, linestyle="--", linewidth=1.0, zorder=1)
    ax.text(9_000, FLOOR + 0.02, "峰值的 10%", fontsize=FS_SMALL, color=MUTED, va="bottom")

    # 曲线名称直接写在曲线旁，不另设图例。
    ax.plot(steps, [inverse_sqrt(s) for s in steps], color=MUTED, linewidth=2.0, zorder=3)
    ax.text(3_000, 0.40, "逆平方根（原始 Transformer）", fontsize=FS_SMALL, color=MUTED)
    ax.plot(steps, [cosine(s) for s in steps], color=DATA_EDGE, linewidth=2.0, zorder=3)
    ax.text(8_700, 0.80, "余弦退火：降到峰值的 10%", fontsize=FS_SMALL, color=DATA_EDGE)
    ax.plot(steps, [wsd(s) for s in steps], color=NEW_EDGE, linewidth=2.0, zorder=3)
    ax.text(6_000, 1.04, "WSD：保持峰值，最后 10% 的步数降下来", fontsize=FS_SMALL, color=NEW_EDGE)

    ax.set_xlabel("训练步数（示意：共 2 万步，预热 2 千步）", fontsize=FS_TEXT, color=INK)
    ax.set_ylabel("学习率 / 峰值学习率", fontsize=FS_TEXT, color=INK)
    ax.set_ylim(0, 1.22)
    ax.set_xlim(0, TOTAL_STEPS)
    ax.set_xticks(range(0, TOTAL_STEPS + 1, 5_000))
    ax.set_xticklabels([f"{x:,}" for x in range(0, TOTAL_STEPS + 1, 5_000)])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(labelsize=FS_SMALL, colors=MUTED)
    ax.grid(True, axis="y", color="#e4e4e1", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUTPUT, dpi=150, facecolor="white")
    print(f"已写入 {OUTPUT}")


if __name__ == "__main__":
    main()
