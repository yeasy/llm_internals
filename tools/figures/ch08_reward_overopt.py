"""生成 8.2 节的示意图：代理奖励与黄金奖励随 KL 距离的变化。

正文位置：08_alignment/8.2_rlhf.md
输出：08_alignment/_images/ch08_reward_overopt.png

横轴是 d = sqrt(KL(pi || pi_init))，纵轴是奖励。黄金奖励用 Gao 等人给出的
函数形式 R(d) = d(alpha - beta log d) 画出形状，代理奖励按论文观察到的
"大致随 sqrt(KL) 线性增长"画成直线。alpha、beta 取教学值，只表形状不表量级。
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt

from _diagram import ACCENT, DATA_EDGE, FS_SMALL, FS_TEXT, MUTED, NEUTRAL_FACE, NEW_EDGE
from _style import image_path, use_cjk_font

OUTPUT = image_path("08_alignment", "ch08_reward_overopt.png")

ALPHA, BETA = 1.0, 0.5          # 教学取值；论文的拟合系数随奖励模型规模变化


def gold(d):
    return d * (ALPHA - BETA * math.log(d))


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    end = 8.2
    dstar = math.exp(ALPHA / BETA - 1)

    ds = [0.02 + 0.02 * i for i in range(400)]
    ax.axvspan(dstar, end, color=NEUTRAL_FACE, zorder=0)
    ax.plot(ds, [gold(d) for d in ds], color=NEW_EDGE, lw=2.4)
    ax.plot(ds, [0.62 * d for d in ds], color=DATA_EDGE, lw=2.4, ls="--")

    # 曲线名称直接写在曲线旁，不另设图例。
    ax.text(5.35, 3.95, "代理奖励：奖励模型的打分", ha="right", fontsize=FS_TEXT, color=DATA_EDGE)
    ax.text(6.35, 1.35, "黄金奖励：\n视作真实目标", ha="left", fontsize=FS_TEXT, color=NEW_EDGE,
            linespacing=1.35)

    ax.plot([dstar, dstar], [0, gold(dstar)], color=ACCENT, lw=1.4, ls=":")
    ax.plot([dstar], [gold(dstar)], "o", color=ACCENT, ms=7, zorder=5)
    ax.text(dstar + 0.12, 0.3, "峰值 $d^* = e^{\\alpha/\\beta - 1}$，此处 KL = $(d^*)^2$",
            fontsize=FS_SMALL, color=ACCENT)
    ax.text(dstar + 0.12, 4.85, "过度优化区：代理奖励仍在上升，黄金奖励已下降", fontsize=FS_SMALL, color=MUTED)

    ax.set_xlabel("策略偏离初始模型的距离 d = $\\sqrt{\\mathrm{KL}(\\pi\\,\\|\\,\\pi_{init})}$",
                  fontsize=FS_TEXT)
    ax.set_ylabel("奖励（示意）", fontsize=FS_TEXT)
    ax.set_xlim(0, end)
    ax.set_ylim(0, 5.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=FS_SMALL, colors=MUTED)
    fig.tight_layout()
    fig.savefig(OUTPUT, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"已写入 {OUTPUT}")


if __name__ == "__main__":
    main()
