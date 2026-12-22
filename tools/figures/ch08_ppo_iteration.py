"""生成 8.2 节的示意图：一轮 PPO 迭代里四个模型谁读谁写。

正文位置：08_alignment/8.2_rlhf.md
输出：08_alignment/_images/ch08_ppo_iteration.png

三列依次是采样、三个模型各自的前向、逐词元奖励与 GAE；底部横条是第 4 步，
分小批更新策略与价值两个模型，所以有两条橙色箭头分别指回它们。
橙色是被更新的权重，灰色是冻结权重，蓝色是数据，青绿是本轮新算出来的量。
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from _diagram import (ACCENT, DATA_EDGE, FS_NAME, FS_TEXT, INK, MUTED, NEW_EDGE, WEIGHT_EDGE, arrow,
                      box, finish, label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("08_alignment", "ch08_ppo_iteration.png")

BW, BH, GAP = 4.9, 1.6, 1.4
XS = [0.0, BW + GAP, 2 * (BW + GAP)]
YS = [6.9, 4.6, 2.3]            # 三行方框的下边界
BAR_Y, BAR_H = -0.75, 1.6


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(9.6, 5.9))
    for x, text in zip(XS, ("1 采样（rollout）", "2 三个模型各算一遍", "3 拼奖励、算优势")):
        label(ax, x + BW / 2, YS[0] + BH + 0.55, text, fontsize=FS_NAME, bold=True, color=ACCENT)

    # ---- 第 1 步：策略采样
    y_c = box(ax, XS[0], (YS[0] + YS[1]) / 2, BW, BH, "一批提示词 x\n各采样一个回答 y", kind="data")
    p_c = box(ax, XS[0], YS[2], BW, BH, "策略 $\\pi_\\theta$（被更新）\n权重先同步给推理引擎",
              kind="weight")
    arrow(ax, (p_c[0], YS[2] + BH), (p_c[0], y_c[1] - BH / 2), color=INK)
    label(ax, p_c[0] + 0.25, (YS[2] + BH + y_c[1] - BH / 2) / 2, "采样", ha="left", color=MUTED)

    # ---- 第 2 步：参考、奖励与价值模型各做一次前向
    texts = (("参考 $\\pi_{\\mathrm{ref}}$（冻结）\n每位一个 log-prob", "neutral"),
             ("奖励 $r_\\varphi$（冻结）\n只给末位一个标量", "neutral"),
             ("价值 $V_\\psi$（被更新）\n每位一个估值", "weight"))
    mids = [box(ax, XS[1], y, BW, BH, t, kind=k) for y, (t, k) in zip(YS, texts)]
    for c in mids:
        arrow(ax, (XS[0] + BW, y_c[1]), (XS[1], c[1]), color=DATA_EDGE)

    # ---- 第 3 步：拼奖励、算优势
    texts = ("逐词元奖励 $r_t$\nKL 惩罚 + 末位 RM 分", "GAE\n$\\hat{A}_t$、回报 $\\hat{R}_t$",
             "裁剪目标 + 价值损失")
    rights = [box(ax, XS[2], y, BW, BH, t, kind="new") for y, t in zip(YS, texts)]
    arrow(ax, (XS[1] + BW, mids[0][1]), (XS[2], rights[0][1] + 0.15), color=NEW_EDGE)
    arrow(ax, (XS[1] + BW, mids[1][1]), (XS[2], rights[0][1] - 0.35), color=NEW_EDGE)
    arrow(ax, (XS[1] + BW, mids[2][1]), (XS[2], rights[1][1] - 0.25), color=NEW_EDGE)
    for up, down in zip(rights, rights[1:]):
        arrow(ax, (up[0], up[1] - BH / 2), (down[0], down[1] + BH / 2), color=NEW_EDGE)

    # ---- 第 4 步：分小批更新策略与价值
    box(ax, XS[0], BAR_Y, XS[2] + BW, BAR_H, "", kind="plain")
    label(ax, XS[0] + 0.35, BAR_Y + BAR_H * 0.7, "4 分小批更新策略与价值", ha="left",
          fontsize=FS_NAME, bold=True, color=ACCENT)
    label(ax, XS[0] + 0.35, BAR_Y + BAR_H * 0.27,
          "同一批 rollout 重复走几个小批：算比率 → 裁剪 → 反传；参考与奖励模型始终不更新",
          ha="left", fontsize=FS_TEXT)
    arrow(ax, (rights[2][0], YS[2]), (rights[2][0], BAR_Y + BAR_H), color=NEW_EDGE)
    for c in (p_c, mids[2]):
        arrow(ax, (c[0], BAR_Y + BAR_H), (c[0], YS[2]), color=WEIGHT_EDGE, lw=2.2)
        label(ax, c[0] + 0.25, (BAR_Y + BAR_H + YS[2]) / 2, "更新", ha="left", color=MUTED)

    finish(fig, ax, OUTPUT, xlim=(-0.2, XS[2] + BW + 0.2), ylim=(BAR_Y - 0.2, YS[0] + BH + 1.1))


if __name__ == "__main__":
    main()
