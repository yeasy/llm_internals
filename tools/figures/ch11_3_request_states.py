"""生成 11.3 节插图：一个请求在调度器里的状态机。

正文位置：11_serving/11.3_scheduler_loop.md
输出：11_serving/_images/ch11_3_request_states.png

四个状态：等待、运行、被抢占、完成。每个方框的第二行写明该状态占不占 KV 显存、
占不占每步的词元预算；箭头旁写触发条件，紫色是显存不足时才走的路径。
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from _diagram import ACCENT, FS_NAME, FS_SMALL, FS_TEXT, MUTED, arrow, box, finish, label
from _style import image_path, use_cjk_font

OUTPUT = image_path("11_serving", "ch11_3_request_states.png")

BW, BH = 13.6, 6.0
XW, XR, XF = 0.0, 23.6, 47.2              # 等待、运行、完成三列的左边界
Y0, Y1 = 16.4, 0.4                        # 主路径与“被抢占”两行的下边界


def state(ax, x, y, name, note, kind):
    box(ax, x, y, BW, BH, "", kind, lw=1.8)
    label(ax, x + BW / 2, y + BH - 1.9, name, fontsize=FS_NAME, bold=True)
    label(ax, x + BW / 2, y + 1.7, note, fontsize=FS_SMALL, color=MUTED)


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(11.0, 5.8))

    state(ax, XW, Y0, "等待 waiting", "不占 KV，不占预算", "neutral")
    state(ax, XR, Y0, "运行 running", "占 KV，占预算", "data")
    state(ax, XF, Y0, "完成 finished", "KV 全部归还", "plain")
    state(ax, XR, Y1, "被抢占 preempted", "KV 释放，词元保留", "plain")

    ym, gap = Y0 + BH / 2, XR - XW - BW
    # 到达 -> 等待
    arrow(ax, (XW + BW / 2, Y0 + BH + 3.0), (XW + BW / 2, Y0 + BH), lw=1.8)
    label(ax, XW + BW / 2, Y0 + BH + 4.1, "请求到达", fontsize=FS_TEXT, bold=True)
    # 等待 -> 运行 -> 完成
    for x, name, note in ((XW + BW, "准入", "词元预算、\n并发上限、\nKV 空间都够"),
                          (XR + BW, "结束", "EOS、停止串、\n长度上限\n或客户端取消")):
        arrow(ax, (x, ym), (x + gap, ym), lw=1.8)
        label(ax, x + gap / 2, ym + 1.2, name, fontsize=FS_TEXT, bold=True)
        label(ax, x + gap / 2, ym - 0.9, note, fontsize=FS_SMALL, va="top")
    # 运行 自环
    arrow(ax, (XR + 4.4, Y0 + BH), (XR + BW - 4.4, Y0 + BH), rad=-1.0, lw=1.8)
    label(ax, XR + BW / 2, Y0 + BH + 4.1, "每步推进 n 个词元", fontsize=FS_TEXT, bold=True)

    # 运行 -> 被抢占
    xc = XR + BW / 2
    arrow(ax, (xc, Y0), (xc, Y1 + BH), color=ACCENT, lw=2.0)
    label(ax, xc + 1.0, Y1 + BH + 3.2, "KV 空间不够：从运行队尾选中，\n释放全部 KV",
          fontsize=FS_SMALL, color=ACCENT, ha="left")
    # 被抢占 -> 等待
    xb, yb = XW + BW / 2, Y1 + BH / 2
    ax.plot([XR, xb], [yb, yb], color=ACCENT, lw=2.0, zorder=1)
    arrow(ax, (xb, yb), (xb, Y0), color=ACCENT, lw=2.0)
    label(ax, xb + 1.0, Y1 + BH + 2.2, "插回等待队列队首，再次准入时\n重算 Prompt 与已生成词元",
          fontsize=FS_SMALL, color=ACCENT, ha="left")

    finish(fig, ax, OUTPUT, xlim=(-0.4, XF + BW + 0.4), ylim=(-0.2, Y0 + BH + 5.4))


if __name__ == "__main__":
    main()
