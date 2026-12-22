"""图：分离式 Prefill-Decode 下一个请求的时间线（11.9.2）。

五条泳道从上到下：用户、全局调度器、Prefill 实例、网络、Decode 实例。要表达三件事：
1. 首词元由 Prefill 侧选出，不等 KV 传输；
2. KV 逐层发出，传输与后面各层的计算重叠；
3. 用户可见的额外等待只剩最后几层 KV 的“尾巴”，落在第二个词元上。

时间轴是示意，不按比例；量级见正文表 11-@11.9-2@。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from _diagram import (ACCENT, DATA_EDGE, FS_NAME, FS_SMALL, FS_TEXT, INK, MUTED, NEW_EDGE,
                      arrow, box, dots, finish, label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("11_serving", "ch11b_disagg_timeline.png")

LANES = [("用户", 16.8), ("全局调度器", 12.9), ("Prefill 实例", 8.9), ("网络", 4.8),
         ("Decode 实例", 0.9)]
H = 1.9                    # 方框高度
X0, X1 = 9.4, 61.6         # 泳道的左右端


def step(ax, x, y, n):
    """编号圆点，压在方框左上角，不占方框里的位置。"""
    ax.add_patch(Circle((x, y), 0.72, facecolor=INK, edgecolor="white", lw=1.3, zorder=8))
    ax.text(x, y - 0.03, str(n), fontsize=FS_SMALL, color="white", fontweight="bold",
            ha="center", va="center", zorder=9)


def card(ax, x, y, w, text, kind, n=None):
    box(ax, x, y, w, H, text, kind, fontsize=FS_SMALL)
    if n:
        step(ax, x, y + H, n)


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(11.2, 4.9))
    y_user, y_sched, y_pre, y_net, y_dec = (y for _, y in LANES)

    # 泳道底线与名称
    for name, y in LANES:
        ax.plot([0, X1], [y - 0.95, y - 0.95], color="#d9d8d3", lw=1.0, zorder=0)
        label(ax, 0, y + H / 2, name, fontsize=FS_NAME, ha="left", bold=True)

    # 尾巴：Prefill 已结束而最后几层的 KV 还在路上
    pre_end, tail_end = 41.0, 44.4
    ax.add_patch(Rectangle((pre_end, y_dec - 0.95), tail_end - pre_end,
                           y_user - y_dec + 0.95, facecolor="#e9e6f7", edgecolor="none",
                           zorder=-1))

    # 1. 请求到达，调度器选一对实例
    card(ax, X0, y_user, 6.0, "发出请求", "plain")
    card(ax, X0, y_sched, 7.6, "选一对实例", "neutral", 1)
    arrow(ax, (X0 + 3.0, y_user), (X0 + 3.0, y_sched + H), color=MUTED)
    arrow(ax, (X0 + 5.6, y_sched), (X0 + 5.6, y_pre + H), color=MUTED)
    arrow(ax, (X0 + 1.6, y_sched), (X0 + 1.6, y_dec + H), color=MUTED)

    # 2. Prefill 逐层计算，最后选出首词元
    w, layer_x = 5.2, [13.8, 19.4, 28.4]
    for x, text, n in zip(layer_x, ["第 1 层", "第 2 层", "第 L 层"], (2, None, None)):
        card(ax, x, y_pre, w, text, "data", n)
    dots(ax, 26.5, y_pre + H / 2, color=INK, spread=0.7, r=0.16)
    label(ax, 26.5, y_pre + H + 0.8, "逐层算出 KV", fontsize=FS_SMALL, color=MUTED)
    card(ax, 34.0, y_pre, pre_end - 34.0, "选出首词元", "new")

    # 3. KV 逐层发出：每层算完即发，与后面各层的计算重叠
    net = [(19.4, 6.6, "第 1 层 KV", 3), (26.2, 6.6, "第 2 层 KV", None),
           (35.6, tail_end - 35.6, "第 L 层 KV", None)]
    for (x1, sw, text, n), x0 in zip(net, layer_x):
        card(ax, x1, y_net, sw, text, "data", n)
        arrow(ax, (x0 + w - 0.2, y_pre), (x1 + 1.6, y_net + H), color=DATA_EDGE, lw=1.3)
    dots(ax, 34.2, y_net + H / 2, color=INK, spread=0.7, r=0.16)
    label(ax, 15.0, y_net + H / 2, "算完一层\n就发一层", fontsize=FS_SMALL, color=MUTED)

    # 4. Decode 侧：预分配块、接收 KV、进入运行队列
    card(ax, X0, y_dec, 8.8, "预分配 KV 块", "neutral", 4)
    card(ax, 18.6, y_dec, tail_end - 18.6, "接收 KV，同时照常为别的请求 Decode", "plain")
    dec_x, dw = [44.8, 50.5, 56.2], 5.4
    for x, text, n in zip(dec_x, ["第 2 个", "第 3 个", "第 4 个"], (5, None, None)):
        card(ax, x, y_dec, dw, text, "new", n)

    # 返回用户
    arrow(ax, (37.5, y_pre + H), (37.5, y_user), color=NEW_EDGE, lw=1.8)
    card(ax, 34.5, y_user, 6.0, "首词元", "new")
    for x, text in zip(dec_x, ["第 2 个", "第 3 个", "第 4 个"]):
        arrow(ax, (x + dw / 2, y_dec + H), (x + dw / 2, y_user), color=NEW_EDGE)
        card(ax, x, y_user, dw, text, "new")

    # 标注：TTFT 与“尾巴”
    yt = y_user + H + 0.7
    ax.annotate("", xy=(40.5, yt), xytext=(X0, yt),
                arrowprops=dict(arrowstyle="<|-|>", color=INK, lw=1.2, shrinkA=0, shrinkB=0))
    label(ax, (X0 + 40.5) / 2, yt + 0.95, "TTFT：排队 + Prefill，不含 KV 传输", fontsize=FS_TEXT,
          bold=True)
    label(ax, tail_end, y_dec - 1.95, "紫色区间是传输的尾巴：没被计算遮住，只推迟第 2 个词元",
          fontsize=FS_SMALL, color=ACCENT, ha="center")

    finish(fig, ax, OUTPUT, xlim=(-0.3, X1 + 0.3), ylim=(-1.9, yt + 1.9))


if __name__ == "__main__":
    main()
