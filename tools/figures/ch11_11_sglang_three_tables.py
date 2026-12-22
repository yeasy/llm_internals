"""生成 11.11 节插图：SGLang 里前缀树、req_to_token 与 KV 池三张表怎样接在一起。

正文位置：11_serving/11.11_sglang_internals.md
输出：11_serving/_images/ch11_11_sglang_three_tables.png

画的是正文算例中“请求 B 的 Prefill 结束”那一刻：A 已结束，它的 1,700 个槽位留在树里；
B 与 A 共享 1,200 个词元的系统提示，B 在 req_to_token 里的那一行前 1,200 格抄自树节点
的 value，后 180 格是本次新分配的槽位。共享靠的是两处出现同一批整数，KV 本身不复制。

三张表自上而下排列，左侧是表名，同一段槽位在三张表里用同一种颜色。
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from _diagram import (DATA_EDGE, FS_NAME, FS_SMALL, FS_TEXT, MUTED, NEW_EDGE, arrow, box, dots,
                      finish, label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("11_serving", "ch11_11_sglang_three_tables.png")

WIDTH = 60.0
X0 = 14.0                                   # 左侧表名与右侧图形的分界


def heading(ax, y, title, note):
    label(ax, 0.0, y + 1.5, title, ha="left", fontsize=FS_NAME, bold=True)
    label(ax, 0.0, y - 1.2, note, ha="left", fontsize=FS_SMALL, color=MUTED)


def node(ax, x, y, text, kind):
    box(ax, x, y, 11.5, 5.4, text, kind, fontsize=FS_SMALL)


def tree(ax, y):
    """根在左、叶在右；返回系统提示节点的中心横坐标与下边界。"""
    up, low, mid = y + 1.0, y - 6.0, y - 2.5
    heading(ax, y, "① 前缀树", "节点记录槽位下标\n与引用锁计数")
    box(ax, X0, mid + 1.6, 3.4, 2.2, "根", "plain", fontsize=FS_SMALL)
    xs, xa, xo = X0 + 5.6, X0 + 20.2, X0 + 34.5
    node(ax, xs, mid, "系统提示 1,200\n槽位 0..1199\nlock_ref = 1", "data")
    node(ax, xa, up, "A 的用户段 300\n槽位 1200..1499\nlock_ref = 0", "neutral")
    node(ax, xo, up, "A 的输出 200\n槽位 1500..1699\nlock_ref = 0", "neutral")
    node(ax, xa, low, "B 的用户段 180\n槽位 1700..1879\nlock_ref = 1", "new")
    ym = mid + 2.7
    arrow(ax, (X0 + 3.4, ym), (xs, ym))
    arrow(ax, (xs + 11.5, ym + 0.9), (xa, up + 2.2))
    arrow(ax, (xs + 11.5, ym - 0.9), (xa, low + 3.2))
    arrow(ax, (xa + 11.5, up + 2.7), (xo, up + 2.7))
    label(ax, xo, low + 2.7, "A 的两段无人引用，\n槽位不足时先淘汰", ha="left", fontsize=FS_SMALL,
          color=MUTED)
    return xs + 5.75, mid


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(11.0, 6.2))

    # ---------------- ① 前缀树 ----------------
    x_sys, y_sys = tree(ax, 24.0)

    # ---------------- ② 请求行 ----------------
    y2, h = 10.4, 2.8
    heading(ax, y2 + h / 2, "② req_to_token", "B 的一行：第 j 列\n是位置 j 的槽位")
    box(ax, X0, y2, 24.0, h, "0   1   2   …   1199", "data", fontsize=FS_TEXT, rounded=False)
    box(ax, X0 + 24.0, y2, 14.0, h, "1700   …   1879", "new", fontsize=FS_TEXT, rounded=False)
    box(ax, X0 + 38.0, y2, 8.0, h, "未用", "plain", fontsize=FS_SMALL, rounded=False,
        color=MUTED)
    arrow(ax, (x_sys, y_sys), (x_sys, y2 + h), color=DATA_EDGE, lw=2.0)
    label(ax, x_sys - 0.7, y2 + h + 2.4, "命中 1,200：\n抄入下标", ha="right", fontsize=FS_SMALL,
          color=DATA_EDGE)
    label(ax, X0 + 31.0, y2 + h + 1.2, "未命中 180：新分配槽位", fontsize=FS_SMALL, color=NEW_EDGE)

    # ---------------- ③ KV 池 ----------------
    y3 = 2.0
    heading(ax, y3 + h / 2, "③ KV 池", "每层一块 K、V，\n一行是一个槽位")
    x = X0
    for w, text, kind in ((16.0, "0..1199", "data"), (9.0, "1200..1499", "neutral"),
                          (9.0, "1500..1699", "neutral"), (9.0, "1700..1879", "new"),
                          (3.0, "", "plain")):
        box(ax, x, y3, w, h, text, kind, fontsize=FS_SMALL, rounded=False)
        x += w
    dots(ax, x - 1.5, y3 + h / 2, color=MUTED, spread=0.7, r=0.16)
    arrow(ax, (X0 + 8.0, y2), (X0 + 8.0, y3 + h), color=DATA_EDGE, lw=2.0)
    arrow(ax, (X0 + 36.0, y2), (X0 + 38.5, y3 + h), color=NEW_EDGE, lw=2.0)
    label(ax, X0 + 22.0, (y2 + y3 + h) / 2, "注意力内核按这一行的下标取 K、V", fontsize=FS_SMALL,
          color=MUTED)
    label(ax, X0 + 8.0, y3 - 1.2, "A 写入，B 直接读", fontsize=FS_SMALL, color=DATA_EDGE)
    label(ax, X0 + 25.0, y3 - 1.2, "A 留下，可淘汰", fontsize=FS_SMALL, color=MUTED)
    label(ax, X0 + 38.5, y3 - 1.2, "B 写入", fontsize=FS_SMALL, color=NEW_EDGE)

    finish(fig, ax, OUTPUT, xlim=(-0.3, WIDTH + 0.3), ylim=(-0.2, 30.8))


if __name__ == "__main__":
    main()
