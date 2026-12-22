"""生成 14.5 节的图：Agent 循环里上下文怎样逐轮变长，前缀缓存省掉了哪一块。

正文位置：14_future_trends/14.5_agent_tool_use.md
输出：14_future_trends/_images/ch14a_agent_context.png

设定：工具定义 10,000 词元（50 个工具，每个约 200 词元），此后每轮新增 2,048
词元（模型的调用片段加工具回灌的结果）。左图画前 6 轮的上下文构成；右图把 30 轮
的预填充总量画成两根柱子。数值如下：
  无缓存 sum_{k=1..30}(10000 + 2048k) = 300,000 + 952,320 = 1,252,320 词元；
  全命中 2048 * 30 = 61,440 词元；比值 20.4。
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from _diagram import (ACCENT, FS_NAME, FS_SMALL, FS_TEXT, INK, MUTED, box, finish, label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("14_future_trends", "ch14a_agent_context.png")

ROUNDS = 6
PER_ROUND = 2048
TOOLS = 10000
UNIT = 0.00105          # 词元 -> 绘图单位
X0, RH, PITCH = 5.2, 2.0, 2.8


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    top = 23.6

    # ---------- 左：每轮的输入 ----------
    label(ax, 0, top + 1.8, "每一轮都要把前面所有内容重新读一遍", ha="left", fontsize=FS_NAME,
          bold=True)
    w_tools, w_new = TOOLS * UNIT, PER_ROUND * UNIT
    for r in range(1, ROUNDS + 1):
        y = top - (r - 1) * PITCH - RH
        label(ax, X0 - 0.8, y + RH / 2, f"第 {r} 轮", ha="right", fontsize=FS_SMALL)
        cached = (r - 1) * w_new
        box(ax, X0, y, w_tools, RH, "工具定义 1 万" if r == 1 else "", "weight",
            fontsize=FS_SMALL, rounded=False)
        if cached:
            box(ax, X0 + w_tools, y, cached, RH,
                f"{(r - 1) * PER_ROUND:,}" if r > 2 else "", "data", fontsize=FS_SMALL,
                rounded=False)
        box(ax, X0 + w_tools + cached, y, w_new, RH, "", "new", rounded=False)
        label(ax, X0 + w_tools + cached + w_new + 0.8, y + RH / 2,
              f"{TOOLS + r * PER_ROUND:,} 词元", ha="left", fontsize=FS_SMALL, color=MUTED)
    ybot = top - ROUNDS * PITCH
    x = X0
    for kind, text, step in (("weight", "工具定义", 7.6), ("data", "前几轮的内容", 9.6),
                             ("new", "本轮新增 2,048", 0)):
        box(ax, x, ybot - 1.0, 1.5, 1.1, "", kind, rounded=False, lw=1.2)
        label(ax, x + 2.0, ybot - 0.45, text, fontsize=FS_SMALL, ha="left")
        x += step
    label(ax, X0, ybot - 2.9, "橙、蓝两段合起来是上一轮的全部输入，命中前缀缓存就不必重算。",
          ha="left", fontsize=FS_SMALL, color=ACCENT)
    label(ax, X0, ybot - 4.6, "等工具返回时引擎并不挂起请求，下一轮带着更长的前缀重新进入。",
          ha="left", fontsize=FS_SMALL, color=INK)

    # ---------- 右：30 轮的预填充总量 ----------
    bx, bw, base = 42.0, 6.6, ybot - 2.4
    label(ax, bx - 1.0, top + 1.8, "30 轮的预填充总量（词元）", ha="left", fontsize=FS_NAME, bold=True)
    no_cache = sum(TOOLS + k * PER_ROUND for k in range(1, 31))
    full_hit = PER_ROUND * 30
    scale = (top - 1.6 - base) / no_cache
    for i, (name, val, kind) in enumerate(
            [("无前缀缓存", no_cache, "data"), ("前缀全命中", full_hit, "new")]):
        x = bx + i * 9.4
        box(ax, x, base, bw, val * scale, "", kind, rounded=False)
        label(ax, x + bw / 2, base + val * scale + 0.9, f"{val:,}", fontsize=FS_NAME, bold=True)
        label(ax, x + bw / 2, base - 1.0, name, fontsize=FS_TEXT)
    label(ax, bx + 9.4 + bw / 2, base + full_hit * scale + 2.8,
          f"相差 {no_cache / full_hit:.1f} 倍", fontsize=FS_TEXT, color=ACCENT, bold=True)
    finish(fig, ax, OUTPUT, xlim=(-0.3, 60.3), ylim=(ybot - 5.5, top + 3.0))


if __name__ == "__main__":
    main()
