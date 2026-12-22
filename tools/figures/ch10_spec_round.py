"""生成 10.6 节插图：投机解码的一轮，草稿 4 个、第 3 个被拒。

正文位置：10_inference_optimization/10.6_speculative_decoding.md
输出：10_inference_optimization/_images/ch10_spec_round.png

蓝 = 数据（草稿词元、目标分布），橙 = 模型（权重），青绿 = 本轮确认产出的词元，
灰 = 作废，紫 = 强调。
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from _diagram import ACCENT, FS_TEXT, MUTED, arrow, box, finish, label
from _style import image_path, use_cjk_font

OUTPUT = image_path("10_inference_optimization", "ch10_spec_round.png")
FS = 10.5


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(10.4, 6.4))
    left, cw, gap = 5.5, 3.5, 0.35          # 五列的起点、列宽、间距
    xs = [left + k * (cw + gap) for k in range(5)]
    right = xs[-1] + cw
    rows = [11.2, 8.2, 5.2, 2.2]            # 四行方框的下边界
    h = 1.6

    steps = (("① 草稿模型", "串行 4 次小前向"), ("② 目标模型", "1 次前向，5 个位置"),
             ("③ 逐位验证", "接受概率 min(1, p/q)"), ("④ 本轮产出", "3 个词元"))
    for y, (name, note) in zip(rows, steps):
        label(ax, 0.0, y + h * 0.72, name, fontsize=FS_TEXT, ha="left", bold=True)
        label(ax, 0.0, y + h * 0.25, note, fontsize=FS, ha="left", color=MUTED)

    # 第 1 行：草稿模型
    box(ax, xs[0], rows[0], cw, h, "上一轮末尾\n词元 x", "data", fontsize=FS)
    for k in range(1, 5):
        box(ax, xs[k], rows[0], cw, h, f"草稿 $d_{k}$\n采自 $q_{k}$", "data", fontsize=FS)
        arrow(ax, (xs[k - 1] + cw, rows[0] + h / 2), (xs[k], rows[0] + h / 2))

    # 第 2 行：目标模型一次前向
    box(ax, xs[0], rows[1], right - xs[0], h,
        "输入 [x, $d_1$, $d_2$, $d_3$, $d_4$]，因果掩码；一次读权重，得到 5 个位置的分布", "weight",
        fontsize=FS)
    for k in range(5):
        arrow(ax, (xs[k] + cw / 2, rows[0]), (xs[k] + cw / 2, rows[1] + h), color=MUTED, lw=1.0)

    # 第 3 行：逐位验证
    cells = [
        ("$p_1$ 验 $d_1$\n接受", "new"),
        ("$p_2$ 验 $d_2$\n接受", "new"),
        ("$p_3$ 验 $d_3$\n拒绝", "plain"),
        ("$p_4$ 验 $d_4$\n作废，不再看", "neutral"),
        ("$p_5$\n全部接受时才用", "neutral"),
    ]
    for k, (text, kind) in enumerate(cells):
        box(ax, xs[k], rows[2], cw, h, text, kind, fontsize=FS)
        arrow(ax, (xs[k] + cw / 2, rows[1]), (xs[k] + cw / 2, rows[2] + h), color=MUTED, lw=1.0)

    # 第 4 行：结果
    for k, text in enumerate(("$d_1$", "$d_2$", "$d_3'$\n重采样得到")):
        box(ax, xs[k], rows[3], cw, h, text, "new", fontsize=FS if k == 2 else FS_TEXT)
        arrow(ax, (xs[k] + cw / 2, rows[2]), (xs[k] + cw / 2, rows[3] + h))
    box(ax, xs[3], rows[3], right - xs[3], h, "$d_3$、$d_4$ 位置的 KV 回滚", "neutral", fontsize=FS)

    # 说明单独成段，不与方块混排
    label(ax, 0.0, 1.2,
          "拒绝 $d_3$ 后，从残差分布 norm(max(0, $p_3 - q_3$)) 重采样得到 $d_3'$，下一轮从 $d_3'$ 接着起草",
          fontsize=FS, color=ACCENT, ha="left")
    label(ax, 0.0, 0.35, "目标模型读一遍权重，确认了 3 个词元；普通解码同样的读取只确认 1 个",
          fontsize=FS, ha="left")
    finish(fig, ax, OUTPUT, xlim=(-0.2, right + 0.2), ylim=(-0.2, 13.1))


if __name__ == "__main__":
    main()
