"""生成 8.4 节的示意图：LoRA 旁路的形状、冻结/可训练分区与显存去向。

正文位置：08_alignment/8.4_peft.md
输出：08_alignment/_images/ch08_lora_bypass.png

上：一个线性层的数据流，按行向量写法标出每个矩阵的形状（Llama 3 8B 的
`W_Q`，d = 4096、r = 16）。灰色是冻结权重，橙色是可训练权重，蓝色是数据。
下：同一层里三份显存各归谁，说明冻结基座省掉的是梯度与优化器状态，激活仍要预留。
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from _diagram import (ACCENT, DATA_EDGE, FS_NAME, FS_SMALL, FS_TEXT, INK, MUTED, arrow, box, finish,
                      label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("08_alignment", "ch08_lora_bypass.png")


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(10.4, 6.2))

    label(ax, 0.0, 12.6, "一个线性层加上 LoRA 旁路（Llama 3 8B 的 W_Q，d = 4096，r = 16）",
          ha="left", fontsize=FS_NAME, bold=True)

    # 主干与旁路同宽、左右对齐；W_0 是一整块，A、B 是两条窄边。
    ym, yw, yb, h = 8.1, 9.7, 6.5, 1.4
    x_c = box(ax, 0.0, ym, 2.6, h, "输入 x\n[1, 4096]", kind="data")
    w_c = box(ax, 3.9, yw, 7.9, h, "$W_0$（冻结）\n[4096, 4096]", kind="neutral")
    a_c = box(ax, 3.9, yb, 2.75, h, "A（可训练）\n[4096, 16]", kind="weight")
    v_c = box(ax, 7.2, yb, 1.3, h, "v\n[1, 16]", kind="data", fontsize=FS_SMALL)
    b_c = box(ax, 9.05, yb, 2.75, h, "B（可训练）\n[16, 4096]", kind="weight")
    add_c = (13.1, ym + h / 2)
    ax.add_patch(plt.Circle(add_c, 0.5, facecolor="white", edgecolor=INK, linewidth=1.5, zorder=3))
    label(ax, *add_c, "+", fontsize=18)
    y_c = box(ax, 14.7, ym, 2.6, h, "输出 y\n[1, 4096]", kind="data")

    for c in (w_c, a_c):
        arrow(ax, (2.6, x_c[1]), (3.9, c[1]), color=DATA_EDGE)
    arrow(ax, (6.65, a_c[1]), (7.2, v_c[1]), color=DATA_EDGE)
    arrow(ax, (8.5, v_c[1]), (9.05, b_c[1]), color=DATA_EDGE)
    arrow(ax, (11.8, w_c[1]), (12.75, add_c[1] + 0.36), color=DATA_EDGE)
    arrow(ax, (11.8, b_c[1]), (12.75, add_c[1] - 0.36), color=DATA_EDGE)
    arrow(ax, (13.6, add_c[1]), (14.7, y_c[1]), color=DATA_EDGE)

    label(ax, w_c[0], yw + h + 0.45, "主干：2 × 4096 × 4096 ≈ 3,355 万次运算",
          fontsize=FS_SMALL, color=MUTED)
    label(ax, w_c[0], yb - 0.45, "旁路：4 × 4096 × 16 ≈ 26 万次运算，占主干 0.78%",
          fontsize=FS_SMALL, color=MUTED)
    label(ax, 14.6, 10.7, "$y = xW_0 + \\frac{\\alpha}{r}\\,xAB$", fontsize=FS_NAME, color=ACCENT)

    # 下半：显存分区
    label(ax, 0.0, 4.55, "这一层的显存各归谁", ha="left", fontsize=FS_NAME, bold=True)
    items = (("$W_0$ 的权重\n冻结，仍要读", "neutral", 2 * 4096 * 4096 / 1e6),
             ("$W_0$ 的梯度与\n优化器状态", "plain", 0.0),
             ("A、B 的权重、梯度\n与优化器状态", "weight", 16 * 2 * 4096 * 16 / 1e6),
             ("前向激活\nLoRA 也要保存", "data", None))
    for i, (txt, kind, mb) in enumerate(items):
        c = box(ax, i * 4.4, 2.1, 4.1, 1.7, txt, kind=kind)
        if mb is None:
            note = "按全参微调估算"
        elif mb == 0.0:
            note = "不再保存"
        else:
            note = f"{mb:.2f} MB"
        label(ax, c[0], 1.6, note, fontsize=FS_TEXT, color=ACCENT if mb == 0.0 else INK,
              bold=mb is not None)

    finish(fig, ax, OUTPUT, xlim=(-0.2, 17.5), ylim=(1.1, 13.1))


if __name__ == "__main__":
    main()
