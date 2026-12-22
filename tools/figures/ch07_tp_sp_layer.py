"""生成 7.3 节的图：一层 Transformer 里张量并行的通信位置，以及叠加序列并行之后的变化。

正文位置：07_distributed_training/7.3_model_tensor_parallel.md
输出：07_distributed_training/_images/ch07_tp_sp_layer.png

注意力与 MLP 两个子层的结构相同，图中只画一个，上下两行按列对齐，便于比较。
上行：只用张量并行。子层被一对算子夹住：
  f 前向不通信、反向 AllReduce；g 前向 AllReduce、反向不通信。
  子层内部的激活按 t 切分，LayerNorm、dropout 与残差上的激活仍是每卡一份完整的 [s, b, h]。
下行：再加序列并行。g 的位置换成 Reduce-Scatter（反向 All-Gather），f 的位置换成 All-Gather（反向 Reduce-Scatter），
  圆圈内直接写前向的原语 AG / RS，
  LayerNorm 与 dropout 区域的激活沿序列维切成 [s/t, b, h]。
  一次 AllReduce = 一次 Reduce-Scatter + 一次 All-Gather，所以通信字节数不变。
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from _diagram import ACCENT, FS_NAME, FS_TEXT, FS_TITLE, INK, MUTED, arrow, box, finish, label
from _style import image_path, use_cjk_font

OUTPUT = image_path("07_distributed_training", "ch07_tp_sp_layer.png")

BH = 2.2                # 方框高度
OPR = 0.85              # 通信算子圆圈的半径
GAP = 1.05              # 相邻两个图形之间的箭头长度
SIDE_W, TP_W = 4.1, 6.0


def row(ax, top, title, sp: bool):
    """画一行：LayerNorm → 通信 → 子层 → 通信 → dropout 与残差；返回右边界。"""
    label(ax, 0.0, top + 2.35, title, ha="left", fontsize=FS_TITLE - 1, bold=True)
    y = top - BH
    ym = y + BH / 2
    outer = "[s/t, b, h]" if sp else "[s, b, h]"
    items = (("norm", "LayerNorm", outer), ("f", "", ""),
             # MLP 中间层按 GPT 类的 4 倍宽标注，与表 7-8 一致。
             ("tp", "子层内的矩阵乘\n输入侧列切，输出侧行切", "[s, b, h/t]，MLP 中间层 [s, b, 4h/t]"),
             ("g", "", ""), ("norm", "dropout + 残差", outer))
    x = 0.0
    for kind, text, shape in items:
        if x > 0:
            arrow(ax, (x - GAP, ym), (x, ym))
        if kind in ("f", "g"):
            # Megatron 序列并行论文把这两个算子记作 g 与 g-bar，与上行的 g 重名；
            # 图中直接写前向的通信原语，避免混淆。
            if sp:
                fw, bw = ("AG", "RS") if kind == "f" else ("RS", "AG")
                name = fw
            else:
                fw, bw = ("不通信", "AllReduce") if kind == "f" else ("AllReduce", "不通信")
                name = kind
            cx = x + OPR
            ax.add_patch(plt.Circle((cx, ym), OPR, facecolor="white", edgecolor=ACCENT,
                                    linewidth=2.2, zorder=3))
            label(ax, cx, ym, name, fontsize=FS_NAME, color=ACCENT, bold=True)
            label(ax, cx, top + 1.15, f"前向 {fw}", fontsize=FS_TEXT, color=INK)
            label(ax, cx, top + 0.42, f"反向 {bw}", fontsize=FS_TEXT, color=MUTED)
            x += 2 * OPR + GAP
        else:
            w = TP_W if kind == "tp" else SIDE_W
            box(ax, x, y, w, BH, text, "weight" if kind == "tp" else "data", fontsize=FS_TEXT)
            changed = sp and kind == "norm"
            label(ax, x + w / 2, y - 0.5, shape, fontsize=FS_TEXT, bold=changed,
                  color=ACCENT if changed else MUTED)
            x += w + GAP
    return x - GAP


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(9.8, 5.8))
    right = row(ax, 9.6, "只用张量并行：每个子层前向、反向各 1 次 AllReduce", sp=False)
    row(ax, 3.2, "再加序列并行：AllReduce 拆成 Reduce-Scatter（RS）与 All-Gather（AG）", sp=True)
    label(ax, 0.0, -0.75,
          "通信字节数不变；蓝色部分的激活从每卡一整份降到 1/t",
          ha="left", fontsize=FS_TEXT, color=ACCENT)
    finish(fig, ax, OUTPUT, xlim=(-0.2, right + 0.2), ylim=(-1.3, 12.5))


if __name__ == "__main__":
    main()
