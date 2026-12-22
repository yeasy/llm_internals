"""生成 13.2 节插图：GPT-2 块与 Llama 块的逐项差异。

正文位置：13_decoder_models/13.2_llama.md
输出：13_decoder_models/_images/ch13_block_diff.png

左边是 GPT-2 式的块（取值按 GPT-2 论文与 openai-community/gpt2-xl 的 config.json；
GPT-2 已是 Pre-LN，归一化放在子层之前），右边是 Llama 3 8B 的块（Llama 3 论文表 3
与模型 config.json）。

每行一个部件：左边部件名，中间两列是两代的做法，右边写这一处改动换来什么。左列灰色是
原来的做法；右列青绿是改掉的部件，橙色是删掉的偏置项。箭头链只串真正的执行顺序：
输入 -> 归一化 -> 自注意力 -> 归一化 -> MLP（两侧同为 Pre-Norm）。位置编码与偏置项是
两条属性而非流程步骤，画在分隔线下方，不进箭头链。
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from _diagram import (ACCENT, FS_NAME, FS_SMALL, FS_TEXT, MUTED, arrow, box, finish, label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("13_decoder_models", "ch13_block_diff.png")

LX, RX, BW = 6.6, 24.2, 15.4         # 两列方框的左边界与宽
NX = RX + BW + 1.2                   # 右侧说明的左边界
H, PITCH = 3.1, 4.1                  # 方框高与行距

# (部件名, GPT-2 的做法, Llama 的做法, 右列颜色, 换来什么)
FLOW = [
    ("输入", "x[T, 1600]", "x[T, 4096]", "data", ""),
    ("归一化", "LayerNorm", "RMSNorm", "new", "仍在子层之前（Pre-Norm）\n不减均值，也没有偏置"),
    ("自注意力", "MHA\n25 个头各有自己的 K/V", "GQA\n32 个 Q 头共用 8 组 K/V", "new",
     "省的是 KV 缓存。对比 Llama 2 7B，\n每层 K/V 投影 33.6M → 8.4M"),
    ("归一化", "LayerNorm", "RMSNorm", "new", ""),
    ("MLP", "两个矩阵，GELU\nd_ff = 4d = 6,400", "三个矩阵，SwiGLU\nd_ff = 3.5d = 14,336", "new",
     "多一个门控矩阵。同一对比下，\n每层 FFN 135.3M → 176.2M"),
]
ATTRS = [
    ("位置编码", "可学习位置嵌入表\n1,024 × 1,600，加在输入上", "RoPE，逐层作用在 Q/K 上\n不占参数，θ = 500,000",
     "new", "带来相对位置性质；\n直接外推仍会掉点"),
    ("偏置项", "所有线性层都带", "线性层一律不带", "weight", "每层省 3d + d + d_ff + d 个数"),
]


def rows(ax, top, items):
    """自 top 往下逐行画，返回每行方框的下边界。"""
    ys = []
    for k, (part, old, new, kind, note) in enumerate(items):
        y = top - H - k * PITCH
        label(ax, LX - 1.0, y + H / 2, part, fontsize=FS_TEXT, bold=True, ha="right")
        box(ax, LX, y, BW, H, old, "data" if kind == "data" else "neutral", fontsize=FS_SMALL)
        box(ax, RX, y, BW, H, new, kind, fontsize=FS_SMALL)
        if kind != "data":
            arrow(ax, (LX + BW, y + H / 2), (RX, y + H / 2), color=ACCENT, lw=1.4)
        if note:
            label(ax, NX, y + H / 2, note, fontsize=FS_SMALL, color=ACCENT, ha="left")
        ys.append(y)
    return ys


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(11.2, 6.5))
    top = 30.0
    for x, title, sub in ((LX, "GPT-2 块", "48 层，d = 1,600，25 个头"),
                          (RX, "Llama 3 8B 块", "32 层，d = 4,096，32 个头")):
        label(ax, x + BW / 2, top + 2.9, title, fontsize=FS_NAME, bold=True)
        label(ax, x + BW / 2, top + 1.2, sub, fontsize=FS_SMALL, color=MUTED)
    label(ax, NX, top + 2.9, "换来什么", fontsize=FS_NAME, bold=True, ha="left")

    ys = rows(ax, top, FLOW)
    for x in (LX, RX):
        for y in ys[:-1]:
            arrow(ax, (x + BW / 2, y), (x + BW / 2, y - PITCH + H), color=MUTED, lw=1.4)

    y_sep = ys[-1] - 1.1
    ax.plot([0, 60], [y_sep, y_sep], color="#d9d8d3", lw=1.0, zorder=0)
    label(ax, 0, y_sep - 1.0, "以下两项是块的属性，不在执行顺序里", fontsize=FS_SMALL, color=MUTED,
          ha="left")
    ys = rows(ax, y_sep - 2.0, ATTRS)
    finish(fig, ax, OUTPUT, xlim=(-0.3, 60.6), ylim=(ys[-1] - 0.3, top + 4.2))


if __name__ == "__main__":
    main()
