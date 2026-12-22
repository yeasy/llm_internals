"""生成 11.8 节的图：一层 Transformer 在张量并行下的数据流（Llama 3 70B，TP = 2）。

正文位置：11_serving/11.8_multi_gpu_inference.md
输出：11_serving/_images/ch11_8_tp_layer.png

上半幅是注意力子层：Q/K/V 投影按列切（等于按头分给各卡），各卡只对本卡的头、本卡的
KV 缓存做注意力，输出投影 W_O 按行切，得到部分和，all-reduce 相加后两卡都拿到完整输出。
下半幅是 MLP 子层：W_gate、W_up 按列切，SiLU 与逐格相乘在本卡完成，W_down 按行切，
再做一次 all-reduce。每个矩阵画成完整的外框，只把本卡持有的那一半涂色；每卡的形状在
两行下方只写一次，按 Llama 3 70B（d_model = 8192，64 个 Q 头，8 个 K/V 头，每头 128 维，
MLP 中间层 28672）除以 TP = 2 算出。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

from _diagram import (ACCENT, FS_NAME, FS_SMALL, FS_TEXT, KINDS, MASK_EDGE, MUTED, arrow,
                      finish, label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("11_serving", "ch11_8_tp_layer.png")

D, N_H, N_KV, D_H, D_FF, TP = 8192, 64, 8, 128, 28672, 2
Q_W, KV_W, FF_W = N_H * D_H // TP, N_KV * D_H // TP, D_FF // TP

WIDTH = 65.0
# 各列中心：X、列切权重、本卡中间结果、行切权重、部分和、all-reduce、输出
CX = (8.3, 18.2, 31.4, 43.0, 51.0, 56.5, 62.0)
DATA_W, DATA_H, MAT = 5.4, 3.0, 5.0       # 数据外框的宽高、权重外框的边长
LANE = 6.4                                # 相邻两张卡的行距


def matrix(ax, cx, cy, w, h, kind, part=None):
    """画一个矩阵：外框是完整形状，part = (方向, 卡号) 时只涂本卡持有的那一份。"""
    face, edge = KINDS[kind]
    x, y = cx - w / 2, cy - h / 2
    ax.add_patch(Rectangle((x, y), w, h, facecolor="white" if part else face,
                           edgecolor=MASK_EDGE if part else edge, linewidth=1.0 if part else 1.5,
                           linestyle=(0, (3, 2)) if part else "-", zorder=2))
    if part:
        axis, k = part
        if axis == "col":
            x, w = x + k * w / TP, w / TP
        else:
            y, h = y + (TP - 1 - k) * h / TP, h / TP
        ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, linewidth=1.6,
                               zorder=3))


def panel(ax, top, title, mid_head, texts):
    """画一个子层：两行（两张卡）七列，形状写在最下面。top 是标题的 y 坐标。"""
    label(ax, 0.0, top, title, ha="left", fontsize=FS_NAME, bold=True)
    y_head = top - 2.6
    for cx, text in ((CX[1], "列切权重"), (CX[2], mid_head), (CX[3], "行切权重")):
        label(ax, cx, y_head, text, fontsize=FS_TEXT, bold=True)
    label(ax, CX[5], y_head, "all-reduce", fontsize=FS_TEXT, bold=True, color=ACCENT)

    half = (DATA_W, MAT, DATA_W, MAT, DATA_W, 2.6, DATA_W)
    rows = [y_head - 4.4 - k * LANE for k in range(TP)]
    for k, cy in enumerate(rows):
        label(ax, 0.0, cy, f"{k} 号卡", ha="left", fontsize=FS_TEXT, bold=True)
        matrix(ax, CX[0], cy, DATA_W, DATA_H, "data")
        matrix(ax, CX[1], cy, MAT, MAT, "weight", ("col", k))
        matrix(ax, CX[2], cy, DATA_W, DATA_H, "data", ("col", k))
        matrix(ax, CX[3], cy, MAT, MAT, "weight", ("row", k))
        matrix(ax, CX[4], cy, DATA_W, DATA_H, "data")
        matrix(ax, CX[6], cy, DATA_W, DATA_H, "data")
        for a in range(6):
            arrow(ax, (CX[a] + half[a] / 2 + 0.4, cy), (CX[a + 1] - half[a + 1] / 2 - 0.4, cy),
                  color=MUTED)
    # all-reduce：跨两张卡的一根竖条
    ax.add_patch(FancyBboxPatch((CX[5] - 1.3, rows[-1] - 2.0), 2.6, rows[0] - rows[-1] + 4.0,
                                boxstyle="round,pad=0,rounding_size=0.4", facecolor="#e9e6f7",
                                edgecolor=ACCENT, linewidth=2.0, zorder=3))
    label(ax, CX[5], (rows[0] + rows[-1]) / 2, "逐\n格\n相\n加", fontsize=FS_SMALL,
          color=ACCENT)
    y_text = rows[-1] - 3.2
    for cx, text in zip(CX, texts):
        if text:
            label(ax, cx, y_text, text, fontsize=FS_SMALL, va="top")
    return y_text


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(11.4, 7.6))

    bottom = panel(ax, 46.0, "注意力子层：按头分卡", "本卡做注意力", (
        f"X\n[T, {D}]",
        f"$W_Q$ [{D}, {Q_W}]\n$W_K$、$W_V$ [{D}, {KV_W}]",
        f"{N_H // TP} 个 Q 头，{N_KV // TP} 个 K/V 头\n拼接后 [T, {Q_W}]",
        f"$W_O$\n[{Q_W}, {D}]",
        f"部分和\n[T, {D}]", "", f"输出\n[T, {D}]"))
    ax.plot([0.0, WIDTH], [bottom - 5.0] * 2, color="#d9d8d3", lw=1.0)
    bottom = panel(ax, bottom - 7.4, "MLP 子层：按中间层宽度分卡", "本卡逐格运算", (
        f"X\n[T, {D}]",
        f"$W_{{gate}}$、$W_{{up}}$\n[{D}, {FF_W}]",
        f"SiLU 与逐格相乘\n[T, {FF_W}]",
        f"$W_{{down}}$\n[{FF_W}, {D}]",
        f"部分和\n[T, {D}]", "", f"输出\n[T, {D}]"))

    finish(fig, ax, OUTPUT, xlim=(-0.3, WIDTH + 0.3), ylim=(bottom - 4.2, 47.6))


if __name__ == "__main__":
    main()
