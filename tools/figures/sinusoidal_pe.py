"""生成图 4-1：正弦位置编码的频率分解可视化。

正文位置：04_position_encoding/4.1_sinusoidal.md
输出：04_position_encoding/_images/sinusoidal_pe_visualization.png

PE 矩阵的构造与正文保留的那段代码一致，此处一并带上，使本脚本可独立运行。
"""

from __future__ import annotations

import math

import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

from _canvas import NAME, PX, SMALL, TITLE, canvas, chart_axes, save, text
from _diagram import DATA_EDGE, INK, MUTED, WEIGHT_EDGE
from _style import image_path, use_cjk_font

OUTPUT = image_path("04_position_encoding", "sinusoidal_pe_visualization.png")

D_MODEL = 64   # 编码维度
MAX_POS = 100  # 位置数量


def sinusoidal_pe(d_model: int = D_MODEL, max_pos: int = MAX_POS) -> torch.Tensor:
    """构造正弦位置编码矩阵（与 4.1 节正文同一段代码）。"""
    pe = torch.zeros(max_pos, d_model)
    position = torch.arange(0, max_pos).unsqueeze(1).float()
    div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                         -(math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)  # 偶数列
    pe[:, 1::2] = torch.cos(position * div_term)  # 奇数列
    return pe


def main() -> None:
    use_cjk_font()
    pe = sinusoidal_pe()
    fig, page = canvas(344)
    text(page, 360, 24, "列号越小，数值随位置变化越快", TITLE, bold=True)

    # 左：编码矩阵，蓝为 +1、白为 0、橙为 -1。
    text(page, 190, 58, "PE 矩阵：64 列 × 100 个位置", NAME, bold=True)
    cmap = LinearSegmentedColormap.from_list("pe", [WEIGHT_EDGE, "#ffffff", DATA_EDGE])
    ax = chart_axes(fig, 50, 78, 280, 212)
    ax.imshow(pe.numpy().T, aspect="auto", cmap=cmap, origin="lower", vmin=-1, vmax=1)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_yticks([0, 10, 20, 30, 40, 50, 60])
    ax.set_xlabel("位置", fontsize=SMALL * PX, color=INK)
    ax.set_ylabel("列号", fontsize=SMALL * PX, color=INK)
    bar = chart_axes(fig, 340, 78, 9, 212)
    bar.imshow(np.linspace(-1, 1, 200)[:, None], aspect="auto", cmap=cmap, origin="lower",
               extent=(0, 1, -1, 1))
    bar.yaxis.tick_right()
    bar.set_yticks([-1, 0, 1])
    bar.set_xticks([])

    # 右：取四列画波形，自下而上列号增大，与左图的纵向一致。
    text(page, 588, 58, "取四列看波形", NAME, bold=True)
    for k, ch in enumerate((30, 20, 10, 0)):
        y = 78 + k * 56
        freq = 1.0 / (10000 ** (ch / D_MODEL))
        ax = chart_axes(fig, 486, y, 222, 44)
        ax.axhline(0, color="#dcdbd6", lw=0.8)
        ax.plot(pe[:, ch].numpy(), color=DATA_EDGE, lw=1.8)
        ax.set_xlim(0, MAX_POS - 1)
        ax.set_ylim(-1.15, 1.15)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(k == 3)
        ax.set_xticks([0, 20, 40, 60, 80] if k == 3 else [])
        text(page, 476, y + 22, f"第 {ch} 列\n频率 {freq:.4f}", SMALL, INK, ha="right")
    text(page, 597, 318, "位置", SMALL, INK)
    text(page, 476, 318, "纵轴都是 −1 到 1", SMALL, MUTED, ha="right")
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
