"""生成图 2-2：缩放后的分数经逐行 Softmax 变成注意力权重。

正文位置：02_attention/2.2_scaled_dot_product.md
输出：02_attention/_images/attention_heatmap.png

Q/K/V 与注意力权重的计算与正文那段可运行示例完全一致，此处一并带上，
使本脚本可独立运行。行列编号与正文的矩阵一致，从 1 起。
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from _canvas import NAME, SMALL, TEXT, TITLE, arrow, canvas, cells, heat, save, text
from _diagram import INK, MUTED
from _style import image_path, use_cjk_font

OUTPUT = image_path("02_attention", "attention_heatmap.png")

CW, CH, TOP = 70, 42, 108
SCORE_X, WEIGHT_X = 84, 414


def compute_attention_weights() -> tuple[torch.Tensor, torch.Tensor]:
    """复现 2.2 节示例，返回（缩放后的分数, 注意力权重）。"""
    Q = torch.tensor([[1, 0, 1, 0],
                      [0, 1, 0, 1],
                      [1, 1, 0, 0]], dtype=torch.float32)

    K = torch.tensor([[1, 1, 0, 0],
                      [0, 0, 1, 1],
                      [1, 0, 1, 0]], dtype=torch.float32)

    d_k = Q.size(-1)  # 4
    scores = torch.matmul(Q, K.transpose(-2, -1))
    scaled_scores = scores / math.sqrt(d_k)
    return scaled_scores, F.softmax(scaled_scores, dim=-1)


def main() -> None:
    use_cjk_font()
    scores, weights = compute_attention_weights()

    fig, ax = canvas(268)
    text(ax, 360, 24, "分数越高，分到的权重越多；每一行的权重之和为 1", TITLE, bold=True)
    text(ax, SCORE_X + 1.5 * CW, 62, "缩放后的分数 $S'$", NAME, bold=True)
    text(ax, WEIGHT_X + 1.5 * CW, 62, "注意力权重 $A$", NAME, bold=True)
    for j in range(3):
        for x in (SCORE_X, WEIGHT_X):
            text(ax, x + (j + 0.5) * CW, TOP - 14, f"键 {j + 1}", SMALL, MUTED)
    for i in range(3):
        y = TOP + (i + 0.5) * CH
        text(ax, SCORE_X - 12, y, f"查询 {i + 1}", SMALL, MUTED, ha="right")
        text(ax, WEIGHT_X + 3 * CW + 12, y, f"和为 {weights[i].sum().item():.0f}", SMALL, MUTED,
             ha="left")

    cells(ax, SCORE_X, TOP, scores.tolist(), CW, CH, "data", TEXT, fmt="{:.1f}".format)
    heat(ax, WEIGHT_X, TOP, weights.tolist(), CW, CH, TEXT, fmt="{:.3f}".format)
    mid = TOP + 1.5 * CH
    arrow(ax, (SCORE_X + 3 * CW + 14, mid), (WEIGHT_X - 14, mid), color=INK, lw=1.8)
    text(ax, (SCORE_X + 3 * CW + WEIGHT_X) / 2, mid - 24, "逐行\nSoftmax", TEXT)
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
