"""生成图 2-4：因果掩码前后的注意力权重热力图对比。

正文位置：02_attention/2.4_self_cross_causal.md
输出：02_attention/_images/causal_mask_heatmap.png

分数与掩码的计算固定 `torch.manual_seed(42)`，每次运行结果可复现；
正文 2.4 节引用的第 3 行分数与权重即取自本脚本的输出。位置编号与正文一致，从 1 起。
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from matplotlib.patches import Rectangle

from _canvas import NAME, SMALL, TEXT, TITLE, arrow, canvas, heat, save, text
from _diagram import ACCENT, INK, MUTED
from _style import image_path, use_cjk_font

OUTPUT = image_path("02_attention", "causal_mask_heatmap.png")

SEQ_LEN, D_K = 4, 8
CW, CH, TOP = 62, 42, 108
LEFT_X, RIGHT_X = 70, 424


def compute_weights() -> tuple[torch.Tensor, torch.Tensor]:
    """返回（无掩码权重, 因果掩码后权重）。"""
    torch.manual_seed(42)
    Q = torch.randn(SEQ_LEN, D_K)
    K = torch.randn(SEQ_LEN, D_K)
    torch.randn(SEQ_LEN, D_K)  # V：按固定次序消耗随机数，保证分数可复现

    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(D_K)

    mask = torch.triu(torch.ones(SEQ_LEN, SEQ_LEN), diagonal=1).bool()
    scores_masked = scores.masked_fill(mask, float("-inf"))

    return F.softmax(scores, dim=-1), F.softmax(scores_masked, dim=-1)


def main() -> None:
    use_cjk_font()
    no_mask, masked = compute_weights()
    future = {(i, j) for i in range(SEQ_LEN) for j in range(i + 1, SEQ_LEN)}

    fig, ax = canvas(322)
    text(ax, 360, 24, "遮住未来位置后，权重只在自己和左边重新分配", TITLE, bold=True)
    for x, name, weights, hidden in ((LEFT_X, "无掩码", no_mask, ()),
                                     (RIGHT_X, "加因果掩码", masked, future)):
        text(ax, x + SEQ_LEN * CW / 2, 62, name, NAME, bold=True)
        heat(ax, x, TOP, weights.tolist(), CW, CH, TEXT, masked=hidden)
        for k in range(SEQ_LEN):
            text(ax, x + (k + 0.5) * CW, TOP - 14, f"位置 {k + 1}", SMALL, MUTED)
            text(ax, x - 10, TOP + (k + 0.5) * CH, f"位置 {k + 1}", SMALL, MUTED, ha="right")
        # 正文讲解的第 3 行。
        ax.add_patch(Rectangle((x, TOP + 2 * CH), SEQ_LEN * CW, CH, fill=False,
                               edgecolor=ACCENT, linewidth=2.4, zorder=7))
    arrow(ax, (LEFT_X + 4 * CW + 12, TOP + 2.5 * CH), (RIGHT_X - 56, TOP + 2.5 * CH),
          color=ACCENT, lw=1.8)
    text(ax, 360, 300, "行是 Query 位置，列是 Key 位置；灰色格被屏蔽；紫框是正文讲解的第 3 行", SMALL, INK)
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
