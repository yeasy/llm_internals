"""生成图 4-2：RoPE 注意力分数随相对距离的相位变化示例。

正文位置：04_position_encoding/4.3_rope.md
输出：04_position_encoding/_images/rope_decay.png

`apply_rope()` 按 4.3 节的旋转公式实现，分数序列固定
`torch.manual_seed(42)`，故曲线可复现。
"""

from __future__ import annotations

import torch

from _canvas import PX, SMALL, TEXT, TITLE, canvas, chart_axes, save, text
from _diagram import DATA_EDGE, INK, MUTED
from _style import image_path, use_cjk_font

OUTPUT = image_path("04_position_encoding", "rope_decay.png")

D = 64            # 向量维度
MAX_DIST = 512    # 最大相对距离
THETA_BASE = 10000.0

# 频率参数
freqs = 1.0 / (THETA_BASE ** (torch.arange(0, D, 2).float() / D))


def apply_rope(x: torch.Tensor, pos: float) -> torch.Tensor:
    """对向量施加 RoPE 旋转。"""
    x_pairs = x.view(-1, 2)
    angles = pos * freqs
    cos_a, sin_a = torch.cos(angles), torch.sin(angles)
    x_rot = torch.stack([
        x_pairs[:, 0] * cos_a - x_pairs[:, 1] * sin_a,
        x_pairs[:, 0] * sin_a + x_pairs[:, 1] * cos_a
    ], dim=-1)
    return x_rot.flatten()


def scores_by_distance() -> tuple[torch.Tensor, list[float]]:
    """固定查询在位置 0，扫描键所在的相对距离，返回（距离, 点积分数）。"""
    torch.manual_seed(42)
    q = torch.randn(D)
    k = torch.randn(D)

    distances = torch.arange(0, MAX_DIST)
    q_pos0 = apply_rope(q, 0)  # 查询固定在位置 0
    scores = [torch.dot(q_pos0, apply_rope(k, float(dist))).item()
              for dist in distances]
    return distances, scores


def main() -> None:
    use_cjk_font()
    distances, scores = scores_by_distance()
    fig, page = canvas(300)
    text(page, 360, 24, "一对随机向量的分数随距离振荡，并不单调衰减", TITLE, bold=True)
    ax = chart_axes(fig, 58, 52, 644, 190)
    ax.axhline(0, color=MUTED, lw=1.0, ls=(0, (4, 3)))
    ax.plot(distances.numpy(), scores, color=DATA_EDGE, lw=1.4)
    ax.set_xlim(0, MAX_DIST)
    ax.set_yticks([-10, 0, 10, 20])
    ax.set_xlabel("相对距离（词元）", fontsize=TEXT * PX, color=INK)
    ax.set_ylabel("注意力分数（点积）", fontsize=TEXT * PX, color=INK)
    ax.tick_params(labelsize=SMALL * PX)
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
