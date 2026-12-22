"""生成图 3-5：BatchNorm 与 LayerNorm 在 [B, T, d] 上沿哪个轴求统计量。

正文位置：03_components/3.6_layer_norm.md
输出：03_components/_images/ch03_norm_axes.png

把 [B, T, d] 摊成一张表：每一行是一个词元（B 个样本 × T 个位置），每一列是一个通道。
左图给 LayerNorm/RMSNorm 圈一行，右图给 BatchNorm 圈一列，并标出各自的统计量个数。
"""

from __future__ import annotations

from _canvas import NAME, SMALL, TEXT, TITLE, canvas, card, save, text
from _diagram import ACCENT, DATA_EDGE, MUTED
from _style import image_path, use_cjk_font

OUTPUT = image_path("03_components", "ch03_norm_axes.png")

ROWS = [(s, p) for s in (1, 2) for p in (1, 2, 3)]
NCOL = 6
CW, CH, TOP = 34, 27, 108


def panel(ax, x0, title, mode, count, note):
    cx = x0 + NCOL * CW / 2
    text(ax, cx, 62, title, NAME, bold=True)
    text(ax, cx, TOP - 16, "d 个通道", SMALL, MUTED)
    for i, (s, p) in enumerate(ROWS):
        y = TOP + i * CH
        for j in range(NCOL):
            hit = i == 1 if mode == "ln" else j == 2
            card(ax, x0 + j * CW, y, CW, CH, kind="data", radius=0, lw=0.8,
                 face="#8db9ee" if hit else None)
        text(ax, x0 - 10, y + CH / 2, f"样本 {s} 位置 {p}", SMALL, MUTED, ha="right")
    box = ((x0, TOP + CH, NCOL * CW, CH) if mode == "ln"
           else (x0 + 2 * CW, TOP, CW, len(ROWS) * CH))
    card(ax, x0, TOP, NCOL * CW, len(ROWS) * CH, kind="plain", face="none", edge=DATA_EDGE,
         radius=0, zorder=3)
    card(ax, *box, kind="plain", face="none", edge=ACCENT, lw=2.6, radius=0, zorder=5)
    bottom = TOP + len(ROWS) * CH
    text(ax, cx, bottom + 24, count, TEXT, ACCENT)
    text(ax, cx, bottom + 48, note, SMALL, MUTED)


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(338)
    text(ax, 360, 24, "LayerNorm 圈一行，BatchNorm 圈一列", TITLE, bold=True)
    panel(ax, 108, "LayerNorm、RMSNorm：沿最后一维", "ln",
          "每个词元算一次，共 B × T 次", "LayerNorm 算 (μ, σ)，RMSNorm 只算均方根")
    panel(ax, 470, "BatchNorm：沿批次与位置", "bn",
          "每个通道跨全批算一对 (μ, σ)，共 d 对", "批小、有填充位、推理只有一条时会失真")
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
