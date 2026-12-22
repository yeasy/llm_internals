"""生成 13.2 节插图：各代模型的参数量与训练词元数，以及它们的 D/N。

正文位置：13_decoder_models/13.2_llama.md
输出：13_decoder_models/_images/ch13_tokens_per_param.png

横轴是参数量 N，纵轴是训练词元数 D，两轴都取对数。斜的虚线是 D/N 等值线：
落在同一条线上的模型，每个参数分到的词元数相同。Chinchilla 的约 20 词元/参数画成
加粗的那条，用来读出各代模型离“算力最优”有多远。点线是等算力线 6ND = C。

数值来源：
- GPT-3    : GPT-3 论文表 D.1（174,600M 参数、300B 词元、3.14E+23 FLOPs）
- LLaMA 1  : LLaMA 论文表 2（6.7B/1.0T、65.2B/1.4T）
- Llama 2  : Llama 2 论文正文“We trained on 2 trillion tokens”
- Llama 3  : Llama 3 论文（405B 参数、15.6T 词元、3.8e25 FLOPs；语料约 15T）
- DeepSeek : DeepSeek-V3 技术报告（37B 激活 / 671B 总量、14.8T 词元）
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from _diagram import (ACCENT, DATA_EDGE, FS_NAME, FS_SMALL, FS_TEXT, INK,
                      MUTED, NEW_EDGE, WEIGHT_EDGE)
from _style import image_path, use_cjk_font

OUTPUT = image_path("13_decoder_models", "ch13_tokens_per_param.png")

# (名字, N, D, 颜色, 文字相对点的像素偏移, 水平对齐, 垂直对齐)
MODELS = [
    ("GPT-3 175B", 174.6e9, 300e9, WEIGHT_EDGE, (12, 2), "left", "bottom"),
    ("LLaMA 1 7B", 6.7e9, 1.0e12, DATA_EDGE, (12, 0), "left", "center"),
    ("LLaMA 1 65B", 65.2e9, 1.4e12, DATA_EDGE, (12, -2), "left", "top"),
    ("Llama 2 70B", 70e9, 2.0e12, DATA_EDGE, (-12, 2), "right", "bottom"),
    ("Llama 3 8B", 8.03e9, 15e12, NEW_EDGE, (12, -2), "left", "top"),
    ("Llama 3.1 405B", 405.85e9, 15.6e12, NEW_EDGE, (-12, -2), "right", "top"),
    ("DeepSeek-V3（激活 37B）", 37e9, 14.8e12, ACCENT, (0, 12), "center", "bottom"),
]


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(9.0, 6.0))

    xlo, xhi = 2e9, 3.0e12
    ylo, yhi = 2e11, 1.1e14
    n = np.logspace(np.log10(xlo), np.log10(xhi), 200)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.set_xlabel("参数量 N（对数坐标）", fontsize=FS_TEXT)
    ax.set_ylabel("训练词元数 D（对数坐标）", fontsize=FS_TEXT)
    ax.set_title("每个参数分到多少词元：GPT-3 是 1.7，Llama 3 8B 是 1,868",
                 fontsize=FS_NAME, fontweight="bold", pad=12)
    ax.grid(True, which="major", ls="-", lw=0.4, color="#dddddc", zorder=0)
    ax.tick_params(labelsize=FS_SMALL)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    # 斜率为 1 的线在画面上的实际角度，标签按它旋转，才与线平行
    (x0, y0), (x1, y1) = ax.transData.transform([(1e10, 1e12), (1e11, 1e13)])
    angle = float(np.degrees(np.arctan2(y1 - y0, x1 - x0)))

    # D/N 等值线
    for ratio, bold, x_at in ((20, True, 1.25e11), (200, False, 2.3e11), (2000, False, 1.4e10)):
        ax.plot(n, ratio * n, ls="--", lw=2.2 if bold else 1.0,
                color=ACCENT if bold else MUTED, alpha=1.0 if bold else 0.6, zorder=1)
        text = "D/N = 20（Chinchilla）" if bold else f"D/N = {ratio:,}"
        ax.text(x_at, ratio * x_at * 1.07, text, fontsize=FS_SMALL,
                color=ACCENT if bold else MUTED, rotation=angle,
                rotation_mode="anchor", ha="left", va="bottom", zorder=4)

    # 等算力线 6ND = C
    for c, tag, x_at, va in ((3.14e23, "6ND = 3.1e23", 1.75e10, "top"),
                             (3.8e25, "6ND = 3.8e25", 7.0e11, "top")):
        ax.plot(n, c / (6 * n), ls=":", lw=1.4, color=INK, alpha=0.55, zorder=1)
        ax.text(x_at, c / (6 * x_at) * 0.92, tag, fontsize=FS_SMALL, color=MUTED,
                rotation=-angle, rotation_mode="anchor", ha="left", va=va, zorder=4)

    for name, N, D, color, off, ha, va in MODELS:
        ax.scatter([N], [D], s=110, color=color, edgecolor="white",
                   linewidth=1.5, zorder=5)
        ax.annotate(f"{name}\nD/N = {D / N:,.0f}" if D / N >= 10
                    else f"{name}\nD/N = {D / N:.1f}",
                    xy=(N, D), xytext=off, textcoords="offset points",
                    fontsize=FS_SMALL, color=INK, ha=ha, va=va,
                    linespacing=1.35, zorder=6)

    fig.savefig(OUTPUT, dpi=150, facecolor="white")
    print(f"已写入 {OUTPUT}")


if __name__ == "__main__":
    main()
