"""生成 5.4 节插图：幂律在 log-log 下何时是直线，以及 IsoFLOP 剖面。

正文位置：05_pretraining/5.4_data_scaling.md
输出：05_pretraining/_images/ch05_scaling_curves.png

左图用 Chinchilla 论文正文公布的一组系数，右图用 arXiv 2404.10102 的重拟合系数
（原因见系数定义处的注释）。

左：固定 D = 1.4T，画 L(N) 与 A / N^0.34。固定 D 时 B / D^0.28 也是常数，
    所以减去 E 还不够直；把全部与 N 无关的项都减掉，才得到斜率 -0.34 的直线。
右：把 D = C / (6N) 代回去，对三个算力预算各画一条 IsoFLOP 剖面，
    标出抛物线最低点，即该预算下的计算最优配比。
"""

from __future__ import annotations

import numpy as np

from _canvas import NAME, PX, SMALL, TITLE, canvas, chart_axes, save, text
from _diagram import ACCENT, DATA_EDGE, INK, MUTED, NEW_EDGE, WEIGHT_EDGE
from _style import image_path, use_cjk_font

OUTPUT = image_path("05_pretraining", "ch05_scaling_curves.png")

# 左图：Chinchilla 论文正文公布的一组系数。
E, A, B, ALPHA, BETA = 1.69, 406.4, 410.7, 0.34, 0.28
# 右图：arXiv 2404.10102 复现该文 Approach 3 后重拟合的一组系数。用它是因为
# 正文公布的那一组已知偏差较大，反解出的最优配比与论文自己用的 20 词元/参数不符。
E2, A2, B2, ALPHA2, BETA2 = 1.8172, 482.01, 2085.43, 0.3478, 0.3658


def loss(n, d):
    return E + A / n ** ALPHA + B / d ** BETA


def loss_refit(n, d):
    return E2 + A2 / n ** ALPHA2 + B2 / d ** BETA2


def main() -> None:
    use_cjk_font()
    fig, page = canvas(372)
    text(page, 360, 24, "减掉全部常数项才得到直线；算力固定时损失有最低点", TITLE, bold=True)

    # ---------------- 左：L 弯、L - E 也弯、只剩参数项才直 ----------------
    text(page, 193, 60, "同一条幂律，三种画法", NAME, bold=True)
    ax = chart_axes(fig, 58, 80, 270, 236)
    n = np.logspace(7, 12, 300)
    d_fixed = 1.4e12
    total = loss(n, d_fixed)
    data_term = B / d_fixed ** BETA
    ax.axhline(E, color=MUTED, lw=1.0, ls=":")
    ax.axhline(data_term, color=MUTED, lw=1.0, ls=":")
    ax.plot(n, total, color=DATA_EDGE, lw=2.4)
    ax.plot(n, total - E, color=NEW_EDGE, lw=2.4)
    ax.plot(n, A / n ** ALPHA, color=ACCENT, lw=2.4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e7, 1e12)
    ax.set_ylim(0.025, 8)
    text(ax, 9e11, 3.1, "$L$：压平到常数项之和", SMALL, DATA_EDGE, ha="right")
    text(ax, 9e11, 1.2, "E = 1.69，拟合下限", SMALL, MUTED, ha="right")
    text(ax, 9e11, 0.42, f"$L-E$：压平到 {data_term:.3f}", SMALL, NEW_EDGE, ha="right")
    text(ax, 1.4e7, 0.1, "$A/N^{0.34}$：直线，\n斜率 −0.34", SMALL, ACCENT, ha="left")
    ax.set_yticks([0.03, 0.1, 0.3, 1, 3], ["0.03", "0.1", "0.3", "1", "3"])
    ax.set_xticks([1e7, 1e8, 1e9, 1e10, 1e11, 1e12], ["1e7", "1e8", "1e9", "1e10", "1e11", "1e12"])
    ax.minorticks_off()
    ax.set_xlabel("参数量 N", fontsize=SMALL * PX, color=INK)
    ax.set_ylabel("损失（nat/词元，对数）", fontsize=SMALL * PX, color=INK)

    # ---------------- 右：IsoFLOP 剖面 ----------------
    text(page, 566, 60, "三个算力预算下的 IsoFLOP 剖面", NAME, bold=True)
    ax = chart_axes(fig, 426, 80, 280, 236)
    budgets = ((1e21, DATA_EDGE, (3.2e9, 2.58)), (1e23, NEW_EDGE, (8e10, 2.27)),
               (1e25, WEIGHT_EDGE, (2.5e9, 1.90)))
    for c, color, (tx, ty) in budgets:
        nn = np.logspace(8, 12.4, 2000)
        dd = c / (6 * nn)
        ll = loss_refit(nn, dd)
        ax.plot(nn, ll, color=color, lw=2.4)
        k = int(np.argmin(ll))
        ax.plot([nn[k]], [ll[k]], "o", color=color, ms=8, mec="white", mew=1.4, zorder=5)
        text(ax, tx, ty, f"C = 1e{int(np.log10(c))}\n{dd[k] / nn[k]:.0f} 词元/参数", SMALL, color)
    ax.set_xscale("log")
    ax.set_xlim(1e8, 10 ** 12.4)
    ax.set_ylim(1.75, 3.5)
    ax.set_yticks([2.0, 2.5, 3.0, 3.5])
    ax.set_xticks([1e8, 1e9, 1e10, 1e11, 1e12], ["1e8", "1e9", "1e10", "1e11", "1e12"])
    ax.minorticks_off()
    ax.set_xlabel("参数量 N（数据量 D = C / 6N）", fontsize=SMALL * PX, color=INK)
    ax.set_ylabel("损失（nat/词元）", fontsize=SMALL * PX, color=INK)
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
