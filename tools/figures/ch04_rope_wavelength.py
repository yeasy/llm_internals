"""生成图 4-3：RoPE 的波长谱、临界维度，以及三种缩放各自改动了哪些频率。

正文位置：04_position_encoding/4.3_rope.md
输出：04_position_encoding/_images/ch04_rope_wavelength.png

左图按 d_h = 128 画出 64 对频率的波长 lambda_i = 2*pi*b^(2i/d_h)，并用一条水平线
标出训练长度；线以上的那些对在整个训练长度内转不满一圈，只覆盖圆周上的一段弧。
右图画每种缩放把第 i 对的波长拉长了多少倍，可直接读出它改动了哪一段频率。

运行时打印越线对数、换底结果与原样保留的对数，供正文与表 4-5 核对。
"""

from __future__ import annotations

import numpy as np

from _canvas import NAME, PX, SMALL, TITLE, canvas, chart_axes, save, text
from _diagram import ACCENT, DATA_EDGE, INK, MUTED, NEW_EDGE, WEIGHT_EDGE
from _style import image_path, use_cjk_font

OUTPUT = image_path("04_position_encoding", "ch04_rope_wavelength.png")

D_H = 128          # 每个注意力头的宽度，Llama 系为 128
N_PAIR = D_H // 2  # 64 对二维子空间
L_TRAIN = 8192     # Llama 3 预训练上下文长度
FACTOR = 8.0       # 扩展倍数 s


def wavelengths(base: float) -> np.ndarray:
    i = np.arange(N_PAIR)
    return 2 * np.pi * base ** (2 * i / D_H)


def llama3_wavelengths(base: float, factor: float = FACTOR,
                       low_freq_factor: float = 1.0,
                       high_freq_factor: float = 4.0,
                       old_context: int = 8192) -> np.ndarray:
    """复刻 meta-llama/llama-models 里 apply_scaling() 的分段规则。"""
    wl = wavelengths(base)
    freq = 1.0 / wl
    low_wl, high_wl = old_context / low_freq_factor, old_context / high_freq_factor
    new_freq = np.where(wl > low_wl, freq / factor, freq)
    smooth = (old_context / wl - low_freq_factor) / (high_freq_factor - low_freq_factor)
    mid = (wl >= high_wl) & (wl <= low_wl)
    new_freq = np.where(mid, (1 - smooth) * new_freq / factor + smooth * new_freq, new_freq)
    return 1.0 / new_freq


def main() -> None:
    use_cjk_font()
    fig, page = canvas(376)
    text(page, 360, 24, "低频对在训练中转不满一圈，三种缩放改动的频段各不相同", TITLE, bold=True)
    idx = np.arange(N_PAIR)

    # ---- 左图：两个 base 的波长谱与临界维度 ----
    text(page, 200, 60, "每一对频率的波长", NAME, bold=True)
    ax = chart_axes(fig, 62, 80, 276, 242)
    wl_small, wl_big = wavelengths(1e4), wavelengths(5e5)
    top = 1e9
    ax.axhspan(L_TRAIN, top, color=ACCENT, alpha=0.07, lw=0)
    ax.semilogy(idx, wl_small, color=DATA_EDGE, lw=2.4)
    ax.semilogy(idx, wl_big, color=WEIGHT_EDGE, lw=2.4)
    ax.axhline(L_TRAIN, color=ACCENT, ls=(0, (5, 3)), lw=1.6)

    n_small = int((wl_small > L_TRAIN).sum())
    n_big = int((wl_big > L_TRAIN).sum())
    text(ax, 1, 9e7, f"虚线以上：训练中转不满一圈\nb = 10,000 有 {n_small}/64 对\n"
         f"b = 500,000 有 {n_big}/64 对", SMALL, ACCENT, ha="left", spacing=1.5)
    text(ax, 1, L_TRAIN * 2.0, "训练长度 8,192", SMALL, ACCENT, ha="left")
    text(ax, 42, 4.5e5, "b = 500,000", SMALL, WEIGHT_EDGE, ha="right")
    text(ax, 63, 7e2, "b = 10,000", SMALL, DATA_EDGE, ha="right")
    ax.set_ylim(3, top)
    ax.set_yticks([1e1, 1e3, 1e5, 1e7, 1e9], ["10", "1e3", "1e5", "1e7", "1e9"])
    ax.minorticks_off()
    ax.set_ylabel("波长（词元，对数）", fontsize=SMALL * PX, color=INK)

    # ---- 右图：s = 8 的三种缩放各把哪一段频率拉长了 ----
    text(page, 552, 60, "s = 8 时波长被拉长几倍", NAME, bold=True)
    bx = chart_axes(fig, 412, 80, 290, 242)
    base = 5e5
    wl = wavelengths(base)
    b_ntk = base * FACTOR ** (D_H / (D_H - 2))
    ratio_ntk = wavelengths(b_ntk) / wl
    ratio_l3 = llama3_wavelengths(base) / wl
    keep = int((ratio_l3 < 1.001).sum())

    bx.axvspan(-1.5, keep - 0.5, color=NEW_EDGE, alpha=0.08, lw=0)
    bx.axhline(1.0, color=MUTED, lw=1.0, ls=":")
    bx.plot(idx, np.full(N_PAIR, FACTOR), color=DATA_EDGE, lw=2.4)
    bx.plot(idx, ratio_ntk, color=WEIGHT_EDGE, lw=2.4)
    bx.plot(idx, ratio_l3, color=NEW_EDGE, lw=2.4)
    text(bx, 0, 8.5, "PI：所有对一律乘 8", SMALL, DATA_EDGE, ha="left")
    text(bx, 0, 6.6, f"Llama 3.1 分段：\n第 0 到 {keep - 1} 对原样保留", SMALL, NEW_EDGE, ha="left")
    text(bx, 63, 2.6, f"NTK 感知：\nb 改为 {b_ntk / 1e6:.2f}e6", SMALL, WEIGHT_EDGE, ha="right")
    text(bx, 63, 0.6, "倍数为 1：该对不动", SMALL, MUTED, ha="right")
    bx.set_ylim(0, 9.2)
    bx.set_yticks([0, 2, 4, 6, 8])
    bx.set_ylabel("波长的倍数", fontsize=SMALL * PX, color=INK)

    for a in (ax, bx):
        a.set_xlim(-1.5, N_PAIR + 0.5)
        a.set_xticks([0, 10, 20, 30, 40, 50, 60])
        a.set_xlabel("频率对编号 i（共 64 对）", fontsize=SMALL * PX, color=INK)
    save(fig, OUTPUT)
    print(f"base 1e4 越线 {n_small}/64；base 5e5 越线 {n_big}/64")
    print(f"NTK 感知 b' = {b_ntk:,.0f}；最高频对倍数 {ratio_ntk[0]:.3f}，最低频对倍数 {ratio_ntk[-1]:.3f}")
    print(f"Llama 3.1 分段：完全不动的对数 {keep}/64，倍数为 8 的对数 {int((ratio_l3 > 7.999).sum())}/64")


if __name__ == "__main__":
    main()
