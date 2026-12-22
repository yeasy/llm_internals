"""生成图 3-19：Prefill 与 Decode 各自落在哪一种瓶颈里。

正文位置：03_components/3.8_gpt_inference_flow.md
输出：03_components/_images/inference_bottleneck.png

横轴是“每从显存读 1 字节，做多少次浮点运算”（对数刻度）。数值按正文 3.8.8 节的
口径算出：借用 GPT-3 Small 尺寸，所有层按全因果注意力估算，FP16 权重，
历史 1,000 个词元；Decode 还包含当前位置。访存只数权重和历史 KV 缓存。
分界线取 10.1 节给出的 H100 拐点（约 295 次/字节）。
"""

from __future__ import annotations

from _canvas import NAME, PX, SMALL, TEXT, TITLE, arrow, canvas, chart_axes, save, text
from _diagram import ACCENT, DATA_EDGE, INK, MUTED
from _style import image_path, use_cjk_font

OUTPUT = image_path("03_components", "inference_bottleneck.png")

D, LAYERS, VOCAB, CTX = 768, 12, 50257, 1000
PARAMS = 12 * D * D * LAYERS + VOCAB * D + 2048 * D
WEIGHT_BYTES = PARAMS * 2
KV_BYTES_PER_TOKEN = 2 * 12 * 64 * LAYERS * 2
LM_HEAD = 2 * D * VOCAB
PREFILL_FLOPS = 24 * CTX * D * D * LAYERS + 2 * CTX * CTX * D * LAYERS + LM_HEAD
DECODE_FLOPS = 24 * D * D * LAYERS + 4 * (CTX + 1) * D * LAYERS + LM_HEAD
RIDGE = 295


def intensity_decode(batch: int) -> float:
    return batch * DECODE_FLOPS / (WEIGHT_BYTES + batch * KV_BYTES_PER_TOKEN * CTX)


def main() -> None:
    use_cjk_font()
    fig, page = canvas(296)
    text(page, 360, 24, "单请求 Decode 受带宽限制，长输入的 Prefill 受算力限制", TITLE, bold=True)
    ax = chart_axes(fig, 14, 66, 692, 178)
    lo, hi = 0.4, 3000
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(1, 0)

    # 两个区域与分界线。
    ax.axvspan(lo, RIDGE, color="#f4f3ef", zorder=0)
    ax.axvspan(RIDGE, hi, color="#e6e5df", zorder=0)
    ax.axvline(RIDGE, color=INK, lw=1.4, zorder=2)
    text(ax, RIDGE, -0.07, f"H100 的分界线：约 {RIDGE} 次/字节", SMALL)
    text(ax, 11, 0.12, "受带宽限制", NAME, bold=True)
    text(ax, 940, 0.12, "受算力限制", NAME, bold=True)

    # 三个工作点。
    y = 0.62
    ax.plot([lo, hi], [y, y], color="#b9b8b2", lw=1.0, zorder=1)
    d1, d32 = intensity_decode(1), intensity_decode(32)
    pre = PREFILL_FLOPS / WEIGHT_BYTES
    for x, tx, s in ((d1, d1, f"Decode，单个请求\n约 {d1:.0f} 次/字节"),
                     (d32, d32, f"Decode，32 个请求合批\n约 {d32:.0f} 次/字节"),
                     (pre, 940, f"Prefill，1,000 个词元\n约 {round(pre, -1):.0f} 次/字节（只数权重）")):
        ax.scatter([x], [y], s=95, color=DATA_EDGE, edgecolor="white", linewidth=1.6, zorder=4)
        text(ax, tx, y + 0.2, s, SMALL)

    # 优化把 Decode 往右推。
    for x0, x1, dashed, s in ((d1 * 1.15, d32 * 0.87, False, "批处理：读一次权重，\n服务多个请求"),
                              (d32 * 1.2, RIDGE * 0.92, True, "再往右要靠：量化、GQA、投机解码")):
        arrow(ax, (x0, y - 0.13), (x1, y - 0.13), color=ACCENT, lw=1.8, dashed=dashed)
        text(ax, (x0 * x1) ** 0.5, y - 0.18, s, SMALL, ACCENT, va="bottom")

    ax.set_yticks([])
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.minorticks_off()
    ax.set_xlabel("每从显存读 1 字节，做多少次浮点运算（对数）", fontsize=TEXT * PX, color=INK)
    ax.spines["left"].set_visible(False)
    save(fig, OUTPUT)
    print(f"decode1={d1:.2f} decode32={d32:.2f} prefill={pre:.0f}")


if __name__ == "__main__":
    main()
