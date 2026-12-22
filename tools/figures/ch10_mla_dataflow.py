"""生成 10.2 节插图：MLA 一个词元的数据流，缓存里到底存了什么。

正文位置：10_inference_optimization/10.2_kv_cache.md
输出：10_inference_optimization/_images/ch10_mla_dataflow.png

形状取 DeepSeek-V3 的公开配置：hidden_size 7168，kv_lora_rank 512，
qk_rope_head_dim 64，qk_nope_head_dim 128，v_head_dim 128，num_attention_heads 128，
q_lora_rank 1536。蓝 = 数据，橙 = 权重，青绿 = 写入缓存的两个向量，紫 = 强调。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from _diagram import (ACCENT, FS_NAME, FS_SMALL, INK, NEW_EDGE, NEW_FACE, arrow, box, finish, label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("10_inference_optimization", "ch10_mla_dataflow.png")
H = 1.7                         # 普通方框的高度


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(10.4, 6.0))
    x_in, x_w, x_v, x_c = 0.0, 4.6, 10.8, 16.9        # 输入、权重、向量、缓存四列
    w_in, w_w, w_v, w_c = 3.5, 5.1, 5.0, 6.3
    y1, y2, y3 = 8.6, 5.9, 2.2                        # 压缩 KV、解耦位置键、查询三行

    label(ax, 0.0, 11.5, "MLA：每层为一个词元写入缓存的只有两个向量（形状取 DeepSeek-V3）",
          ha="left", fontsize=FS_NAME, bold=True)

    # 输入与三条支路
    box(ax, x_in, y2, w_in, H, "新词元的表示\n$x_t$  [1, 7168]", "data", fontsize=FS_SMALL)
    rows = ((y1, "$W^{DKV}$\n[7168, 512]", "$c_t$  [1, 512]\n不带位置信息", "new"),
            (y2, "$W^{KR}$，再做 RoPE\n[7168, 64]", "$k^R_t$  [1, 64]\n各头共用，带位置", "new"),
            (y3, "$W^{DQ}$、$W^{UQ}$、$W^{QR}$\n7168 → 1536\n→ 每头 128 + 64",
             "$q^C_t$ [128 头, 128]\n$q^R_t$ [128 头, 64]", "data"))
    for y, weight, vector, kind in rows:
        h = H if y != y3 else 2.2
        yc = y + h / 2
        box(ax, x_w, y, w_w, h, weight, "weight", fontsize=FS_SMALL)
        box(ax, x_v, y, w_v, h, vector, kind, fontsize=FS_SMALL)
        arrow(ax, (x_in + w_in, y2 + H / 2), (x_w, yc))
        arrow(ax, (x_w + w_w, yc), (x_v, yc))
        arrow(ax, (x_v + w_v, yc), (x_c, yc))

    # 缓存：每行一个词元，512 与 64 两段按真实比例画
    top, bottom = y1 + H, y2
    box(ax, x_c, bottom, w_c, top - bottom, "", "neutral")
    label(ax, x_c + w_c / 2, top - 0.45, "本层 KV 缓存 [t, 576]", fontsize=FS_SMALL, bold=True)
    strip, sx = w_c - 0.8, x_c + 0.4
    for k in range(3):
        y = top - 1.35 - k * 0.42
        cut = strip * 512 / 576
        ax.add_patch(Rectangle((sx, y), cut, 0.34, facecolor=NEW_FACE, edgecolor=NEW_EDGE, zorder=3))
        ax.add_patch(Rectangle((sx + cut, y), strip - cut, 0.34, facecolor=NEW_EDGE,
                               edgecolor=NEW_EDGE, zorder=3))
    label(ax, x_c + w_c / 2, bottom + 1.05,
          "每个词元一行：$c_j$ 与 $k^R_j$\n512 + 64 = 576 个数\nBF16 下 1,152 字节", fontsize=FS_SMALL)

    # 打分
    box(ax, x_c, y3, w_c, 2.2,
        "每个头给位置 j 打分：\n" r"$q^C_t (W^{UK})^{\top} c_j^{\top} + q^R_t (k^R_j)^{\top}$",
        "plain", fontsize=FS_SMALL)
    arrow(ax, (x_c + w_c / 2, bottom), (x_c + w_c / 2, y3 + 2.2))

    notes = (("对照：存完整的 K、V 要 2 × 128 头 × 128 = 32,768 个数，576 约为它的 1/57", ACCENT),
             (r"打分时 $q^C_t (W^{UK})^{\top}$ 先算成 [1, 512]，$c_j$ 不必展开成 128 个头的 K；"
              "V 侧先对 $c_j$ 加权求和，再乘 $W^{UV}$ 与 $W^O$", INK))
    for k, (text, color) in enumerate(notes):
        label(ax, 0.0, 1.2 - k * 0.85, text, ha="left", fontsize=FS_SMALL, color=color)
    finish(fig, ax, OUTPUT, xlim=(-0.2, x_c + w_c + 0.2), ylim=(-0.2, 12.1))


if __name__ == "__main__":
    main()
