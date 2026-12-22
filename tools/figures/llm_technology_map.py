"""生成图 1-0：从应用到硬件的职责分层；箭头表示依赖，不表示请求的先后顺序。

正文位置：01_introduction/1.0_technology_map.md
输出：01_introduction/_images/llm_technology_map.png

每层只列三四个代表技术，软件名称与讲解入口见正文表 1-0。橙色是产生权重的训练路径，
蓝色是处理请求的推理路径，右侧竖条是贯穿各层的工作。
"""

from __future__ import annotations

from _canvas import (NAME, SMALL, TITLE, arrow, canvas, card, save, text)
from _diagram import INK, MUTED
from _style import image_path, use_cjk_font

OUTPUT = image_path("01_introduction", "llm_technology_map.png")

LEFT, STACK_W = 14, 580          # 各层方框的左边界与总宽
SIDE_X, SIDE_W = 608, 100        # 右侧竖条


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(566)

    def chips(x, y, w, names, gap=6):
        cw = (w - gap * (len(names) - 1)) / len(names)
        for k, name in enumerate(names):
            left = x + k * (cw + gap)
            card(ax, left, y, cw, 26, name, "plain", SMALL, lw=1.0, edge="#c8c6c0")

    def box(x, y, w, h, title, ref, names, kind="neutral"):
        """一层：名称与章节在左，代表技术在右；窄框把代表技术排成两行。"""
        card(ax, x, y, w, h, kind=kind, lw=1.3)
        if w > 400:
            text(ax, x + 14, y + h / 2 - 10, title, NAME, bold=True, ha="left")
            text(ax, x + 14, y + h / 2 + 11, ref, SMALL, MUTED, ha="left")
            chips(x + 196, y + h / 2 - 13, w - 208, names)
        else:
            text(ax, x + 12, y + 18, title, NAME, bold=True, ha="left")
            text(ax, x + w - 12, y + 18, ref, SMALL, MUTED, ha="right")
            chips(x + 8, y + 36, w - 16, names[:2])
            chips(x + 8, y + 68, w - 16, names[2:])

    text(ax, 360, 24, "每一层依赖下面一层，训练与推理共用底层", TITLE, bold=True)

    box(14, 50, 580, 58, "应用与 Agent", "14.5 节",
        ["RAG 检索", "工作流", "Agent 工具调用"])
    box(14, 130, 580, 58, "模型服务", "11.13 节", ["API 网关", "路由与限流", "扩缩容"])
    box(14, 210, 258, 104, "训练与后训练", "第 5–8 章",
        ["数据与预训练", "分布式训练", "SFT、DPO、RLHF", "LoRA"], "weight")
    box(336, 210, 258, 104, "推理执行", "第 9–11 章",
        ["Prefill 与 Decode", "KV 缓存", "连续批处理", "量化、投机解码"], "data")
    box(14, 338, 580, 58, "模型结构与计算", "第 2–4 章、3.8 节",
        ["词嵌入与位置", "注意力与 MLP", "归一化与残差"])
    box(14, 418, 580, 58, "算子、运行时与通信", "11.14 节",
        ["CUDA、Triton 内核", "FlashAttention", "NCCL 集合通信"])
    box(14, 498, 580, 58, "硬件与基础设施", "11.12 节",
        ["GPU 与显存", "服务器", "集群", "数据中心"])

    arrow(ax, (465, 108), (465, 130))
    arrow(ax, (465, 188), (465, 210))
    arrow(ax, (143, 314), (143, 338))
    arrow(ax, (465, 314), (465, 338))
    arrow(ax, (304, 396), (304, 418))
    arrow(ax, (304, 476), (304, 498))
    text(ax, 304, 238, "权重\n配置\n分词器", SMALL, INK, spacing=1.3)
    arrow(ax, (272, 272), (336, 272), color=INK)

    # 贯穿各层的工作：竖条与所有层等高，不是流程里的一步。
    card(ax, SIDE_X, 50, SIDE_W, 506, kind="plain", dashed=True, lw=1.2)
    text(ax, SIDE_X + SIDE_W / 2, 76, "贯穿各层", NAME, bold=True)
    for y, name, ref in ((148, "数据治理", "5.5 节"), (250, "质量评估", "8.6 节"),
                         (352, "安全与权限", "14.5 节"),
                         (454, "可观测性\n与成本", "11.13 节")):
        text(ax, SIDE_X + SIDE_W / 2, y, name, SMALL)
        text(ax, SIDE_X + SIDE_W / 2, y + (30 if "\n" in name else 21), ref, SMALL, MUTED)

    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
