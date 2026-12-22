"""生成 11.10 节插图：一个请求在 vLLM 三类进程之间走过的路径。

正文位置：11_serving/11.10_vllm_internals.md
输出：11_serving/_images/ch11_10_vllm_request_path.png

组件名取自 vLLM v0.29.0 的源码（vllm/v1/engine、vllm/v1/core、vllm/v1/executor、
vllm/v1/worker）。图上的编号与正文 11.10.1 的八个步骤一一对应：左列自上而下是去程
（①—④），底部自左向右是一次前向（⑤），右列自下而上是回程（⑥—⑧）。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

from _diagram import (DATA_EDGE, FS_NAME, FS_SMALL, FS_TEXT, INK, MUTED, NEUTRAL_EDGE,
                      NEW_EDGE, arrow, box, finish, label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("11_serving", "ch11_10_vllm_request_path.png")

WIDTH = 56.0
LX, LW = 2.0, 24.0          # 去程一列
RX, RW = 30.0, 24.0         # 回程一列


def band(ax, y, h, title, note, note_x=WIDTH - 2.0, note_ha="right"):
    """画一条代表进程的底框，左上角写进程名。"""
    ax.add_patch(FancyBboxPatch((0.4, y), WIDTH - 0.8, h,
                                boxstyle="round,pad=0,rounding_size=0.6",
                                facecolor="#fafaf8", edgecolor=NEUTRAL_EDGE,
                                linewidth=1.1, linestyle=(0, (5, 3)), zorder=0))
    label(ax, 2.0, y + h - 1.7, title, ha="left", fontsize=FS_NAME, bold=True)
    label(ax, note_x, y + h - 1.7, note, ha=note_ha, fontsize=FS_SMALL, color=MUTED)


def step(ax, x, y, n, color):
    """手绘带圈数字，避免依赖字体里的 ①②③。"""
    ax.add_patch(Circle((x, y), 1.05, facecolor=color, edgecolor="white", linewidth=1.6,
                        zorder=8))
    ax.text(x, y - 0.05, str(n), fontsize=FS_TEXT, color="white", fontweight="bold",
            ha="center", va="center", zorder=9)


def card(ax, x, y, w, h, n, title, body, kind, color):
    """一个步骤：编号压在左上角，首行是组件名，其余是它做的事。"""
    box(ax, x, y, w, h, "", kind)
    label(ax, x + w / 2, y + h - 1.45, title, fontsize=FS_TEXT, bold=True)
    label(ax, x + w / 2, y + (h - 2.0) / 2, body, fontsize=FS_SMALL)
    if n:
        step(ax, x, y + h, n, color)


def main() -> None:
    use_cjk_font()
    fig, ax = plt.subplots(figsize=(10.5, 9.9))
    xl, xr = LX + LW / 2, RX + RW / 2

    # ---------------- 顶部：客户端 ----------------
    label(ax, xl, 50.6, "去程：HTTP 请求", fontsize=FS_NAME, bold=True, color=DATA_EDGE)
    label(ax, xr, 50.6, "回程：流式文本", fontsize=FS_NAME, bold=True, color=NEW_EDGE)
    arrow(ax, (xl, 49.4), (xl, 43.6), color=DATA_EDGE, lw=2.2)
    arrow(ax, (xr, 43.6), (xr, 49.4), color=NEW_EDGE, lw=2.2)

    # ---------------- API 服务进程 ----------------
    band(ax, 37.0, 10.4, "API 服务进程", "CPU 进程")
    card(ax, LX, 38.2, LW, 5.4, 1, "InputProcessor", "套模板、分词、校验参数", "data",
         DATA_EDGE)
    card(ax, RX, 38.2, RW, 5.4, 8, "OutputProcessor", "增量反分词、匹配停止串", "new",
         NEW_EDGE)

    arrow(ax, (xl, 38.2), (xl, 28.0), color=DATA_EDGE, lw=2.2)
    arrow(ax, (xr, 28.0), (xr, 38.2), color=NEW_EDGE, lw=2.2)
    step(ax, xl, 34.6, 2, DATA_EDGE)
    label(ax, xl + 1.7, 34.6, "ZMQ：词元 ID、采样参数", ha="left", fontsize=FS_SMALL,
          color=DATA_EDGE)
    label(ax, xr + 1.0, 34.6, "ZMQ：新词元 ID", ha="left", fontsize=FS_SMALL, color=NEW_EDGE)

    # ---------------- 引擎核心进程 ----------------
    band(ax, 18.8, 13.4, "引擎核心进程", "EngineCoreProc")
    card(ax, LX, 20.0, LW, 8.0, 3, "Scheduler", "按词元预算组批\n向 BlockPool 申请块号",
         "data", DATA_EDGE)
    card(ax, RX, 20.0, RW, 8.0, 7, "update_from_output", "记录新词元、检查停止条件\n释放已完成请求的块",
         "new", NEW_EDGE)

    arrow(ax, (xl, 20.0), (xl, 9.0), color=DATA_EDGE, lw=2.2)
    arrow(ax, (xr, 9.0), (xr, 20.0), color=NEW_EDGE, lw=2.2)
    step(ax, xl, 16.3, 4, DATA_EDGE)
    label(ax, xl + 1.7, 16.3, "共享内存：广播批增量", ha="left", fontsize=FS_SMALL,
          color=DATA_EDGE)
    step(ax, xr, 16.3, 6, NEW_EDGE)
    label(ax, xr + 1.7, 16.3, "一个 rank 回传结果", ha="left", fontsize=FS_SMALL,
          color=NEW_EDGE)

    # ---------------- worker 进程 ----------------
    band(ax, 0.4, 13.4, "GPU worker 进程", "每张卡一个；单卡时与引擎核心同进程",
         note_x=WIDTH / 2, note_ha="center")
    card(ax, LX, 1.6, 15.0, 7.4, 5, "GPUModelRunner", "按块表拼出\n本步输入", "data",
         DATA_EDGE)
    card(ax, 20.5, 1.6, 15.0, 7.4, None, "前向", "模型权重\n+ KV 缓存张量", "weight", INK)
    card(ax, 39.0, 1.6, 15.0, 7.4, None, "Sampler", "每个请求采样\n一个新词元", "new", INK)
    arrow(ax, (17.0, 5.3), (20.5, 5.3), lw=1.8)
    arrow(ax, (35.5, 5.3), (39.0, 5.3), lw=1.8)

    finish(fig, ax, OUTPUT, xlim=(0, WIDTH), ylim=(0, 51.8))


if __name__ == "__main__":
    main()
