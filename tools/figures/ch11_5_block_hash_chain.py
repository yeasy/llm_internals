"""生成 11.5 节插图：按块链式哈希怎样匹配前缀。

正文位置：11_serving/11.5_prefix_reuse.md
输出：11_serving/_images/ch11_5_block_hash_chain.png

教学设定：块大小 4 个词元。请求 A 有 14 个词元，前 3 块写满并进入缓存；请求 B 与 A
共享前 10 个词元。B 的第 3 块里只有 2 个词元相同，整块的哈希不同，所以只命中 8 个词元。
图中的哈希值取 SHA-256 的前 4 位十六进制，只为显示“相同输入得到相同的键”。
"""

from __future__ import annotations

import hashlib

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from _diagram import (ACCENT, DATA_EDGE, FS_NAME, FS_SMALL, FS_TEXT, MUTED, NEW_EDGE, arrow,
                      box, finish, grid, label)
from _style import image_path, use_cjk_font

OUTPUT = image_path("11_serving", "ch11_5_block_hash_chain.png")

BLOCK = 4
REQ_A = list("ABCDEFGHIJKLMN")
REQ_B = list("ABCDEFGHIJ") + list("wxyz")
CW, CH, GAP = 2.6, 2.6, 2.2     # 词元格的宽、高，块与块之间的空隙
X0 = 13.0                       # 第 0 块的左边界


def chain(tokens):
    """返回每个写满的块的键（前 4 位十六进制）。"""
    parent, keys = b"seed", []
    for i in range(0, len(tokens) // BLOCK * BLOCK, BLOCK):
        digest = hashlib.sha256(repr((parent, tuple(tokens[i:i + BLOCK]))).encode()).digest()
        keys.append(digest.hex()[:4])
        parent = digest
    return keys


def block_x(b):
    return X0 + b * (BLOCK * CW + GAP)


def draw_request(ax, top, tokens, kinds, block_ids, id_y):
    """画一行词元，按块分组；kinds[b] 是第 b 块的配色，块名写在 id_y 高度。"""
    n_blocks = (len(tokens) + BLOCK - 1) // BLOCK
    for b in range(n_blocks):
        cells = tokens[b * BLOCK:(b + 1) * BLOCK]
        grid(ax, block_x(b), top, [cells], kind=kinds[b], cell_w=CW, cell_h=CH, fontsize=FS_TEXT)
        label(ax, block_x(b) + len(cells) * CW / 2, id_y, block_ids[b],
              fontsize=FS_SMALL, color=MUTED)


def row_name(ax, y, name, note):
    label(ax, 0.0, y + 0.95, name, ha="left", fontsize=FS_NAME, bold=True)
    label(ax, 0.0, y - 1.05, note, ha="left", fontsize=FS_SMALL, color=MUTED)


def main():
    use_cjk_font()
    keys_a, keys_b = chain(REQ_A), chain(REQ_B)
    fig, ax = plt.subplots(figsize=(11.0, 7.8))
    bw = BLOCK * CW
    xc = [block_x(b) + bw / 2 for b in range(3)]

    # ---------- 请求 A：词元 → 键 → 登记进索引，自上而下 ----------
    top_a, ya = 38.0, 27.8
    row_name(ax, top_a - CH / 2, "请求 A", "14 个词元，已算完")
    draw_request(ax, top_a, REQ_A, ["data", "data", "data", "neutral"],
                 ["物理块 0", "物理块 1", "物理块 2", "物理块 3"], top_a + 1.2)
    row_name(ax, ya + 2.0, "A 的键", "父键也参与计算")
    parents = ["种子", keys_a[0], keys_a[1]]
    for b in range(3):
        cells = "".join(REQ_A[b * BLOCK:(b + 1) * BLOCK])
        box(ax, block_x(b), ya, bw, 4.0, f"H({parents[b]}, {cells})\n= {keys_a[b]}", "data",
            fontsize=FS_SMALL)
        arrow(ax, (xc[b], top_a - CH), (xc[b], ya + 4.0), color=MUTED)
        if b:
            arrow(ax, (block_x(b - 1) + bw, ya + 2.0), (block_x(b), ya + 2.0),
                  color=ACCENT, lw=2.0)
    label(ax, block_x(3), ya + 2.0, "没写满：\n不算键，不共享", ha="left", fontsize=FS_SMALL,
          color=MUTED)

    # ---------- 哈希表 ----------
    ty = 20.0
    ax.add_patch(Rectangle((-0.8, ty - 1.1), 62.0, 5.2, facecolor="#f7f7f4", edgecolor="none",
                           zorder=0))
    row_name(ax, ty + 1.5, "缓存索引", "键 → 物理块")
    for b in range(3):
        box(ax, block_x(b), ty, bw, 3.0, f"{keys_a[b]} → 块 {b}", "neutral", fontsize=FS_TEXT)
        arrow(ax, (xc[b], ya), (xc[b], ty + 3.0), color=MUTED)

    # ---------- 请求 B：词元 → 键 → 查索引，自下而上 ----------
    yb, top_b = 11.6, 7.8
    row_name(ax, yb + 1.5, "B 的键", "逐块计算、查表")
    verdict = ["命中", "命中", "未命中"]
    for b in range(3):
        hit = keys_b[b] == keys_a[b]
        box(ax, block_x(b), yb, bw, 3.0, f"{keys_b[b]}：{verdict[b]}", "data" if hit else "new",
            fontsize=FS_TEXT)
        arrow(ax, (xc[b], top_b), (xc[b], yb), color=MUTED)
        if hit:
            arrow(ax, (xc[b], yb + 3.0), (xc[b], ty), color=MUTED)
    label(ax, xc[2], yb + 5.2, "没有这个键，查表停止", fontsize=FS_SMALL, color=ACCENT)
    label(ax, block_x(3), yb + 1.5, "I、J 相同，w、x\n不同，键即不同", ha="left",
          fontsize=FS_SMALL, color=ACCENT)
    row_name(ax, top_b - CH / 2, "请求 B", "前 10 个词元同 A")
    draw_request(ax, top_b, REQ_B, ["data", "data", "new", "new"],
                 ["复用块 0", "复用块 1", "新分配块 7", "新分配块 8"], top_b - CH - 1.2)

    # 下方：哪些词元要重算
    y = top_b - CH - 2.6
    ax.plot([block_x(0), block_x(1) + bw], [y, y], color=DATA_EDGE, lw=2.0)
    label(ax, (block_x(0) + block_x(1) + bw) / 2, y - 1.3, "命中 8 个词元，不再计算",
          fontsize=FS_SMALL, color=DATA_EDGE)
    ax.plot([block_x(2), block_x(3) + 2 * CW], [y, y], color=NEW_EDGE, lw=2.0)
    label(ax, (block_x(2) + block_x(3) + 2 * CW) / 2, y - 1.3, "Prefill 6 个词元（含共享的 I、J）",
          fontsize=FS_SMALL, color=NEW_EDGE)

    finish(fig, ax, OUTPUT, xlim=(-0.8, 61.2), ylim=(y - 2.4, top_a + 2.4))


if __name__ == "__main__":
    main()
