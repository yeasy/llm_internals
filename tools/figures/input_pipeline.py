"""生成图 3-10：一条消息怎样变成初始表示 X⁽⁰⁾。

正文位置：03_components/3.8_gpt_inference_flow.md
输出：03_components/_images/input_pipeline.png

聊天模板把消息排成一串文字，分词器切成 6 个词元并给出 ID；下方每行一个词元，自左向右
按 ID 从词嵌入矩阵 E 取一行，加上该位置的位置向量，六行叠成 [6, 4] 的 X⁽⁰⁾。
图中的数值与正文表 3-16 完全一致。
"""

from __future__ import annotations

from _canvas import NAME, SMALL, TEXT, TITLE, arrow, canvas, card, cells, save, text
from _diagram import ACCENT, INK, MUTED
from _style import image_path, use_cjk_font

OUTPUT = image_path("03_components", "input_pipeline.png")

TOKENS = ["〈user〉", "2", "+", "3", "=", "〈assistant〉"]
IDS = [0, 11, 12, 13, 14, 1]
EMB = [[0.0, 0.0, 0, 0], [0.9, -0.1, 1, 0], [-0.2, 0.8, 0, 0],
       [0.7, 0.7, 1, 0], [0.6, -0.4, 0, 1], [0.5, -0.5, 0, 1]]
POS = [[0.1 * i, 0.1 * i, 0, 0] for i in range(6)]
X0 = [[round(e + p, 1) for e, p in zip(er, pr)] for er, pr in zip(EMB, POS)]

TOP, PITCH, H, CW = 226, 34, 26, 33          # 表格的上沿、行距、格高与格宽
TOK_X, ID_X, E_X, P_X, X_X = 44, 170, 214, 382, 562


def fmt(v):
    return str(int(v)) if v == int(v) else f"{v:.1f}"


def main() -> None:
    use_cjk_font()
    fig, ax = canvas(484)
    text(ax, 360, 24, "每个词元查表取一行，再加上位置向量", TITLE, bold=True)

    # 消息 → 模板 → 分词。
    for y, name, s in ((50, "① 用户消息", "role: user    content: 2 + 3 等于几？"),
                       (112, "② 模板输出", "〈user〉 2 + 3 = 〈assistant〉")):
        text(ax, 14, y + 16, name, TEXT, ha="left", bold=True)
        card(ax, 110, y, 584, 32, s, "plain", TEXT)
    arrow(ax, (402, 82), (402, 112))
    text(ax, 412, 97, "聊天模板：加上角色标记，排成一串", SMALL, MUTED, ha="left")
    arrow(ax, (92, 144), (92, 178))
    text(ax, 102, 159, "分词器：切成 6 个词元，每个词元对应一个整数 ID", SMALL, MUTED, ha="left")

    # 表头。
    for x, s in ((TOK_X + 48, "③ 词元"), (E_X + 2 * CW, "④ E 的一行"),
                 (P_X + 2 * CW, "⑤ 位置向量 p"), (X_X + 2 * CW, "⑥ 初始表示")):
        text(ax, x, 192, s, TEXT, bold=True)
    for x, s in ((24, "位置"), (ID_X, "ID"), (E_X + 2 * CW, "按 ID 查表"),
                 (P_X + 2 * CW, "随位置取值"), (X_X + 2 * CW, "逐格相加")):
        text(ax, x, 212, s, SMALL, MUTED)

    for i, (tok, tid) in enumerate(zip(TOKENS, IDS)):
        y = TOP + i * PITCH
        mid = y + H / 2
        text(ax, 24, mid, str(i + 1), TEXT, MUTED)
        card(ax, TOK_X, y, 96, H, tok, "data", TEXT, lw=1.2, radius=4)
        text(ax, ID_X, mid, str(tid), NAME, bold=True)
        arrow(ax, (TOK_X + 96, mid), (ID_X - 12, mid), head=8)
        arrow(ax, (ID_X + 13, mid), (E_X, mid), head=8)
        cells(ax, E_X, y, [EMB[i]], CW, H, "weight", TEXT, fmt=fmt)
        text(ax, (E_X + 4 * CW + P_X) / 2, mid, "+", 17)
        cells(ax, P_X, y, [POS[i]], CW, H, "weight", TEXT, fmt=fmt)
        text(ax, (P_X + 4 * CW + X_X) / 2, mid, "=", 17)

    # 右侧六行紧挨着叠成一个矩阵，与左边各行对齐。
    cells(ax, X_X, TOP - (PITCH - H) / 2, X0, CW, PITCH, "data", TEXT, fmt=fmt)
    bottom = TOP + 6 * PITCH
    text(ax, X_X + 2 * CW, bottom + 14, "$X^{(0)}$，形状 [6, 4]", TEXT, INK, bold=True)
    text(ax, X_X + 2 * CW, bottom + 34, "送入第 1 层", SMALL, MUTED)
    text(ax, 14, bottom + 14, "行数 6：每个位置一行；列数 4：d_model = 4", SMALL, MUTED, ha="left")
    text(ax, 14, bottom + 34, "真实模型每行有几百到上万个数", SMALL, ACCENT, ha="left")
    save(fig, OUTPUT)


if __name__ == "__main__":
    main()
