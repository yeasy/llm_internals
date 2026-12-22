"""Verify tiled online-Softmax attention (FlashAttention) against standard attention.

Run: python3 examples/flash_attention_toy.py
Pure Python standard library only (no PyTorch, no downloads).
Compares standard materialized scaled dot-product attention with FlashAttention-2
style Q-outer / KV-inner tiled online Softmax in both causal and non-causal modes,
verifying numerical equivalence (< 1e-12) and HBM element traffic scaling.
"""

from __future__ import annotations

import math
import random


def make_matrix(rows: int, cols: int, rng: random.Random) -> list[list[float]]:
    """Generate a random [rows, cols] matrix with values in [-1, 1]."""
    return [[rng.uniform(-1.0, 1.0) for _ in range(cols)] for _ in range(rows)]


def _validate_qkv(
    q: list[list[float]],
    k: list[list[float]],
    v: list[list[float]],
) -> tuple[int, int, int, int]:
    if not q or not k or not v:
        raise ValueError("q, k, v must be non-empty 2D lists")
    n_q, d_k = len(q), len(q[0])
    n_k, d_k2 = len(k), len(k[0])
    n_v, d_v = len(v), len(v[0])
    if d_k == 0 or d_v == 0:
        raise ValueError("head dimensions must be positive")
    if d_k != d_k2 or n_k != n_v:
        raise ValueError("incompatible Q, K, V shapes")
    if any(len(row) != d_k for row in q) or any(len(row) != d_k for row in k):
        raise ValueError("Q and K rows must have uniform head_dim")
    if any(len(row) != d_v for row in v):
        raise ValueError("V rows must have uniform value_dim")
    return n_q, n_k, d_k, d_v


def standard_attention(
    q: list[list[float]],
    k: list[list[float]],
    v: list[list[float]],
    *,
    causal: bool = True,
) -> list[list[float]]:
    """Standard scaled dot-product attention materializing the full [N_q, N_k] matrix."""
    n_q, n_k, d_k, d_v = _validate_qkv(q, k, v)
    if causal and n_q != n_k:
        raise ValueError("causal mode requires len(q) == len(k)")
    scale = 1.0 / math.sqrt(d_k)

    # 1. Materialize S = Q K^T / sqrt(d_k)
    scores: list[list[float]] = []
    for i in range(n_q):
        qi = q[i]
        row = []
        for j in range(n_k):
            if causal and j > i:
                row.append(-math.inf)
            else:
                dot = sum(qi[c] * k[j][c] for c in range(d_k))
                row.append(dot * scale)
        scores.append(row)

    # 2. Materialize P = softmax(S)
    probs: list[list[float]] = []
    for row in scores:
        row_max = max(row)
        exps = [0.0 if s == -math.inf else math.exp(s - row_max) for s in row]
        denom = sum(exps)
        probs.append([e / denom for e in exps])

    # 3. Compute O = P V
    out: list[list[float]] = []
    for i in range(n_q):
        pi = probs[i]
        out_row = [0.0] * d_v
        for j in range(n_k):
            w = pi[j]
            if w == 0.0:
                continue
            vj = v[j]
            for c in range(d_v):
                out_row[c] += w * vj[c]
        out.append(out_row)
    return out


def tiled_online_attention(
    q: list[list[float]],
    k: list[list[float]],
    v: list[list[float]],
    *,
    block_q: int = 8,
    block_kv: int = 8,
    causal: bool = True,
) -> list[list[float]]:
    """FlashAttention-2 style tiled attention with online Softmax rescaling.

    Iterates Q blocks in the outer loop and K/V blocks in the inner loop so each
    output block O_i is accumulated on-chip and written to HBM once, without ever
    materializing the full [N, N] score or probability matrix.
    """
    n_q, n_k, d_k, d_v = _validate_qkv(q, k, v)
    if block_q < 1 or block_kv < 1:
        raise ValueError("block sizes must be positive integers")
    if causal and n_q != n_k:
        raise ValueError("causal mode requires len(q) == len(k)")
    scale = 1.0 / math.sqrt(d_k)

    out: list[list[float]] = [[0.0] * d_v for _ in range(n_q)]

    for i_start in range(0, n_q, block_q):
        i_end = min(i_start + block_q, n_q)
        rows = i_end - i_start
        m_state = [-math.inf] * rows
        l_state = [0.0] * rows
        acc = [[0.0] * d_v for _ in range(rows)]

        for j_start in range(0, n_k, block_kv):
            if causal and j_start >= i_end:
                # Entire K/V block lies strictly in the future for every query in this Q block.
                break
            j_end = min(j_start + block_kv, n_k)

            for r in range(rows):
                i = i_start + r
                qi = q[i]
                tile_scores: list[float] = []
                for j in range(j_start, j_end):
                    if causal and j > i:
                        tile_scores.append(-math.inf)
                    else:
                        dot = sum(qi[c] * k[j][c] for c in range(d_k))
                        tile_scores.append(dot * scale)

                tile_max = max(tile_scores)
                if tile_max == -math.inf:
                    continue

                m_prev = m_state[r]
                m_new = tile_max if tile_max > m_prev else m_prev
                alpha = 0.0 if m_prev == -math.inf else math.exp(m_prev - m_new)
                p_tile = [
                    0.0 if s == -math.inf else math.exp(s - m_new)
                    for s in tile_scores
                ]

                l_state[r] = alpha * l_state[r] + sum(p_tile)
                acc_row = acc[r]
                for c in range(d_v):
                    acc_row[c] *= alpha
                for u, w in enumerate(p_tile):
                    if w == 0.0:
                        continue
                    vj = v[j_start + u]
                    for c in range(d_v):
                        acc_row[c] += w * vj[c]
                m_state[r] = m_new

        for r in range(rows):
            inv_l = 1.0 / l_state[r]
            out[i_start + r] = [val * inv_l for val in acc[r]]

    return out


def max_abs_error(a: list[list[float]], b: list[list[float]]) -> float:
    """Return max |a[i][j] - b[i][j]| over two same-shaped 2D lists."""
    if len(a) != len(b) or any(len(ra) != len(rb) for ra, rb in zip(a, b)):
        raise ValueError("matrix shapes do not match")
    return max(
        abs(x - y)
        for ra, rb in zip(a, b)
        for x, y in zip(ra, rb)
    )


def standard_hbm_elements(seq_len: int, head_dim: int) -> int:
    """HBM element reads + writes for naive 3-kernel materialized forward attention.

    1) S = Q K^T: read Q (Nd), read K (Nd), write S (N^2)
    2) P = softmax(S): read S (N^2), write P (N^2)
    3) O = P V: read P (N^2), read V (Nd), write O (Nd)
    Total = 4 N d + 4 N^2 elements.
    """
    return 4 * seq_len * head_dim + 4 * seq_len * seq_len


def tiled_hbm_elements(
    seq_len: int,
    head_dim: int,
    block_q: int,
    block_kv: int,
    *,
    causal: bool = True,
) -> int:
    """HBM element reads + writes for Q-outer / KV-inner FlashAttention-2 forward.

    Each Q block is read once and its O block is written once; K and V blocks
    not skipped by causal masking are streamed once per Q block.
    """
    if min(seq_len, head_dim, block_q, block_kv) < 1:
        raise ValueError("sizes must be positive integers")
    total = 0
    for i_start in range(0, seq_len, block_q):
        i_end = min(i_start + block_q, seq_len)
        q_rows = i_end - i_start
        # Read Q_i and write O_i once each.
        total += 2 * q_rows * head_dim
        for j_start in range(0, seq_len, block_kv):
            if causal and j_start >= i_end:
                break
            j_end = min(j_start + block_kv, seq_len)
            kv_rows = j_end - j_start
            # Read K_j and V_j.
            total += 2 * kv_rows * head_dim
    return total


def main() -> None:
    rng = random.Random(42)
    seq_len, head_dim = 37, 16
    q = make_matrix(seq_len, head_dim, rng)
    k = make_matrix(seq_len, head_dim, rng)
    v = make_matrix(seq_len, head_dim, rng)

    print(f"Exactness check (N={seq_len}, d={head_dim}, block_q=8, block_kv=6):")
    for causal in (False, True):
        ref = standard_attention(q, k, v, causal=causal)
        tiled = tiled_online_attention(q, k, v, block_q=8, block_kv=6, causal=causal)
        err = max_abs_error(ref, tiled)
        assert err < 1e-12, f"causal={causal} error too large: {err}"
        label = "causal    " if causal else "non-causal"
        print(f"  {label}: max_abs_error = {err:.3e} (< 1e-12 OK)")

    print("\nForward HBM traffic comparison (elements, d=64, block_q=64, block_kv=64):")
    print(f"  {'N':>6} | {'Standard':>12} | {'Tiled(full)':>12} | {'Tiled(causal)':>13} | {'Savings(causal)':>15}")
    print("  " + "-" * 68)
    d = 64
    bq = bkv = 64
    for n in (64, 512, 2048, 4096):
        std = standard_hbm_elements(n, d)
        fl_full = tiled_hbm_elements(n, d, bq, bkv, causal=False)
        fl_causal = tiled_hbm_elements(n, d, bq, bkv, causal=True)
        ratio = std / fl_causal
        print(f"  {n:>6} | {std:>12,} | {fl_full:>12,} | {fl_causal:>13,} | {ratio:>14.2f}x")
    print("\nNote: Element counts verify O(N^2) vs O(N^2 d / B_q) HBM traffic scaling;")
    print("pure-Python loop timings cannot extrapolate GPU SRAM/HBM kernel speedup.")


if __name__ == "__main__":
    main()
