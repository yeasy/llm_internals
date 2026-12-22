"""Verify lossless speculative decoding rejection sampling and theoretical speedup.

Run: python3 examples/speculative_decoding_toy.py
Pure Python standard library only (no PyTorch, no downloads).
Computes the exact output distribution when a draft token x ~ q is accepted with probability
min(1, p(x)/q(x)) and otherwise resampled from norm(max(0, p - q)), and checks that it equals the
target distribution p (max absolute error < 1e-14). Fixed-seed Monte Carlo sampling cross-checks it.
"""

from __future__ import annotations

import random


def _validate_probs(probs: list[float], name: str) -> None:
    if not probs:
        raise ValueError(f"{name} must be non-empty")
    if not all(p >= 0.0 for p in probs):  # also rejects NaN
        raise ValueError(f"{name} contains negative or NaN probabilities")
    total = sum(probs)
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"{name} must sum to 1 (got {total})")


def residual_distribution(
    target_probs: list[float],
    draft_probs: list[float],
) -> list[float]:
    """Return normalized residual distribution r(x) = max(0, p(x) - q(x)) / Z.

    When p == q (Z == 0), rejection never occurs; returns an all-zero vector.
    """
    _validate_probs(target_probs, "target_probs")
    _validate_probs(draft_probs, "draft_probs")
    if len(target_probs) != len(draft_probs):
        raise ValueError("target_probs and draft_probs must have the same length")
    raw = [max(0.0, p - q) for p, q in zip(target_probs, draft_probs)]
    z = sum(raw)
    if z <= 0.0:
        return [0.0] * len(target_probs)
    return [val / z for val in raw]


def expected_acceptance_rate(
    target_probs: list[float],
    draft_probs: list[float],
) -> float:
    """Compute exact acceptance probability alpha = sum_x q(x) * min(1, p(x)/q(x))."""
    _validate_probs(target_probs, "target_probs")
    _validate_probs(draft_probs, "draft_probs")
    if len(target_probs) != len(draft_probs):
        raise ValueError("target_probs and draft_probs must have the same length")
    alpha = sum(
        q * min(1.0, p / q) if q > 0.0 else 0.0
        for p, q in zip(target_probs, draft_probs)
    )
    return min(1.0, alpha)  # rounding can push the sum slightly above 1


def analytical_marginal_distribution(
    target_probs: list[float],
    draft_probs: list[float],
) -> list[float]:
    """Compute the exact marginal output distribution of speculative rejection sampling.

    P_out(x) = q(x) * min(1, p(x)/q(x)) + (1 - alpha) * r(x)
    """
    alpha = expected_acceptance_rate(target_probs, draft_probs)
    res = residual_distribution(target_probs, draft_probs)
    reject_prob = 1.0 - alpha
    marginal: list[float] = []
    for p, q, r in zip(target_probs, draft_probs, res):
        accept_term = q * min(1.0, p / q) if q > 0.0 else 0.0
        marginal.append(accept_term + reject_prob * r)
    return marginal


def _sample_categorical(probs: list[float], rng: random.Random) -> int:
    u = rng.random()
    acc = 0.0
    for idx, p in enumerate(probs):
        acc += p
        if u < acc:
            return idx
    return len(probs) - 1


def speculative_sample_one(
    target_probs: list[float],
    draft_probs: list[float],
    rng: random.Random,
    *,
    residual: list[float] | None = None,
) -> tuple[int, bool]:
    """Draw one token using speculative rejection sampling. Returns (token_id, accepted)."""
    res = residual if residual is not None else residual_distribution(target_probs, draft_probs)
    draft_token = _sample_categorical(draft_probs, rng)
    q_x = draft_probs[draft_token]
    p_x = target_probs[draft_token]
    accept_prob = 1.0 if q_x <= 0.0 else min(1.0, p_x / q_x)
    if rng.random() < accept_prob:
        return draft_token, True
    return _sample_categorical(res, rng), False


def monte_carlo_verify(
    target_probs: list[float],
    draft_probs: list[float],
    *,
    num_samples: int = 100_000,
    seed: int = 42,
) -> dict[str, object]:
    """Verify marginal distribution and acceptance rate empirically via Monte Carlo."""
    if num_samples < 1:
        raise ValueError("num_samples must be positive")
    rng = random.Random(seed)
    res = residual_distribution(target_probs, draft_probs)
    counts = [0] * len(target_probs)
    accepted = 0
    for _ in range(num_samples):
        token, ok = speculative_sample_one(target_probs, draft_probs, rng, residual=res)
        counts[token] += 1
        if ok:
            accepted += 1
    empirical = [c / num_samples for c in counts]
    max_err = max(abs(a - b) for a, b in zip(empirical, target_probs))
    tv_dist = 0.5 * sum(abs(a - b) for a, b in zip(empirical, target_probs))
    return {
        "empirical_probs": empirical,
        "empirical_alpha": accepted / num_samples,
        "max_abs_error": max_err,
        "tv_distance": tv_dist,
    }


def expected_tokens_per_step(alpha: float, gamma: int) -> float:
    """Expected tokens emitted per target verification pass (Leviathan et al., 2023)."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    if gamma < 1:
        raise ValueError("gamma must be a positive integer")
    if abs(1.0 - alpha) < 1e-12:
        return float(gamma + 1)
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


def theoretical_speedup(alpha: float, gamma: int, cost_ratio: float) -> float:
    """Theoretical wall-clock speedup when draft step costs `cost_ratio` of target step."""
    if cost_ratio < 0.0:
        raise ValueError("cost_ratio must be non-negative")
    return expected_tokens_per_step(alpha, gamma) / (gamma * cost_ratio + 1.0)


def main() -> None:
    cases = [
        ("well-aligned", [0.45, 0.25, 0.15, 0.10, 0.05], [0.40, 0.28, 0.17, 0.10, 0.05]),
        ("mismatched  ", [0.10, 0.50, 0.25, 0.10, 0.05], [0.45, 0.15, 0.15, 0.15, 0.10]),
        ("zero-draft  ", [0.30, 0.35, 0.20, 0.15], [0.50, 0.50, 0.00, 0.00]),
        ("identical   ", [0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25]),
    ]

    print("Analytical marginal equivalence check (exact P_out vs target p):")
    for label, p, q in cases:
        alpha = expected_acceptance_rate(p, q)
        marginal = analytical_marginal_distribution(p, q)
        err = max(abs(a - b) for a, b in zip(marginal, p))
        assert err < 1e-14, f"{label} analytical error too large: {err}"
        print(f"  {label}: alpha={alpha:.4f}, max_abs_error={err:.3e} (< 1e-14 OK)")

    p_demo = [0.45, 0.25, 0.15, 0.10, 0.05]
    q_demo = [0.30, 0.30, 0.20, 0.15, 0.05]
    exact_alpha = expected_acceptance_rate(p_demo, q_demo)
    mc = monte_carlo_verify(p_demo, q_demo, num_samples=100_000, seed=42)
    print("\nMonte Carlo verification (100,000 draws, seed=42):")
    print(f"  target p    : {[round(x, 4) for x in p_demo]}")
    print(f"  empirical p : {[round(x, 4) for x in mc['empirical_probs']]}")
    print(f"  alpha exact : {exact_alpha:.4f} | empirical: {mc['empirical_alpha']:.4f}")
    print(f"  max_abs_err : {mc['max_abs_error']:.4f} | TV distance: {mc['tv_distance']:.4f}")

    print(f"\nTheoretical speedup at alpha={exact_alpha:.2f} (E[tokens] / (gamma * c + 1)):")
    print(f"  {'gamma':>5} | {'E[tok]':>7} | {'c=0.05':>8} | {'c=0.10':>8} | {'c=0.20':>8}")
    print("  " + "-" * 48)
    for gamma in (2, 4, 6, 8):
        e_tok = expected_tokens_per_step(exact_alpha, gamma)
        s05 = theoretical_speedup(exact_alpha, gamma, 0.05)
        s10 = theoretical_speedup(exact_alpha, gamma, 0.10)
        s20 = theoretical_speedup(exact_alpha, gamma, 0.20)
        print(f"  {gamma:>5} | {e_tok:>7.2f} | {s05:>7.2f}x | {s10:>7.2f}x | {s20:>7.2f}x")
    print("\nNote: Speedup formula assumes memory-bound verification (target verifies gamma+1")
    print("tokens in ~1 target step); high concurrency or large gamma degrades this assumption.")


if __name__ == "__main__":
    main()
