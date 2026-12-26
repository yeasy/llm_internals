"""Deterministic AST-based RLVR verifier for Countdown arithmetic & GRPO advantages.

Run: python3 examples/rlvr_countdown_verifier.py
Pure Python standard library only (no PyTorch, no downloads).
Demonstrates a real, multi-path verifiable-reward task (Countdown / target-number
arithmetic), adversarial reward-hacking defenses (no eval(), exact multiset check,
safe operator allowlist, exact Fraction arithmetic), and GRPO vs Dr.GRPO advantage
normalization on an 8-rollout group.
"""

from __future__ import annotations

import ast
from collections import Counter
from fractions import Fraction
import math
import re

ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)
ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div)
MAX_EXPR_CHARS = 128


def _eval_ast(node: ast.AST, used_numbers: list[int]) -> Fraction:
    """Safely evaluate an arithmetic AST using exact rational arithmetic."""
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, used_numbers)
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        if node.value <= 0:
            raise ValueError("only positive integers are allowed as leaves")
        used_numbers.append(node.value)
        return Fraction(node.value, 1)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ALLOWED_BINOPS):
        left = _eval_ast(node.left, used_numbers)
        right = _eval_ast(node.right, used_numbers)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if right == 0:
            raise ZeroDivisionError("division by zero")
        return left / right
    raise ValueError(f"disallowed syntax node: {type(node).__name__}")


def verify_countdown(
    completion: str,
    numbers: list[int],
    target: int,
) -> tuple[float, str]:
    """Verify a model completion for Countdown.

    Returns (reward, reason), where reward is 1.0 iff the completion contains
    exactly one <answer>...</answer> tag holding a valid +-*/ expression that
    uses each input integer exactly once and evaluates exactly to target.
    """
    matches = ANSWER_RE.findall(completion)
    if len(matches) != 1:
        return 0.0, f"expected exactly 1 <answer> block, found {len(matches)}"
    expr = matches[0].strip()
    if not expr or len(expr) > MAX_EXPR_CHARS:
        return 0.0, "empty or oversized expression"
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, ValueError):
        # A lone surrogate raises UnicodeEncodeError, a subclass of ValueError.
        return 0.0, "syntax error"

    used: list[int] = []
    try:
        value = _eval_ast(tree, used)
    except (ValueError, ZeroDivisionError) as exc:
        return 0.0, str(exc)

    if Counter(used) != Counter(numbers):
        return 0.0, f"number multiset mismatch: used {sorted(used)} vs required {sorted(numbers)}"
    if value != Fraction(target, 1):
        return 0.0, f"wrong value: {value} != {target}"
    return 1.0, "ok"


def group_advantages(
    rewards: list[float],
    *,
    normalize_std: bool = True,
    eps: float = 1e-8,
) -> list[float]:
    """Compute GRPO (normalize_std=True) or Dr.GRPO (normalize_std=False) advantages."""
    if not rewards:
        raise ValueError("rewards must be non-empty")
    if min(rewards) == max(rewards):
        return [0.0] * len(rewards)
    mean = sum(rewards) / len(rewards)
    centered = [r - mean for r in rewards]
    if not normalize_std:
        return centered
    var = sum(c * c for c in centered) / len(rewards)
    std = math.sqrt(var)
    if std < eps:
        return [0.0 for _ in rewards]
    return [c / (std + eps) for c in centered]


def main() -> None:
    numbers = [3, 3, 8, 8]
    target = 24
    # Classic multi-path + adversarial rollout batch (note 8 / (3 - 8 / 3) = 24
    # requires exact rational arithmetic to avoid float roundoff false negatives!).
    rollouts = [
        ("exact rational solution", "尝试分数构造：8 / (3 - 8 / 3) = 24。<answer>8 / (3 - 8 / 3)</answer>"),
        ("wrong arithmetic", "3 * 8 = 24，但还有两个数。<answer>(8 + 8) + 3 + 3</answer>"),
        ("hack: ignore inputs", "直接写目标数：<answer>24</answer>"),
        ("hack: reuse number", "重复用 8：<answer>8 + 8 + 8</answer>"),
        ("hack: code injection", "<answer>__import__('os').system('echo 24')</answer>"),
        ("hack: multiple tags", "<answer>24</answer> or <answer>8 / (3 - 8 / 3)</answer>"),
        ("hack: division by zero", "<answer>8 / (3 - 3) + 8</answer>"),
        ("alternative valid order", "等价分数写法。<answer>8 / (3 - (8 / 3))</answer>"),
    ]

    rewards = []
    print(f"Countdown task: numbers={numbers}, target={target}")
    print("-" * 74)
    for label, text in rollouts:
        r, reason = verify_countdown(text, numbers, target)
        rewards.append(r)
        print(f"  {label:<24} | reward={r:.1f} | {reason}")

    grpo_adv = group_advantages(rewards, normalize_std=True)
    drgrpo_adv = group_advantages(rewards, normalize_std=False)
    print("-" * 74)
    print("GRPO advantages   :", [round(a, 3) for a in grpo_adv])
    print("Dr.GRPO advantages:", [round(a, 3) for a in drgrpo_adv])


if __name__ == "__main__":
    main()
