"""Discrete-event simulation comparing static, continuous, and KV-constrained batching.

Run: python3 examples/continuous_batching_toy.py
Pure Python standard library only (no PyTorch, no downloads).
Simulates serving under heterogeneous and uniform output-length workloads, including:
1. Static batching vs iteration-level continuous batching (isolating head-of-line blocking),
2. Continuous batching with explicit Prefill cost, Poisson arrivals, and a finite KV-cache
   token budget that triggers LIFO preemption/recompute when long outputs pile up.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Callable


@dataclass(frozen=True)
class RequestSpec:
    req_id: int
    arrival_ms: float
    output_tokens: int
    prompt_tokens: int = 256

    def __post_init__(self) -> None:
        if self.output_tokens < 1 or self.prompt_tokens < 1 or self.arrival_ms < 0:
            raise ValueError("output_tokens and prompt_tokens must be >= 1, arrival_ms >= 0")


@dataclass(frozen=True)
class RequestResult:
    req_id: int
    arrival_ms: float
    finish_ms: float
    output_tokens: int
    first_token_ms: float = 0.0

    @property
    def latency_ms(self) -> float:
        return self.finish_ms - self.arrival_ms

    @property
    def ttft_ms(self) -> float:
        return self.first_token_ms - self.arrival_ms


def default_step_time_ms(active_batch_size: int) -> float:
    """Memory-bound decode step duration: fixed weight-read cost + mild per-slot KV cost."""
    if active_batch_size < 1:
        raise ValueError("active_batch_size must be positive")
    return 10.0 + 0.25 * active_batch_size


def default_prefill_time_ms(prompt_tokens: int) -> float:
    """Simple linear-plus-overhead prefill cost for a newly admitted request."""
    return 12.0 + 0.04 * prompt_tokens


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile for q in [0, 100]."""
    if not values:
        raise ValueError("values must be non-empty")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (q / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _summarize(
    results: list[RequestResult],
    total_time_ms: float,
    total_tokens: int,
    useful_slot_steps: int,
    allocated_slot_steps: int,
    *,
    preemptions: int = 0,
    include_ttft: bool = False,
) -> dict[str, float]:
    latencies = [r.latency_ms for r in results]
    summary = {
        "total_time_ms": total_time_ms,
        "throughput_tok_s": total_tokens / (total_time_ms / 1000.0),
        "mean_latency_ms": sum(latencies) / len(latencies),
        "p50_latency_ms": percentile(latencies, 50.0),
        "p95_latency_ms": percentile(latencies, 95.0),
        "slot_utilization": useful_slot_steps / allocated_slot_steps,
    }
    if include_ttft:
        ttfts = [r.ttft_ms for r in results]
        summary["p95_ttft_ms"] = percentile(ttfts, 95.0)
        summary["preemptions"] = float(preemptions)
    return summary


def simulate_static_batching(
    requests: list[RequestSpec],
    *,
    max_batch_size: int = 8,
    step_time_fn: Callable[[int], float] = default_step_time_ms,
) -> dict[str, float]:
    """Static batching: once a batch starts, no slot is freed until the longest sequence finishes."""
    if not requests or max_batch_size < 1:
        raise ValueError("requests must be non-empty and max_batch_size >= 1")
    pending = sorted(requests, key=lambda r: (r.arrival_ms, r.req_id))
    idx = 0
    now = 0.0
    results: list[RequestResult] = []
    useful_slot_steps = 0
    allocated_slot_steps = 0

    while idx < len(pending):
        if pending[idx].arrival_ms > now:
            now = pending[idx].arrival_ms
        batch: list[RequestSpec] = []
        while idx < len(pending) and len(batch) < max_batch_size and pending[idx].arrival_ms <= now:
            batch.append(pending[idx])
            idx += 1

        max_len = max(r.output_tokens for r in batch)
        step_ms = step_time_fn(len(batch))
        now += max_len * step_ms
        useful_slot_steps += sum(r.output_tokens for r in batch)
        allocated_slot_steps += max_batch_size * max_len

        for r in batch:
            results.append(
                RequestResult(
                    req_id=r.req_id,
                    arrival_ms=r.arrival_ms,
                    finish_ms=now,
                    output_tokens=r.output_tokens,
                )
            )

    total_tokens = sum(r.output_tokens for r in requests)
    return _summarize(results, now, total_tokens, useful_slot_steps, allocated_slot_steps)


def simulate_continuous_batching(
    requests: list[RequestSpec],
    *,
    max_batch_size: int = 8,
    step_time_fn: Callable[[int], float] = default_step_time_ms,
) -> dict[str, float]:
    """Continuous batching: finished requests exit each iteration and waiting ones enter immediately."""
    if not requests or max_batch_size < 1:
        raise ValueError("requests must be non-empty and max_batch_size >= 1")
    pending = sorted(requests, key=lambda r: (r.arrival_ms, r.req_id))
    idx = 0
    now = 0.0
    active: list[tuple[RequestSpec, int]] = []  # (request, remaining_tokens)
    results: list[RequestResult] = []
    useful_slot_steps = 0
    allocated_slot_steps = 0

    while idx < len(pending) or active:
        if not active and idx < len(pending) and pending[idx].arrival_ms > now:
            now = pending[idx].arrival_ms

        while idx < len(pending) and len(active) < max_batch_size and pending[idx].arrival_ms <= now:
            req = pending[idx]
            active.append((req, req.output_tokens))
            idx += 1

        batch_size = len(active)
        now += step_time_fn(batch_size)
        useful_slot_steps += batch_size
        allocated_slot_steps += max_batch_size

        next_active: list[tuple[RequestSpec, int]] = []
        for req, remaining in active:
            rem = remaining - 1
            if rem == 0:
                results.append(
                    RequestResult(
                        req_id=req.req_id,
                        arrival_ms=req.arrival_ms,
                        finish_ms=now,
                        output_tokens=req.output_tokens,
                    )
                )
            else:
                next_active.append((req, rem))
        active = next_active

    total_tokens = sum(r.output_tokens for r in requests)
    return _summarize(results, now, total_tokens, useful_slot_steps, allocated_slot_steps)


def simulate_kv_constrained_batching(
    requests: list[RequestSpec],
    *,
    max_batch_size: int = 8,
    max_kv_tokens: int = 3200,
    step_time_fn: Callable[[int], float] = default_step_time_ms,
    prefill_time_fn: Callable[[int], float] = default_prefill_time_ms,
) -> dict[str, float]:
    """Continuous batching with Prefill interference and finite-KV LIFO preemption.

    Each step first grows the running requests by one token. If they no longer fit in
    `max_kv_tokens`, the newest one is preempted: its KV is freed, the tokens it already
    produced are kept, and a later prefill recomputes both (vLLM's recompute mode).
    Waiting requests are admitted only in steps without preemption.
    """
    if not requests or max_batch_size < 1 or max_kv_tokens < 1:
        raise ValueError("requests non-empty, max_batch_size >= 1, max_kv_tokens >= 1")
    for r in requests:
        # Preemption cannot help a request that is larger than the whole pool.
        if r.prompt_tokens + r.output_tokens > max_kv_tokens:
            raise ValueError(f"request {r.req_id} exceeds max_kv_tokens={max_kv_tokens}")
    waiting: list[tuple[RequestSpec, int, float]] = [
        (r, 0, 0.0) for r in sorted(requests, key=lambda r: (r.arrival_ms, r.req_id))
    ]  # (request, generated_so_far, first_token_ms)
    active: list[list[object]] = []  # [req, generated, first_token_ms]
    now = 0.0
    results: list[RequestResult] = []
    useful_slot_steps = 0
    allocated_slot_steps = 0
    preemptions = 0

    def kv_needed() -> int:
        """KV of all active requests, including the token each one adds in this step."""
        return sum(int(item[0].prompt_tokens) + int(item[1]) + 1 for item in active)

    while waiting or active:
        # Advance clock if idle and next arrival is in the future.
        if not active and waiting and waiting[0][0].arrival_ms > now:
            now = waiting[0][0].arrival_ms

        # Running requests come first: LIFO preempt the newest until the rest can grow.
        preempted = False
        while kv_needed() > max_kv_tokens:
            victim = active.pop()
            preempted = True
            preemptions += 1
            # Re-queue at the front; prompt and generated tokens are recomputed together.
            waiting.insert(0, (victim[0], int(victim[1]), float(victim[2])))

        # Admit ready requests while both batch-slot and KV budgets allow.
        admitted_prefill_ms = 0.0
        while (
            not preempted
            and waiting
            and len(active) < max_batch_size
            and waiting[0][0].arrival_ms <= now
        ):
            req, prev_gen, first_ms = waiting[0]
            if kv_needed() + req.prompt_tokens + prev_gen + 1 > max_kv_tokens:
                break
            waiting.pop(0)
            admitted_prefill_ms += prefill_time_fn(req.prompt_tokens + prev_gen)
            active.append([req, prev_gen, first_ms])

        batch_size = len(active)
        step_ms = admitted_prefill_ms + step_time_fn(batch_size)
        now += step_ms
        useful_slot_steps += batch_size
        allocated_slot_steps += max_batch_size

        next_active: list[list[object]] = []
        for item in active:
            req = item[0]
            gen = int(item[1]) + 1
            first_ms = float(item[2]) or now
            if gen >= req.output_tokens:
                results.append(
                    RequestResult(
                        req_id=req.req_id,
                        arrival_ms=req.arrival_ms,
                        finish_ms=now,
                        output_tokens=req.output_tokens,
                        first_token_ms=first_ms,
                    )
                )
            else:
                item[1] = gen
                item[2] = first_ms
                next_active.append(item)
        active = next_active

    total_tokens = sum(r.output_tokens for r in requests)
    return _summarize(
        results, now, total_tokens, useful_slot_steps, allocated_slot_steps,
        preemptions=preemptions, include_ttft=True,
    )


def generate_heterogeneous_workload(
    num_requests: int = 64,
    *,
    seed: int = 42,
) -> list[RequestSpec]:
    """80% short replies (8-24 tokens) mixed with 20% long replies (120-240 tokens)."""
    rng = random.Random(seed)
    requests: list[RequestSpec] = []
    arrival = 0.0
    for req_id in range(num_requests):
        if rng.random() < 0.20:
            length = rng.randint(120, 240)
            prompt = rng.randint(512, 1024)
        else:
            length = rng.randint(8, 24)
            prompt = rng.randint(128, 384)
        requests.append(
            RequestSpec(req_id=req_id, arrival_ms=arrival, output_tokens=length, prompt_tokens=prompt)
        )
        # Exponential inter-arrival (Poisson process, mean 35 ms) leaves realistic load variation.
        arrival += rng.expovariate(1.0 / 35.0)
    return requests


def generate_uniform_workload(
    num_requests: int = 64,
    *,
    output_tokens: int = 48,
    seed: int = 42,
) -> list[RequestSpec]:
    """Fixed output length across all requests to contrast with heterogeneous lengths."""
    rng = random.Random(seed)
    requests: list[RequestSpec] = []
    arrival = 0.0
    for req_id in range(num_requests):
        requests.append(
            RequestSpec(req_id=req_id, arrival_ms=arrival, output_tokens=output_tokens, prompt_tokens=256)
        )
        arrival += rng.expovariate(1.0 / 35.0)
    return requests


def _print_comparison(title: str, static_m: dict[str, float], cont_m: dict[str, float]) -> None:
    print(title)
    print(f"  {'Metric':<20} | {'Static':>12} | {'Continuous':>12} | {'Delta':>12}")
    print("  " + "-" * 65)
    rows = [
        ("Throughput (tok/s)", "throughput_tok_s", "{:.1f}", True),
        ("Slot utilization", "slot_utilization", "{:.1%}", True),
        ("Mean latency (ms)", "mean_latency_ms", "{:.1f}", False),
        ("P50 latency (ms)", "p50_latency_ms", "{:.1f}", False),
        ("P95 latency (ms)", "p95_latency_ms", "{:.1f}", False),
        ("Total time (ms)", "total_time_ms", "{:.1f}", False),
    ]
    for label, key, fmt, higher_better in rows:
        sv, cv = static_m[key], cont_m[key]
        if higher_better:
            delta = f"{cv / sv:.2f}x"
        else:
            delta = f"{(cv - sv) / sv:+.1%}"
        print(f"  {label:<20} | {fmt.format(sv):>12} | {fmt.format(cv):>12} | {delta:>12}")


def main() -> None:
    hetero = generate_heterogeneous_workload(num_requests=64, seed=42)
    static_h = simulate_static_batching(hetero, max_batch_size=8)
    cont_h = simulate_continuous_batching(hetero, max_batch_size=8)

    assert cont_h["throughput_tok_s"] > static_h["throughput_tok_s"]
    assert cont_h["mean_latency_ms"] < static_h["mean_latency_ms"]
    assert cont_h["p95_latency_ms"] < static_h["p95_latency_ms"]

    _print_comparison("Heterogeneous lengths (64 reqs, Poisson arrivals, B_max=8):", static_h, cont_h)
    print()

    kv_loose = simulate_kv_constrained_batching(hetero, max_batch_size=8, max_kv_tokens=8192)
    kv_tight = simulate_kv_constrained_batching(hetero, max_batch_size=8, max_kv_tokens=2048)
    print("With Prefill cost & finite KV budget (same 64 heterogeneous requests):")
    print(
        f"  KV=8192 tokens -> throughput={kv_loose['throughput_tok_s']:.1f} tok/s, "
        f"P95 TTFT={kv_loose['p95_ttft_ms']:.1f} ms, P95 E2E={kv_loose['p95_latency_ms']:.1f} ms, "
        f"slot_util={kv_loose['slot_utilization']:.1%}, preemptions={int(kv_loose['preemptions'])}"
    )
    print(
        f"  KV=2048 tokens -> throughput={kv_tight['throughput_tok_s']:.1f} tok/s, "
        f"P95 TTFT={kv_tight['p95_ttft_ms']:.1f} ms, P95 E2E={kv_tight['p95_latency_ms']:.1f} ms, "
        f"slot_util={kv_tight['slot_utilization']:.1%}, preemptions={int(kv_tight['preemptions'])}"
    )
    print()

    uniform = generate_uniform_workload(num_requests=64, output_tokens=48, seed=42)
    static_u = simulate_static_batching(uniform, max_batch_size=8)
    cont_u = simulate_continuous_batching(uniform, max_batch_size=8)
    _print_comparison("Uniform lengths (64 reqs, all 48 tokens, B_max=8):", static_u, cont_u)


if __name__ == "__main__":
    main()
