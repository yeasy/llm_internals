"""Regression contracts and numerical verifications for authoritative revisions."""
from __future__ import annotations

import math
from pathlib import Path
import random
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples import (
    continuous_batching_toy,
    flash_attention_toy,
    rlvr_countdown_verifier,
    speculative_decoding_toy,
)
from tools import build_html_reader


class AuthoritativeRevisionContracts(unittest.TestCase):
    def read(self, rel_path: str) -> str:
        return (ROOT / rel_path).read_text(encoding="utf-8")

    def test_pascanu_vanishing_condition_uses_largest_singular_value_not_spectral_radius(self):
        # Counterexample: W has spectral radius sqrt(0.5) < 1, yet diag(1, 0) @ W
        # has top-left entry 1.5, so repeated products diverge as 1.5^k.
        w = ((1.5, 2.0), (-1.0, -1.0))
        trace = w[0][0] + w[1][1]
        det = w[0][0] * w[1][1] - w[0][1] * w[1][0]
        disc = trace * trace - 4 * det
        self.assertLess(disc, 0)
        spectral_radius = math.sqrt(det)
        self.assertLess(spectral_radius, 1.0)
        # With D = diag(1, 0), (D W)^k grows at 1.5^k -> infinity.
        self.assertGreater(w[0][0], 1.0)

        text = self.read("01_introduction/1.2_rnn_cnn_limits.md")
        self.assertIn("最大奇异值", text)
        self.assertNotIn("谱半径：$$\\lambda_1 < 1/\\gamma$$ 是梯度消失的**充分**条件", text)

    def test_mla_absorption_avoids_offline_premerge_weight_blowup(self):
        # DeepSeek-V3 dimensions: d=7168, n_h=128, d_h=128, d_c=512, d_c'=1536.
        d, n_h, d_h, d_c, d_cq = 7168, 128, 128, 512, 1536
        separate_q_k = d * d_cq + d_cq * (n_h * d_h) + d_c * (n_h * d_h)
        premerged_q_k = d * (n_h * d_c)
        self.assertGreater(premerged_q_k / separate_q_k, 10.0)
        separate_v_o = d_c * (n_h * d_h) + (n_h * d_h) * d
        premerged_v_o = (n_h * d_c) * d
        self.assertGreater(premerged_v_o / separate_v_o, 3.5)

        text = self.read("10_inference_optimization/10.2_kv_cache.md")
        self.assertNotIn("可以预先合并成一个矩阵", text)
        self.assertNotIn("再乘一次预先合并的", text)
        self.assertIn("结合律", text)

    def test_moe_h100_w8a8_fp8_ridge_point_distinguished_from_w8a16(self):
        h100_bf16_peak = 990.0
        h100_fp8_peak = 1979.0
        h100_hbm_bw = 3.35
        ridge_bf16 = h100_bf16_peak / h100_hbm_bw
        ridge_fp8 = h100_fp8_peak / h100_hbm_bw
        self.assertAlmostEqual(ridge_bf16, 295.5, delta=1.0)
        self.assertAlmostEqual(ridge_fp8, 590.7, delta=1.0)
        # Under W8A8 FP8, I = 2b >= 591 => b >= ~295 (same as BF16).
        self.assertGreater(ridge_fp8 / 2.0, 290.0)

        text = self.read("14_future_trends/14.2_moe.md")
        self.assertIn("591", text)
        self.assertIn("W8A8", text)
        self.assertIn("W8A16", text)

    def test_alibi_plus_rn_overflow_and_rope_bf16_mantissa_fixed(self):
        # At r=0.5, n=131072, +r*n = 65536 overflows FP16 (max 65504).
        self.assertGreater(0.5 * 131072, 65504)
        alibi = self.read("04_position_encoding/4.4_alibi_others.md")
        self.assertIn("溢出", alibi)
        self.assertNotIn("所以偏置只需要键的位置，每个头只存一个斜率，可以在注意力内核里按位置现算", alibi)

        rope = self.read("04_position_encoding/4.3_rope.md")
        self.assertIn("7 位显式尾数", rope)
        self.assertNotIn("bf16 只有 8 位尾数", rope)
        self.assertIn("StreamingLLM", rope)

    def test_prefill_emits_the_first_token_and_final_token_needs_no_kv(self):
        toy = continuous_batching_toy
        for output_tokens in (1, 2):
            with self.subTest(output_tokens=output_tokens):
                request = toy.RequestSpec(0, 0, output_tokens, prompt_tokens=4)
                result = toy.simulate_kv_constrained_batching(
                    [request], max_kv_tokens=4 + output_tokens - 1
                )
                self.assertAlmostEqual(result["p95_ttft_ms"], 12.16)
                self.assertAlmostEqual(result["total_time_ms"], 12.16 + 10.25 * (output_tokens - 1))
                with self.assertRaises(ValueError):
                    toy.simulate_kv_constrained_batching([request], max_kv_tokens=4 + output_tokens - 2)

    def test_recompute_preserves_first_token_time_and_avoids_an_extra_decode(self):
        toy = continuous_batching_toy
        prefills, decodes = [], []

        def prefill(length):
            prefills.append(length)
            return toy.default_prefill_time_ms(length)

        def decode(size):
            decodes.append(size)
            return toy.default_step_time_ms(size)

        result = toy.simulate_kv_constrained_batching(
            [toy.RequestSpec(i, 0, 2, prompt_tokens=4) for i in range(2)],
            max_kv_tokens=8, prefill_time_fn=prefill, step_time_fn=decode,
        )
        self.assertEqual(result["preemptions"], 1)
        self.assertEqual(prefills, [4, 4, 5])
        self.assertEqual(decodes, [1])
        self.assertAlmostEqual(result["p95_ttft_ms"], 12.16 * 1.95)
        self.assertAlmostEqual(result["total_time_ms"], 12.16 * 2 + 10.25 + 12.20)

    def test_tied_decimal_rewards_give_zero_with_or_without_std_normalization(self):
        for normalize in (False, True):
            self.assertEqual(
                rlvr_countdown_verifier.group_advantages([0.7] * 7, normalize_std=normalize),
                [0.0] * 7,
            )

    def test_zero_dependency_toy_examples_verify_numerics(self):
        # 1. Tiled online softmax matches standard attention to ~1e-15.
        rng = random.Random(42)
        q = flash_attention_toy.make_matrix(17, 8, rng)
        k = flash_attention_toy.make_matrix(17, 8, rng)
        v = flash_attention_toy.make_matrix(17, 8, rng)
        for causal in (False, True):
            ref = flash_attention_toy.standard_attention(q, k, v, causal=causal)
            tiled = flash_attention_toy.tiled_online_attention(
                q, k, v, block_q=5, block_kv=4, causal=causal
            )
            diff = max(
                abs(a - b)
                for row_ref, row_tiled in zip(ref, tiled)
                for a, b in zip(row_ref, row_tiled)
            )
            self.assertLess(diff, 1e-12)

        # 2. Speculative decoding marginal distribution equals target p exactly.
        p = [0.55, 0.25, 0.15, 0.05]
        q_dist = [0.40, 0.35, 0.15, 0.10]
        marginal = speculative_decoding_toy.analytical_marginal_distribution(p, q_dist)
        for pi, mi in zip(p, marginal):
            self.assertAlmostEqual(pi, mi, places=14)

        # 3. Continuous batching beats static batching on heterogeneous lengths,
        # and finite KV budget triggers preemption & degrades TTFT/throughput.
        reqs = continuous_batching_toy.generate_heterogeneous_workload()
        static = continuous_batching_toy.simulate_static_batching(reqs, max_batch_size=8)
        cont = continuous_batching_toy.simulate_continuous_batching(reqs, max_batch_size=8)
        self.assertGreater(cont["throughput_tok_s"], static["throughput_tok_s"] * 1.5)
        self.assertLess(cont["p95_latency_ms"], static["p95_latency_ms"] * 0.5)
        kv_loose = continuous_batching_toy.simulate_kv_constrained_batching(
            reqs, max_batch_size=8, max_kv_tokens=8192
        )
        kv_tight = continuous_batching_toy.simulate_kv_constrained_batching(
            reqs, max_batch_size=8, max_kv_tokens=2048
        )
        self.assertEqual(kv_loose["preemptions"], 0.0)
        self.assertGreater(kv_tight["preemptions"], 0.0)
        self.assertGreater(kv_tight["p95_ttft_ms"], kv_loose["p95_ttft_ms"] * 2.0)
        for prefix in ("", "en/"):
            appendix = self.read(prefix + "appendix/a6_practice_path.md")
            row = next(line for line in appendix.splitlines() if line.startswith("| `examples/continuous_batching_toy.py`"))
            for result in (kv_loose, kv_tight):
                self.assertIn(f"{result['throughput_tok_s']:.1f} tok/s", row)
                self.assertIn(f"{result['p95_ttft_ms']:.1f} ms", row)
            self.assertIn(f"{kv_loose['slot_utilization']:.1%}", row)
            self.assertIn(f"`{kv_tight['preemptions']:.0f}`", row)

        # 4. RLVR Countdown AST verifier handles exact rationals & blocks hacks.
        nums, target = [3, 3, 8, 8], 24
        ok_reward, _ = rlvr_countdown_verifier.verify_countdown(
            "推理过程：<answer>8 / (3 - 8 / 3)</answer>", nums, target
        )
        self.assertEqual(ok_reward, 1.0)
        for hack in (
            "<answer>24</answer>",
            "<answer>8 + 8 + 8</answer>",
            "<answer>__import__('os').system('echo 24')</answer>",
            "<answer>24</answer><answer>8 / (3 - 8 / 3)</answer>",
            "<answer>8 / (3 - 3) + 8</answer>",
        ):
            r, _ = rlvr_countdown_verifier.verify_countdown(hack, nums, target)
            self.assertEqual(r, 0.0, f"failed to block hack: {hack}")
        adv = rlvr_countdown_verifier.group_advantages([1.0, 0.0, 0.0, 1.0], normalize_std=True)
        self.assertAlmostEqual(sum(adv), 0.0, places=9)

    def test_html_reader_preserves_cross_page_anchors(self):
        path_to_id = {
            "appendix/a9_impl_reference.md": "p99",
            "appendix/a6_practice_path.md": "p96",
        }
        rewritten = build_html_reader.process_file(
            "见[附录 A.9](../appendix/a9_impl_reference.md#impl-flash-attention)。",
            "10_inference_optimization",
            [],
            path_to_id,
        )
        self.assertIn("#impl-flash-attention", rewritten)
        self.assertIn('data-page="p99"', rewritten)

    def test_html_reader_template_escapes_dollar_signs(self):
        # Pandoc reads "$" as the start of a variable; a literal one is "$$".
        rest = re.sub(r"\$(?:title|body)\$|\$\$", "", build_html_reader.TEMPLATE)
        self.assertNotIn("$", rest)


if __name__ == "__main__":
    unittest.main()
