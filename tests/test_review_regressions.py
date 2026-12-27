"""Recompute cross-chapter figures from their inputs and require both editions to match."""

from __future__ import annotations

import ast
import math
import re
import unittest
from pathlib import Path

from examples.continuous_batching_toy import RequestSpec, percentile
from examples.flash_attention_toy import tiled_hbm_elements
from examples.rlvr_countdown_verifier import verify_countdown


ROOT = Path(__file__).resolve().parents[1]
EDITIONS = {"zh": ROOT, "en": ROOT / "en"}

GIB = 1024**3
# Llama 3 8B, from its config.json.
D, LAYERS, HEADS, KV_HEADS, FFN, VOCAB = 4096, 32, 32, 8, 14336, 128256
HEAD_DIM = D // HEADS
PER_LAYER = 2 * D * D + 2 * D * KV_HEADS * HEAD_DIM + 3 * D * FFN
PARAMS_8B = LAYERS * PER_LAYER + 2 * VOCAB * D + (2 * LAYERS + 1) * D
KV_BYTES_PER_TOKEN = 2 * LAYERS * KV_HEADS * HEAD_DIM * 2


def read(edition: str, relative: str) -> str:
    return (EDITIONS[edition] / relative).read_text(encoding="utf-8")


def line_with(text: str, *needles: str) -> str:
    """Return the only line that contains every needle."""
    hits = [
        line for line in text.splitlines() if all(needle in line for needle in needles)
    ]
    if len(hits) != 1:
        raise AssertionError(f"expected one line with {needles}, found {len(hits)}")
    return hits[0]


class CapacityTests(unittest.TestCase):
    """An H100 has 80 GiB of HBM, not 80 decimal gigabytes."""

    def test_8b_concurrency_uses_binary_capacity(self):
        weights = PARAMS_8B * 2
        free = 80 * GIB - weights
        limit = free / (4096 * KV_BYTES_PER_TOKEN)
        self.assertEqual(round(weights / 1e9, 2), 16.06)
        self.assertEqual(round(limit), 130)
        for edition in EDITIONS:
            with self.subTest(edition=edition):
                line = line_with(
                    read(edition, "10_inference_optimization/10.1_bottleneck.md"),
                    "85.9 − 16.06",
                )
                self.assertIn(f"{round(limit)}", line)
                for path in ("02_attention/2.5_complexity_limits.md",
                             "03_components/3.7_full_architecture.md"):
                    text = read(edition, path)
                    self.assertRegex(text, r"85\.9\s*GB")
                    self.assertNotIn("63.94", text)

    def test_70b_concurrency_uses_binary_capacity(self):
        per_request = 4096 * 2 * 80 * 8 * 128 * 2
        free = 8 * 80 * GIB - 140e9
        gqa, mha = free / per_request, free / (per_request * 8)
        self.assertEqual(round(free / 1e9), 547)
        self.assertEqual((round(gqa), round(mha)), (408, 51))
        for edition in EDITIONS:
            with self.subTest(edition=edition):
                line = line_with(
                    read(edition, "10_inference_optimization/10.2_kv_cache.md"),
                    "547 ÷ 1.34",
                )
                for value in (408, 51):
                    self.assertRegex(line, rf"\b{value}\b")

    def test_kv_pool_is_the_same_everywhere_in_chapter_11(self):
        pool = 80 * GIB * 0.9 - PARAMS_8B * 2 - 2e9
        self.assertAlmostEqual(pool / 1e9, 59.25, delta=0.011)
        self.assertAlmostEqual(pool / KV_BYTES_PER_TOKEN, 452_033, delta=40)
        for edition, root in EDITIONS.items():
            self.assertIn("59.25", read(edition, "11_serving/11.1_engines_overview.md"))
            for folder in ("11_serving", "appendix"):
                for path in sorted((root / folder).glob("*.md")):
                    with self.subTest(path=str(path.relative_to(ROOT))):
                        self.assertNotRegex(
                            path.read_text(encoding="utf-8"), r"53\.94|411,500|25,?720"
                        )


    def test_kv_pool_tensor_shape_in_the_implementation_reference(self):
        block_bytes = 16 * KV_BYTES_PER_TOKEN
        pool = 0.9 * 80 * GIB - PARAMS_8B * 2 - 2e9
        blocks = int(pool // block_bytes)
        self.assertEqual(blocks, 28252)
        for edition in EDITIONS:
            text = read(edition, "appendix/a9_impl_reference.md")
            with self.subTest(edition=edition):
                self.assertIn(f"[{blocks}, 8, 16, 256]", text)
                self.assertIn(f"{blocks * block_bytes / 1e9:.2f} GB", text)

    def test_single_gpu_70b_fp8_concurrency_in_the_hardware_section(self):
        kv = 4096 * 2 * 80 * 8 * 128 * 2
        expected = {"H100": (80, 1), "H200": (141, 45), "B200": (180, 73)}
        for edition in EDITIONS:
            text = read(edition, "11_serving/11.12_hardware.md")
            for name, (gib, concurrency) in expected.items():
                with self.subTest(edition=edition, gpu=name):
                    total = gib * GIB / 1e9
                    self.assertEqual(
                        int((total * 0.9 - 70 - 5) * 1e9 / kv), concurrency
                    )
                    line = line_with(text, f"- **{name}**", "× 0.9 − 70 − 5")
                    self.assertIn(f"{total:.1f} × 0.9", line)
                    self.assertRegex(line, rf"\b{concurrency}\b|\bone\b")


class ArchitectureArithmeticTests(unittest.TestCase):
    def test_deepseek_v3_active_parameters_follow_the_official_convention(self):
        d, vocab, layers, dense, expert = 7168, 129280, 61, 18432, 2048
        attention = (
            d * 1536 + 1536 * 128 * (128 + 64) + d * (512 + 64)
            + 512 * 128 * 256 + 128 * 128 * d
        ) * layers
        experts = (layers - 3) * (8 + 1) * 3 * d * expert
        router = (layers - 3) * 256 * d
        head = vocab * d
        official = attention + experts + router + 3 * 3 * d * dense + head
        self.assertEqual(f"{official / 1e9:.1f}", "36.6")
        self.assertEqual(f"{(official + head) / 1e9:.2f}", "37.55")
        self.assertEqual(f"{official / 671e9:.1%}", "5.5%")
        for edition in EDITIONS:
            with self.subTest(edition=edition):
                self.assertIn("36.6B", read(edition, "14_future_trends/14.2_moe.md"))

    def test_lm_head_share_excludes_the_input_table(self):
        head = VOCAB * D
        share = head / (PARAMS_8B - head)
        self.assertEqual(f"{share:.1%}", "7.0%")
        for edition in EDITIONS:
            for path in ("03_components/3.1_tokenization.md",
                         "05_pretraining/5.4_data_scaling.md"):
                with self.subTest(edition=edition, path=path):
                    line = line_with(read(edition, path), "dV", "7.0%")
                    self.assertNotIn("6.5%", line)
            self.assertIn("7.0%", read(edition, "appendix/a3_model_reference.md"))

    def test_encoder_decoder_counts_cross_attention(self):
        encoder, decoder = 4 + 8, 4 + 4 + 8
        parameters = (encoder + decoder) / encoder
        per_token = (encoder + decoder) / 2
        self.assertEqual(f"{parameters:.2f}", "2.33")
        self.assertEqual(per_token, 14)
        for edition in EDITIONS:
            with self.subTest(edition=edition):
                text = read(edition, "05_pretraining/5.3_encoder_decoder.md")
                self.assertIn("2.33P", text)
                self.assertIn("14d^2", text)

    def test_merging_mla_projections_would_enlarge_the_weights(self):
        d, q, rank, heads, head_dim, layers = 7168, 1536, 512, 128, 128, 61
        full, merged = heads * head_dim, heads * rank
        # An RMSNorm follows W^{DQ}, so only W^{UQ} and W^{UK} can be multiplied in advance.
        query = q * full + rank * full
        value = rank * full + full * d
        extra = (q * merged - query + d * merged - value) * layers * 2
        self.assertEqual(f"{query / 1e6:.1f}", "33.6")
        self.assertEqual(f"{q * merged / 1e6:.1f}", "100.7")
        self.assertEqual(f"{value / 1e6:.1f}", "125.8")
        self.assertEqual(f"{extra / 1e9:.1f}", "50.1")
        for edition in EDITIONS:
            with self.subTest(edition=edition):
                text = read(edition, "10_inference_optimization/10.2_kv_cache.md")
                for value_text in ("33.6M", "100.7M", "125.8M", "50.1 GB"):
                    self.assertIn(value_text, text)
                self.assertNotIn("93.8 GB", text)

    def test_span_corruption_loss_positions_count_the_sentinels(self):
        dropped = 512 * 0.15
        target = dropped + dropped / 3 + 1
        self.assertEqual(f"{target / 512:.2f}", "0.20")
        for edition in EDITIONS:
            with self.subTest(edition=edition):
                text = read(edition, "05_pretraining/5.3_encoder_decoder.md")
                self.assertIn("0.20T", line_with(text, "2.33P", "| T5 |"))

    def test_crossover_length_of_the_original_decoder_layer(self):
        # Linear 32nd^2 against quadratic 6n^2d once cross-attention is included.
        self.assertEqual(round(32 * 512 / 6), 2731)
        for edition in EDITIONS:
            with self.subTest(edition=edition):
                text = read(edition, "01_introduction/1.4_transformer_idea.md")
                self.assertIn("2,731", line_with(text, "6{,}144"))

    def test_node_forwarding_time_uses_h800_nvlink(self):
        payload = 4096 * 8 * 7168 * 3  # FP8 dispatch plus BF16 combine
        self.assertEqual(f"{payload / 160e9 * 1e3:.1f}", "4.4")
        self.assertEqual(f"{payload / 450e9 * 1e3:.1f}", "1.6")
        for edition in EDITIONS:
            with self.subTest(edition=edition):
                text = read(edition, "11_serving/11.8_multi_gpu_inference.md")
                self.assertIn("4.4 ms", line_with(text, "160 GB/s"))

    def test_scheduler_excludes_prefill_sample_from_decode_and_final_token_from_kv(self):
        a = PARAMS_8B * 2 / 3.35e12
        b = 1250 * KV_BYTES_PER_TOKEN / 3.35e12
        steps = 500 - 1
        peak = 1000 + 1000 - 1
        capacity = 320 / (steps * (a + b * 320))
        for edition in EDITIONS:
            with self.subTest(edition=edition):
                text = read(edition, "11_serving/11.3_scheduler_loop.md")
                line_with(text, f"| {peak:,} | {400_000 // peak} |")
                for rate in (5, 10, 20, 30):
                    rho = rate * steps * b
                    tpot = a / (1 - rho)
                    batch = rate * steps * tpot
                    line_with(
                        text, f"| {rate} | {rho:.3f} | {batch:.1f} | "
                        f"{tpot * 1000:.2f} | {batch * 1250:,.0f} |",
                    )
                line_with(text, f"{steps} × 0.02044", f"{capacity:.1f}", f"{1 / (steps * b):.1f}")
                line_with(text, "λ = 35", f"{(35 - capacity) * 60:.0f}")

    def test_capacity_plan_steady_state_and_limit(self):
        a = PARAMS_8B * 2 / 3.35e12
        b = 1250 * KV_BYTES_PER_TOKEN / 3.35e12
        prefill, steps = 0.0359, 500 - 1

        def steady_batch(rate):
            return rate * steps * a / (1 - rate * prefill - rate * steps * b)

        batch = steady_batch(10)
        self.assertEqual(round(batch), 60)
        self.assertEqual(round(batch / (10 * steps) * 1e3), 12)
        limit = (1 - a / 0.04) / (prefill + steps * b)
        self.assertEqual(f"{limit:.1f}", "14.6")
        self.assertAlmostEqual(steady_batch(limit) / (limit * steps), 0.04)
        self.assertGreater(20 * (prefill + steps * b), 1)
        for edition in EDITIONS:
            with self.subTest(edition=edition):
                text = read(edition, "11_serving/11.13_best_practices.md")
                line_with(text, f"10 × {steps} ×", f"{10 * steps * b:.3f}", "≈ 60`", "14.6", "72%", "49%")

    def test_idle_sessions_share_the_system_prompt(self):
        self.assertEqual(round((450_000 - 1000) / 4000, -1), 110)
        self.assertEqual(4000 * KV_BYTES_PER_TOKEN // 1024**2, 500)
        for edition in EDITIONS:
            with self.subTest(edition=edition):
                text = read(edition, "11_serving/11.5_prefix_reuse.md")
                line_with(text, "500 MiB", "110")


class CitationTests(unittest.TestCase):
    def test_completep_does_not_point_at_an_unrelated_paper(self):
        for path in sorted(ROOT.rglob("*.md")):
            if any(part.startswith(".") or part == "node_modules"
                   for part in path.relative_to(ROOT).parts):
                continue
            with self.subTest(path=str(path.relative_to(ROOT))):
                self.assertNotIn("2504.13137", path.read_text(encoding="utf-8"))

    def test_reward_model_accuracy_is_not_reported_as_labeler_agreement(self):
        for edition in EDITIONS:
            with self.subTest(edition=edition):
                text = read(edition, "08_alignment/8.2_rlhf.md").replace("\\%", "%")
                line = line_with(text, "72.4%", "69.6%", "72.6%")
                subject = {"zh": "奖励模型在训练组上的准确率", "en": "Reward model accuracy"}
                self.assertIn(subject[edition], line)

    def test_reference_list_covers_every_arxiv_id_in_the_book(self):
        arxiv = re.compile(r"arxiv\.org/(?:abs|html|pdf)/(\d{4}\.\d{4,5})")
        link_order = {}
        for edition, root in EDITIONS.items():
            listed_text = read(edition, "appendix/a4_references.md")
            listed = set(arxiv.findall(listed_text))
            link_order[edition] = re.findall(r"\]\((https?://[^)\s]+)\)", listed_text)
            cited = set()
            for path in [*root.glob("[01]*_*/*.md"), *root.glob("appendix/*.md")]:
                if path.name != "a4_references.md":
                    cited |= set(arxiv.findall(path.read_text(encoding="utf-8")))
            with self.subTest(edition=edition):
                self.assertGreater(len(cited), 300)
                self.assertEqual(cited - listed, set())
        self.assertEqual(link_order["zh"], link_order["en"])

    def test_section_links_name_the_file_they_open(self):
        pattern = re.compile(
            r"\[(?:Section\s+)?(\d+\.\d+)(?:\.\d+)?(?:\s*节)?\]\(([^)#\s]+\.md)"
        )
        for edition, root in EDITIONS.items():
            for path in sorted(root.glob("[01]*_*/*.md")) + sorted(
                (root / "appendix").glob("*.md")
            ):
                for number, target in pattern.findall(path.read_text(encoding="utf-8")):
                    with self.subTest(
                        edition=edition, path=path.name, link=f"{number} -> {target}"
                    ):
                        self.assertTrue(
                            Path(target).name.startswith(f"{number}_"),
                            f"{path}: link text {number} opens {target}",
                        )


class StructureTests(unittest.TestCase):
    """Titles and section numbers must agree with the files they refer to."""

    HEADING = re.compile(r"^#+ (.+?)\s*$", re.M)
    NUMBERED = re.compile(r"^#+ (\d+\.\d+\.\d+)\b", re.M)
    LINK = re.compile(r"\[(?:Section\s+)?(\d+\.\d+\.\d+)(?:\s*节)?\]\(([^)#\s]*)")
    PROSE = {
        "zh": re.compile(r"(?<![\d.v/=+\-])(\d{1,2}\.\d{1,2}\.\d{1,2})\s*节"),
        "en": re.compile(r"Sections?\s+(\d{1,2}\.\d{1,2}\.\d{1,2})"),
    }

    def chapter_files(self, edition):
        root = EDITIONS[edition]
        return sorted(root.glob("[01]*_*/*.md")) + sorted((root / "appendix").glob("*.md"))

    def test_table_of_contents_repeats_the_page_titles(self):
        entry = re.compile(r"^\s*\* \[(.+?)\]\(([^)]+\.md)\)", re.M)
        for edition, root in EDITIONS.items():
            entries = entry.findall(read(edition, "SUMMARY.md"))
            self.assertGreater(len(entries), 100)
            for title, target in entries:
                with self.subTest(edition=edition, target=target):
                    heading = self.HEADING.search((root / target).read_text("utf-8"))
                    self.assertIsNotNone(heading)
                    self.assertEqual(title, heading.group(1))

    def test_table_and_figure_numbers_are_unique_continuous_and_captioned(self):
        labels = {"zh": ("表", "图"), "en": ("Table", "Figure")}
        for edition in EDITIONS:
            for label in labels[edition]:
                plural = "s?" if edition == "en" else ""
                caption = re.compile(
                    rf"^[*_]{{0,2}}{label} ((?:\d+|[A-Z])-\d+)[*_]{{0,2}}[:.：]", re.M
                )
                mention = re.compile(rf"{label}{plural} ((?:\d+|[A-Z])-\d+)")
                captions, mentions = [], set()
                for path in self.chapter_files(edition):
                    text = path.read_text(encoding="utf-8")
                    captions += caption.findall(text)
                    mentions |= set(mention.findall(text))
                with self.subTest(edition=edition, label=label):
                    self.assertGreater(len(captions), 100)
                    self.assertEqual(len(captions), len(set(captions)))
                    self.assertEqual(mentions - set(captions), set())
                    chapters = {}
                    for number in captions:
                        chapter, index = number.split("-")
                        chapters.setdefault(chapter, set()).add(int(index))
                    for chapter, found in chapters.items():
                        start = min(found)
                        self.assertLessEqual(start, 1, chapter)
                        self.assertEqual(found, set(range(start, max(found) + 1)), chapter)

    def test_referenced_subsections_exist(self):
        for edition in EDITIONS:
            numbers = {
                path: set(self.NUMBERED.findall(path.read_text(encoding="utf-8")))
                for path in self.chapter_files(edition)
            }
            every = set().union(*numbers.values())
            self.assertGreater(len(every), 500)
            for path in numbers:
                text = path.read_text(encoding="utf-8")
                for number, target in self.LINK.findall(text):
                    opened = (path.parent / target).resolve() if target else path
                    with self.subTest(edition=edition, path=path.name, link=number):
                        self.assertIn(number, numbers[opened])
                for number in self.PROSE[edition].findall(text):
                    with self.subTest(edition=edition, path=path.name, prose=number):
                        self.assertIn(number, every)


class RecipeTests(unittest.TestCase):
    def test_sampler_order_follows_the_default_vllm_sampler(self):
        order = {
            "zh": ("logit_bias", "三种惩罚", "禁词", "温度", "Min-p", "Top-k"),
            "en": ("logit_bias", "Three penalties", "Banned words", "Temperature", "Min-p", "Top-k"),
        }
        for edition, steps in order.items():
            row = line_with(read(edition, "09_decoding/9.3_sampling.md"), "| vLLM |")
            with self.subTest(edition=edition):
                self.assertIn("v0.29.0/vllm/v1/worker/gpu/sample/sampler.py", row)
                positions = [row.index(step) for step in steps]
                self.assertEqual(positions, sorted(positions))

    def test_documented_example_scripts_exist_or_are_restored_first(self):
        script = re.compile(r"examples/[\w/.-]+\.(?:py|jsonl)")
        for edition, root in EDITIONS.items():
            for path in [*root.glob("[01]*_*/*.md"), *root.glob("appendix/*.md")]:
                text = path.read_text(encoding="utf-8")
                restored = set()
                for command in re.findall(r"git restore --source=(?:.*\\\n)*.*", text):
                    restored |= set(script.findall(command))
                missing = {
                    name for name in script.findall(text)
                    if not (ROOT / name).exists() and name not in restored
                }
                with self.subTest(edition=edition, path=path.name):
                    self.assertEqual(missing, set())

    def test_recipes_avoid_removed_interfaces(self):
        for edition in EDITIONS:
            text = read(edition, "appendix/a7_framework_recipes.md")
            with self.subTest(edition=edition):
                self.assertNotIn("max_prompt_length", text)
                self.assertNotRegex(text, r"torch_dtype=torch\.\w+[,)]")
                self.assertNotRegex(text, r"-m sglang\.bench_serving")
                self.assertIn("-m sglang.benchmark.serving", text)

    def test_python_blocks_parse(self):
        for edition in EDITIONS:
            text = read(edition, "appendix/a7_framework_recipes.md")
            blocks = re.findall(r"^```python\n(.*?)^```", text, re.M | re.S)
            self.assertGreater(len(blocks), 5)
            for index, block in enumerate(blocks):
                with self.subTest(edition=edition, block=index):
                    ast.parse(block)


class ExampleInputTests(unittest.TestCase):
    def test_verifier_scores_malformed_unicode_as_wrong(self):
        reward, _ = verify_countdown("<answer>\ud800</answer>", [1, 2], 3)
        self.assertEqual(reward, 0.0)

    def test_tiled_cost_rejects_nonpositive_sizes(self):
        for sizes in ((0, 64, 64, 64), (4096, 64, 0, 64), (4096, 64, 64, -1)):
            with self.subTest(sizes=sizes), self.assertRaises(ValueError):
                tiled_hbm_elements(*sizes)

    def test_batching_toy_rejects_invalid_input(self):
        with self.assertRaises(ValueError):
            RequestSpec(req_id=0, arrival_ms=-1.0, output_tokens=1)
        with self.assertRaises(ValueError):
            percentile([], 0.95)


class NumericalClaimTests(unittest.TestCase):
    def test_frequency_penalty_scales_the_unnormalized_weight(self):
        factor = math.exp(-50 * 0.2)
        weights = [math.exp(x) for x in (2, 1, 0, -1, -2)]
        before = weights[0] / sum(weights)
        weights[0] *= factor
        after = weights[0] / sum(weights)
        self.assertNotAlmostEqual(after, before * factor)
        for edition, label in (("zh", "未归一化权重"), ("en", "unnormalized weight")):
            with self.subTest(edition=edition):
                row = line_with(read(edition, "09_decoding/9.3_sampling.md"), "| `frequency_penalty` |")
                self.assertIn(label, row)
                self.assertIn(rf"{factor * 1e5:.1f} \times 10^{{-5}}", row)

    def test_qk_orientation_and_row_normalization(self):
        # The two cross-scores are both zero. Their row denominators differ.
        def cross_weight(middle):
            return 1 / sum(math.exp(s / math.sqrt(2)) for s in (0, middle, 1))

        for edition in EDITIONS:
            with self.subTest(edition=edition):
                text = read(edition, "02_attention/2.1_qkv_intuition.md")
                line_with(text, r"W_Q^\top W_K = W^Q (W^K)^\top",
                          r"W_O W_V = (W^V W^O)^\top")
                line_with(text, f"{cross_weight(0.6):.3f}", f"{cross_weight(0.8):.3f}", "Softmax" if edition == "zh" else "softmax")

    def test_alibi_distance_factor_is_not_a_retrieval_cutoff(self):
        factor = math.exp(-3000 / 256)
        target = math.exp(20) * factor
        others = sum(math.exp(-d / 256) for d in range(100_000) if d != 3000)
        self.assertLess(factor, 1e-4)
        for edition in EDITIONS:
            with self.subTest(edition=edition):
                text = read(edition, "04_position_encoding/4.4_alibi_others.md")
                line_with(text, "3,000", "100,000", f"{target / (target + others):.2%}")

    def test_checkpoint_peak_uses_the_longest_whole_segment(self):
        layers, seq, width, heads = 96, 2048, 12_288, 96
        checkpoint = 2 * seq * width / 1e9
        activation = seq * width * (34 + 5 * heads * seq / width) / 1e9

        def peak(k):
            return k * checkpoint + math.ceil(layers / k) * activation

        self.assertEqual(min(range(1, layers + 1), key=peak), 96)
        for edition in EDITIONS:
            with self.subTest(edition=edition):
                text = read(edition, "07_distributed_training/7.5_activation_checkpointing.md")
                for k in (1, 10, 74, 96):
                    longest = math.ceil(layers / k)
                    row = line_with(text, f"| {k} | {longest} |")
                    self.assertIn(f"| {k * checkpoint:.2f} GB | {longest * activation:.2f} GB | "
                                  f"{peak(k):.2f} GB |", row)

    def test_quantization_grid_handles_zero_and_one_sided_groups(self):
        # Load just the arithmetic helper so this test does not require Matplotlib.
        script = ROOT / "tools/figures/ch10_quant_grid.py"
        tree = ast.parse(script.read_text(encoding="utf-8"))
        func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "quantize")
        ns = {}
        exec(compile(ast.Module(body=[func], type_ignores=[]), str(script), "exec"), ns)
        self.assertEqual(ns["quantize"]([0, 0], 0, 4), (1, [0, 0]))
        with self.assertRaises(ValueError):
            ns["quantize"]([1], 1, 1)
        scale, restored = ns["quantize"]([0.1, -0.2, 0.3], 8, 4)
        self.assertEqual((scale, restored), (8 / 7, [0, 0, 0]))

        for edition in EDITIONS:
            with self.subTest(edition=edition):
                chapter = read(edition, "10_inference_optimization/10.4_quantization.md")
                line_with(chapter, "s = 1", "z = 0", "q = 0")
                line_with(chapter, "[1, 2]", "2/15", "z = 0")
                appendix = read(edition, "appendix/a1_math_basics.md")
                line_with(appendix, r"\min(0,", r"\max(0,")
                line_with(appendix, "s = 1", "z = 0", "q = 0")

    def test_beam_scores_follow_conditional_probability_geometric_means(self):
        for edition in EDITIONS:
            with self.subTest(edition=edition):
                text = read(edition, "09_decoding/9.2_greedy_beam.md")
                line_with(text, "几何平均" if edition == "zh" else "geometric mean", "0.8", "0.85")
                for gnmt, alpha in ((True, 0), (True, 0.6), (True, 1), (False, 0.6), (False, 1)):
                    scores = []
                    for length, mean in ((5, 0.8), (10, 0.85)):
                        divisor = ((length + 5) / 6 if gnmt else length) ** alpha
                        scores.append(length * math.log(mean) / divisor)
                    row = line_with(text, *(f"| −{-value:.3f} |" for value in scores))
                    labels = ("短", "长") if edition == "zh" else ("Short", "Long")
                    self.assertEqual(row.split("|")[-2].strip(), labels[scores[1] > scores[0]])

    def test_score_difference_is_checked_directly(self):
        half_width = 1.96 * math.hypot(10, 10)
        for edition in EDITIONS:
            with self.subTest(edition=edition):
                text = read(edition, "08_alignment/8.6_evaluation.md")
                line_with(text, "1,000", "1,030", f"[{30 - half_width:.2f}, {30 + half_width:.2f}]")

    def test_cosine_decay_is_steepest_in_the_middle(self):
        def rate(progress: float) -> float:
            step = 1e-6
            low = 0.5 * (1 + math.cos(math.pi * (progress - step)))
            high = 0.5 * (1 + math.cos(math.pi * (progress + step)))
            return (low - high) / (2 * step)

        self.assertGreater(rate(0.5), 5 * rate(0.05))
        self.assertGreater(rate(0.5), 5 * rate(0.95))
        for edition, wrong in (("zh", "末期快速"), ("en", "drops quickly at the end")):
            with self.subTest(edition=edition):
                self.assertNotIn(
                    wrong, read(edition, "06_training_techniques/6.2_lr_schedule.md")
                )


if __name__ == "__main__":
    unittest.main()
