## A.3 Quick Reference for Major Model Specifications

This appendix lists representative models from the main text in two tables. Table A-1 gives the architectural configurations of open-weight models, which you can use directly to estimate parameter counts and KV cache size. Table A-2 records the main milestones for closed-source models. The rest of the appendix contains the parameter calculations moved from the chapters.

> Model catalogs, model IDs, retirement dates, and API prices for closed-source models change quickly. Rely on [A.5](a5_volatile_facts.md) for these.

### A.3.1 Architectures of Major Open-Weight Models

The table focuses on open-weight models analyzed in Chapters 12 through 14. For encoder-decoder models, layer counts are written as `encoder layers+decoder layers`. MoE models list both total parameters and active parameters per token. A dash (`—`) marks dimensions not disclosed in public configuration files or technical reports.

| Model | Release Date | Architecture | Total / Active Parameters | Layers | Hidden Width | Q / KV Heads | Context Length | Key Features |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- |
| Transformer Base / Big | 2017.06 | Enc-Dec | 65M / 213M (all active) | 6+6 | 512 / 1,024 | 8/8, 16/16 | — | Original architecture, sinusoidal positional encoding, Post-LN |
| BERT-Base / Large | 2018.10 | Encoder | 110M / 340M (all active) | 12 / 24 | 768 / 1,024 | 12/12, 16/16 | 512 | MLM + NSP, learned position and segment embeddings |
| RoBERTa-Base | 2019.07 | Encoder | 125M (all active) | 12 | 768 | 12 / 12 | 512 | No NSP, dynamic masking, 50K byte-level BPE vocabulary |
| ALBERT-Base | 2019.09 | Encoder | 12M (all active) | 12 (1 shared layer) | 768 (E=128) | 12 / 12 | 512 | Factorized embeddings + parameter sharing across layers |
| ModernBERT-Base | 2024.12 | Encoder | 149M (all active) | 22 | 768 | 12 / 12 | 8,192 | RoPE with two bases, GeGLU, 1 global layer in every 3 with a 128-token sliding window in the rest |
| GPT-2 XL | 2019.02 | Decoder | 1.56B (all active) | 48 | 1,600 | 25 / 25 | 1,024 | Pre-LN, GELU, learned position table |
| T5-Base / Large | 2019.10 | Enc-Dec | 223M / 738M (all active) | 12+12 / 24+24 | 768 / 1,024 | 12/12, 16/16 | 512 (training) | Text-to-text, RMSNorm, bucketed relative position biases |
| Llama 2-7B / 70B | 2023.07 | Decoder | 6.7B / 70B (all active) | 32 / 80 | 4,096 / 8,192 | 32/32, 64/8 | 4,096 | Pre-RMSNorm, RoPE, SwiGLU. GQA introduced in 70B |
| Llama 3-8B / 70B | 2024.04 | Decoder | 8.0B / 70.6B (all active) | 32 / 80 | 4,096 / 8,192 | 32/8, 64/8 | 8,192 | 128K vocabulary, GQA, RoPE base of 500,000 |
| Llama 3.1-405B | 2024.07 | Decoder | 405.9B (all active) | 126 | 16,384 | 128 / 8 | 128K | Piecewise RoPE scaling, dense open-weight flagship |
| Llama 4 Scout | 2025.04 | MoE-Dec | 109B / 17B | 48 | 5,120 | 40 / 8 | 10M | 1 of 16 routed experts + 1 shared, iRoPE (1 layer in every 4 without RoPE) |
| Llama 4 Maverick | 2025.04 | MoE-Dec | 400B / 17B | 48 | 5,120 | 40 / 8 | 1M | 1 of 128 routed experts + 1 shared, natively multimodal |
| Mistral 7B | 2023.09 | Decoder | 7.2B (all active) | 32 | 4,096 | 32 / 8 | 8,192 | GQA + sliding-window attention (window of 4,096) |
| Mixtral 8x7B | 2023.12 | MoE-Dec | 46.7B / 12.9B | 32 | 4,096 | 32 / 8 | 32K | 2 of 8 routed experts, same attention dimensions as Mistral 7B |
| Gemma 2-27B | 2024.06 | Decoder | 27B (all active) | 46 | 4,608 | 32 / 16 ($$d_h=128$$) | 8,192 | GeGLU, RMSNorm before and after each sublayer, soft caps on attention and output logits, alternating sliding-window and global layers |
| Gemma 3-27B | 2025.03 | Decoder | 27B (all active) | 62 | 5,376 | 32 / 16 ($$d_h=128$$) | 128K | Multimodal, QK-Norm, two RoPE bases, sliding-window and global layers at 5:1 |
| DeepSeek-V3 / R1 | 2024.12 / 2025.01 | MoE-Dec | 671B / 37B | 61 | 7,168 | 128 (MLA) | 128K | MLA (512-dimensional latent vector), 8 of 256 experts + 1 shared, FP8, MTP. R1 is the reasoning model trained with RL |
| DeepSeek-V4-Pro | 2026.04 (preview) / 08 (official) | MoE-Dec | 1.6T / 49B | 61 | 7,168 | 128 / 1 ($$d_h=512$$) | 1M | CSA/HCA hybrid attention, 6 of 384 experts + 1 shared, mHC residual connections, Muon optimizer, MIT license |
| DeepSeek-V4-Flash | 2026.04 (preview) / 07 (official) | MoE-Dec | 284B / 13B | 43 | 4,096 | 64 / 1 ($$d_h=512$$) | 1M | Same architecture as V4-Pro, 6 of 256 experts + 1 shared, MIT license |
| Qwen 2.5-72B | 2024.09 | Decoder | 72.7B (all active) | 80 | 8,192 | 64 / 8 | 128K | GQA, biases retained in Q, K, and V, stronger multilingual and coding performance |
| Qwen3-235B-A22B | 2025.04 | MoE-Dec | 235B / 22B | 94 | 4,096 | 64 / 4 ($$d_h=128$$) | 32K (128K with YaRN) | 8 of 128 experts, no shared experts, QK-Norm, thinking mode switched within one set of weights |
| Qwen3.5-397B-A17B | 2026.02 | Hybrid MoE-Dec | 397B / 17B | 60 (45 linear + 15 full) | 4,096 | 32 / 2 ($$d_h=256$$, full attention layers) | 256K (extensible to about 1M) | Gated DeltaNet and gated full attention at 3:1, 10 of 512 experts + 1 shared |
| Qwen4-35B-A3B | 2026.12 | Hybrid MoE-Dec | 35B / 3B (plus 20B n-gram + 2B MTP) | 40 (30 linear + 10 sparse) | 2,048 | 16 / 2 ($$d_h=256$$, sparse attention layers) | 1M | Gated DeltaNet alternating with Qwen Sparse Attention, 8 of 256 experts + 1 shared, conditional memory embeddings, Apache 2.0 |
| Kimi K2 | 2025.07 | MoE-Dec | 1T / 32B | 61 | 7,168 | 64 (MLA) | 128K | 8 of 384 routed experts + 1 shared, dense first layer, trained with MuonClip |
| Kimi K3 | 2026.07 (open weights) | Hybrid MoE-Dec | 2.8T / 104B | 93 (69 KDA + 24 Gated MLA) | 7,168 | 96 ($$d_h=128$$) | 1M | No explicit positional encoding (NoPE), 16 of 896 experts + 2 shared, native vision |
| gpt-oss-120b | 2025.08 | MoE-Dec | 116.8B / 5.13B | 36 | 2,880 | 64 / 8 ($$d_h=64$$) | 128K | MoE with 4 of 128 experts, 18 banded and 18 dense layers alternating, attention sinks |

Table A-1: Architectures and parameter counts of major open-weight models, from official `config.json` files, technical reports, or model cards. The T5-Large count comes from the released weights. The paper gives 770M, and the release date is that of the arXiv preprint. The Mistral 7B context length comes from Table 1 of the paper. The released configuration sets `max_position_embeddings` to 32,768. Developers differ on whether active parameters include the input embeddings (see [Section 13.3.5](../13_decoder_models/13.3_deepseek_gemini.md)).

### A.3.2 Milestones for Representative Closed-Source Models

Closed-source models usually do not disclose layer counts, hidden widths, or parameter counts. The table lists only representative milestones. For currently available models, deprecation status, and prices, see the [A.5 volatile facts table](a5_volatile_facts.md).

| Model | Release Date | Form and Disclosed Architecture | Context Length | Main Changes |
| --- | --- | --- | --- | --- |
| GPT-3 175B | 2020.05 | Dense decoder (96 layers, $$d=12{,}288$$) | 2,048 | Few-shot in-context learning at scale. The paper discloses the full configuration |
| GPT-4 / GPT-4o | 2023.03 / 2024.05 | Multimodal (details undisclosed) | 8K / 128K | Image input. GPT-4o supports real-time interaction over text, images, and audio |
| o1 / o3 | 2024.12 / 2025.04 | Reasoning models (details undisclosed) | 200K | Large-scale reinforcement learning and test-time compute scaling |
| GPT-5 / GPT-5.4 / GPT-5.6 | 2025.08–2026.07 | Multimodal reasoning (details undisclosed) | 400K–1,050K | Combine regular chat and reasoning. From 5.6 on, three tiers (Sol, Terra, and Luna) with a maximum output of 128K |
| GPT-6 / GPT-6.3 Astra | 2026.09–2026.12 | Multimodal reasoning (details undisclosed) | 1,050K | Current OpenAI flagship generation. The catalog recommends 6.3 Astra as the starting point |
| Claude 3.5 / 3.7 Sonnet | 2024.06 / 2025.02 | Multimodal (details undisclosed) | 200K | Coding and tool use. 3.7 introduced hybrid reasoning (both retired) |
| Claude Opus 4–4.8 | 2025.05–2026.05 | Multimodal (details undisclosed) | 200K–1M | Longer contexts and Adaptive Thinking. 4 and 4.1 are retired, 4.5 is deprecated, and 4.6 through 4.8 are listed as legacy |
| Claude Fable 5.2 / Opus 5.6 / Sonnet 5.6 / Haiku 5.5 | 2026.10–2026.12 | Multimodal (details undisclosed) | 1M | Anthropic’s current main generation (128K output). Mythos models have the same specifications but are limited to invited, verified organizations |
| Gemini 1.5 Pro / Flash | 2024.02 / 2024.05 | Pro is an MoE decoder. Flash is a dense decoder with parallel branches | 1M–2M | Native multimodality and million-token contexts |
| Gemini 2.5 Pro | 2025.03–06 | Natively multimodal sparse MoE decoder | 1M | The report states that the whole family uses sparse MoE and that Flash and smaller models train through distillation (now deprecated) |
| Gemini 3.5 / 3.8 Flash | 2026.05–09 | Natively multimodal (details undisclosed) | 1M | High-throughput Flash models for coding and agents. 3.5 is deprecated and automatically routed to 3.6. 3.8 is the stable version |
| Gemini Carbon / Neon / Helium | 2026.11–2026.12 | Natively multimodal (details undisclosed) | 1M | Current Gemini generation. Carbon is the flagship reasoning model, and Helium succeeds Hydrogen for high-volume workloads. Default output of 64K, or up to 1M with long decode |

Table A-2: Milestones for representative closed-source models. The table includes older models. When selecting a model, check the current catalog and deprecation status in [A.5](a5_volatile_facts.md).

### Key Abbreviations

- **Enc-Dec**: Encoder-decoder architecture
- **MoE-Dec**: Mixture-of-experts decoder architecture
- **MLM**: Masked language modeling
- **NSP**: Next sentence prediction
- **GQA**: Grouped-query attention
- **MLA**: Multi-head latent attention
- **RoPE**: Rotary position embedding

### Using the Tables

- Use the configurations in Table A-1 to estimate parameter counts, weight memory, and KV cache per token. For the methods, see [A.1](a1_math_basics.md) and [Section 10.2](../10_inference_optimization/10.2_kv_cache.md).

### Detailed Parameter Counts Moved from the Main Text

The main text gives only the results, rounded to as many significant digits as needed. This section presents the component-by-component calculations used to verify exact counts against released weights, in section number order.

#### Section 2.1.5: Attention and MLP Parameters in GPT-3 6.7B

The configuration uses `d_model = 4096`, 32 layers, an MLP intermediate dimension of 16,384, and a vocabulary of 50,257. The count excludes biases and LayerNorm.

- Attention in one layer: `4 × 4096² = 67,108,864`.
- MLP in one layer: `2 × 4096 × 16,384 = 134,217,728`.
- Each layer has 201,326,592 parameters in total. Attention accounts for `67,108,864 ÷ 201,326,592 = 33.3%`.
- Across 32 layers, attention has `67,108,864 × 32 = 2,147,483,648` parameters. Attention and MLPs together have `201,326,592 × 32 = 6,442,450,944`. Adding `50,257 × 4096 = 205,852,672` token embedding parameters brings the total to about 6.65 billion, consistent with the stated 6.7B.

#### Section 3.2.4: Total Parameter Count for GPT-2 Small

The widely cited “117M” for GPT-2 small is wrong. In the README of its [gpt-2 repository](https://github.com/openai/gpt-2), OpenAI states that the parameter counts in the paper and earlier blog posts were in error. Summing the publicly released weights gives 124,439,808 parameters. OpenAI’s model card also gives 124M. This book consistently uses the sum of the individual components.

#### Section 3.4.4: Parameters in One FFN Layer of GPT-3 175B

GPT-3 uses a two-matrix FFN. Each FFN layer has `2 × 12,288 × 49,152 = 1,207,959,552` parameters, or `8.0 d²`.

#### Section 3.7.7: Matrix Parameters and Total Parameters

The seven matrices in each Llama 3 8B layer contain 218,103,808 parameters, or 6,979,321,856 across 32 layers. Each layer also has two RMSNorm modules with a combined 8,192 parameters that do not participate in matrix multiplication. This book counts only the seven matrices when estimating matrix multiplication or weight memory traffic. It sums all components when reporting the total parameter count (8,030,261,248).

#### Section 4.2.2: Total Parameter Counts for Models with Learned Position Embeddings

- GPT-2 Small has 124,439,808 parameters = token embedding table 38,597,376 + position embedding table 786,432 + 12 layers × 7,087,872 + final normalization 1,536.
- BERT-base has 109,482,240 parameters, including the token and position embedding tables, segment embeddings, 12 layers, and pooler.
- The dimensions come from public configurations. GPT-2 uses `n_positions` and `n_embd`. BERT uses `max_position_embeddings` and `hidden_size`. For GPT-3 175B, Table 2.1 of the paper gives `d_model = 12,288` and a context length of 2,048.

#### Section 7.1: Parameter Breakdown for Llama 3 8B and 70B

The released Llama 3 weights have 128,256 vocabulary rows. The input embedding and output projection use separate, untied weights. Each layer contains four Q/K/V/O projections, three SwiGLU matrices, and two RMSNorm modules. A final RMSNorm follows the stack. Summing these components gives 218 million parameters per layer and 8.03 billion total for 8B, and 856 million per layer and 70.55 billion total for 70B. The BF16 weights occupy 16.06 GB and 141.1 GB, respectively.

#### Section 8.4.1: LoRA Parameter Fraction for a Square Matrix

Start with the simplest case, a square matrix with $$d = 4096$$ and $$r = 8$$.

- Trainable parameters: $$2 \times 4096 \times 8 = 65{,}536$$, or about 65,000.
- Original matrix: $$4096 \times 4096 = 16{,}777{,}216$$, or about 16.78 million.
- Fraction: $$65{,}536 / 16{,}777{,}216 = 0.39\%$$.

The compression factor is $$d/(2r)$$. It is 256× at $$r=8$$, 128× at $$r=16$$, and only 32× at $$r=64$$. Thus, a reduction by “a factor of several hundred” holds only for $$r \le 8$$. At the commonly used $$r=16$$, the factor drops to just over 100.

#### Section 9.1.2: Logit Shapes, Byte Counts, and the LM Head’s 7.0% Share of Compute

**Shape.** For each sequence, the LM head takes only the hidden vector at the last position of the final layer and produces logits.

- GPT-3 Small: `h[B, 768] × W_vocab[768, 50257] → logits[B, 50257]`
- Llama 3 8B: `h[B, 4096] × W_vocab[4096, 128256] → logits[B, 128256]`

`B` is the number of sequences in the batch. Each subsequent step takes inputs and produces outputs of this shape until a token is selected.

**Size.** Sampling typically uses FP32 (see Section 9.3.8 for the rationale). One row of Llama 3 8B logits occupies `128,256 × 4 = 513,024` bytes, or about 501 KiB. At `B = 256`, the logits occupy `256 × 513,024` bytes, or about 125 MiB. One row for GPT-3 Small occupies `50,257 × 4 = 201,028` bytes, or about 196 KiB.

**How much compute does the LM head use?** Matrix multiplications in one Llama 3 8B decoding step take about 15 billion operations. The LM head accounts for about 7.0%. This fraction increases as the vocabulary grows or the model shrinks.

> [!NOTE]
> **Advanced: Deriving the 7.0% figure.** Under the counting convention in Section 1.4.5, a matrix multiplication `[a, b] × [b, c]` takes about `2abc` operations. In each Llama 3 8B layer, Q and O each have `4096 × 4096` matrix parameters, K and V each have `4096 × 1024`, and the MLP has three matrices of `4096 × 14336` each. That totals 218,103,808 parameters per layer, or about 6.98 billion across 32 layers. The LM head has `4096 × 128,256 = 525,336,576` parameters, or about 525 million. Matrix multiplications in one decoding step take about `2 × (6.98 + 0.525) billion ≈ 15 billion` operations. The LM head accounts for `5.25 ÷ 75.05 ≈ 7.0%`.

#### Section 9.6.3: Deriving the 2.3× to 3× Net Speedup from Diffusion with MoE

> **Advanced: MoE models gain less.** Diffusion yields a net speedup of about 2.3× to 3× for MoE models, compared with 15× to 20× for dense models. At each autoregressive decoding step, each layer reads only the 8 active experts. Each of the 256 positions on the canvas selects 8 experts. If routing is approximately uniform, the probability that no position selects a given expert is `(1 − 8/128)²⁵⁶ ≈ 7 × 10⁻⁸`. Each forward pass therefore reads nearly all 128 experts. A rough bandwidth-bound estimate puts the FP8 weight reads for a canvas forward pass at 25.2 GB, taking about `25.2 ÷ 3,350 ≈ 7.5 ms`. Autoregressive decoding with the same model reads only 3.8 GB, taking about 1.1 ms. Each forward pass costs about 6.6× as much and yields 15 to 20 tokens. The net speedup is about `15 ÷ 6.6` to `20 ÷ 6.6`, or 2.3× to 3×. This estimate ignores KV reads, the encoder forward pass, and kernel overhead. It illustrates only the order of magnitude. Sparse models already read fewer weights, so diffusion saves a smaller proportion than it does in dense models.

#### Sections 10.1.2 and 10.6.2: Two Ways to Estimate Critical Batch Size

Section 10.1.2 estimates the critical batch size using `2N` operations per token, treating embedding lookups as multiply-adds. In Llama 3 8B, matrix multiplications across 32 layers actually take `2 × 32 × 218,103,808 ≈ 1.396 × 10¹⁰` operations (counting only matrices and excluding RMSNorm). This is 0.87 times `2N = 1.606 × 10¹⁰`. Under this convention:

- Prefill arithmetic intensity is $$I \approx 0.87T$$. It crosses the ridge point only when T exceeds about 340. The critical batch size is likewise `295 × 1.606 ÷ 1.396 ≈ 340`.
- Speculative verification must produce logits at every position. The LM head adds `1.05 × 10⁹` operations, bringing the total to `1.50 × 10¹⁰`. Reading the weights once takes 4.79 ms. Compute time matches weight read time at `4.79 ms × 990 TFLOPs/s ÷ 1.50 × 10¹⁰ ≈ 316` positions. With `B = 64` and `γ = 4`, computation for 320 positions takes 4.85 ms, just over the 4.79 ms needed to read the weights.

The three estimates (295, 316, and 340) differ only in whether they count the embedding and LM head at each position. The main text consistently uses about 300.

#### Section 10.4.2: Accounting for Reductions in the Actual W4A16 Speedup

The LM head often remains at 16 bits, and each step reads only one row of the embedding table. Each of these two components occupies `128,256 × 4,096 × 2 B = 1.05 GB`. Excluding the embedding table, each BF16 step reads `16.06 − 1.05 = 15.01 GB`. With 4.125-bit linear layers and a BF16 LM head, each step reads `(15.01 − 1.05) × 4.125 ÷ 16 + 1.05 ≈ 4.65 GB`. The ratio is `15.01 ÷ 4.65 ≈ 3.2`.

#### Sections 11.5.5 and 11.6: Detailed Counts for Linear Projections in Each Llama 3 8B Layer

Table 3-25 in Section 3.8.7 gives the configuration: `d_model = 4096`, `n_kv = 8`, `d_h = 128`, an MLP intermediate dimension of 14,336, 32 layers, and 128,256 vocabulary rows.

| Projection | Shape | Parameters | `d_in + d_out` | FLOPs per Token | Additional LoRA FLOPs at `r = 16` | Percentage Increase |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `W_Q`, `W_O` (each) | `[4096, 4096]` | 16,777,216 | 8,192 | 33,554,432 | 262,144 | 0.78% |
| `W_K`, `W_V` (each) | `[4096, 1024]` | 4,194,304 | 5,120 | 8,388,608 | 163,840 | 1.95% |
| `W_gate`, `W_up` (each) | `[4096, 14336]` | 58,720,256 | 18,432 | 117,440,512 | 589,824 | 0.50% |
| `W_down` | `[14336, 4096]` | 58,720,256 | 18,432 | 117,440,512 | 589,824 | 0.50% |
| Total per layer (seven projections) | | 218,103,808 | 81,920 | 436,207,616 | 2,621,440 | 0.60% |

Table A-3: Parameters, FLOPs, and LoRA overhead for the seven linear projections in one Llama 3 8B layer.

- Multiplication by the weights takes `2 × 4096 × (4096 + 4096 + 2 × 1024 + 3 × 14336) = 2 × 4096 × 53,248 = 436,207,616` operations per token per layer. Across 32 layers, the count is `1.396 × 10¹⁰`, twice the 6.98 billion matrix parameters. The LM head adds `2 × 4096 × 128,256 ≈ 1.05 × 10⁹` operations per sampling position.
- The base model has 8,030,261,248 parameters, occupying 16.06 GB in BF16/FP16.
- An `r = 16` adapter covering all seven projections has `16 × 81,920 = 1,310,720` values per layer and 41,943,040 across 32 layers. In FP16, it occupies 83.9 MB, or 0.52% of the base model’s size. At `r = 8`, it occupies 41.9 MB, and at `r = 64`, 335.5 MB. An `r = 16` adapter applied only to `W_Q` and `W_V` occupies 13.6 MB. Each unit of rank across seven projections and 32 layers takes `81,920 × 32 × 2 B = 5,242,880 B`, equivalent to the KV cache for 40 tokens.
- Switching adapters after merging requires updating `32 × 218,103,808 × 2 B = 13.96 GB` of linear weights across 32 layers. Reading and writing them once each transfers 27.9 GB and takes at least 8.3 ms on an H100. Computing all `AB` products for one adapter takes about `2 × 16 × 218,103,808 × 32 ≈ 2.23 × 10¹¹` operations.
- For the compute estimates in Table 11-16 of Section 11.6, multiplication by the weights takes about 15.01 billion operations per token (32 layers of linear projections plus the LM head). Scoring and reading take `4 × 1,000 × 4,096 × 32 ≈ 5.2 × 10⁸` operations, and LoRA adds `2 × 41,943,040 ≈ 8.4 × 10⁷`. The 22.94 GB in the “32 distinct adapters” row is the sum of 16.061 GB of weights, `32 × 131.072 MB = 4.194 GB` of KV cache, and `32 × 83.886 MB = 2.684 GB` of adapters.
- For SGMV arithmetic intensity (in Punica notation), let the batch contain `s_n` rows and `n` distinct adapters, with weights of shape `[h_i, h_o]`. Then FLOPs `= 2 s_n h_i h_o`, and bytes transferred `= 2[s_n (h_i + h_o) + n h_i h_o]`. For a down-projection with `h_i = 4096`, `h_o = 16`, and `s_n = 32`, arithmetic intensity is 0.94 FLOPs per byte with 32 distinct adapters, 3.20 with 8, and 10.64 with a single adapter. As segment length approaches infinity, the upper bound is `h_i h_o ÷ (h_i + h_o) ≈ 15.9`.

#### Section 11.8.1: Llama 3 70B Weights

Each layer has attention projections of `8192 × 8192` for Q, two of `8192 × 1024` for K and V, and `8192 × 8192` for `W_O`, totaling 151.0 million parameters. The three SwiGLU matrices each have shape `8192 × 28672`, totaling 704.6 million parameters. That gives 855.6 million per layer and 68.45 billion across 80 layers. The embedding table and LM head each have shape `128256 × 8192`, totaling 2.1 billion parameters. The model has 70.55 billion parameters in all, occupying 141.1 GB in BF16.

#### Sections 12.1.3 and 12.1.4: BERT-Base and BERT-Large

The embedding stage has four components (token embedding table, position embedding table, segment embeddings, and the two sets of LayerNorm parameters in the embedding layer).

$$
30522 \times 768 + 512 \times 768 + 2 \times 768 + 2 \times 768 = 23{,}837{,}184
$$

Each layer has four components.

$$
\underbrace{4(768^2 + 768)}_{\text{Q/K/V/output projections}} + \underbrace{768 \times 3072 + 3072}_{\text{FFN up-projection}} + \underbrace{3072 \times 768 + 768}_{\text{FFN down-projection}} + \underbrace{4 \times 768}_{\text{two LayerNorm modules}} = 7{,}087{,}872
$$

| Component | Calculation | Parameters | Share |
| --- | --- | ---: | ---: |
| Embedding stage | See above | 23,837,184 | 21.8% |
| 12 encoder layers | `12 × 7,087,872` | 85,054,464 | 77.7% |
| pooler | `768² + 768` | 590,592 | 0.5% |
| Base model total | — | 109,482,240 | 100% |
| MLM head | `(768² + 768) + 2 × 768 + 30522` | 622,650 | — |
| NSP head | `2 × 768 + 2` | 1,538 | — |
| Including both pretraining heads | — | 110,106,428 | — |

Table A-4: BERT-Base parameter counts by component. The total including the pretraining heads matches the parameter count in the tensor metadata for `google-bert/bert-base-uncased`. Applying the same calculation with `H = 1024`, `L = 24`, and an FFN intermediate dimension of 4,096 gives 335,141,888 parameters for the BERT-Large base model. Adding 1,082,170 for the MLM head and 2,050 for the NSP head gives 336,226,108, again matching the released weights. The paper’s 340M is a rounded figure.

Applying the same per-layer formula to GPT-3 Small gives the same backbone count of `12 × 7,087,872 = 85,054,464`. Adding `50257 × 768 + 2048 × 768 = 40,170,240` for the token and position embedding tables gives 125,224,704, or the 125M reported in the GPT-3 paper.

There are two ways to count training tokens. Assuming a sequence length of 512 throughout gives `256 × 512 × 10⁶ = 1.31 × 10¹¹`. Using the actual schedule in the paper (128 for the first 90% of steps and 512 for the final 10%) gives `256 × (9 × 10⁵ × 128 + 10⁵ × 512) = 4.26 × 10¹⁰`. RoBERTa used full-length sequences throughout, for `8192 × 512 × 5 × 10⁵ = 2.10 × 10¹²` tokens. That is 16× or 49× BERT’s count, respectively. The RoBERTa paper gives the same conversion. BERT’s 1 million steps at a batch size of 256 require as much compute as about 31,000 steps at a batch size of 8K. RoBERTa ran for 500,000 steps.

#### Section 12.2.1: RoBERTa Parameter Counts

The token embedding table has `50265 − 30522 = 19,743` additional rows, the position embedding table has 2 additional rows, and the segment embedding table has 1 fewer row.

$$
\text{RoBERTa-base} = 109{,}482{,}240 + (19{,}743 + 2 - 1) \times 768 = 124{,}645{,}632
$$

$$
\text{RoBERTa-large} = 335{,}141{,}888 + (19{,}743 + 2 - 1) \times 1{,}024 = 355{,}359{,}744
$$

These models have 15,163,392 and 20,217,856 more parameters than their BERT counterparts with the same dimensions, consistent with the paper’s estimates of about 15M and 20M additional parameters.

#### Section 12.2.2: ALBERT-base Parameter Count

The entire embedding stage uses a width of `E = 128`. Only the final `[128, 768]` projection increases the width to H.

| Component | Calculation | Parameters |
| --- | --- | ---: |
| Token embedding table | `30000 × 128` | 3,840,000 |
| Position embedding table | `512 × 128` | 65,536 |
| Segment embeddings | `2 × 128` | 256 |
| LayerNorm | `2 × 128` | 256 |
| `E → H` projection and bias | `128 × 768 + 768` | 99,072 |
| Embedding stage total | — | 4,005,120 |
| One shared layer | Same as one BERT-Base layer | 7,087,872 |
| pooler | `768² + 768` | 590,592 |
| Base model total | — | 11,683,584 |

Table A-5: ALBERT-base parameter counts by component. The total agrees with the paper’s 12M. The 108M that the ALBERT paper reports for BERT-base and the 110M in the BERT paper refer to the same model. Adding 158,688 parameters for the MLM head gives 11,842,272, matching the tensor metadata for `albert/albert-base-v2`. The MLM head has three components: the `H → E` transformation with `768 × 128 + 128 = 98,432` parameters, LayerNorm with `2 × 128 = 256`, and two `[30000]` vocabulary bias vectors stored separately in the checkpoint (`predictions.bias` and `predictions.decoder.bias`), totaling 60,000. The projection back to the vocabulary shares its matrix with the token embedding table, so it adds no parameters. At `H = 4096`, embedding factorization reduces the count from 122,880,000 to 4,364,288.

#### Sections 12.3.1 and 12.4.3: Two Ways to Estimate Compute per Forward Pass

`24Td²L + 4T²dL` counts only the six weight matrices, excluding biases and LayerNorm. For BERT-Base processing 512 tokens, the weight term contributes 87.0 GFLOPs and the attention term 9.7 GFLOPs, for a total of 96.6 GFLOPs. At 4,096 tokens, the two terms are 696 and 618 GFLOPs, respectively. The formula `2 × non-embedding parameters × token count` includes biases and LayerNorm, adding 9,984 parameters per layer beyond `12d²`. This raises the weight term by 0.14% to 87.1 GFLOPs. The retrieval cost table uses the latter method.

The estimate for in-batch negatives also uses the latter method. At `B = 1024`, scoring takes `2 × 1024 × 1024 × 768 ≈ 1.61` GFLOPs. A forward pass takes about 5.5 GFLOPs for a 32-token query and about 46.0 GFLOPs for a 256-token passage. The batch total is `1024 × (5.5 + 46.0) ≈ 52.7` TFLOPs. Scoring costs less than one ten-thousandth as much as encoding.

#### Section 12.3.3: BigBird Score Counts per Head by Block Type

With `n = 4096` and a block size of 64, there are 64 query blocks. The [Hugging Face implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/big_bird/modeling_big_bird.py) divides them into three groups. The first and last blocks are global, and each reads all 4,096 keys. The two blocks immediately adjacent to them each read `(4 + 3) × 64 = 448` keys because their windows overlap the global blocks. Each of the remaining 60 interior blocks reads `(3 + 2 + 3) × 64 = 512` keys.

$$
2 \times 64 \times 4096 + 2 \times 64 \times 448 + 60 \times 64 \times 512 = 2{,}547{,}712
$$

Each term is “number of blocks × 64 query tokens per block × keys read per token.” This reduces the score count by a factor of 6.59 from the full matrix’s 16,777,216 entries. With 12 heads in fp16, the scores occupy 58.3 MiB. The abstract’s claim that BigBird can handle sequences “8 times as long” compares its capacity with the previous length limit. It does not describe the score reduction factor for this configuration.

#### Section 12.4.1: ModernBERT-base’s 149M Parameters

Each layer has four bias-free linear layers and two LayerNorm modules with weights only. The linear layers are `Wqkv[768, 2304]`, `Wo[768, 768]`, the GeGLU up-projection `Wi[768, 2304]` (its output splits in half, with one half passing through the activation and the other serving as the gate), and the down-projection `[1152, 768]`. The total is `768 × 2304 + 768² + 768 × 2304 + 1152 × 768 + 2 × 768 = 5,015,040`.

$$
\underbrace{22 \times 5{,}015{,}040 - 768}_{\text{22 layers, one fewer LayerNorm in layer 1}} + \underbrace{50368 \times 768 + 768}_{\text{embeddings and subsequent LayerNorm}} + \underbrace{768}_{\text{final LayerNorm}} = 149{,}014{,}272
$$

The subtraction of 768 reflects an implementation detail. The pre-attention normalization in layer 1 is an identity mapping because normalization has already taken place after the embedding layer. The token embeddings and decoder matrix share weights. Adding 590,592 parameters for the MLM head and 50,368 for the decoder bias gives 149,655,232, matching the tensor metadata for `answerdotai/ModernBERT-base`.

#### Section 13.1.1: Parameter Counts by Component for GPT-1, GPT-2 XL, and GPT-3

Each layer has $$12d^2$$ weights (four square attention matrices totaling $$4d^2$$ and two MLP matrices totaling $$8d^2$$). The model also has token embeddings $$V \cdot d$$, position embeddings $$n_{ctx} \cdot d$$, normalization parameters, and biases. Each layer has $$9d$$ biases in total ($$3d$$ for the combined Q, K, V attention projection, $$d$$ for the output projection, and $$4d$$ and $$d$$ for the two MLP matrices).

| Component | GPT-1 | GPT-2 XL | GPT-3 175B |
| --- | ---: | ---: | ---: |
| Block weights $$12Ld^2$$ | 84,934,656 | 1,474,560,000 | 173,946,175,488 |
| Token embeddings $$V \cdot d$$ | 31,087,104 | 80,411,200 | 617,558,016 |
| Position embeddings $$n_{ctx} \cdot d$$ | 393,216 | 1,638,400 | 25,165,824 |
| Subtotal for the three components above | 116,414,976 | 1,556,609,600 | 174,588,899,328 |
| LayerNorm weights and biases | 36,864 (24 modules) | 310,400 (97 modules) | 4,743,168 (193 modules) |
| Linear layer biases $$9Ld$$ | 82,944 | 691,200 | 10,616,832 |
| Total | 116,534,784 | 1,557,611,200 | 174,604,259,328 |

Table A-6: Parameter counts by component for three GPT generations. GPT-1 uses Post-Norm, with 2 LayerNorm modules per layer and 24 in all. GPT-2 and GPT-3 use Pre-Norm, with 2 per layer and 1 more at the end. The GPT-3 total agrees with the 174,600M reported in Table D.1 of the paper.

Checkpoint verification: The tensors in `openai-community/openai-gpt` on Hugging Face contain 119,680,512 elements, exceeding 116,534,784 by 3,145,728. The difference exactly matches the $$512 \times 512$$ causal mask buffer stored in each of the 12 layers. These buffers contain no model parameters. The GPT-1 and GPT-2 XL totals match the element counts in the checkpoints’ parameter tensors.

Training compute: GPT-3 required $$6ND = 6 \times 1.746 \times 10^{11} \times 3 \times 10^{11} = 3.14 \times 10^{23}$$ FLOPs. Dividing by $$8.64 \times 10^{19}$$ FLOPs per PF-day gives about 3,640 PF-days, consistent with 3.64E+03 in Table D.1 of the paper.

#### Section 13.1.7: Reproducing the Parameter Table in the gpt-oss-120b Model Card

Use $$d = 2{,}880$$, an expert intermediate dimension of 2,880, $$L = 36$$, 128 experts, 4 experts per token, and a vocabulary of 201,088.

- **Attention.** The four projections in each layer have $$2{,}880 \times 4{,}096 + 2 \times 2{,}880 \times 512 + 4{,}096 \times 2{,}880 = 26{,}542{,}080$$ parameters. Here, 4,096 is the total query width of $$64 \times 64$$, and 512 is the total width of $$8 \times 64$$ for each of K and V. Adding the four projection biases, $$4{,}096 + 512 + 512 + 2{,}880 = 8{,}000$$, and 64 attention sink biases gives 26,550,144 parameters per layer, or 0.96B across 36 layers.
- **Experts.** Each expert has three SwiGLU matrices with $$3 \times 2{,}880^2 = 24{,}883{,}200$$ parameters, plus 8,640 biases. Across 128 experts and 36 layers, the matrices alone account for 114.66B parameters. Adding the expert biases and $$2{,}880 \times 128 + 128 = 368{,}768$$ router parameters per layer gives 114.71B.
- **Embedding and unembedding.** $$2 \times 201{,}088 \times 2{,}880 = 1.16\text{B}$$.
- **Total parameters.** The three components sum to 116.83B. Each matches the corresponding entry in Table 1 of the [gpt-oss model card](https://arxiv.org/abs/2508.10925).
- **Active parameters per token.** The 4 experts contribute $$4 \times 24{,}883{,}200 \times 36 = 3.58\text{B}$$, attention contributes 0.96B, and unembedding contributes $$201{,}088 \times 2{,}880 = 0.58\text{B}$$, totaling 5.12B. The biases of these 4 experts and the routers in each layer add about 0.015B, bringing the total to 5.13B, or 4.4% of all parameters. Following the model card’s convention, the active parameter count includes unembedding and excludes embedding.
- **KV cache.** If all 36 layers used dense attention, the cache would occupy $$2 \times 36 \times 8 \times 64 \times 2 = 73{,}728$$ bytes per token, or 9.66 GB for 131,072 tokens. In practice, 18 dense layers cache the full sequence (4.83 GB), and 18 banded attention layers retain only 128 rows each (4.72 MB combined), for a total of about 4.84 GB.

#### Section 13.2.3: Exact Parameter Counts for Three Llama Model Sizes

Per layer = attention ($$2d^2 + 2d \cdot n_{kv} d_h$$) + FFN ($$3d \cdot d_{ff}$$) + two RMSNorm modules ($$2d$$). Total = number of layers × parameters per layer + untied embeddings and LM head ($$2Vd$$) + final RMSNorm ($$d$$).

| Model | Attention per Layer | FFN per Layer | Total per Layer | All Layers | Embeddings + LM Head | Total Parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama 2 7B | 67,108,864 | 135,266,304 | 202,383,360 | 6,476,267,520 | 262,144,000 | 6,738,415,616 |
| Llama 3 8B | 41,943,040 | 176,160,768 | 218,112,000 | 6,979,584,000 | 1,050,673,152 | 8,030,261,248 |
| Llama 3.1 405B | 570,425,344 | 2,617,245,696 | 3,187,703,808 | 401,650,679,808 | 4,202,692,608 | 405,853,388,800 |

Table A-7: Parameter counts by component for three Llama model sizes. The first two rows match the element counts of the parameter tensors in the Hugging Face checkpoints.

Two changes account for the difference between 7B and 8B. The K/V projections shrink from $$2 \times 4{,}096 \times 4{,}096 = 33{,}554{,}432$$ to $$2 \times 4{,}096 \times 1{,}024 = 8{,}388{,}608$$ parameters per layer, saving 25,165,824. The FFN grows from $$3 \times 4{,}096 \times 11{,}008$$ to $$3 \times 4{,}096 \times 14{,}336$$, adding 40,894,464. The net increase is 15,728,640.

#### Section 13.2.6: Why the Published Llama 3 Scaling Law Coefficients Cannot Be Used Directly

The Llama 3 paper fits $$N^{\star}(C) = AC^{\alpha}$$ and reports $$(\alpha, A) = (0.53, 0.29)$$. Following the paper’s notation, $$N^{\star}(C)$$ denotes the optimal number of training tokens for compute budget $$C$$. Substituting the coefficients rounded to two decimal places gives $$0.29 \times (3.8 \times 10^{25})^{0.53} \approx 10.5\text{T}$$, which does not match the paper’s 16.55T. When $$C$$ is on the order of $$10^{25}$$, each 0.01 change in $$\alpha$$ changes the result by a factor of about 1.8. Cite 402B and 16.55T directly from the paper’s extrapolation.

#### Section 13.3.5: Mixtral 8x7B Parameter Breakdown and the Gap Between Its Count and “8×7B”

The `mistralai/Mixtral-8x7B-v0.1` configuration specifies 32 layers, $$d = 4{,}096$$, 32 Q heads with 8 K/V heads, an expert intermediate dimension of 14,336, 8 experts, 2 experts per token, and a vocabulary of 32,000.

- Attention has 41,943,040 parameters per layer (the same dimensions as Llama 3 8B). Each expert has $$3 \times 4{,}096 \times 14{,}336 = 176{,}160{,}768$$ parameters, the router has $$4{,}096 \times 8 = 32{,}768$$, and the two RMSNorm modules have 8,192 combined.
- Each layer has $$41{,}943{,}040 + 8 \times 176{,}160{,}768 + 32{,}768 + 8{,}192 = 1{,}451{,}270{,}144$$ parameters, or 46,440,644,608 across 32 layers.
- Adding the untied embeddings and LM head, $$2 \times 32{,}000 \times 4{,}096 = 262{,}144{,}000$$, and 4,096 parameters for the final RMSNorm gives 46,702,792,704 parameters, matching the checkpoint’s tensor element count exactly.
- To count active parameters per token, replace 8 with 2 in the expression above. The result is $$32 \times (41{,}943{,}040 + 2 \times 176{,}160{,}768 + 32{,}768 + 8{,}192) + 262{,}144{,}000 + 4{,}096 = 12{,}879{,}925{,}248$$, or 27.6% of the total.

Mixtral’s dense counterpart, Mistral 7B, has the same configuration values for every field that determines parameter count, except that it has one FFN per layer. It has 7,241,732,096 parameters. Eight independent copies would have 57,933,856,768 parameters, exceeding Mixtral’s count by 11,231,064,064. Seven extra copies of attention account for $$7 \times 32 \times 41{,}943{,}040 = 9{,}395{,}240{,}960$$, and seven extra copies of the embeddings and LM head account for $$7 \times 262{,}144{,}000 = 1{,}835{,}008{,}000$$. Together they account for 11,230,248,960. The remaining 815,104 come from seven extra copies of the normalization parameters minus the routers found only in the MoE model, $$7 \times (32 \times 8{,}192 + 4{,}096) - 32 \times 32{,}768 = 815{,}104$$.

#### Section 13.4.2: T5-Base Parameter Counts by Component

The `google-t5/t5-base` configuration specifies $$d = 768$$, $$d_{ff} = 3{,}072$$, 12 heads with 64 dimensions each, 12 encoder layers, 12 decoder layers, a vocabulary of 32,128, and bias-free linear layers.

- The four projections in one attention module have $$4 \times 768^2 = 2{,}359{,}296$$ parameters. The T5 v1.0 FFN has two matrices with $$2 \times 768 \times 3{,}072 = 4{,}718{,}592$$ parameters.
- Each encoder layer has one attention module, an FFN, and two normalization modules, totaling 7,079,424 parameters. Each decoder layer adds a cross-attention module and a normalization module, bringing its total to 9,439,488.
- The 12 layers in each stack contain 84,953,088 and 113,273,856 parameters, respectively. Adding each stack’s final normalization and relative position bias tables (1 for the encoder and 2 for the decoder, each with 384 values) gives 84,954,240 and 113,275,392.
- The shared embeddings have $$32{,}128 \times 768 = 24{,}674{,}304$$ parameters. The three components sum to 222,903,936, matching the checkpoint’s tensor element count. The decoder’s second bias table (384 values) is ignored on loading, so the model itself has 222,903,552 parameters.
- The encoder accounts for $$84{,}954{,}240 / 198{,}229{,}632 = 42.9\%$$ of the parameters in the two stacks. Cross-attention accounts for $$12 \times 2{,}359{,}296 / 222{,}903{,}936 = 12.7\%$$ of all parameters.

#### Section 14.2.6: Sources for Architectural Parameters of Major MoE Models

- Mixtral 8x7B: `config.json` in `mistralai/Mixtral-8x7B-v0.1` specifies `num_local_experts = 8`, `num_experts_per_tok = 2`, and `intermediate_size = 14336`.
- DeepSeek-V3: `config.json` and Section 4.2 of the [technical report](https://arxiv.org/abs/2412.19437) (see the Section 14.2.1 entry in [A.9](a9_impl_reference.md) for the keys and values). Summing the components in the configuration gives 671.03B total parameters, excluding the MTP module. Active parameters per token, counting the output head but not the input embeddings, come to 36.63B, or 5.46%. This matches the 36.6B in the [official weight documentation](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/README_WEIGHTS.md), which the technical report rounds to 37B (5.51%). Adding the input embeddings, $$129{,}280 \times 7{,}168 = 0.93\text{B}$$, gives 37.55B, or 5.60%.
- Llama 4 Scout: `config.json` specifies `num_local_experts = 16`, `num_experts_per_tok = 1`, `intermediate_size = 8192`, and `intermediate_size_mlp = 16384`. Each Llama 4 MoE layer has a shared expert in addition to the routed experts.
- Qwen3.5-397B-A17B: `config.json` specifies `num_experts = 512`, `num_experts_per_tok = 10`, and `moe_intermediate_size = 1024`.
- The Switch Transformer row covers the range in the paper. The lower bound of 2 comes from Figure 12 in Appendix D, and the upper bound of 2048 comes from Switch-C.

#### Section 14.3.7: Sources for Published Hybrid Architecture Layer Layouts

- Jamba: The configuration in Figure 1 of the [paper](https://arxiv.org/abs/2403.19887) uses `l = 8`, `a : m = 1:7`, `e = 2`, `n = 16`, and top-2 routing.
- Qwen3.5-397B-A17B: The `layer_types` array in the Hugging Face repository’s `config.json` contains 45 `linear_attention` and 15 `full_attention` entries, corresponding to `full_attention_interval = 4`. The configuration also provides `num_experts`, `num_experts_per_tok`, `num_key_value_heads = 2`, and `head_dim = 256`.
- Kimi Linear and Kimi K3: See their respective technical reports for the layer layouts. The K3 expert count comes from Table 1 of the [technical report](https://arxiv.org/abs/2607.24653).
- NVIDIA Nemotron 3 Ultra: NVIDIA’s official model card is the authoritative source for the parameter count. The abstract of the [LatentMoE paper](https://arxiv.org/abs/2601.18089) documents its use of LatentMoE.
- MiniMax-Text-01: Section 2 of the [MiniMax-01 paper](https://arxiv.org/abs/2501.08313). The Lightning Attention recurrence in the paper omits normalization and gating.

#### Section 14.4.3: Sources for Parameter Counts of Bridging Modules

- LLaVA-1.5-7B: `config.json` in `liuhaotian/llava-v1.5-7b` specifies `mm_hidden_size = 1024`, `hidden_size = 4096`, and `mm_projector_type = mlp2x_gelu`. The `1024 → 4096 → 4096` projector has 20,979,712 parameters. The 13B version uses `hidden_size = 5120`. The same calculation gives about 31.47 million parameters. LLaVA-1.0’s single linear projection has `1024 × 4096 + 4096 = 4,198,400` parameters.
- Q-Former’s 188M parameters and 32 queries: Section 3.1 of the [BLIP-2 paper](https://arxiv.org/abs/2301.12597).
- The Perceiver Resampler’s 64 latent variables and layer count: Section 2.1 and Table 4 of the [Flamingo paper](https://arxiv.org/abs/2204.14198). Table 5 gives its parameter count as 194M.
