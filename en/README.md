# LLM Internals

How large language models work, from Transformer architecture and training to inference and deployment.

**[Read online](https://baohua.ai/books/llm_internals/en/)** · [Chinese edition](https://baohua.ai/books/llm_internals/) · [GitBook (Chinese)](https://yeasy.gitbook.io/llm_internals/di-yi-bu-fen-ji-chu-pian/01_introduction/1.0_technology_map)

[Contents on GitHub](https://github.com/yeasy/llm_internals/blob/main/en/SUMMARY.md) · [Download PDF](https://github.com/yeasy/llm_internals/releases/download/preview-pdf/llm_internals-en.pdf)

<img src="cover.png" width="210" alt="LLM Internals cover">

## About This Book

In their 2017 paper “Attention Is All You Need,” Vaswani and colleagues introduced the Transformer. Replacing recurrence and convolution with attention reshaped deep learning. Today, the Transformer underlies nearly every large language model, from BERT and GPT-4 to Llama and DeepSeek.

**Why does self-attention divide dot products by $$\sqrt{d_k}$$? What do multiple attention heads offer over a single head? Why do deep networks need residual connections? If rotary position embeddings encode relative positions, why can a model still fail on sequences longer than those it saw during training?** The answers lie in the mathematics of the Transformer and the reasoning behind its design.

Each design choice in the Transformer and its successors addresses a limitation of an earlier approach. A few measurements help explain these choices. How many steps connect two positions, and how many must run in sequence? Which computation dominates a layer as sequences grow longer, the linear cost of applying weights or the quadratic cost of attention? Does GPU memory capacity or bandwidth limit inference? This book uses these questions to examine why each design emerged, when it works, and what has replaced it. Key conclusions come with estimates you can check by hand, and core mechanisms come with experiments you can run.

## Where to Start

- **Understand how models work** · Start with [scaled dot-product attention](02_attention/2.2_scaled_dot_product.md), then trace the computation from input to generation in a [GPT-style decoder-only model](03_components/3.8_gpt_inference_flow.md).
- **Study model training in depth** · Start with [autoregressive pretraining](05_pretraining/5.1_autoregressive.md) to understand the objective function, then read about [distributed training](07_distributed_training/README.md) and [post-training](08_alignment/README.md).
- **Optimize inference and deployment** · Start with [inference bottleneck analysis](10_inference_optimization/10.1_bottleneck.md) to assess the costs of computation and memory access, then read about the [KV cache](10_inference_optimization/10.2_kv_cache.md) and [continuous batching](11_serving/11.2_continuous_batching.md).

This book assumes that you know matrix multiplication, conditional probability, and derivatives, and that you can read Python code. If basic machine learning concepts are new to you, start with [AI for Beginners](https://baohua.ai/books/ai_beginner_guide/en/). Read the fundamentals in order before exploring training or inference in depth. Four CPU experiments run without dependencies or model weights: `examples/flash_attention_toy.py`, `examples/speculative_decoding_toy.py`, `examples/continuous_batching_toy.py`, and `examples/rlvr_countdown_verifier.py`. After installing PyTorch, you can also run `python3 examples/kv_cache.py` from the repository root to compare outputs step by step with and without a KV cache. Use the [reproducible experiments in A.6](appendix/a6_practice_path.md) to verify computations and state, then use the [open-source framework exercises in A.7](appendix/a7_framework_recipes.md) to evaluate trade-offs among quality, performance, and resource use under real workloads. [Appendix A.9](appendix/a9_impl_reference.md) lists the framework symbols and configuration keys for each chapter.

## Book Structure

- **Fundamentals (Chapters 1–4)** · Start with [sequence modeling](01_introduction/README.md) and learn about attention, Transformer components, and positional encoding.
- **Training (Chapters 5–8)** · Start with [pretraining](05_pretraining/README.md) and study optimization, distributed training, and alignment.
- **Inference and Deployment (Chapters 9–11)** · Start with [decoding strategies](09_decoding/README.md) and analyze inference bottlenecks and serving system design.
- **Models and Emerging Research (Chapters 12–14)** · Start with [encoder models](12_encoder_models/README.md) and compare their design choices with those of decoder models and emerging architectures.
- **Appendices** · Consult the reference material on [mathematical foundations, PyTorch examples, model parameters, and engineering practices](appendix/README.md).

## Learning Roadmap

```mermaid
graph TD
    Start["Start Learning About LLMs"] --> Ch1["Chapter 1: Fundamentals of Sequence Modeling"]
    Ch1 --> Ch2["Chapter 2: Attention Mechanisms"]
    Ch2 --> Ch3["Chapter 3: Transformer Components"]
    Ch3 --> Ch4["Chapter 4: Positional Encoding"]
    Ch4 --> Beginner["Goal for AI Beginners: Explain the Core Mechanisms"]

    Ch4 --> Ch5["Chapter 5: Pretraining Objectives"]
    Ch5 --> Ch6["Chapter 6: Training Techniques"]
    Ch6 --> Ch7["Chapter 7: Distributed Training"]
    Ch7 --> Ch8["Chapter 8: Alignment"]
    Ch8 --> Algorithm["Goal for Algorithm Engineers: Design a Training Plan"]

    Ch5 --> Ch9["Chapter 9: Decoding"]
    Ch9 --> Ch10["Chapter 10: Inference Optimization"]
    Ch10 --> Ch11["Chapter 11: Serving Systems"]
    Ch11 --> Systems["Goal for Systems Engineers: Validate a Deployment Plan"]

    Ch5 --> Ch12["Chapter 12: Encoder Models"]
    Ch6 --> Ch13["Chapter 13: Widely Used Models"]
    Ch12 --> Ch13
    Ch13 --> Ch14["Chapter 14: Emerging Research Directions"]
    Ch14 --> Research["Goal for Researchers: Formulate Falsifiable Hypotheses"]
```

Figure 0-1. Learning roadmap for this book.

The arrows in this directed acyclic graph mark prerequisites. Each path ends with three assessments. To demonstrate proficiency, complete the derivation, work through the calculation, and run the code. “AI beginner” refers to a reader who is new to the principles of large language models but already has the background listed above. On a first pass through Chapters 1–4, you can skip the memory and compute calculations and focus on the three assessments in the table.

In practice, you also need to reproduce a baseline independently, isolate the source of an improvement in a controlled experiment, balance quality against latency and resource limits, and diagnose failures from logs, tensors, and performance profiles. Appendix A.6 lists the criteria for assessing these skills. Small models help verify how a mechanism works. Large-scale training, evaluation on real tasks, and production operations require separate experience.

| Reader | Prerequisites | Derivation | Calculation | Code |
| --- | --- | --- | --- | --- |
| **AI beginner** | [Chapter 1](01_introduction/README.md) → [Chapter 2](02_attention/README.md) → [Chapter 3](03_components/README.md) → [Chapter 4](04_position_encoding/README.md) | Write out [scaled dot-product attention](02_attention/2.2_scaled_dot_product.md) independently and explain the scaling factor | Calculate a set of two-dimensional rotations by hand for [sinusoidal positional encoding](04_position_encoding/4.1_sinusoidal.md) | Run and verify attention, RoPE, and RMSNorm in the [PyTorch examples in the appendix](appendix/a2_pytorch_examples.md) |
| **Algorithm engineer** | [Chapters 1–4](04_position_encoding/README.md) → [Chapter 5](05_pretraining/README.md) → [Chapter 6](06_training_techniques/README.md) → [Chapter 7](07_distributed_training/README.md) → [Chapter 8](08_alignment/README.md) | Derive what [autoregressive pretraining](05_pretraining/5.1_autoregressive.md) and [DPO](08_alignment/8.3_dpo.md) optimize from their objective functions | Recalculate the memory required per GPU for training state with [ZeRO sharding](07_distributed_training/7.2_zero.md) across 64 GPUs | Run the [training step and checkpoint recovery experiments in A.6](appendix/a6_practice_path.md) (see [Section 7.7](07_distributed_training/7.7_checkpoint.md)) and verify that results remain consistent after recovery |
| **Systems engineer** | [Chapters 1–5](05_pretraining/README.md) → [Chapter 9](09_decoding/README.md) → [Chapter 10](10_inference_optimization/README.md) → [Chapter 11](11_serving/README.md) | Explain how [prefill and decode bottlenecks](10_inference_optimization/10.1_bottleneck.md) determine scheduling policy | Recalculate whether the [KV cache](10_inference_optimization/10.2_kv_cache.md) and [model weights](11_serving/11.12_hardware.md) fit in the target GPU’s memory | Run the [dependency-free inference and continuous batching simulations in A.6](appendix/a6_practice_path.md#a6-inference-toys) (see [Section 11.2](11_serving/11.2_continuous_batching.md)) and check throughput and P95 latency |
| **Researcher** | [Chapters 1–6](06_training_techniques/README.md) → [Chapter 12](12_encoder_models/README.md) → [Chapter 13](13_decoder_models/README.md) → [Chapter 14](14_future_trends/README.md) | Formulate a falsifiable hypothesis about the mechanism behind [test-time compute scaling](14_future_trends/14.6_test_time_scaling.md) | Analyze how sensitive the compute budget is to [batch size and sequence length](06_training_techniques/6.4_batch_sequence.md) | Run a controlled experiment against an [efficient attention](14_future_trends/14.1_efficient_attention.md) baseline, fix the random seed, and report errors |

<details>

<summary>Audience and Learning Objectives</summary>

### Intended Audience

- **AI/NLP researchers** who need a thorough understanding of Transformer design principles and variants
- **Algorithm engineers** who develop architectures for large language models or work on training, fine-tuning, and deployment
- **Machine learning practitioners** who already know how to use models and want to understand why they work
- **University students and faculty** who want to incorporate the latest industry practices into their research on deep learning and large language models

### Learning Objectives

1. **Why Transformers displaced RNNs**. At typical sequence lengths, a Transformer uses no less computation than an RNN. Its speed comes from a constant number of sequential steps and a one-hop path between any two positions.
2. **Why attention is designed this way**. Dividing by $$\sqrt{d_k}$$ makes the scale of the scores independent of head width. Multiple heads replace one weighted average with several. With fixed positional encoding parameters, a causal mask keeps earlier keys and values unchanged, so they can be cached.
3. **How the components work together**. Residual connections give gradients a path that bypasses the sublayer. Pre-Norm makes deep stacks easier to train. The feedforward network accounts for most parameters in each layer.
4. **Trade-offs in positional encoding**. From sinusoidal encoding to RoPE, how can attention scores depend only on relative positions? What enables extrapolation beyond the training length?
5. **Why pretraining works this way**. Next-token prediction matches the generation process, and every position supplies a supervision signal. Scaling laws make it possible to estimate training requirements in advance.
6. **Training system design**. Why is learning rate warmup necessary? How does mixed-precision training preserve accuracy? How does distributed training assign different forms of parallelism to different interconnects based on communication volume?
7. **Alignment objectives**. RLHF requires training a reward model and sampling online. DPO reformulates the same objective as a loss over preference pairs.
8. **First principles of inference optimization**. During single-sequence decoding, the GPU reads the model weights for each token it generates. Memory bandwidth often limits throughput. How does speculative decoding speed up generation while preserving the output distribution?
9. **Architectural choices in widely used LLMs**. Llama established a standard combination of pre-layer RMSNorm, SwiGLU, RoPE, and GQA. Subsequent departures have focused on MoE and attention mechanisms that require less cache space.
10. **Open questions in emerging research**. Linear attention and state space models recover the constant-size state of RNNs at the cost of limited exact recall. What is the central challenge in multimodal fusion?

</details>

## Further Reading

- [AI for Beginners](https://baohua.ai/books/ai_beginner_guide/en/) · Basic concepts and common applications of artificial intelligence.
- [Context Engineering Guide](https://baohua.ai/books/context_engineering_guide/en/) · From prompt engineering to context engineering.
- [AI Security Guide](https://baohua.ai/books/ai_security_guide/en/) · Security threats to large language models and defenses against them.

<details>

<summary>More Books in the Series</summary>

- [Prompt Engineering Guide](https://baohua.ai/books/prompt_engineering_guide/en/) · Prompt design and applications.
- [Claude Technical Guide](https://baohua.ai/books/claude_guide/en/) · Claude’s core capabilities and practical uses.
- [Agentic AI Guide](https://baohua.ai/books/agentic_ai_guide/en/) · Agent architectures, multi-agent collaboration, and engineering practices.
- [OpenClaw Guide](https://baohua.ai/books/openclaw_guide/en/) · Hands-on work with an open-source agent framework.
- [Harness Engineering Guide](https://baohua.ai/books/harness_engineering_guide/en/) · Model integration and output governance in agent harnesses.

</details>

## Feedback and Contributions

Report errors or suggest improvements through [GitHub Issues](https://github.com/yeasy/llm_internals/issues), or [submit a pull request](https://github.com/yeasy/llm_internals/pulls).

<details>

<summary>Local Development and Preview</summary>

After installing [mdPress](https://github.com/yeasy/mdpress), start the local preview from the repository root, then open `http://localhost:9000`.

Use [mdPress 0.8.5](https://github.com/yeasy/mdPress/releases/tag/v0.8.5) or later to render inline equations and set the correct text width for Chinese prose.

```bash
brew install --cask yeasy/tap/mdpress-cli
mdpress-cli serve
```

The [PDF preview](https://github.com/yeasy/llm_internals/releases/download/preview-pdf/llm_internals-en.pdf) tracks updates to the main branch. For official versions, see the [releases page](https://github.com/yeasy/llm_internals/releases/latest).

</details>

## License

This book is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

You may share and adapt the material as long as you give credit, use it only for noncommercial purposes, and distribute adaptations under the same license.
