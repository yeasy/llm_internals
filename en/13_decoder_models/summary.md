## Chapter Summary

**Mainstream decoders now share a basic architecture of pre-RMSNorm, SwiGLU, RoPE, and GQA. Model families depart from it mainly in two ways. MoE adds total parameters with little increase in per-token compute, and MLA, hybrid attention, and local windows shrink the KV cache for long contexts.**

- **[Section 13.1](13.1_gpt_series.md) (the GPT family):** From GPT-1 to GPT-3, parameter counts grew by three orders of magnitude with few changes to the architecture, and post-training turned a text completion model into an assistant. Reasoning tokens count toward output charges, context, and latency. The open-weight gpt-oss-120b has an active fraction of 4.4%, and half its layers read only a local window, which halves the KV cache.
- **[Section 13.2](13.2_llama.md) (the Llama family):** Llama fixed a dense recipe in which GQA mainly saves cache space, cutting the KV cache per token in 8B to a quarter of what MHA requires. For models that serve very high traffic, training small models far past the compute-optimal point pays off. Llama 4 moved to MoE with Top-1 routing, iRoPE, and early-fusion multimodality.
- **[Section 13.3](13.3_deepseek_gemini.md) (DeepSeek, Qwen, Gemma, and others):** In sparse models, total parameters determine memory and active parameters determine compute. Before comparing active parameters, check whether they include the input embeddings. DeepSeek-V4 and Kimi K3 both use fine-grained MoE, hybrid attention, and Muon-family optimizers. With a strong teacher available, small and medium models should start with distillation before RL. Qwen’s changes focus on hybrid attention, Gemma’s on local windows and distillation, and Phi’s on data quality.
- **[Section 13.4](13.4_t5_bart.md) (encoder-decoder models):** Encoder-decoder models keep pace when matched for either parameter count or compute. They gave way in general-purpose chat mainly because their training objective does not match direct prompting, and also because the encoder must reprocess the full sequence on every turn. They are still used for transforming fixed inputs and for encoding text in text-to-image models.

Full attention, dense feedforward networks, and single-turn autoregressive decoding are also still changing. The next chapter covers efficient attention, MoE, state space hybrids, multimodal models, agents, and test-time scaling.

### Self-Assessment

Try answering these questions from memory. The links point to the relevant sections.

1. Estimate GPT-1’s parameter count using $$12Ld^2$$ plus the embedding terms ($$L = 12$$, $$d = 768$$, $$V = 40{,}478$$, $$n_{ctx} = 512$$). Why did the share of parameters in embeddings fall from 27% in GPT-1 to 0.4% in GPT-3? ([Section 13.1.1](13.1_gpt_series.md))
2. A request supplies 2,000 input tokens, and the model generates 8,000 reasoning tokens and 500 visible tokens. How many tokens count toward billing, context usage, and latency, respectively? ([Section 13.1.6](13.1_gpt_series.md))
3. Llama 3 8B has 32 layers, 8 K/V heads, and 128 dimensions per head. Calculate the KV cache per token in BF16. Why is cache space the main saving from GQA? How much of the increase in parameters from widening the FFN does GQA offset? ([Sections 13.2.3 and 13.2.4](13.2_llama.md))
4. Llama 3 8B has a $$D/N$$ ratio of about 1,900, far above Chinchilla’s roughly 20. What did the extra training compute buy? How many tokens must the model serve before cumulative inference compute exceeds training compute? When is this trade-off unfavorable? ([Section 13.2.5](13.2_llama.md))
5. How does MoE sparsity in Llama 4 Scout and Maverick differ from that in DeepSeek-V3? Which two kinds of layers make up iRoPE, and how does Scout’s advertised 10-million-token context relate to its training length? ([Section 13.2.6](13.2_llama.md))
6. Why does the $$6ND$$ estimate for DeepSeek-V3 pretraining use 37B instead of 671B? When comparing active parameters for Mixtral, DeepSeek-V3, and gpt-oss, why should you first check whether they include the input embeddings? ([Sections 13.3.1 and 13.3.5](13.3_deepseek_gemini.md))
7. Why does Mixtral 8x7B have 46.7B total parameters instead of 56B? Does the KV cache change with the number of experts? ([Section 13.3.5](13.3_deepseek_gemini.md))
8. Roughly what fraction of the long-context KV cache remains with the 3:1 hybrid attention in Qwen3.5-397B-A17B and with the 5:1 sliding-window alternation in Gemma 3? What did Gemma 3 use in attention to replace Gemma 2’s soft cap? ([Sections 13.3.6 and 13.3.7](13.3_deepseek_gemini.md))
9. In a 10-turn conversation that adds 500 tokens per turn, how many tokens in total must a decoder-only model and an encoder-decoder model each process? What architectural property accounts for the difference, and what mechanism is needed to realize the savings? ([Section 13.4.3](13.4_t5_bart.md))

---

> 📝 **Found an error or have a suggestion?** Please open an [issue](https://github.com/yeasy/llm_internals/issues) or submit a [PR](https://github.com/yeasy/llm_internals/pulls).
