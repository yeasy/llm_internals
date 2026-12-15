## Chapter Summary

**Two matrix products determine what a head does.** Without projections, the score matrix is symmetric. If all position vectors have the same norm, each position ranks itself first. Three projections remove both constraints. The bilinear form $$W^Q (W^K)^\top$$ has rank at most $$d_k$$ and determines where to read. The product $$W^V W^O$$ determines what to read and where to write it. Individual Q and K coordinates have no fixed meaning. Standard multi-head attention uses $$4d^2$$ parameters per layer, about a third of the total for a feedforward width of $$4d$$. With GQA and SwiGLU, this share falls to about a fifth.

**Scaling makes the score scale independent of head width, but only at initialization.** The standard deviation of the dot product grows as $$\sqrt{d_k}$$. At $$d_k = 128$$, it is about 11.3 without scaling. In the example in [Section 2.2.3](2.2_scaled_dot_product.md), omitting scaling at $$d_k = 64$$ reduces $$a(1-a)$$ for the largest weight by a factor of about 664. Logits continue to grow during training. QK-Norm, logit soft-capping, and QK-clip keep them in check throughout training.

**Weight ratios depend only on score gaps, and the unit row sum causes dilution.** A score gap of $$\Delta$$ gives a weight ratio of $$e^{\Delta}$$. A position with a 5-point lead has a weight of 0.225 at $$n = 512$$ and 0.001 at $$n = 131{,}072$$. To maintain the same weight, the score gap must grow with $$\ln n$$. A 256-fold increase in length requires an additional 5.5 points.

**Multi-head attention replaces one weighted average with $$n_h$$ averages at the same parameter and operation counts.** In the original paper's ablation study, performance peaked on a broad plateau from 8 to 16 heads. A single head scored 0.9 BLEU lower. The score matrix for one head has rank at most $$d_h$$. In practice, designers keep $$d_h$$ between 64 and 128 and add heads as the model grows wider. Most heads can be pruned, and attention weights do not constitute an explanation.

**A causal mask offers three benefits at the cost of access to only the left context.** It prevents answer leakage. One forward pass yields $$n$$ training signals. The K and V vectors for earlier positions remain unchanged at every layer, so they can be cached, and identical prefixes can be reused across requests. Apply the mask to the scores. Masking an entire row produces NaN. Padding masks hide columns, not rows. Packed documents require a block-diagonal mask.

**The quadratic term catches up with the linear term only at $$n \approx 12d$$.** At $$d = 4096$$ and a context length of 8K, the quadratic term for causal attention is just 16.7% of the linear term. For contexts of a few thousand tokens, the bottlenecks are the feedforward network and the projections. During training, the first limit is the memory needed for the score matrices (32 GiB across 32 layers for GPT-3 6.7B at a sequence length of 4K). FlashAttention reduces this memory cost without lowering computational complexity.

**Memory bandwidth and capacity constrain decoding.** Each byte of weights read supports only about 1 operation, more than two orders of magnitude below the H100's crossover point of about 300 operations per byte. Llama 3 8B uses 128 KiB of KV cache per token, or 16 GiB for a 128K context. Once the total context length across a batch exceeds about 123,000 tokens, each step reads more bytes from the KV cache than from the weights.

**Current defaults.** Use three independent projections, 128 dimensions per head, and GQA with 8 K/V heads (the DeepSeek family uses MLA). Attention runs in a fused kernel, with softmax computed in FP32. Most pretraining runs omit attention dropout. Long training runs use techniques such as QK-Norm to constrain logits. Pretraining packs documents with a block-diagonal causal mask. Batched generation uses left padding. The first measures for managing the cost of quadratic attention are exact, IO-aware implementations and cache compression. Trainable sparsity and mixtures of linear and full attention layers are reserved for newer models designed for long contexts and high concurrency. Both require a commitment at training time.

Every formula in this chapter starts with the $$X$$ in $$Q = XW^Q$$. We have yet to explain where each row of $$X$$ comes from.

### Self-Test

Answer the questions from memory, then use the references in parentheses to review the relevant sections.

1. What two problems arise when you score the input vectors directly ($$XX^\top$$)? Which mathematical property causes each problem, and how do projections eliminate them? ([2.1.2](2.1_qkv_intuition.md))
2. Why does an individual query dimension have no fixed meaning? What is the upper bound on the rank of $$W^Q (W^K)^\top$$, and which dimension determines it? ([2.1.3](2.1_qkv_intuition.md))
3. Assuming independent components with zero mean and unit variance, derive the standard deviation of the dot product at $$d_k = 64$$. What does scaling actually guarantee, and why does the correction hold only at initialization? ([2.2.3](2.2_scaled_dot_product.md))
4. One position scores 5 points higher than every other position. How does its weight change as the sequence length grows from 512 to 8,192? How much must the score gap increase to maintain the original weight? ([2.2.4](2.2_scaled_dot_product.md))
5. With $$d = 4096$$, $$n = 4096$$, and FP16, what happens to the parameter count, the FLOPs for scoring and reading, and the memory occupied by the score matrices in a naive implementation when you increase the head count from 8 to 32? What changes with a fused kernel? ([2.3.3](2.3_multi_head.md))
6. Why is the causal mask added to the scores instead of multiplied into the weights? Why does it keep K and V for earlier positions unchanged at every layer, and why can't bidirectional attention do the same? ([2.4.2, 2.4.3](2.4_self_cross_causal.md))
7. At what sequence length do the two terms for one layer, $$24nd^2$$ and $$2n^2d$$, become equal? With $$d = 4096$$, $$n = 8{,}192$$, and a causal mask, what percentage of the linear term is the quadratic term? ([2.5.1, 2.5.3](2.5_complexity_limits.md))
8. Llama 3 8B uses 128 KiB of KV cache per token and has 16.06 GB of 16-bit weights. For a single request, at what context length does each decode step read as many bytes from the KV cache as from the weights? What about a batch size of 32? ([2.5.4](2.5_complexity_limits.md))

---

> 📝 **Found an error or have a suggestion?** Please open an [issue](https://github.com/yeasy/llm_internals/issues) or submit a [PR](https://github.com/yeasy/llm_internals/pulls).
