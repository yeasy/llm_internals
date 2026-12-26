## Chapter Summary

**Self-attention uses low-rank bilinear scoring and a softmax whose rows sum to 1 to put any two positions one hop apart. The price is memory for score matrices during training, bandwidth and KV capacity during inference, and structural limitations that include attention sinks, length dilution, rank collapse, and limited state tracking at fixed depth.**

- **2.1 Query, key, and value projections**: Three projections remove the symmetry of unprojected scores and the tendency of each position to score itself highest. What the model learns is $$W^Q (W^K)^\top$$, with rank at most $$d_k$$, and $$W^V W^O$$. Without extra per-head transformations, the scores are invariant to any invertible change of basis. RoPE restricts the change of basis to matrices that commute with its rotations, and QK-Norm to matrices that preserve norms.
- **2.2 Scaled dot-product attention**: Dividing by $$\sqrt{d_k}$$ makes the score scale independent of head width only at initialization. Preventing entropy collapse throughout training takes QK-Norm (applied before RoPE when it includes $$\gamma$$), logit soft-capping ($$c\tanh(z/c)$$), or QK-clip. μP uses $$1/d_k$$ because queries and keys become correlated once features are learned. The ratio of two softmax weights depends only on the score gap, $$e^\Delta$$, and offsetting dilution in long sequences requires a gap that grows with $$\ln n$$.
- **2.3 Multi-head attention**: Multiple heads replace one weighted average with $$n_h$$ parallel ones at no cost in total parameters. In practice, head width stays between 64 and 128, and wider models get more heads. GQA lets several Q heads share one set of K/V, which shrinks the KV cache considerably with little loss in quality.
- **2.4 Self-attention, cross-attention, and causal masks**: The source of K and V and the visibility mask are independent choices. A causal mask is added to the scores. It yields $$n$$ training signals in one forward pass. With fixed model weights and positional encoding parameters, it keeps K and V at earlier positions unchanged in every layer, so they can be cached and reused across requests.
- **2.5 Complexity and structural limitations**: The quadratic term of causal attention catches up with the linear term only at $$n \approx 12d$$. Training is often limited first by memory for the $$n \times n$$ score matrices, which FlashAttention avoids storing. Decoding is limited by memory bandwidth and KV capacity. For Llama 3 8B, KV reads match weight reads at about 123,000 tokens in total across the batch. Attention also has five structural limitations: no notion of order, attention sinks caused by rows that must sum to 1, length dilution, rank collapse in stacks of pure attention, and limited state tracking at fixed depth.

Every formula in this chapter starts with the input matrix $$X$$. [Chapter 3](../03_components/README.md) explains how text becomes $$X$$ through tokenization and embedding lookup, and how attention, feedforward networks, residual connections, and normalization form a complete model.

### Self-Test

Answer the questions from memory, then use the references in parentheses to review the relevant sections.

1. What two problems arise when you score the input vectors directly ($$XX^\top$$)? Which mathematical property causes each problem, and how do projections eliminate them? ([2.1.1 and 2.1.2](2.1_qkv_intuition.md))
2. Without extra transformations, why does an individual query dimension have no fixed meaning? How do RoPE and QK-Norm restrict the change-of-basis matrix $$R$$? ([2.1.3](2.1_qkv_intuition.md))
3. Assuming independent components with zero mean and unit variance, derive the standard deviation of the dot product at $$d_k = 64$$. Why does QK-Norm with a learnable scale $$\gamma$$ not commute with RoPE? Why does μP change the scaling factor to $$1/d_k$$? ([2.2.3](2.2_scaled_dot_product.md))
4. One position scores 5 points higher than every other position. How does its weight change as the sequence length grows from 512 to 8,192? How much must the score gap increase to maintain the original weight? ([2.2.4](2.2_scaled_dot_product.md))
5. With $$d = 4096$$, $$n = 4096$$, and FP16, what happens to the parameter count, the FLOPs for scoring and reading, and the memory occupied by the score matrices in a naive implementation when you increase the head count from 8 to 32? What changes with a fused kernel? ([2.3.3](2.3_multi_head.md))
6. Why is the causal mask added to the scores instead of multiplied into the weights? Why does it keep K and V for earlier positions unchanged at every layer, and why can't bidirectional attention do the same? ([2.4.2, 2.4.3](2.4_self_cross_causal.md))
7. At what sequence length do the two terms for one layer, $$24nd^2$$ and $$2n^2d$$, become equal? Llama 3 8B uses 128 KiB of KV cache per token and has 16.06 GB (about 14.96 GiB) of 16-bit weights. At what context length does each decode step read as many bytes from the KV cache as from the weights, for a single request and for a batch size of 32? ([2.5.1, 2.5.4](2.5_complexity_limits.md))
8. How are attention sinks related to massive activations, and which architectural changes mitigate them? Which state-tracking problems are out of reach for a fixed-depth Transformer in a single forward pass, and which are not? Would switching to Mamba remove this limit? ([2.5.5](2.5_complexity_limits.md))

---

> 📝 **Found an error or have a suggestion?** Please open an [issue](https://github.com/yeasy/llm_internals/issues) or submit a [PR](https://github.com/yeasy/llm_internals/pulls).
