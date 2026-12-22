# Chapter 2: Why Attention Is Central to the Transformer

Attention is a differentiable lookup. At each position, the model scores a query against every key and uses the scores to combine the values. In a model with $$d = 4096$$, the $$O(n^2)$$ term of causal attention catches up with the cost of the projections and feedforward network only at about 49,000 tokens. Yet when a naive implementation trains a 6.7B model, a single sequence of length 4K needs 32 GiB of GPU memory just for its score matrices.

This chapter covers what the lookup retrieves, the scale of the scores, multiple heads, visibility, and computational limits.

- [Section 2.1](2.1_qkv_intuition.md) explains how three independent projections remove the symmetry of the score matrix and the tendency of each position to score itself highest. It then examines the rank and invariance of the learned products $$W^Q (W^K)^\top$$ and $$W^V W^O$$.
- [Section 2.2](2.2_scaled_dot_product.md) derives the $$1/\sqrt{d_k}$$ factor, explains how QK-Norm, logit soft-capping, and μP control the score scale, and covers exponential amplification and length dilution in softmax.
- [Section 2.3](2.3_multi_head.md) covers how attention splits into heads, why head widths are typically 64 to 128, and how GQA and MQA shrink the KV cache.
- [Section 2.4](2.4_self_cross_causal.md) separates two choices, where K and V come from and which positions are visible, and shows how a causal mask supports both parallel training and the KV cache.
- [Section 2.5](2.5_complexity_limits.md) works out the compute, memory, and bandwidth costs of training and decoding and describes five structural limitations that do not depend on hardware.

Starting in this chapter, we use row-vector notation throughout (see [Section 2.1.1](2.1_qkv_intuition.md)) and count operations according to the convention in [Section 1.4.5](../01_introduction/1.4_transformer_idea.md).
