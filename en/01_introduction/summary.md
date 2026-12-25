## Chapter Summary

**The Transformer did not prevail by saving operations. It puts any two positions one hop apart and reduces sequential steps during training to a constant, which turns sequence modeling into the large matrix multiplications that GPUs handle best. The price is attention's quadratic term and a KV cache that grows linearly with length.**

- **1.0 Technology map**: LLM systems consist of layers for hardware, operators and runtimes, models, training and inference, serving, and applications. A billion FP16 parameters occupy about 2 GB. A dense model rereads all its weights in every decode step.
- **1.1 Challenges of sequence modeling**: A language model uses the chain rule to predict one token at a time, and cross-entropy per token and perplexity measure its quality. Efficiency depends on both total operations and sequential steps. On GPUs, the latter often limits training throughput.
- **1.2 Limits of RNNs and CNNs**: RNNs suffer from decay through repeated multiplication (a largest singular value $$\sigma_1 < 1/\gamma$$ guarantees vanishing gradients) and from $$O(n)$$ sequential steps. An LSTM's additive path preserves gradients only when the forget gate stays close to 1. Convolution reduces sequential steps to $$O(1)$$, but connecting the two ends of a sequence takes $$O(n/k)$$ layers with standard convolution and $$O(\log_k n)$$ with dilated convolution. The one remaining advantage of RNNs is a constant $$O(d)$$ state during inference.
- **1.3 The birth of attention**: Seq2Seq is limited because the encoder must compress the sentence before it knows what the decoder will need. Bahdanau attention defers the choice of where to read until each decoding step, which reduces the path length to 1. In exchange, the model keeps $$O(n)$$ states and computes $$n \times m$$ scores.
- **1.4 The Transformer**: The architecture stacks self-attention, position-wise feedforward networks, residual connections, and normalization. A decoder-only layer takes about $$24nd^2 + 2n^2d$$ operations, and the feedforward network accounts for two-thirds of both the parameters and the linear term. Training and prefill are parallel, while decode remains sequential. Current models keep this structure but use a decoder only, Pre-Norm with RMSNorm, RoPE, SwiGLU, and GQA.
- **1.5 Milestones**: Self-supervised pretraining lets many tasks reuse the most expensive computation. Scaling laws ($$C \approx 6ND$$, with about 20 tokens per parameter under the Chinchilla allocation) let researchers estimate the effects of scale in advance. Since 2022, instruction alignment, open weights, MoE, long contexts, inference-time compute, and agents have each extended what models can do and introduced new bottlenecks.

[Chapter 2](../02_attention/README.md) covers the geometry of the query, key, and value projections, the numerical limits of scaled dot products, and the arithmetic of splitting attention into heads.

### Self-Assessment

Answer the questions from memory, then use the references in parentheses to review the relevant sections.

1. For a sequence of 3 tokens, the model assigns the correct tokens probabilities of 0.5, 0.5, and 0.125, respectively. What are the mean cross-entropy and perplexity? Why use perplexity instead of joint probability to compare sentences of different lengths? ([1.1.1](1.1_seq_challenge.md))
2. Why must we measure computational efficiency in terms of both total work and sequential steps? What are the asymptotic orders of these two quantities for RNNs and self-attention? ([1.1.2](1.1_seq_challenge.md), [1.2.5](1.2_rnn_cnn_limits.md))
3. Why does the sufficient condition for vanishing gradients given by Pascanu et al. use the largest singular value of $$W_h$$ rather than its spectral radius? Why is the LSTM’s $$c$$ path unaffected by $$W_h$$, and what must hold for it to preserve gradients? ([1.2.3, 1.2.4](1.2_rnn_cnn_limits.md))
4. A vector of 8,000 float32 values can hold far more information than a sentence contains. Why is the fixed-size vector in Seq2Seq still a bottleneck? ([1.3.1](1.3_attention_birth.md))
5. In a single decoding step with Bahdanau attention, why must scoring use $$s_{i-1}$$ rather than $$s_i$$? Given scores of 2, 4, and 3, what are the three weights? ([1.3.2](1.3_attention_birth.md))
6. Counting one multiply-add as 2 operations, which matrix multiplications contribute to the $$24nd^2$$ and $$2n^2d$$ terms in a decoder-only layer? Why does a causal mask halve the computation only if the kernel skips blocks in the upper triangle? ([1.4.5](1.4_transformer_idea.md))
7. If Transformer training can run in parallel, why must generation still proceed one token at a time? How many positions do Prefill and Decode each process? What work does the KV cache save, and what extra storage does it require? ([1.4.3](1.4_transformer_idea.md))
8. Which five components have changed in modern models with public configurations compared with the original 2017 Transformer? What parts of the basic architecture remain? ([1.4.6](1.4_transformer_idea.md))
9. Use $$C \approx 6ND$$ to estimate the training compute for GPT-3 175B. What do the 2 and 4 in the factor of 6 represent? Why are scaling-law exponents not universal? ([1.5.2](1.5_milestones.md))

---

> 📝 **Found an error or have a suggestion?** Please open an [Issue](https://github.com/yeasy/llm_internals/issues) or submit a [PR](https://github.com/yeasy/llm_internals/pulls).
