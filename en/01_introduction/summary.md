## Chapter Summary

The criteria introduced in this chapter recur throughout the book.

**Locate the bottleneck.** Use the [technology map](1.0_technology_map.md) to identify which layer a new technology changes and what constraint it addresses. The layers cover hardware, operators and runtimes, models, training and inference, serving, and applications. A billion FP16 parameters occupy about 2 GB. When decoding a single sequence with a dense model, each new token requires a full pass over the weights.

**A language model predicts one token at a time.** The chain rule gives an exact factorization. Training minimizes mean cross-entropy per token. Exponentiating this mean gives perplexity. The left-to-right ordering matches the generation process.

**Computational efficiency requires two measures.** Total work and the number of sequential steps can move in opposite directions. A recurrent layer requires $$O(nd^2)$$ work and $$O(n)$$ sequential steps. A self-attention layer requires $$O(n^2d)$$ work and $$O(1)$$ sequential steps. On GPUs, the number of sequential steps often determines training speed.

**RNNs struggle with repeated multiplication and sequential dependencies.** If each backward step scales the gradient by 0.9, only $$3.0 \times 10^{-5}$$ of it remains after 100 steps. The one-step Jacobian along an LSTM’s additive path is $$\operatorname{diag}(f_t)$$. With $$f = 0.99$$, a fraction of 0.37 remains after 100 steps. This requires the forget gate to stay close to 1. Measurements show that LSTM language models use only about 200 tokens of context on average. The one remaining advantage of RNNs is their fixed-size $$O(d)$$ state at inference time.

**Convolutions run in parallel but have long paths.** With $$k = 3$$, a standard convolution needs 500 layers to cover 1,000 positions. A dilated convolution needs 7. Keep the two counts distinct.

**The Seq2Seq bottleneck is timing, not capacity.** A vector of 8,000 float32 values holds 256,000 bits, far more than the 865-bit upper bound for a 50-word sentence. The difficulty is that the encoder must finish compressing the input before it knows what the decoder will ask for. Attention defers the decision about where to read until decoding, reducing the path length to 1. Under the same training conditions, BLEU rose from 17.82 to 26.75. The cost is $$O(n)$$ storage and $$n \times m$$ score computations, the same trade-off we will encounter later with the KV cache.

**The Transformer gains speed by reducing sequential steps, not operation counts.** Counting one multiply-add as 2 operations, a layer takes about $$24nd^2 + 2n^2d$$ operations. The ratio of the quadratic term to the linear term is $$n/(12d)$$, only 16.7% at $$n = 8192$$ and $$d = 4096$$. The feed-forward network accounts for two-thirds of both the parameters and the linear term.

**Training is parallel, generation sequential.** A causal mask lets position $$i$$ read only positions $$1$$ through $$i$$. Inference consists of Prefill, which processes the entire prompt at once, and Decode, which processes one new token per round. Keys and values at earlier positions remain unchanged. Storing them in a KV cache avoids recomputation at the cost of a cache that grows linearly with sequence length. This is the starting point for Chapters 9 through 11.

**We can estimate the effects of scale before training.** Loss follows a power law with respect to parameter count. The functional form is robust, but the exponent varies with the data and fitting method (0.076 for Kaplan and 0.34 for Chinchilla). Training compute is $$C \approx 6ND$$, or $$3.14 \times 10^{23}$$ FLOPs for GPT-3. The compute-optimal allocation is about 20 tokens per parameter.

**Current defaults.** The basic architecture remains the same as in 2017: attention and a position-wise feed-forward network, residual connections and normalization, and a stack of identically structured layers. Five components have changed: a decoder-only architecture, Pre-Norm with RMSNorm, RoPE, SwiGLU, and GQA. For general-purpose tasks, start with prompting. If prompting falls short, fine-tune with SFT or LoRA (see [Chapter 8](../08_alignment/README.md)). Since 2022, most changes have concerned how models are used and the systems around them. Instruction alignment, open weights, MoE, long contexts, inference-time compute, and agents have each introduced new costs.

The next chapter explains how to compute the query, key, and value projections and what determines the scale of attention scores.

### Self-Assessment

Answer the questions from memory, then use the references in parentheses to review the relevant sections.

1. For a sequence of 3 tokens, the model assigns the correct tokens probabilities of 0.5, 0.5, and 0.125, respectively. What are the mean cross-entropy and perplexity? Why use perplexity instead of joint probability to compare sentences of different lengths? ([1.1.1](1.1_seq_challenge.md))
2. Why must we measure computational efficiency in terms of both total work and sequential steps? What are the asymptotic orders of these two quantities for RNNs and self-attention? ([1.1.2](1.1_seq_challenge.md), [1.2.5](1.2_rnn_cnn_limits.md))
3. If each backward step scales the gradient by 0.9, how much remains after 100 steps? Why is the LSTM’s $$c$$ path unaffected by $$W_h$$, and under what condition does this hold? ([1.2.3, 1.2.4](1.2_rnn_cnn_limits.md))
4. A vector of 8,000 float32 values can hold far more information than a sentence contains. Why is the fixed-size vector in Seq2Seq still a bottleneck? ([1.3.1](1.3_attention_birth.md))
5. In a single decoding step with Bahdanau attention, why must scoring use $$s_{i-1}$$ rather than $$s_i$$? Given scores of 2, 4, and 3, what are the three weights? ([1.3.2](1.3_attention_birth.md))
6. Counting one multiply-add as 2 operations, which matrix multiplications contribute to the $$24nd^2$$ and $$2n^2d$$ terms in a layer? At $$d = 512$$, what sequence length makes the two terms equal with a causal mask? What about without a mask? ([1.4.5](1.4_transformer_idea.md))
7. If Transformer training can run in parallel, why must generation still proceed one token at a time? How many positions do Prefill and Decode each process? What work does the KV cache save, and what extra storage does it require? ([1.4.3](1.4_transformer_idea.md))
8. Which five components have changed in modern models with public configurations compared with the original 2017 Transformer? What parts of the basic architecture remain? ([1.4.6](1.4_transformer_idea.md))
9. Use $$C \approx 6ND$$ to estimate the training compute for GPT-3 175B. What do the 2 and 4 in the factor of 6 represent? Why are scaling-law exponents not universal? ([1.5.2](1.5_milestones.md))

---

> 📝 **Found an error or have a suggestion?** Please open an [Issue](https://github.com/yeasy/llm_internals/issues) or submit a [PR](https://github.com/yeasy/llm_internals/pulls).
