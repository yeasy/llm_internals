## Chapter Summary

**How far a position scheme can extrapolate is limited mainly by what training covered. Being able to evaluate the formula at any position does not mean the model can use the result.**

- **Sinusoidal positional encoding (Section 4.1)**: A shift in position corresponds to an orthogonal linear transformation, and the inner product of two encodings depends only on relative distance. Once the encodings enter the residual stream, three terms in the expanded score contain position, and $$W_Q W_K^\top$$ sits inside the position–position term. Attention scores are then no longer translation invariant, and useful extrapolation in experiments extends only a few dozen tokens.
- **Learned positional encoding (Section 4.2)**: The parameter overhead is small (0.63% in GPT-2 Small and 0.014% in GPT-3 175B). The cost is structural. The weight shape fixes the maximum length, going beyond it halts the forward pass, and later rows are undertrained when sequences skew short. These tables are therefore used mainly in models with a fixed or strictly bounded length.
- **Rotary positional encoding (Section 4.3)**: Each layer multiplies the row vectors $$q$$ and $$k$$ on the right by $$R(m\theta)^\top$$ and $$R(n\theta)^\top$$, leaving only $$R((n-m)\theta)$$ in the inner product. RoPE takes up no residual stream channels and has no parameters. But low-frequency pairs that never complete a rotation in training enter unfamiliar phases on overlong inputs. Extending the context takes a large base with long-sequence training, or frequency scaling such as position interpolation and YaRN.
- **Score biases and no explicit position (Section 4.4)**: ALiBi’s negative linear bias acts as a set of soft windows with exponential decay whose widths are independent of sequence length. Perplexity therefore does not collapse with length, but distant keys fall below $$10^{-4}$$, which hinders long-range retrieval. NoPE relies only on the position information carried by the causal mask. Recent hybrid designs use different position schemes in local and global layers.

This concludes Part I, “Foundations.” What objective a model trains on and how much data it consumes are the subject of [Chapter 5](../05_pretraining/README.md).

### Self-Assessment

Answer the questions from memory, then use the references in parentheses to review the relevant sections.

1. Use the angle addition formulas to write the 2×2 block of $$\text{PE}(pos + k) = \text{PE}(pos) M_k$$ in the row-vector convention. Then use Table 4-1 to verify the first two entries of $$\text{PE}(2)$$ for $$k = 1$$. ([Section 4.1.4](4.1_sinusoidal.md))
2. The dot product of two sinusoidal position encodings depends only on distance. Why does the actual attention score still change when the entire sequence shifts? ([Section 4.1.5](4.1_sinusoidal.md))
3. Given $$L_{\mathrm{max}} = 1024$$ and $$d_{\text{model}} = 768$$, how many parameters does the position table have? What happens when the input exceeds 1,024 tokens? When do the later rows get too little training? ([Sections 4.2.2–4.2.4](4.2_learnable.md))
4. Given $$\theta = \pi/6$$ and the row vectors $$q = (1, 0)$$ and $$k = (1, 1)$$, calculate the dot product after rotation for the position pair $$(3, 1)$$. Explain why $$(23, 21)$$ gives the same result. ([Section 4.3.1](4.3_rope.md))
5. RoPE scores depend on position only through $$n - m$$. Why does direct extrapolation still fail? With $$d_h = 128$$, $$b = 10{,}000$$, and a training length of 4,096, how many frequency pairs never complete a full rotation during training? ([Section 4.3.4](4.3_rope.md))
6. With a scaling factor of $$s = 8$$, what divisors do position interpolation and NTK-aware scaling each apply to the highest- and lowest-frequency pairs? What two main approaches do published models take to extend context length? ([Section 4.3.5](4.3_rope.md))
7. For an ALiBi head with slope $$1/2$$, at what distance does the Softmax multiplier fall to 1%? Writing $$-r(m-n)$$ as $$+r\cdot n$$ is mathematically equivalent. Why does it fail in FP16 or BF16? ([Section 4.4.1](4.4_alibi_others.md))
8. With RoPE, how does KV cache handling differ between a first-in, first-out sliding window and StreamingLLM, which keeps the initial attention sinks? Why can’t the cache of a piece of text be reused exactly after a different preceding context? ([Section 4.3.6](4.3_rope.md))

---

> 📝 **Found an error or have a suggestion?** Please open an [issue](https://github.com/yeasy/llm_internals/issues) or submit a [PR](https://github.com/yeasy/llm_internals/pulls).
