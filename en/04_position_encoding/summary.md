## Chapter Summary

Position can enter the model through an addition to the embeddings, a rotation of each layer’s queries and keys, or a bias on attention scores. The key test is how well each method performs beyond the training length.

**Training coverage determines the limits of extrapolation.** This principle runs through the chapter. With sinusoidal encoding and $$d_{\text{model}} = 512$$, 133 frequency pairs never complete a full rotation within a training length of 512. Experiments showed an extrapolation margin of only a few dozen tokens. Learned position tables raise an error beyond $$L_{\mathrm{max}}$$, and their later rows get too little training when the length distribution favors short sequences. With RoPE, $$d_h = 128$$, a base of 10,000, and a training length of 4,096, 18 frequency pairs never complete a full rotation. Direct extrapolation can drive perplexity above $$10^3$$.

**A linear shift transformation does not make attention translation invariant.** Shifting a sinusoidal encoding amounts to a blockwise rotation that depends only on the size of the shift. The dot product of two encodings depends only on distance. But once the encodings are added to the embeddings, the score expands into four terms. Three contain position information, and the position–position term has $$W_Q^T W_K$$ between the two position vectors. Shifting the entire sequence changes all three terms.

**The cost of a learned position table lies in its structure more than its parameter count.** The position table accounts for just 0.63% of the parameters in GPT-2 Small and 0.014% in GPT-3 175B. The cost is that the weight shape fixes the maximum length, and the model has no prior relating one row to another.

**RoPE builds relative position into the inner product.** The query and key each undergo a rotation that depends only on absolute position. The two rotations cancel their common component in the inner product, making the score a function of relative distance. RoPE occupies no residual stream channels and adds no parameters. Values remain unrotated because rotating them would introduce absolute phase into the output. Scores oscillate with distance. They decrease with distance only when the content matches and the phases align across subspaces.

**Extending the context means choosing which frequencies to interpolate.** Position interpolation divides all frequencies by $$s$$, sacrificing high-frequency resolution as well. Performance degrades beyond about $$s = 8$$. Increasing the base (NTK-aware scaling), NTK-by-parts, and YaRN interpolate only the low frequencies and preserve the high frequencies. All require continued training, ranging from a few hundred steps to more than ten thousand.

**Linear biases act as a set of soft windows.** ALiBi’s 8 heads act as 8 soft windows ranging in width from 9 to about 1,200 tokens. Window widths are independent of sequence length, so perplexity stays under control. But the multipliers for distant keys fall below $$10^{-4}$$, making long-range retrieval infeasible. Maintaining stable perplexity as sequences grow longer and retrieving information from a long context are distinct capabilities.

**Current practice.** New large language models use RoPE. There are two ways to extend the context. One is to use a large base from the start of training (500,000 in Llama 3), then continue training on long sequences in stages. The other is to pretrain on short contexts, then apply frequency-dependent scaling such as YaRN and continue training for roughly a thousand steps (DeepSeek-V3). Position interpolation serves only as a baseline. Scaling at inference time alone is a fallback. Fixed-length models can still use learned or sinusoidal tables. A recent trend is to mix schemes across layers. Local layers encode position or use a small base, while global layers omit position information or use a large base.

This concludes Part I, “Foundations.” The success of every scheme in this chapter depends on the lengths the model saw during training. The next chapter examines the training objective itself and how much data training requires.

### Self-Assessment

Answer the questions from memory, then use the references in parentheses to review the relevant sections.

1. Use the angle addition formulas to explain the relationship between $$\text{PE}(pos + k)$$ and $$\text{PE}(pos)$$. Then use Table 4-1 to verify the first entry of $$\text{PE}(2)$$ for $$k = 1$$. ([Section 4.1.4](4.1_sinusoidal.md))
2. The dot product of two sinusoidal position encodings depends only on distance. Why does the actual attention score still change when the entire sequence shifts? ([Section 4.1.5](4.1_sinusoidal.md))
3. Given $$L_{\mathrm{max}} = 1024$$ and $$d_{\text{model}} = 768$$, how many parameters does the position table have? What happens when the input exceeds 1,024 tokens? When do the later rows get too little training? ([Sections 4.2.2–4.2.4](4.2_learnable.md))
4. Given $$\theta = \pi/6$$, $$q = (1, 0)$$, and $$k = (1, 1)$$, calculate the dot product after rotation for the position pair $$(3, 1)$$. Explain why $$(23, 21)$$ gives the same result. ([Section 4.3.1](4.3_rope.md))
5. RoPE scores depend on position only through $$n - m$$. Why does direct extrapolation still fail? With $$d_h = 128$$, $$b = 10{,}000$$, and a training length of 4,096, how many frequency pairs never complete a full rotation during training? ([Section 4.3.4](4.3_rope.md))
6. With a scaling factor of $$s = 8$$, what divisors do position interpolation and NTK-aware scaling each apply to the highest- and lowest-frequency pairs? What are the two current approaches to extending context length? ([Section 4.3.5](4.3_rope.md))
7. For an ALiBi head with slope $$1/2$$, at what distance does the Softmax multiplier fall to 1%? Why does stable perplexity as sequence length increases fail to guarantee long-range retrieval? ([Section 4.4.1](4.4_alibi_others.md))
8. RoPE caches rotated keys. Why can the model evict old tokens from the beginning of the sequence without rotating those keys again? What prevents it from reusing a prefix in a different context? ([Section 4.3.6](4.3_rope.md))

---

> 📝 **Found an error or have a suggestion?** Please open an [issue](https://github.com/yeasy/llm_internals/issues) or submit a [PR](https://github.com/yeasy/llm_internals/pulls).
