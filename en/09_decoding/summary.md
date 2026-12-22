## Chapter Summary

**Generation is sequential, and token choices are final.** Each forward pass yields a single conditional distribution. The selected token immediately becomes part of the context for subsequent predictions. The KV cache reduces computation to one row per step, but each step still reads the weights once. The order of operations from logits to tokens determines how API parameters interact. Sorting, handling per-request parameters, and applying masks on the CPU account for most of the overhead. Arithmetic contributes little. Production failures often arise outside the loop itself, from missing stop tokens, padding on the wrong side in static batches, or partial characters in streamed output.

**The most probable output is not necessarily the best.** Greedy decoding and beam search approximate the search for the most probable sequence. Yet in one translation experiment, exact search found that the highest-scoring output was the empty string for more than half the sentences. Beam search works precisely because its search is incomplete. That is why beam width has an optimal value and why length normalization is necessary. Beam search suits only tasks where the input largely determines the output. Use sampling for dialogue and long-form writing.

**The head of the distribution is reliable. The tail is not.** Maximum likelihood training encourages the model to assign some probability mass to every token. Smoothing inflates probability estimates in the tail. Temperature adjusts entropy without changing the argmax. Truncation removes the tail. Methods differ only in whether they use rank, cumulative probability mass, or probability relative to the peak. Their failure modes follow directly from these criteria. In a flat distribution, Top-p admits many tail tokens. With a sharp peak, Min-p reduces to greedy decoding. Processing order affects the result, and engines use different defaults.

**Constrained decoding guarantees syntactic validity, and only that.** The main challenge is the mismatch between characters and tokens. A precomputed index mapping states to valid tokens resolves it. The trade-off is that stepwise masking overweights branches that are easy to enter but unlikely to yield a valid completion. It guarantees neither completion nor semantic correctness.

**Test-time scaling spends more compute on the same model.** Sampling a correct answer is easier than identifying it. The verifier sets the upper bound on gains. Voting works only when the correct answer is the mode. Drawing multiple samples in parallel consumes throughput without adding latency. Extending reasoning time adds latency. Tasks with no reliable way to check correctness see limited gains.

**Diffusion decoding uses otherwise idle compute capacity.** It decouples the number of forward passes from output length at the cost of sampling positions independently within each step. It requires well over 10 times as much computation as autoregression. It is faster only for a single memory-bound request, and the advantage fades as concurrency rises.

**Practical defaults today.** Start with the sampling settings recommended in the model card. Reasoning models typically advise explicitly against greedy decoding in thinking mode. If no recommendations are available, use a temperature no higher than 1 with Top-p between 0.9 and 0.95. Pair higher temperatures with Min-p. Leave repetition penalties off by default and apply a small penalty only after confirming a loop. `temperature = 0` does not guarantee reproducibility. For bitwise reproducibility, fix the batch composition or use deterministic mode. When the output must be parseable, specify the format in the prompt, apply constrained decoding, and check the finish reason. Give reasoning models a generous output limit and use the thinking budget to control latency. Consider multiple samples and search when a reliable verifier is available.

### Self-Check

After reading this chapter, you should be able to answer the following questions without referring to the text. If you get stuck, review the sections in parentheses.

1. A prompt contains 1,000 tokens, and generation selects 500 tokens, ending with EOS. With a KV cache, how many forward passes are required? How many rows does the cache contain at the end, and why isn’t the count 1,500? ([9.1.1](9.1_autoregressive_decode.md))
2. Why can greedy decoding skip temperature scaling and truncation but not penalties? ([9.1.2](9.1_autoregressive_decode.md))
3. Two candidates have cumulative log probabilities of −1.116 (5 tokens) and −1.625 (10 tokens). Which wins without normalization? Which wins after averaging per token? Why does increasing Hugging Face’s `length_penalty` produce longer outputs? ([9.2.3](9.2_greedy_beam.md))
4. At one step, a single token at the head of the distribution has probability 0.3. The remaining 0.7 is spread evenly across 10,000 tail tokens. How many tokens do `top_p = 0.9` and `min_p = 0.1` each retain? What is wrong with each result? ([9.3.3, 9.3.4](9.3_sampling.md))
5. With the same $$\tau = 2$$ and `top_p = 0.9`, why does applying temperature scaling first produce a different distribution from applying truncation first? ([9.3.7](9.3_sampling.md))
6. At the first step, A and B each have probability 0.5. After A, only 10% of continuations are grammatical. After B, all are valid. What fraction of outputs start with A under stepwise masking? What fraction start with A under the conditional distribution? When are the two fractions close? ([9.4.5](9.4_constrained.md))
7. Suppose each sample has a 0.4 probability of being correct. With only two possible answers, one right and one wrong, more votes make the wrong outcome increasingly certain. With four possible answers (0.4, 0.3, 0.2, 0.1), voting still works. What accounts for the difference? ([9.5.1](9.5_test_time_scaling.md))
8. Diffusion decoding requires 13 to 17 times as much computation as autoregression to generate 256 tokens. Why can it still be faster for a single request? Why does this advantage disappear as concurrency rises? ([9.6.2, 9.6.3](9.6_diffusion_lm.md))

---

> 📝 **Found an error or have a suggestion?** Please open an [issue](https://github.com/yeasy/llm_internals/issues) or submit a [PR](https://github.com/yeasy/llm_internals/pulls).
