## Chapter Summary

**Pretraining uses the best available corpus to approximate the true distribution of text within a compute budget.**

**5.1 Autoregressive models and multi-token prediction.** The chain rule is an identity. The negative log-likelihood per token equals the entropy of the data plus a KL divergence, and also gives the code length for lossless compression. At random initialization, loss is about $$\ln n_{\text{vocab}}$$; a well-trained model reaches about 2 nats per token. A causal mask lets one forward pass over $$T$$ tokens yield $$T-1$$ training signals. The costs are one-sided context and exposure bias. Multi-token prediction (MTP) keeps the causal mask and supervises several future tokens at each position. It can also act as a draft head for speculative decoding. It pays for this with extra vocabulary projections and forward computation.

**5.2 Masked language models.** Without a causal mask, stacked layers leak the answer indirectly. MLM instead corrupts about 15% of the input positions and gains deep bidirectional representations. It gives up supervision density (77 positions versus 511) and incremental autoregressive generation. Later encoders use dynamic masking and drop NSP. Some raise the masking rate to 30%, and others switch to replaced token detection.

**5.3 Encoder-decoders and the split between paradigms.** Encoders, decoders, and prefix language models differ only in the shape of the visibility matrix. With $$L$$ layers in each stack and cross-attention included, an encoder-decoder has about $$2.33P$$ nonembedding parameters but needs only about one-sixth more compute than a single stack. Decoder-only models prevailed in general-purpose generation mainly because the pretraining objective matches direct prompting and a single-stack KV cache can grow turn by turn. Supervision density is only supporting evidence.

**5.4 Scaling laws and inference-aware allocation.** Loss falls smoothly with scale as a power law with small exponents. At fixed training compute $$C = 6ND$$, the optimum is flat, at about 20 tokens per parameter. Counting inference shifts the optimum toward smaller models trained longer, and real decisions must also weight the two kinds of FLOPs by hardware utilization and quantization. For MoE models, training compute depends on $$N_{\text{active}}$$, and the ratio should be reported for both active and total parameters. Up to 4 passes over the whole corpus cost almost nothing; beyond 16, returns fall off sharply.

**5.5 Data pipeline, mid-training, and synthetic data.** Web pages become useful tokens only after text extraction, language identification, heuristic filtering, near-deduplication, and model-based scoring. Scoring has the greatest impact, while overly aggressive deduplication erases the quality signal in republished content. Mid-training and annealing often follow the main phase: extending the context in stages, raising the share of math and code data, and averaging the weights of several annealing runs. Rephrased web pages, synthetic textbooks, and code checked by execution fill gaps in scarce domains. Keeping real data and adding synthetic data to it, rather than replacing it, avoids model collapse.

Section 5.1 defined the negative log-likelihood to minimize. [Chapter 6](../06_training_techniques/README.md) covers the update rules that reduce it.

### Self-Test

Answer the questions from memory, then use the references in parentheses to review the relevant sections.

1. Why can a single forward pass over a sequence of length $$T$$ produce $$T-1$$ supervision signals? What does multi-token prediction gain in training and in inference, and at what cost? ([Sections 5.1.2 and 5.1.8](5.1_autoregressive.md))
2. A model assigns probabilities of 0.5, 0.25, and 0.125 to three correct tokens. What is the average loss in nats across these three positions? With a vocabulary of 50,257 tokens, roughly what loss should you expect at the first training step? ([Section 5.1.3](5.1_autoregressive.md))
3. Why is it not a flaw that the loss cannot reach zero? How does minimizing loss relate to approximating the true distribution? ([Section 5.1.4](5.1_autoregressive.md))
4. Suppose position $$t$$ cannot read its own input and must predict $$x_t$$ using only the left and right context. Why can the answer still leak through a stack of layers? ([Section 5.2.1](5.2_masked_lm.md))
5. For a sequence of length 256 with 15% of positions selected, roughly how many positions receive `[MASK]`, receive a random token, or remain unchanged? By what factor does the number of supervised positions differ from that in autoregressive training? Why does that factor differ from the gap in learning efficiency? ([Sections 5.2.3 and 5.2.5](5.2_masked_lm.md))
6. With an input length of 1,024, a corruption rate of 15%, and a mean span length of 3, how long are the encoder input and the decoder target? With $$L$$ layers in each stack, why does an encoder-decoder have about $$2.33P$$ nonembedding parameters rather than $$2P$$, and why is its compute still close to that of an $$L$$-layer single stack? ([Sections 5.3.3 and 5.3.6](5.3_encoder_decoder.md))
7. At fixed compute, how much do the predicted losses differ for token-to-parameter ratios of 20 and 93? When adding inference costs to a scaling law, why can’t training and inference FLOPs simply be added one for one? ([Sections 5.4.4 and 5.4.5](5.4_data_scaling.md))
8. For two documents with similarity 0.8, how do you calculate the probability that they become a candidate duplicate pair with 14 bands of 8 rows each? Under what conditions does synthetic data cause model collapse? ([Sections 5.5.5 and 5.5.8](5.5_data_pipeline.md))

---

> 📝 **Found an error or have a suggestion?** Please open an [Issue](https://github.com/yeasy/llm_internals/issues) or submit a [PR](https://github.com/yeasy/llm_internals/pulls).
