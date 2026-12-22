## Chapter Summary

**Bidirectional encoders trade generation ability and supervision density for bidirectional context. They are small and return a result in one forward pass, so today they are used mainly for retrieval, reranking, and high-volume classification.**

- **[Section 12.1](12.1_bert.md) (the BERT baseline):** BERT-Base has about 85.1M parameters in its 12-layer backbone, identical layer by layer to a GPT of the same size. The two differ only in the causal mask, vocabulary, and absolute position table. BERT gets about 77 supervised positions per 512 tokens in exchange for deep bidirectional representations. It cannot generate in a single step, has no KV cache, and is limited by a 512-row position table. Without contrastive fine-tuning, `[CLS]` does not serve as a sentence embedding.
- **[Section 12.2](12.2_roberta_albert.md) (three directions of improvement, plus DeBERTa):** RoBERTa used nearly 49 times as many training tokens, by actual sequence lengths, and showed that the baseline was undertrained. ALBERT’s embedding factorization and cross-layer sharing cut the parameter count to 1/9 without removing a single matrix multiplication from the forward pass (the xxlarge variant trains at only 0.3 times the throughput of BERT-large). ELECTRA extended the loss to 100% of positions, which was worth 1.9 points in the ablation. Together with DeBERTaV3’s disentangled attention, it is among the improvements still in use.
- **[Section 12.3](12.3_longformer_bigbird.md) (sparse encoders for long text):** At `n = 4096`, Longformer and BigBird compute 1/7.98 and 1/6.59 as many attention scores as a full matrix. They depend on specialized kernels and are less expressive at the same depth. Once FlashAttention removed the quadratic term from training memory, long-context encoders moved to local windows in most layers and full global attention in a few.
- **[Section 12.4](12.4_modern_retrieval.md) (modern encoders and vector retrieval):** ModernBERT adopts RoPE, Pre-LN, GeGLU, unpadding, and alternating attention across layers. XLM-R puts nearly 70% of its parameters into a multilingual vocabulary, and BGE-M3 builds on it for cross-lingual retrieval with three representations. Hard negatives supply the gradient in contrastive learning (at `τ = 0.05`, one hard negative raises the loss about a thousandfold). Compute costs divide the retrieval work between a bi-encoder that retrieves and a cross-encoder that reranks. Late chunking addresses references across passages, and ColPali addresses lost page layout. Outside retrieval, encoders serve as safety guardrails, semantic routers, and PII detectors.

ModernBERT has already brought RoPE, GeGLU, Pre-LN, and FlashAttention back to the encoder. The next chapter turns to decoder families, which took a different path in scale, attention, and MoE sparsity.

### Self-Assessment

Try answering these questions from memory. The links point to the relevant sections.

1. Which three components make up BERT-Base’s parameter count? What share do embeddings account for, and what do they do during a forward pass after fine-tuning? How much does the GPT-3 Small backbone differ in parameter count? ([Section 12.1.3](12.1_bert.md))
2. Why can’t BERT generate in a single step? What problems arise from the conditional independence of masked positions and the lack of a reusable KV cache, respectively? ([Section 12.1.7](12.1_bert.md))
3. How did RoBERTa’s training token count compare with BERT’s? Which counting methods yield the 16-fold and 49-fold estimates? ([Section 12.2.1](12.2_roberta_albert.md))
4. Given `V = 30000`, `E = 128`, and `H = 768`, calculate the embedding parameter count before and after factorization. ALBERT-base has only 12M parameters. Why does its forward pass require as much compute as BERT-base’s? ([Section 12.2.2](12.2_roberta_albert.md))
5. ELECTRA raises the share of positions that contribute to the loss from 15% to 100%. Why does performance fail to improve by a factor of `1 / 0.15 ≈ 6.7`? Which three contributions does Table 12-6 identify? ([Section 12.2.3](12.2_roberta_albert.md))
6. When BERT-Base reads 512 tokens, attention accounts for only a tenth of the compute. Why was the quadratic term still a limiting factor at the time? ([Section 12.3.1](12.3_longformer_bigbird.md))
7. At `n = 4096` and `w = 512`, how many scores does each head compute with a sliding window? What fraction of the full attention score count is that? Why can’t 12 layers of windowed attention alone connect the two ends of the sequence? How do global tokens bridge the gap? ([Section 12.3.2](12.3_longformer_bigbird.md))
8. Given a cosine similarity of 0.9 for the positive example, 0.1 for random negatives, and `τ = 0.05`, why do 1,023 random negatives produce almost no gradient? What is the loss after replacing one with a hard negative whose cosine similarity is 0.8? ([Section 12.4.3](12.4_modern_retrieval.md#sec-12-4-3))
9. For one query over 1 million passages, how many online forward passes do a cross-encoder and a bi-encoder each require? Which information loss in the retrieval pipeline does late chunking address, and which does ColPali address? ([Section 12.4.3](12.4_modern_retrieval.md#sec-12-4-3), [Section 12.4.4](12.4_modern_retrieval.md#sec-12-4-4))
10. BERT-Base and Llama 3 8B differ by a factor of 75 in the compute required to read the same 512 tokens. Does the gap come from architecture or scale? Why are encoders still used for retrieval and safety guardrails? ([Section 12.4.5](12.4_modern_retrieval.md#sec-12-4-5), [Section 12.4.6](12.4_modern_retrieval.md#sec-12-4-6))

---

> 📝 **Found an error or have a suggestion?** Please open an [issue](https://github.com/yeasy/llm_internals/issues) or submit a [PR](https://github.com/yeasy/llm_internals/pulls).
