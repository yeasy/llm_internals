## A.8 Common Interview Questions and Where to Find the Answers

Interviews for language model roles tend to cover a narrow range of topics. Almost every interview touches on several of them: attention, positional encoding, layer components, training, alignment, decoding, and inference optimization. This appendix maps common questions to sections of the book, outlines the key points to cover, and lists widely repeated misconceptions separately.

The key points are only an outline. The challenge lies in the follow-up questions. Why was it designed this way? What are the orders of magnitude involved? When does it fail? See the derivations and worked examples in the corresponding sections for answers.

### A.8.1 Attention

| Question | Key points | Section |
| -------- | -------------------- | --- |
| What are Q, K, and V? | Three projections of the same input produce Q, K, and V. Q represents what the current position is looking for, and K represents the features available for matching at each position. Their dot product gives the score. V holds the content retrieved according to those scores. | [2.1](../02_attention/2.1_qkv_intuition.md) |
| Why divide by $$\sqrt{d_k}$$? | If the components are independent and have unit variance, the dot product has variance $$d_k$$. Scaling brings it back to 1, preventing softmax saturation and near-zero gradients. | [2.2](../02_attention/2.2_scaled_dot_product.md) |
| Why use multiple heads? | A single head produces just one weighted average, blending information from multiple positions so that the contributions cannot be separated. Multiple heads produce multiple distributions. | [2.3](../02_attention/2.3_multi_head.md) |
| How does multi-head attention differ from a single head of the same total width? | The projection parameter count and computational cost are the same. The difference is the number of softmax distributions. Many heads can be pruned with little effect on performance. | [2.3](../02_attention/2.3_multi_head.md) |
| How do self-attention, cross-attention, and causal masking work? | Self-attention and cross-attention differ in whether Q and K/V come from the same sequence. A causal mask sets scores for future positions to negative infinity. | [2.4](../02_attention/2.4_self_cross_causal.md) |
| What is the computational complexity of attention? | Scoring costs $$O(n^2 d)$$. Projections and the FFN cost $$O(n d^2)$$ and account for most of the computation at shorter sequence lengths. | [2.5](../02_attention/2.5_complexity_limits.md) |
| What inherent limitations does attention have? | Beyond quadratic cost, there are four. Attention has no inherent notion of order, the requirement that each row sum to 1 creates attention sinks, attention becomes diluted as sequences grow longer, and stacking attention alone leads to rank collapse. | [2.5](../02_attention/2.5_complexity_limits.md) |

Table A-2: Common interview questions about attention.

### A.8.2 Positional Encoding

| Question | Key points | Section |
| -------- | -------------------- | --- |
| Why do we need positional encoding? | Self-attention is equivariant to permutations of the input. Without positional information, it cannot distinguish word orders. | [3.3](../03_components/3.3_position_encoding.md) |
| How is sinusoidal positional encoding designed? | It uses sines and cosines at multiple frequencies. The encoding can be computed for any position, but that does not guarantee good extrapolation. | [4.1](../04_position_encoding/4.1_sinusoidal.md) |
| What limits learned positional encodings? | Each position has its own vector. Positions beyond the training length have no defined encoding. | [4.2](../04_position_encoding/4.2_learnable.md) |
| How does RoPE work, and what are its advantages? | RoPE rotates Q and K according to position, so their dot product depends on position only through relative distance. It adds no parameters and works with KV caching. | [4.3](../04_position_encoding/4.3_rope.md) |
| Can RoPE extrapolate? | RoPE also fails beyond the training length. Interpolation methods such as PI, NTK, and YaRN extend its usable context length. | [4.3](../04_position_encoding/4.3_rope.md) |
| What is ALiBi? | It leaves the representations unchanged and adds a bias proportional to distance to the attention scores. | [4.4](../04_position_encoding/4.4_alibi_others.md) |

Table A-3: Common interview questions about positional encoding.

### A.8.3 Layer Components and Parameter Counts

| Question | Key points | Section |
| -------- | -------------------- | --- |
| How does BPE build a vocabulary? | Starting with bytes or characters, it repeatedly merges the most frequent adjacent pair. During encoding, it segments the input by applying merges in the order listed in the merge table. | [3.1](../03_components/3.1_tokenization.md) |
| How is the FFN structured, and what does it do? | It first expands the dimensionality, then reduces it. At each position, it mixes channels and applies a nonlinearity. Most modern models use SwiGLU with three matrices. | [3.4](../03_components/3.4_feedforward.md) |
| Why is the intermediate width of SwiGLU about 8/3 times the model width? | Its three matrices must match the parameter count of the two-matrix version with a 4× expansion. Actual models commonly use expansion factors of 2.6 to 5.3, with a few reaching 8. | [3.4](../03_components/3.4_feedforward.md) |
| What do residual connections do? | They provide an additional identity path for backpropagation, so gradients need not pass through a chain of multiplications across every layer. | [3.5](../03_components/3.5_residual.md) |
| Why use LayerNorm instead of BatchNorm? | Small batches yield unstable statistics, padding skews the statistics, and training and inference use different statistics. | [3.6](../03_components/3.6_layer_norm.md) |
| How do Pre-LN and Post-LN differ? | In Post-LN, the identity path passes through LN, which rescales gradients at every layer and makes warmup necessary. Pre-LN preserves a purely additive path and is more stable, at the cost of diluting the contributions of deeper layers. | [3.6](../03_components/3.6_layer_norm.md) |
| What does RMSNorm omit? | It skips mean subtraction and the bias $$\beta$$, scaling only by the root mean square. | [3.6](../03_components/3.6_layer_norm.md) |
| How do you estimate the parameter count of a single layer? | Attention contributes $$4d^2$$ parameters, and an FFN with a 4× expansion contributes $$8d^2$$, for a total of about $$12d^2$$. GQA and SwiGLU change the relative shares of the two terms. | [3.7](../03_components/3.7_full_architecture.md) |
| What steps does generation involve? | Tokenization, embedding, six steps in each of L layers, final normalization, the LM head, and sampling. Prefill runs once, and decoding proceeds one token at a time. | [3.8](../03_components/3.8_gpt_inference_flow.md) |

Table A-4: Common interview questions about layer components.

### A.8.4 Pretraining and Training Techniques

| Question | Key points | Section |
| -------- | -------------------- | --- |
| How do causal and masked LMs differ? | A causal LM uses a causal attention mask to predict the next token. A masked LM replaces input tokens and uses bidirectional attention. | [5.1](../05_pretraining/5.1_autoregressive.md), [5.2](../05_pretraining/5.2_masked_lm.md) |
| What masking rate does BERT use? | It selects 15% of positions. Of those, it replaces 80% with `[MASK]`, replaces 10% with a random word, and leaves 10% unchanged. | [5.2](../05_pretraining/5.2_masked_lm.md) |
| What do scaling laws tell us? | Loss decreases according to power laws as parameter count, data volume, and compute increase. Chinchilla found that parameter count and training data should grow in proportion, at about 20 tokens per parameter. | [5.4](../05_pretraining/5.4_data_scaling.md) |
| How does AdamW differ from Adam? | AdamW decouples weight decay from the gradient and applies it directly to the parameters. | [6.1](../06_training_techniques/6.1_loss_optimizer.md) |
| Why is warmup necessary? | Post-LN gradients tend to be large early in training. Adam's second-moment estimates are inaccurate during the first few steps. | [6.2](../06_training_techniques/6.2_lr_schedule.md) |

Table A-5: Common interview questions about pretraining and training techniques.

### A.8.5 Distributed Training and Mixed Precision

| Question | Key points | Section |
| -------- | -------------------- | --- |
| How much GPU memory does each parameter require during training? | Mixed-precision training with Adam requires about 16 bytes per parameter, with 2 for the parameter, 2 for the gradient, and 12 for optimizer states. Activations require additional memory. | [7.2](../07_distributed_training/7.2_zero.md) |
| What are the three stages of ZeRO? | The stages progressively shard optimizer states, gradients, and parameters. The first two stages have the same communication volume as DDP. The third requires about 1.5× as much. | [7.2](../07_distributed_training/7.2_zero.md) |
| How does tensor parallelism partition matrices? | It splits the first matrix by columns and the second by rows. Each sublayer requires only one all-reduce. | [7.3](../07_distributed_training/7.3_model_tensor_parallel.md) |
| What causes bubbles in pipeline parallelism? | Stages sit idle while waiting for one another. Increasing the number of microbatches reduces the fraction of time spent idle. | [7.4](../07_distributed_training/7.4_pipeline_hybrid.md) |
| What is activation recomputation? | It saves fewer activations during the forward pass and recomputes them during the backward pass, trading time for GPU memory. | [7.5](../07_distributed_training/7.5_activation_checkpointing.md) |
| How do BF16 and FP16 differ? | Both use 16 bits. BF16 has as many exponent bits as FP32, giving it a wide dynamic range that usually eliminates the need for loss scaling. | [7.6](../07_distributed_training/7.6_mixed_precision.md) |

Table A-6: Common interview questions about distributed training and mixed precision.

### A.8.6 Alignment and Fine-Tuning

| Question | Key points | Section |
| -------- | -------------------- | --- |
| What does a model learn from SFT? | It mainly learns how to format responses and what role to assume. Its knowledge comes from pretraining. SFT uses the same loss as pretraining, usually computed only over the response. | [8.1](../08_alignment/8.1_sft.md) |
| What are the three steps of RLHF? | Perform SFT, train a reward model on pairwise comparisons, and optimize the policy using PPO with a KL penalty. | [8.2](../08_alignment/8.2_rlhf.md) |
| How does the KL penalty differ from PPO clipping? | The KL penalty limits how far the policy strays from the SFT reference model. Clipping limits how far each update moves the policy from the old policy used for sampling. | [8.2](../08_alignment/8.2_rlhf.md) |
| What does GRPO change? | It samples a group of responses to the same question and uses rewards standardized within the group as advantages, eliminating the value network. | [8.2](../08_alignment/8.2_rlhf.md) |
| How does DPO work, and what is the trade-off? | It uses the closed-form solution to the KL-constrained objective to train the policy directly on preference pairs. It eliminates the reward model and online sampling but can learn only offline. | [8.3](../08_alignment/8.3_dpo.md) |
| How does LoRA work? | It freezes the original weights and adds a low-rank update $$AB$$ through a parallel branch. $$B$$ is initialized to zero. The update can be merged into the weights after training, eliminating inference overhead. | [8.4](../08_alignment/8.4_peft.md) |
| What problems can fine-tuning cause? | Catastrophic forgetting, the alignment tax, learning style alone, and self-induced data contamination. Training loss does not reveal these problems. | [8.5](../08_alignment/8.5_practice.md) |

Table A-7: Common interview questions about alignment and fine-tuning.

### A.8.7 Decoding

| Question | Key points | Section |
| -------- | -------------------- | --- |
| How does beam search differ from greedy decoding? | Beam search retains multiple candidates. It works well for translation and summarization but tends to produce bland, repetitive text in open-ended generation. | [9.2](../09_decoding/9.2_greedy_beam.md) |
| How do temperature, top-k, and top-p work? | Temperature rescales logits. Top-k retains a fixed number of tokens. Top-p retains the shortest prefix of tokens ranked by decreasing probability whose cumulative probability reaches p. | [9.3](../09_decoding/9.3_sampling.md) |
| How does constrained decoding guarantee the output format? | At each step, it sets the logits of tokens that violate the grammar to negative infinity. | [9.4](../09_decoding/9.4_constrained.md) |

Table A-8: Common interview questions about decoding.

### A.8.8 Inference Optimization and Serving

| Question | Key points | Section |
| -------- | -------------------- | --- |
| What are the bottlenecks in prefill and decoding? | Prefill is compute-bound. Decoding is memory-bound because each step processes only one token but must read all the weights. | [10.1](../10_inference_optimization/10.1_bottleneck.md) |
| Why does KV caching work? | With a causal mask, new tokens do not change K and V at earlier positions. They can be computed once and reused. | [10.2](../10_inference_optimization/10.2_kv_cache.md) |
| How large is the KV cache? | It stores $$2 L n_{kv} d_h$$ values per token. Llama 2 70B requires 320 KiB per token in FP16. | [10.2](../10_inference_optimization/10.2_kv_cache.md) |
| How do MQA, GQA, and MLA work? | In MQA and GQA, multiple query heads share K/V heads, so cache size decreases in proportion to $$n_{kv}$$. MLA caches low-dimensional latent vectors instead. | [10.2](../10_inference_optimization/10.2_kv_cache.md) |
| What makes FlashAttention faster? | Tiling and online softmax avoid writing the $$[T, T]$$ matrix back to GPU memory. The result is exact. Memory traffic decreases, while computation increases slightly. | [10.3](../10_inference_optimization/10.3_flash_attention.md) |
| What makes quantization difficult? | Activations contain outliers. Common methods include SmoothQuant, GPTQ, and AWQ. | [10.4](../10_inference_optimization/10.4_quantization.md) |
| Why does speculative decoding preserve the output distribution? | Each draft token is accepted with probability $$\min(1, p/q)$$. On rejection, a replacement is sampled from the residual distribution. The output distribution exactly matches the target model's. | [10.6](../10_inference_optimization/10.6_speculative_decoding.md) |
| How do continuous batching and PagedAttention work? | Scheduling occurs at each iteration, allowing requests to enter or leave the batch at any time. Fixed-size blocks of KV cache eliminate fragmentation. | [11.2](../11_serving/11.2_continuous_batching.md) |
| Why deploy prefill and decoding separately? | They have different bottlenecks. Batching them together increases both time to first token and inter-token latency. | [11.9](../11_serving/11.9_disaggregated_serving.md) |

Table A-9: Common interview questions about inference optimization and serving.

### A.8.9 Architectural Advances

| Question | Key points | Section |
| -------- | -------------------- | --- |
| How does MoE work, and what are its challenges? | A router selects the top-k experts for each token, activating only a small fraction of all parameters. The challenges are balancing the load and keeping all experts resident in GPU memory. | [14.2](../14_future_trends/14.2_moe.md) |
| How do linear attention and Mamba work? | They replace the KV cache with a fixed-size recurrent state and use input-dependent decay to control forgetting. They are less effective than full attention at exact retrieval. | [14.1](../14_future_trends/14.1_efficient_attention.md), [14.3](../14_future_trends/14.3_ssm_hybrid.md) |
| What are the main costs of long contexts? | There are three: the quadratic term in computation, GPU memory for the KV cache, and communication when the workload is split across multiple GPUs. | [14.7](../14_future_trends/14.7_long_context.md) |

Table A-10: Common interview questions about architectural advances.

### A.8.10 Widely Repeated Misconceptions

The following claims often appear in interview write-ups. Repeating them verbatim can leave you struggling to answer follow-up questions.

**“RoPE performs better on long texts.”** RoPE also fails beyond the training length. Section 4.3.4 examines why. RoPE supports long contexts through positional interpolation applied after training. ALiBi's perplexity does not spike beyond the training length, but as Section 4.4 explains, ALiBi behaves more like a set of fixed-width soft windows. Stable perplexity does not mean the model can use distant information.

**“The FFN is a two-layer MLP, usually with GELU as its activation function.”** That was the configuration used by BERT and GPT-3. Since 2023, most mainstream open-source models have used SwiGLU with three matrices. See Table 3-9 in Section 3.4.5.

**“The FFN accounts for about two-thirds of the parameters.”** This holds only for GPT-3-style configurations. Llama 3 8B uses GQA to reduce the attention parameter count and widens the FFN, which accounts for 80% of the parameters in each layer.

**“$$d_{\text{model}}$$ must equal the number of heads times the width of each head.”** This is simply the convention most models follow. In Table 2.1 of the [GPT-3 paper](https://arxiv.org/abs/2005.14165), the 13B model's width of 5,140 does not equal 40 × 128.

**“We divide by $$\sqrt{d_k}$$ to prevent vanishing gradients.”** That describes the effect. Explain the cause first. The variance of the dot product grows linearly with $$d_k$$, and scaling brings it back to 1.

**“The complexity of attention is $$O(n^2 d)$$.”** That covers only scoring. The full layer also includes projections and an FFN that cost $$O(n d^2)$$. According to the ratio derived in Section 2.5, with a causal mask, the quadratic term overtakes the linear term only when the sequence length exceeds roughly $$12d$$.

**“Multi-head attention lets each head learn a different subspace.”** That is the intuition. The mechanism is the use of multiple softmax distributions. Empirical studies show that many heads are redundant.

**“BatchNorm is unsuitable for NLP because sentences vary in length.”** That is only part of the explanation. Unstable statistics in small batches and the mismatch between training and inference statistics matter just as much.

**“Masked LMs and causal LMs use different masks.”** The word “mask” refers to two distinct operations. A masked LM replaces input tokens. A causal LM applies a lower-triangular mask to the attention matrix.

**“InstructGPT introduced RLHF.”** The InstructGPT paper states that its method follows the work of Ziegler et al. (2019) and Stiennon et al. (2020). The latter already used the full three-step procedure of SFT, reward modeling, and PPO.

**“GRPO is simply reinforcement learning with verifiable rewards.”** GRPO is an algorithm that eliminates the value network. The source of the rewards is a separate question. The DeepSeekMath paper that introduced GRPO used a reward model.

**“FlashAttention reduces computation.”** It actually performs about 13% more floating-point operations because of recomputation during the backward pass. Its speedup comes from a substantial reduction in reads from and writes to GPU memory. See Table 10-7 in Section 10.3.
