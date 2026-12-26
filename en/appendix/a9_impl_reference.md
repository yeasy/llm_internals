## A.9 Framework Implementation and Configuration Reference

Chapters 2 through 14 focus on mechanisms and design tradeoffs. Source code class names, configuration keys, launch arguments, defaults, and version-specific details change faster, so this appendix collects them in chapter order. Entries with a version number apply to that version. Unversioned entries describe the behavior of each framework's main branch at the time of writing. Check the official documentation and release notes before upgrading a framework.

<a id="impl-core-components"></a>

### Section 2.1.5: Attention Projection Names in Common Implementations

| Implementation | Module names | Weight shapes | Bias |
| --- | --- | --- | --- |
| Hugging Face Llama | `q_proj`, `k_proj`, `v_proj`, `o_proj` (`nn.Linear`) | `q_proj` is `[n_h × d_h, d_model]`. `k_proj` and `v_proj` are `[n_kv × d_h, d_model]` | Controlled by `config.attention_bias`, which is `False` for the Llama family |
| Hugging Face GPT-2 | `c_attn`, `c_proj` (`Conv1D`) | `c_attn` fuses Q/K/V into one `[768, 3 × 768]` matrix. The forward pass splits the result into three parts with `split` | Yes |

Attention weights in two common implementations. `nn.Linear` stores weights in output-by-input order, the transpose of the `[input, output]` layout used for $$XW$$ in the main text. GPT-2's `Conv1D` stores weights as `[input, output]` and fuses the three projections into one matrix. One matrix multiplication computes Q, K, and V. With GQA, the output widths of `k_proj` and `v_proj` depend on `n_kv` rather than `n_h`.

To determine the width of each head, Hugging Face first reads `head_dim` from the configuration. If it is absent, the implementation falls back to `hidden_size // num_attention_heads`. Qwen3-4B sets `hidden_size` to 2560, `num_attention_heads` to 32, and `head_dim` to 128. Since `32 × 128 = 4096` differs from 2560, `o_proj` projects the result back to 2560.

<a id="impl-sdpa"></a>

### Section 2.2.5: Mapping PyTorch `scaled_dot_product_attention` to the Four Steps in the Main Text

The signature is `scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False)`.

| Step in the main text | API counterpart | Key points |
| --- | --- | --- |
| Input Q, K, V | `query` has shape `[..., Hq, L, E]`, `key` has shape `[..., H, S, E]`, and `value` has shape `[..., H, S, Ev]` | A common layout is `[B, n_h, T, d_h]`. `L` is the number of queries and `S` the number of key-value pairs. They need not match. This `S` follows PyTorch's notation and is unrelated to the score matrix $$S$$ in the main text. `E` is $$d_k$$, and `Ev` is $$d_v$$ |
| Scale factor $$1/\sqrt{d_k}$$ | `scale` | Defaults to $$1/\sqrt{E}$$, where $$E$$ is the last dimension of `query`. A custom value supports scaling schemes such as μP |
| Add a mask before softmax | `attn_mask` or `is_causal=True` | In a Boolean mask, `True` means the position participates in attention, the opposite of the `masked_fill` convention. Floating-point masks are added directly to the scores. Neither mask type can be combined with `is_causal` |
| Dropout after softmax | `dropout_p` | Applies to attention weights after softmax and before multiplication by $$V$$ |
| Fewer K/V heads than Q heads | `enable_gqa=True` | See Section 2.3.7 in the main text |

The function selects among several backends, including fused implementations that avoid writing the `[L, S]` score matrix back to GPU memory and a straightforward mathematical implementation. The latter keeps intermediate results in FP32 for half-precision inputs. Hugging Face's eager Llama attention implementation writes softmax as `softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)`. It computes in FP32 and then converts back to the original precision.

### Section 2.4.3: Mask Conversion in Hugging Face

Hugging Face's masking utilities convert a Boolean mask to a floating-point mask with `0.0` at visible positions and `torch.finfo(dtype).min` at masked positions. They then add it to the scores. Using a very small finite value in place of $$-\infty$$ prevents half-precision `inf` values from turning into `NaN` in subsequent operations.

### Section 2.4.7: Kernel Interface for Variable-Length Packing

FlashAttention's variable-length interface, `flash_attn_varlen_func`, represents boundaries with `cu_seqlens`, the prefix sums of sequence lengths. The kernel processes each segment separately, so it never computes scores across segments. It needs no explicit `[n, n]` block-diagonal mask and skips masked blocks. Resetting `position_ids` changes only the positional encoding. It cannot enforce visibility boundaries.

### Section 3.1.5: Inspecting a Real Tokenizer

Four entries in Hugging Face's `tokenizer.json` are worth inspecting:

- `model.vocab` maps tokens to IDs.
- `model.merges` is the ordered merge table that supplies the ranks in Section 3.1.3.
- `pre_tokenizer` contains the pretokenization regular expression from Section 3.1.4.
- `added_tokens` lists special tokens and their IDs.

tiktoken organizes tokenizers by encoding name. Common encodings include `gpt2`, `cl100k_base`, and `o200k_base`, with `n_vocab` values of 50,257, 100,277, and 200,019, respectively. The official tiktoken README reports speeds 3 to 6 times those of comparable open-source tokenizers.

GPT-2's vocabulary file uses `bytes_to_unicode` to map the 256 byte values one-to-one to 256 printable Unicode characters. BPE then operates on the mapped characters. The vocabulary file therefore appears to contain only visible characters, although the underlying units are still bytes. The pretokenization regular expressions are in `tiktoken_ext/openai_public.py` in the tiktoken repository. SentencePiece enables byte fallback through the `byte_fallback` option.

### Section 3.2.7: Module Names for Embeddings and the LM Head

| Framework / model | Input embedding | Position embedding | Final normalization | Output projection | Relevant configuration fields |
| --- | --- | --- | --- | --- | --- |
| PyTorch | `nn.Embedding(num_embeddings, embedding_dim)`, weights `[V, d]` | — | — | — | `sparse=True` enables sparse row gradients |
| HF Llama | `model.embed_tokens` | None (RoPE) | `model.norm` | `lm_head` | `vocab_size`, `hidden_size`, `tie_word_embeddings` |
| HF GPT-2 | `wte` | `wpe` | `ln_f` | Tied to `wte` | Same as above |

The HF implementation of Gemma 2 multiplies embeddings by `config.hidden_size ** 0.5`. `LlamaModel` in the Llama family applies no scaling.

With tensor parallelism, the embedding table is sharded by row along `V`. Each GPU holds only its own range. Results for IDs outside that range are zeroed before an all-reduce (see Section 7.3). Vocabulary sizes are often padded to a multiple that makes the shards even. For the logits tensor `[B, T, V]`, Llama 3 8B with `B = 4`, `T = 8192`, and BF16 requires `4 × 8192 × 128256 × 2 = 8,405,385,216` bytes of GPU memory, about 7.8 GiB.

### Sections 3.4.5 and 3.4.7: FFN Fields and Module Names

To inspect a model's FFN, look at `hidden_act` for the activation function. Gemma uses `hidden_activation`. A gating projection in the MLP class, either `gate_proj` or `gate_up_proj` stored jointly with the up projection, indicates a gated FFN. In MoE models, a field such as `first_k_dense_replace` gives the number of initial dense layers. It is 3 for DeepSeek-V3 and 1 for Kimi K2.

HF's `LlamaMLP` defines three projections, `gate_proj`, `up_proj`, and `down_proj`. `config.hidden_act` selects the activation (`"silu"` for the Llama family), `config.intermediate_size` sets the intermediate width, and `config.mlp_bias` controls bias. The forward computation is `down_proj(act_fn(gate_proj(x)) * up_proj(x))`. The gate branch receives the activation. Swapping the names of the two branches is mathematically equivalent. Inference engines often concatenate `gate_proj` and `up_proj` horizontally into one matrix, compute both outputs in a single matrix multiplication, and split the result. This saves one kernel launch and one additional read of `x`. The exact names vary by engine version.

Several activation fields have the following meanings:

| Field | Meaning |
| --- | --- |
| `gelu_new` | The tanh approximation to GELU (GPT-2) |
| `gelu_pytorch_tanh` | The same approximation. Gemma applies it to the gate branch, yielding GeGLU |
| `silu` | Swish₁, the gating activation in SwiGLU |
| `relu2` | Squared ReLU, $$\max(0, z)^2$$ (Nemotron-4) |

Phi-4 stores `W_gate` and `W_up` horizontally concatenated into a `[d, 2d_ff]` matrix. The algorithm is unchanged. Although the gpt-oss configuration specifies `silu`, the implementation makes three additional changes. The gate uses $$z\,\sigma(1.702z)$$ and first caps its input at 7. The other branch clips its input to ±7 and then adds 1.

### Section 3.5.6: Residual Connections in Layer Implementations

HF's `LlamaDecoderLayer.forward` contains two occurrences each of `residual = hidden_states` and `hidden_states = residual + hidden_states`. The first pair surrounds `input_layernorm` and attention. The second surrounds `post_attention_layernorm` and `mlp`. When reading a new model's layer implementation, find these two pairs of statements first to determine where normalization occurs.

### Section 3.6.8: Normalization Module Names, $$\epsilon$$, and Parameterization

| Model | Module | Parameters and initialization | $$\epsilon$$ field | Names within a layer |
| --- | --- | --- | --- | --- |
| HF Llama | `LlamaRMSNorm` | One `weight`, initialized to all ones | `rms_norm_eps`, set to `1e-5` for Llama 2/3 | `input_layernorm` (before attention), `post_attention_layernorm` (before the FFN), `model.norm` (final) |
| HF Gemma 2 | `Gemma2RMSNorm` | `weight` initialized to all zeros. The forward pass scales by `(1.0 + weight)` | Similar field | Also includes `pre_feedforward_layernorm` and `post_feedforward_layernorm` |
| HF GPT-2 | `LayerNorm` | `weight`, `bias` | `layer_norm_epsilon` | `ln_1`, `ln_2`, `ln_f` |

`LlamaRMSNorm.forward` first converts the input to `torch.float32`. After computing the mean square and `rsqrt`, it converts the result back to the original dtype. Gemma 2's `(1.0 + weight)` parameterization is mathematically equivalent to a $$\gamma$$ initialized to 1. However, weight decay acts around 0 instead of 1, changing the regularization behavior. Ignoring this distinction when porting weights throws off the scale of the entire model.

### Section 3.7.4: Modern Layer Settings in `config.json`

Several settings in the third column of Table 3-12 correspond to fields in `config.json`: `hidden_act` (FFN activation), `rms_norm_eps` (RMSNorm), `intermediate_size` (FFN width), `rope_theta` (RoPE, see the entry for Section 4.3.6), `num_key_value_heads` (GQA), `attention_bias` and `mlp_bias` (biases), and `tie_word_embeddings` (weight tying).

The bias row is easy to remember backward. The original Transformer's multihead attention projections have no bias. Only the FFN, $$\max(0, xW_1+b_1)W_2+b_2$$, has two bias terms. The GPT-2 family added biases to the attention projections. In the HF implementation, these projections use `Conv1D`, which always has a `bias` parameter.

### Section 3.7.5: GQA Implementation

When computing attention scores, each K/V group is replicated $$n_h / n_{kv}$$ times to pair with its corresponding query heads. The HF implementation performs this step in `repeat_kv`. To determine whether a model uses GQA, check whether `num_key_value_heads` is smaller than `num_attention_heads`.

### Section 4.2.5: Configuration Keys for Learned Position Tables and OPT's Position Offset

| Model | Position table configuration key | Module name | Notes |
| --- | --- | --- | --- |
| GPT-2 | `n_positions` (equivalently, `max_position_embeddings`) | `transformer.wpe`, alongside the token embedding `transformer.wte` | Adds only the token and position embeddings |
| BERT | `max_position_embeddings` | `embeddings.position_embeddings` | Also has segment embeddings `token_type_embeddings` (`type_vocab_size` is 2). The sum of all three embeddings passes through LayerNorm and Dropout |

When decoding with a KV cache, the position ID of a new token is `arange(1) + past_seen_tokens`. GPT-2 uses this implementation.

OPT's position table has length $$L_{\mathrm{max}} + 2$$. Every position ID receives an offset of 2 at lookup. The expression `cumsum(attention_mask) * attention_mask - 1` computes position IDs while skipping left padding. The extra multiplication by the mask is essential. Without it, positions whose mask is 0 inherit the preceding cumulative sum instead of all mapping to −1. Copying `position_ids` directly from another model introduces a two-position error.

<a id="impl-rope"></a>

### Section 4.3.5: Piecewise Scaling in Llama 3.1

Llama 3.1's `rope_scaling` specifies `rope_type = "llama3"`, `factor = 8`, `low_freq_factor = 1`, `high_freq_factor = 4`, and `original_max_position_embeddings = 8192`. Let $$s = 8$$, $$f_{\text{lo}} = 1$$, $$f_{\text{hi}} = 4$$, and $$L_0 = 8192$$. Pairs with wavelength $$\lambda < L_0/f_{\text{hi}} = 2048$$ remain unchanged. For pairs with $$\lambda > L_0/f_{\text{lo}} = 8192$$, divide the frequency by 8. Between the two thresholds, interpolate linearly in $$L_0/\lambda$$, the number of turns completed within the original context:

$$w_i = \frac{L_0/\lambda_i - f_{\text{lo}}}{f_{\text{hi}} - f_{\text{lo}}}, \qquad \theta_i' = (1 - w_i)\frac{\theta_i}{s} + w_i \theta_i$$

With $$b = 500{,}000$$ and $$d_h = 128$$, pairs 0 through 28 remain unchanged, pairs 29 through 34 fall in the transition region, and pairs 35 through 63 have their frequencies divided by 8. Consider pair 32 in the transition region. Here, $$\theta = 1.414 \times 10^{-3}$$, $$\lambda = 4{,}443$$, $$w_{32} = (8192/4443 - 1)/(4 - 1) = 0.281$$, and $$\theta' = 0.719 \times \theta/8 + 0.281\,\theta = 5.248 \times 10^{-4}$$. The effective divisor is only 2.69. A comment in Meta's reference implementation says these constants came from a grid search.

### Section 4.3.6: RoPE Configuration Keys and Implementation Details

| Configuration key | Meaning | Example values |
| --- | --- | --- |
| `rope_theta` | Base $$b$$ | `500000.0` for Llama 3. GPT-NeoX calls it `rotary_emb_base` and sets it to `10000` |
| `rope_scaling` | Scaling scheme and parameters | `rope_type` takes a key from `ROPE_INIT_FUNCTIONS`: `linear`, `dynamic`, `yarn`, `longrope`, `llama3`, or `proportional`. If omitted, `default` uses the original formula without scaling |
| `max_position_embeddings` | Maximum declared supported position | 131072 for Llama 3.1 |
| `partial_rotary_factor` | Rotate only the first fraction of each head's dimensions | GPT-NeoX calls it `rotary_pct`. The 20B model uses 0.25 |

Common RoPE configuration keys from the models' published `config.json` files and Transformers' `modeling_rope_utils.py`. Transformers v5 merges all of these except `max_position_embeddings` into `rope_parameters`. It still reads the old keys and converts them automatically.

- **Pairing layout.** Hugging Face's `rotate_half` pairs the first half with the second half (dimensions 0 and 64, 1 and 65, and so on). The cosine and sine tables are concatenated from `[T, d_h/2]` to `[T, d_h]`. Converting Meta's original weights to HF format requires corresponding row permutations of `q_proj` and `k_proj`.
- **FP32 cosine and sine tables.** The Transformers Llama implementation computes these tables in FP32, then converts the results back to the activation dtype. Versions through v5.18.0 explicitly disable automatic mixed precision for this step. Starting with v5.19.0, the code uses elementwise FP32 multiplication instead.
- **Shapes.** `Q[T, d_h] ⊙ cos[T, d_h] → [T, d_h]`. Each cosine and sine table contains `[T, d_h/2]` distinct entries, duplicated to `[T, d_h]` to align with Q.

### Section 4.4.1: ALiBi Implementation

The bias is a constant tensor independent of content, added to the mask with shape `[n_h, T, T]`. Since adding a constant to a row leaves softmax unchanged, the implementation needs only key positions. BLOOM constructs a tensor of shape `[B × n_h, 1, T]` containing only key positions and broadcasts it across the query dimension. FlashAttention supports this bias natively through `alibi_slopes`, which accepts FP32 slopes of shape `(n_h,)` or `(B, n_h)`.

### Section 4.4.2: Bucketing T5 Relative Position Biases

| Relative distance | 0 | 1 | 15 | 16 | 17 | 20 | 24 | 32 | 64 | 96 | 128 and above |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bucket ID | 0 | 1 | 15 | 16 | 16 | 17 | 19 | 21 | 26 | 29 | 31 |

T5 relative distance buckets (32 buckets, maximum distance 128, causal direction), calculated using Transformers' `_relative_position_bucket` rules. The first 16 buckets correspond one-to-one to distances 0 through 15. The remaining 16 start at distance 16, with widths that grow logarithmically. All distances of 113 or more fall into bucket 31. The configuration keys are `relative_attention_num_buckets` and `relative_attention_max_distance`.

### Section 4.4.3: Configuring Hybrid Position Schemes Across Layers

- **Llama 4.** `no_rope_layers` indicates which layers use RoPE. `no_rope_layer_interval` defaults to 4, omitting RoPE every fourth layer. `attention_chunk_size` defaults to 8192. Layers with RoPE use chunked local attention. SmolLM3 uses the same configuration keys.
- **Cohere Command family** (`cohere2` architecture). The layer type determines whether to call `apply_rotary_pos_emb`. Sliding-window layers apply RoPE, while global layers omit it.
- **Gemma 3.** Sliding-window and global layers each have their own $$\theta$$. Global layers use 1,000,000, and sliding-window layers use 10,000.

<a id="impl-training-distributed"></a>

### Section 5.1.7: Label Shifting and Ignore Markers in Causal Language Models

Hugging Face's causal language model interface accepts a single `labels` tensor with the same length as `input_ids`. The loss function performs the shift. It first pads the right side of `labels` with one −100, then takes `labels[..., 1:]` to align with the logits. For `A B C D`, the logits have 4 rows. Padding produces `A B C D −100`. Removing the first entry gives `B C D −100`, aligned row by row with the 4 logits rows. The fourth row contributes no loss, leaving 3 supervised positions. Cross-entropy defaults to `ignore_index` of −100. Marked positions contribute to neither the numerator nor the denominator. Megatron-LM shifts in the dataset instead. By default, `GPTDataset` reads one extra token, uses the first n as `tokens` and the last n as `labels`, and marks positions excluded from the loss with `loss_mask`.

### Section 5.2.7: Default Parameters for MLM Mask Allocation

BERT's official `create_pretraining_data.py` defaults to `max_seq_length = 128`, `masked_lm_prob = 0.15`, and `max_predictions_per_seq = 20` ($$128 \times 0.15 = 19.2$$ rounded up). Hugging Face's `DataCollatorForLanguageModeling` expresses the 80/10/10 rule with three parameters: `mlm_probability = 0.15`, `mask_replace_prob = 0.8`, and `random_replace_prob = 0.1`. The remaining 0.1 stays unchanged. It samples masks on the fly for each batch, a form of dynamic masking.

### Section 5.3.2: T5 Sentinel Tokens

Sentinels are special tokens added to the vocabulary. They correspond to no wordpiece. T5's SentencePiece vocabulary has 32,000 entries. Hugging Face's `T5Tokenizer` appends `extra_ids = 100` sentinels by default, starting with `<extra_id_0>`. The `vocab_size` in `t5-base`'s `config.json` is 32128, obtained by rounding 32,100 up for alignment. During training, `T5ForConditionalGeneration` shifts `labels` to the right to obtain `decoder_input_ids`.

### Section 6.1.5: Muon in Megatron

NVIDIA Megatron Core provides a **layer-wise distributed optimizer** for Muon. It assigns an entire layer to one data-parallel process, so orthogonalization no longer requires communication across data-parallel processes. This resolves the conflict between elementwise sharding in ZeRO/FSDP and orthogonalization's need for a complete matrix. The corresponding Megatron-LM command-line arguments (core_v0.21.0) are as follows:

| Argument | Meaning |
| --- | --- |
| `--optimizer muon` | Select Muon. Adding `--use-distributed-optimizer` enables the layer-wise distributed optimizer |
| `--muon-num-ns-steps` | Number of Newton-Schulz iterations, default 5 |
| `--muon-tp-mode` | How to orthogonalize weights sharded by tensor parallelism, default `duplicated` (computed on the complete matrix) |
| `--muon-scalar-optimizer` | Optimizer for embedding, bias, and normalization parameters, `adam` (default) or `lion` |

### Section 6.2.4: Learning Rate Schedule Names in Frameworks

- Hugging Face `transformers.optimization` provides `get_cosine_schedule_with_warmup`, `get_linear_schedule_with_warmup`, `get_inverse_sqrt_schedule`, `get_cosine_with_min_lr_schedule_with_warmup`, and `get_wsd_schedule`. Select the schedule through `lr_scheduler_type`. The WSD enum value is `SchedulerType.WARMUP_STABLE_DECAY`.
- Megatron-LM accepts `constant`, `linear`, `cosine`, `inverse-square-root`, and `WSD` for `--lr-decay-style`. `--min-lr` specifies the final value. `--lr-warmup-iters` or `--lr-warmup-fraction` specifies warmup duration. For WSD, `--lr-wsd-decay-style` (`exponential`, `linear`, `cosine`, or `minus_sqrt`) and `--lr-wsd-decay-iters` control the decay phase separately.

### Sections 6.3.2 and 6.3.6: Distributed Gradient Clipping and Soft-Cap Configuration

- When tensor parallelism, pipeline parallelism, or FSDP shards parameters, computing the global norm requires reducing the sum of squares across GPUs before taking the square root. FSDP1 provides its own `clip_grad_norm_` method. FSDP2 parameters are `DTensor` objects, so call `torch.nn.utils.clip_grad_norm_()` directly. Megatron-LM specifies the threshold with `--clip-grad` (default 1.0) and performs cross-group reduction inside the distributed optimizer. PyTorch's clipping functions return the total norm before clipping, which can serve directly as a monitoring metric.
- In Hugging Face's Gemma 2 configuration, the soft-cap fields are `attn_logit_softcapping` (default 50.0) and `final_logit_softcapping` (default 30.0). FlashAttention's Python API provides the `softcap` argument for attention-layer soft-capping.

### Section 6.4.2: Sequence Boundaries in Packed Inputs

The `cu_seqlens` argument of FlashAttention's variable-length interface describes packed sequence boundaries and is equivalent to a block-diagonal attention mask. See the entries for Sections 2.4.7 and 10.3.8 in this appendix.

### Sections 7.1.4 and 7.1.5: NCCL and DDP

- NCCL's [`NCCL_ALGO` environment variable](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) lists algorithms such as Ring and Tree. By default, NCCL selects an algorithm automatically based on the topology.
- DDP ([documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)) sets its bucket size through `bucket_cap_mb`, which defaults to 25 MiB. After the first iteration, DDP rebuilds the buckets once in the order in which gradients actually became ready. With `find_unused_parameters=True` and a nonstatic graph, it skips the rebuild and fills buckets in reverse parameter registration order.
- The `no_sync()` context manager accumulates gradients locally during backward passes inside its scope. The first backward pass after leaving the context synchronizes them together. The forward pass must also run inside the context.
- `find_unused_parameters=True` traverses the autograd graph at each step to identify parameters that produce no gradient in that step and marks them ready in advance. Models with conditional branches need this option. It costs one additional graph traversal per step.
- `gradient_as_bucket_view=True` makes gradient tensors direct views into the buckets, saving a copy equal in size to the gradients.

<a id="impl-fsdp-zero"></a>

### Section 7.2: DeepSpeed ZeRO and FSDP2 Interfaces

DeepSpeed ([configuration documentation](https://www.deepspeed.ai/docs/config-json/)):

| Configuration option | Corresponding mechanism |
| --- | --- |
| `zero_optimization.stage` | 0 through 3: disabled, shard optimizer state, also shard gradients, then also shard parameters |
| `overlap_comm` | Whether gradient reduction overlaps backward computation |
| `reduce_bucket_size` | Number of elements per reduction. Serves the same purpose as a DDP bucket |
| `reduce_scatter` | Use Reduce or Reduce-Scatter instead of AllReduce for gradient reduction. Enabled by default |
| `stage3_prefetch_bucket_size` | Parameter prefetch buffer size. Smaller values save GPU memory but make computation more likely to wait for communication |
| `stage3_max_live_parameters` | Maximum number of full parameters resident on each GPU at once, the second term in the peak memory formula in Section 7.2.3 |
| `offload_optimizer`, `offload_param` | ZeRO-Offload/Infinity offloading. The latter applies only to stage 3 |

PyTorch FSDP2 (`fully_shard`, [documentation](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)):

- At initialization, `model.parameters()` entries change in place from `torch.Tensor` to `DTensor` sharded along dimension 0. Before the forward and backward passes, a pre-hook performs All-Gather and converts them back to ordinary tensors. A post-hook then releases the unsharded parameters.
- Each call to `fully_shard(module)` forms a communication group whose parameters are retrieved with a single All-Gather. The documentation calls for bottom-up, layer-by-layer application. Wrapping only the outermost module is insufficient.
- `reshard_after_forward` set to `True` implements standard ZeRO-3. With `False`, parameters remain resident after the forward pass, eliminating the backward All-Gather and bringing communication volume back to 2Ψ. The root unit defaults to `False`. An integer reshards parameters into a smaller group after the forward pass, such as 8 GPUs within a node.
- In `MixedPrecisionPolicy`, `param_dtype` sets the precision for All-Gather and computation, while `reduce_dtype` sets the precision for gradient reduction. The sharded parameters retain high precision and double as master weights. When `reduce_dtype` is unset, reduction precision follows the parameter's `grad_dtype` starting with PyTorch 2.15 (FP32 for FP32 parameters). Earlier versions follow `param_dtype`. To reduce in BF16, set it explicitly.
- HSDP uses a two-dimensional device mesh. Dimension 0 represents nodes, and dimension 1 represents GPUs within a node. Parameter placement is `(Replicate(), Shard(0))`, sharding along mesh dimension 1 and replicating along dimension 0. Full sharding on a one-dimensional mesh uses `(Shard(0),)`. The 0 in `Shard(0)` refers to dimension 0 of the parameter tensor itself, independently of the mesh dimension numbering.

### Section 7.3: Tensor Parallelism Source Code and Interfaces

- Megatron-LM implements f and g from Section 7.3.3 as two `torch.autograd.Function` classes in `megatron/core/tensor_parallel/mappings.py`: `_CopyToModelParallelRegion` (identity forward, `_reduce` backward) and `_ReduceFromModelParallelRegion` (the reverse). The layer definitions in `megatron/core/tensor_parallel/layers.py` include `ColumnParallelLinear`, `RowParallelLinear`, and `VocabParallelEmbedding`. `VocabParallelCrossEntropy` computes cross-entropy over sharded logits. `tensor_model_parallel_size` sets the degree of parallelism, and `sequence_parallel` enables sequence parallelism. `tp_comm_overlap` divides communication into smaller operations and interleaves them with matrix multiplications in the same layer. It requires sequence parallelism.
- Native PyTorch provides `parallelize_module` in `torch.distributed.tensor.parallel`, along with `ColwiseParallel`, `RowwiseParallel`, `SequenceParallel`, and `loss_parallel` for computing cross-entropy over sharded logits ([documentation](https://docs.pytorch.org/docs/stable/distributed.tensor.parallel.html)).

### Section 7.5: Recomputation Interfaces

- PyTorch's `torch.utils.checkpoint.checkpoint` defaults to `preserve_rng_state=True`, saving and restoring random number generator state at checkpoints. The [documentation](https://docs.pytorch.org/docs/stable/checkpoint.html) recommends the `use_reentrant=False` implementation.
- Megatron-LM's `CudaRNGStatesTracker` gives dropout different seeds across GPUs inside tensor-parallel regions and identical seeds outside them.
- Megatron-LM uses `recompute_granularity` to select the granularity. `selective` recomputes the submodules specified by `recompute_modules` (default `core_attn`). `full` recomputes entire layers. `recompute_method` determines which layers participate. `uniform` divides layers into equal groups and saves one checkpoint per group. `block` recomputes only a specified number of layers per pipeline stage and saves the remaining layers as usual.

### Section 7.6: AMP Interfaces and Defaults

- `torch.amp.GradScaler` defaults to an `init_scale` of 65,536, `backoff_factor` of 0.5, `growth_factor` of 2.0, and `growth_interval` of 2,000 steps ([documentation](https://docs.pytorch.org/docs/stable/amp.html)).
- When combining gradient accumulation and clipping, finish `scaler.scale(loss).backward()` for all microbatches. Call `scaler.unscale_(optimizer)` once, then monitor and clip the gradient norm. Finish with `scaler.step(optimizer)` and `scaler.update()`.
- On CUDA, `torch.autocast` uses the specified low precision for matrix multiplication, convolution, `linear`, and similar operations. It uses FP32 for `softmax`, `log_softmax`, `layer_norm`, `cross_entropy`, `exp`, `log`, `pow`, `sum`, `norm`, and others. Another group of operations uses the widest input type. Operations outside the rules follow their inputs. The lists vary by device backend. CUDA's list does not directly apply to CPUs. Explicit `dtype` arguments and in-place operations also have exceptions. With native AMP, avoid manually calling `.half()` or `.bfloat16()` on the model.

### Section 7.7.3: Distributed Checkpointing

In PyTorch Distributed Checkpoint (DCP), found in `torch.distributed.checkpoint` ([documentation](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)), `save` has each rank save only its local shards, producing at least one file per rank per checkpoint. `async_save` first copies the state to CPU memory for staging, then writes it from a separate thread. Pinned memory must be enabled through `StagingOptions`. Any state object implementing `state_dict` and `load_state_dict` can be saved alongside the others. Data loader position and random number generator state can use this interface.

<a id="impl-alignment-decoding"></a>

<a id="impl-trl-sft"></a>

### Section 8.1.2: Three Data Formats and Masking Options in TRL SFTTrainer

The following entries correspond to the TRL v1.7.0 [`SFTTrainer` documentation](https://huggingface.co/docs/trl/v1.7.0/sft_trainer) and [implementation](https://github.com/huggingface/trl/blob/v1.7.0/trl/trainer/sft_trainer.py). The defaults below apply to text data without precomputed `labels`.

- **Language modeling format.** A single `text` field or a complete `messages` list. By default, loss covers all valid targets in the sequence. The presence of `user` and `assistant` roles does not automatically restrict training to answers.
- **Prompt-completion format.** Separate `prompt` and `completion` fields. With the default `completion_only_loss=None`, training covers only the completion. Set `completion_only_loss=False` to disable this prompt mask.
- **Assistant-only training.** Conversational data requires explicitly setting `assistant_only_loss=True`. The template must mark assistant generation spans with `{% generation %}` and `{% endgeneration %}`. TRL can automatically substitute a training template with these markers for some supported model families. Verify other templates yourself. If completion masking is also enabled, training covers only the intersection of the two masks.

**This choice determines which turns receive supervision in a multiturn conversation.** The recipe in Section 8.1.2 uses complete `messages` with an assistant mask. It can train on several assistant turns, producing multiple noncontiguous loss spans. If the history goes into `prompt` and the final answer into `completion`, completion-only training supervises only the final turn. Before training, inspect an actual batch and compare `input_ids` with `labels` token by token. Check whether user and system positions are −100, whether the intended assistant turns remain, and whether answer-ending tokens still receive supervision.

### Section 8.3.5: TRL DPOTrainer Configuration Options

TRL's `DPOTrainer` exposes $$\beta$$, the loss variant, and precomputation of reference log probabilities as configuration options. Parameter names change across versions, but the underlying choices remain the same: **one $$\beta$$, one loss function shape, and whether to persist the reference log probabilities.**

<a id="impl-vllm-sampling"></a>

### Section 9.1.2: Processing Order in vLLM's Sampler and Where It Computes logprobs

> [!NOTE]
> vLLM has a new and an old model runner (Section 11.10), each with its own sampler. By default, v0.29.0 uses the new one (`vllm/v1/worker/gpu/sample/sampler.py`). After converting logits to FP32, it applies `logit_bias` (including allowlists and `min_tokens`), penalties, banned words, the thinking budget, temperature, Min-p, Top-k, and Top-p, then samples. Rows with a temperature of 0 receive no noise, which is equivalent to taking the argmax. The old sampler (`vllm/v1/sample/sampler.py`, removed in v0.34.0) divides processors into two groups based on whether they can change the argmax, then routes each request to a greedy or random sampling path. By default, both compute `logprobs` after the grammar mask but before all other processors. Unconstrained requests receive the model's original distribution. Constrained requests receive the distribution with invalid tokens masked out. Neither is the distribution actually used for sampling.

### Section 9.1.3: Llama 3's Two Stop Token IDs and HF's unfinished_sequences

**A model can have multiple stop tokens.** Llama 3's [official tokenizer](https://github.com/meta-llama/llama3/blob/main/llama/tokenizer.py) defines `stop_tokens = {<|end_of_text|>, <|eot_id|>}`. Special tokens follow the 128,000 base tokens. The former is the second special token, ID 128001. The latter is the tenth, ID 128009. `<|end_of_text|>` marks the end of the entire text, while `<|eot_id|>` marks the end of a conversation turn. The chat template appends the latter to each message. A chat model selects `<|eot_id|>` when it finishes a turn. If the stop set contains only `<|end_of_text|>`, the loop continues, and the model keeps generating until it reaches the length limit. Most cases of a model that “won't stop” arise from this kind of configuration error.

**Sequences that finish early in a batch.** In static batching, sequences that finish early must continue occupying their slots. Hugging Face's `generate()` tracks them with an `unfinished_sequences` vector. Finished rows receive `pad_token_id` in every subsequent iteration, and the entire batch waits for the longest sequence. Continuous batching removes completed sequences immediately and fills their slots with new requests (see [Section 11.2](../11_serving/11.2_continuous_batching.md)).

### Section 9.1.4: Hugging Face's padding_side and Right-Padding Warning

Set `padding_side="left"` on the Hugging Face tokenizer. `generate()` warns when it detects right-padded inputs for a decoder-only model. When single-example inference works but batched inference produces nonsense, the padding direction is usually at fault. The model and weights are generally fine.

### Section 9.1.5: The Two Offsets in vLLM's detokenize_incrementally

**Procedure.** Incremental detokenization decodes a window of tokens rather than individual tokens. For fast tokenizers, vLLM uses `DecodeStream` from the `tokenizers` library (0.22.0 or later). Other tokenizers go through [`detokenize_incrementally`](https://github.com/vllm-project/vllm/blob/v0.29.0/vllm/tokenizers/detokenizer_utils.py), which maintains two offsets, `prefix_offset` and `read_offset`:

1. Decode the tokens from `prefix_offset` to `read_offset` into the prefix text.
2. Decode the tokens from `prefix_offset` to the end into the new text.
3. If the new text is no longer than the prefix text, or ends in U+FFFD because the final byte sequence is incomplete, emit nothing in this iteration and leave both offsets unchanged.
4. Otherwise, emit the portion of the new text beyond the prefix text and advance both offsets.

The window includes a few previously emitted tokens so that spacing and merge rules apply in the correct context.

### Section 9.2.2: Cache Reordering and early_stopping in Hugging Face Beam Search

**Reorder the KV cache with the sequences.** If the first sequence in the new iteration comes from the second sequence in the previous iteration, it must read the old second sequence's cache. A straightforward implementation gathers each layer's K and V again according to `beam_idx` at every iteration. In Hugging Face, the corresponding operation is `_reorder_cache` or the cache object's `reorder_cache(beam_idx)`. If two new sequences share the same parent, the implementation must also duplicate the parent's cache. A paged KV cache handles this by updating pointers in the block table and copying a shared block only when writing to it (see copy-on-write in [Section 11.4](../11_serving/11.4_kv_memory_management.md)).

**When to stop.** Collecting W completed sequences does not always justify stopping. Sequences still being extended may overtake them after normalization. Hugging Face controls this behavior through `early_stopping`. With `True`, search stops once it has `num_beams` completed sequences. With `False`, a heuristic estimates whether further search could improve the result. With `"never"`, search stops only when improvement is provably impossible. At the end, it returns the top `num_return_sequences` sequences by normalized score.

### Section 9.2.3: The Direction of Hugging Face's length_penalty

**The parameter name is easy to misinterpret.** Hugging Face's `length_penalty` is the exponent in the length normalization formula that divides the score by $$|y|^{\alpha}$$ ([Section 9.2.3](../09_decoding/9.2_greedy_beam.md)). The score is divided by `length ** length_penalty`, with a default exponent of 1.0. Since scores are negative, positive values favor longer sequences and negative values favor shorter ones. Increasing this “penalty” produces longer outputs.

### Section 9.3.1: How vLLM and HF Handle Temperatures Approaching Zero

**Two limits.** As $$\tau \to 0$$, the exponential of the largest term dominates all others. The distribution concentrates on the argmax, equivalent to greedy decoding. Implementations avoid dividing by zero. vLLM uses greedy decoding only when the temperature is 0 and raises any temperature between 0 and 0.01 to 0.01. Hugging Face requires a strictly positive temperature and selects greedy decoding through `do_sample=False`. As $$\tau \to \infty$$, all terms approach equality and the distribution approaches uniformity. With Llama 3's vocabulary, each token has a probability of about `1 ÷ 128,256 ≈ 7.8 × 10⁻⁶`.

### Section 9.3.3: Top-p Sorting Cost and vLLM's Native PyTorch Path

**Cost.** Finding the nucleus requires sorting by probability. Llama 3's logits have 128,256 columns, comprising 128,000 base tokens and 256 reserved special tokens (see Section 9.1.3). Comparison sorting this many entries takes roughly `n log₂ n ≈ 2.2 × 10⁶` comparisons per row per iteration, making it the most expensive step in sampling. The docstring for vLLM's native PyTorch path, `apply_top_k_top_p_pytorch` (used when the batch size is below 8 or Triton is unavailable), explicitly warns that sorting can be slow for large batches. Section 9.3.8 presents an alternative that avoids sorting.

### Section 9.3.6: Which Tokens HF and vLLM Count for Penalties

**The counting scopes differ.** Hugging Face's repetition penalty counts prompt tokens as previously seen by default. Pass `prompt_ignore_length` to exclude them. vLLM's repetition penalty also counts both prompt and output tokens, while its frequency and presence penalties count only output tokens. Check the scope before transferring parameter settings.

### Section 9.3.8: Four Implementation Details in Engine Sampling Paths

The following four points cover `torch.multinomial`, FP32/FP64 precision, FlashInfer rejection sampling, and vocabulary-parallel sampling.

- PyTorch itself uses the exponential race from [Section 9.3.8](../09_decoding/9.3_sampling.md), which samples $$q_i \sim \text{Exp}(1)$$ for each token and takes the argmax of $$p_i/q_i$$. When drawing only 1 sample or sampling without replacement, `torch.multinomial` takes this fast path: `q = empty_like(p).exponential_(1)`, division, and argmax. A source comment traces the method to Gumbel-Softmax. The `random_sample` function in vLLM's old sampler implements it separately because, according to its docstring, `torch.multinomial` introduces CPU-GPU synchronization. A separate implementation also makes it easier to assign independent random number generators to individual requests.
- Softmax always runs in FP32. The smallest positive value representable in FP16 is about `6 × 10⁻⁸`. Smaller probabilities become 0. BF16 has only 7 fraction bits, giving a relative precision of about 0.8%. Half precision can distort entire stretches of the long tail across 128,000 entries. vLLM converts logits to FP32 at the start of the processing chain. The `use_fp64_gumbel` option also allows FP64 noise.
- The default sampler in vLLM v0.29.0 chooses a path for the entire batch. It uses FlashInfer if FlashInfer is available, at least one request specifies Top-k or Top-p, no request is greedy or has an explicit `seed`, and no request needs processed `logprobs`. FlashInfer's rejection sampling kernel performs truncation and sampling in one step. Otherwise, the sampler truncates first. The Triton kernel `gumbel_sample` then adds Gumbel noise to the logits and takes the argmax. Rejection sampling draws a candidate, discards it if it fails the condition, and repeats until a candidate qualifies. The two paths are only statistically equivalent. Identical seeds do not guarantee identical outputs across them. The old sampler's counterparts are `forward_cuda` and `forward_native` in `TopKTopPSampler`, removed in v0.34.0.
- When tensor parallelism shards the vocabulary, unrestricted full-vocabulary sampling can use a local maximum on each GPU followed by one global max reduction that preserves the index. Top-p, banned-token lists, or constraint masks require a global candidate set or probability mass. Actual communication savings depend on the framework implementation.

### Section 9.3.9: Per-Request Seeds in vLLM

**Seeds.** Sampling randomness comes from the noise added during sampling ([Section 9.3.8](../09_decoding/9.3_sampling.md)). The default sampler in vLLM v0.29.0 computes the noise directly from the seed, position, and token ID. Requests without a `seed` receive a random one when they are added. The old sampler creates a separate random number generator for each request with a `seed` and overwrites only that request's row of noise. A TODO in the source notes that this path processes requests individually and is slower. A fixed seed fixes only the noise. Reproducing the output also requires the same engine and version, the same hardware, the same code path, and logits that do not change with batch composition (Section 9.3.9).

### Section 9.4.7: vLLM structured_outputs Fields and Backends

> [!NOTE]
> vLLM stores constraints in `SamplingParams.structured_outputs`, whose type is `StructuredOutputsParams`. Each field specifies a type of constraint: `json`, `regex`, `choice`, `grammar`, `json_object`, or `structural_tag`. `StructuredOutputsConfig.backend` selects the backend from `auto`, `xgrammar`, `guidance`, `outlines`, and `lm-format-enforcer`. The default is `auto`. Earlier versions called this feature guided decoding and used parameter names such as `guided_json` and `guided_regex`. Version v0.12.0 removed those fields. Both naming schemes refer to the same feature in older documentation and code.

### Section 9.6.3: Sampler Settings in the DiffusionGemma Model Card

**Sampler.** The model card turns the instruction to “keep the most confident predictions” in Section 9.6.1 into concrete criteria. The maximum number of denoising steps is 48. The temperature applied to the logits falls linearly from 0.8 to 0.4. Each step selects a set of positions with the lowest entropy and replaces every unselected position with a new random token. Sampling stops early when the average entropy across the canvas falls below the threshold and the highest-probability token at every position remains unchanged for two consecutive steps.

Both criteria address the conditional independence approximation in Section 9.6.1. The number of positions selected per step varies. The sampler selects positions in ascending order of entropy while keeping an upper bound on the mutual information among the selected positions below 0.1. Mutual information measures precisely the dependencies between positions that independent sampling ignores. A position's mutual information with other positions cannot exceed its own entropy, so the sampler selects low-entropy positions first. Early stopping requires both conditions. Average entropy below 0.005 indicates that the distributions at individual positions have concentrated. Unchanged highest-probability tokens for two consecutive steps indicate that the canvas is no longer being rewritten. If only the first condition holds, a position may have just changed, leaving the conditioning information for other positions in flux.

<a id="impl-inference-serving"></a>

### Sections 10.2.4 and 10.2.7: GQA and MLA Configuration Keys

- In Hugging Face model configurations, `num_attention_heads` and `num_key_value_heads` specify the numbers of Q and KV heads, respectively. During computation, each group's K and V are replicated or broadcast along the head dimension to the query heads in that group.
- DeepSeek-V3's MLA configuration specifies `hidden_size = 7168`, `num_attention_heads = 128`, `kv_lora_rank = 512` (the width of the cached latent vector), `qk_nope_head_dim = 128`, `qk_rope_head_dim = 64` (the width of the separate RoPE path), and `v_head_dim = 128`. The query side also has a low-dimensional latent vector $$c^{Q}_t$$ with `q_lora_rank = 1536`, where $$q^{R}_t = \operatorname{RoPE}(c^{Q}_t W^{QR})$$.
- Source comments in vLLM's MLA backend call the two computation modes compute friendly (used for prefill, expanding K and V to their full shapes) and data-movement friendly (used for decode, reading the 576-dimensional cache directly after absorbing the projections).

### Sections 10.2.6 and 10.3.7: Tensor Shapes for Paged KV Caches

- **Physical block pool.** Each layer has one large tensor for K and another for V, each shaped `[num_blocks, block_size, n_kv, d_h]`. Blocks are allocated on demand and need not be physically contiguous.
- **Block table.** Each request has an integer array of shape `[max_num_blocks_per_seq]`. Entry k gives the physical block number corresponding to logical block k. The K/V pair at position i occupies slot `i % block_size` in physical block `block_table[i // block_size]`.
- The `flash_attn` package's `flash_attn_with_kvcache` accepts a `block_table` of shape `[batch_size, max_num_blocks_per_seq]`. In this case, `k_cache` has shape `[num_blocks, page_block_size, nheads_k, headdim]`, and `page_block_size` must be a multiple of 256. The same call writes the new tokens' K and V into the corresponding slots.

<a id="impl-flash-attention"></a>

### Sections 10.3.3–10.3.6: Hardware Mapping in FlashAttention 2 Through 4

GPU thread and memory hierarchies, based on the FlashAttention-3 paper's description of the H100:

| Level | Unit of parallelism | Corresponding storage | Capacity and bandwidth (H100) |
| --- | --- | --- | --- |
| Chip | grid | GMEM, or HBM | 80 GiB, 3.35 TB/s |
| GPC | threadblock cluster | L2 cache | 50 MiB, 12 TB/s |
| SM | threadblock, or CTA | SMEM, on-chip shared memory | 228 KiB per SM, 31 TB/s across the GPU |
| Thread | thread | RMEM, registers | Up to 256 registers per thread |

GPU thread and memory hierarchies. A warp consists of 32 threads. Four adjacent warps form a warpgroup. Threads within the same CTA can address SMEM directly.

- **FA3 (Hopper).** The Tensor Memory Accelerator (TMA) transfers data asynchronously between GMEM and SMEM. Warpgroup-level `WGMMA` instructions invoke Tensor Cores asynchronously and can read inputs directly from shared memory. Warp specialization divides the warps in a CTA into producers, which use TMA only to load the next K and V tiles into a circular buffer in SMEM, and consumers, which perform only matrix multiplications. It uses `setmaxnreg` to allocate more registers to the warpgroups performing matrix multiplications. The FP8 path uses blockwise quantization, with independent scales for each small Q, K, and V tile, and incoherent processing, which multiplies the inputs by the product of a random ±1 diagonal matrix and a Hadamard matrix before quantization.
- **FA4 (Blackwell).** Each SM adds 256 KB of Tensor Memory (TMEM) for intermediate Tensor Core results. Matrix multiplication tiles increase from 64 × 128 to 128 × 128. Tensor Core operations are fully asynchronous and can write directly to TMEM. Backpropagation uses 2-CTA MMA mode to reduce shared memory traffic and atomic additions. The hardware instruction for exponentiation is `MUFU.EX2`. Software emulation computes $$2^{\lfloor x \rfloor}$$ by having the integer ALU rewrite the exponent bits and approximates the fractional part with a polynomial using FMA. Only 10–25% of the elements in each row use this method. The proportion is tuned empirically based on the throughput ratio of matrix multiplication to exponentiation. When the FA3 design runs on Blackwell, shared memory traffic and exponentiation take 25–60% longer than matrix multiplication.
- **Instructions and architecture identifiers.** `cp.async` requires sm_80 or later. `tcgen05.mma` targets sm_100a and sm_110a (PTX ISA 9.0 renamed sm_101a to sm_110a).

### Section 10.3.8: Framework Entry Points for Attention Kernels

- PyTorch's `torch.nn.functional.scaled_dot_product_attention` automatically selects among FlashAttention-2, Memory-Efficient Attention, and the C++ mathematical implementation, with cuDNN as an additional backend on CUDA. The `torch.nn.attention.sdpa_kernel` context manager restricts backend selection. When inputs do not meet the fused backends' requirements, PyTorch silently falls back to the mathematical implementation. It prints the reasons and raises an error only if that implementation is also disabled.
- Hugging Face Transformers selects the implementation through the `attn_implementation` argument to `from_pretrained`, such as `"sdpa"` or `"flash_attention_2"`.
- The `flash_attn` package provides `flash_attn_func`, `flash_attn_varlen_func`, and `flash_attn_with_kvcache`. The variable-length interface concatenates a batch of sequences into `[total_tokens, n_h, d_h]` and accepts cumulative length arrays `cu_seqlens_q` and `cu_seqlens_k`, each shaped `[batch_size + 1]`. Three sequences of lengths 3, 5, and 2 correspond to `[0, 3, 8, 10]`.

### Section 10.4.7: Quantized Weight Storage and Framework Entry Points

- Four-bit weights are packed two per byte or, as in AutoGPTQ's `qweight`, eight per 32-bit integer. Scales and zero points are stored separately in small tensors. For Llama 3 8B's `down_proj[14336 → 4096]` with `g = 128`, each output channel's 14,336 input weights form 112 groups. The scale tensor has shape `[4096, 112]` and occupies 0.92 MB in FP16. The packed weights occupy 29.4 MB, compared with 117.4 MB in the original BF16 format.
- Hugging Face Transformers loads or creates quantized models through the `quantization_config` argument to `from_pretrained`, such as `GPTQConfig(bits=4, ...)`.
- vLLM uses `--quantization` to specify the weight quantization method and `--kv-cache-dtype` to specify the KV cache storage type. `auto` follows the model's data type, and `fp8` is equivalent to `fp8_e4m3`.
- The GPTQ implementation updates 128 columns at a time and uses Cholesky decomposition for numerical stability.

### Section 10.6.3: Framework Entry Points for Speculative Decoding

vLLM, TensorRT-LLM, and SGLang all support speculative decoding. In vLLM, pass a JSON object through `--speculative-config`. `method` selects the draft source. Common values listed in the documentation include `draft_model`, `ngram`, `suffix`, `mtp`, `eagle3`, and `dflash`. `model` specifies the draft model, and `num_speculative_tokens` corresponds to $$\gamma$$. The `ngram` method also uses `prompt_lookup_min` and `prompt_lookup_max` to control the matching window.

<a id="impl-trtllm"></a>

### Section 11.1.3: TensorRT-LLM Deployment Reference

The PyTorch backend in current TensorRT-LLM releases loads checkpoints directly without precompiling an engine. The TensorRT engine backend has been [removed](https://nvidia.github.io/TensorRT-LLM/latest/legacy/tensorrt-backend-removal.html). The [historical build workflow](https://nvidia.github.io/TensorRT-LLM/latest/legacy/architecture/workflow.html) in older materials, “original weights → TensorRT-LLM checkpoint → build engine → run,” applies only to older versions. An engine is an inference execution artifact and cannot serve as a checkpoint for resuming training. When maintaining a legacy service, use examples and runtime libraries from the same version. Avoid combining old conversion scripts with new entry points.

- **Inputs.** Supply complete weights, model configuration, and a tokenizer for a supported model. Quantized models also require a matching quantization configuration and scales. In the [quickstart](https://nvidia.github.io/TensorRT-LLM/latest/quick-start-guide.html), `LLM` can load a local Hugging Face model directory or a supported quantized checkpoint. The online serving entry point is `trtllm-serve`. The training framework should first export inference weights (see [A.7.3](a7_framework_recipes.md#distributed-frameworks)).
- **Startup and request path.** At startup, load the weights, determine precision and the parallel layout, and configure KV capacity, maximum batch size, and token budgets. See the [serving entry point](https://nvidia.github.io/TensorRT-LLM/latest/commands/trtllm-serve/trtllm-serve.html) for the arguments. At runtime, each rank has a `PyExecutor` worker process. `Scheduler` selects work for the current iteration, `KVCacheManager` prepares cache blocks, `ModelEngine` performs the forward pass, and `Sampler` selects tokens from the logits ([architecture overview](https://nvidia.github.io/TensorRT-LLM/latest/developer-guide/overview.html)). This loop has the same structure as Figure 11-1 in Section 11.1.
- **Optimization and acceptance checks.** First, use a supported high-precision configuration to verify tokenization, the chat template, stopping conditions, and held-out quality. Then add quantization, multiple GPUs, or prefix reuse individually. Quantized weight formats, scaling methods, and available kernels must match ([quantization documentation](https://nvidia.github.io/TensorRT-LLM/latest/features/quantization.html)). Consult the [feature combination matrix](https://nvidia.github.io/TensorRT-LLM/latest/features/feature-combination-matrix.html) to determine which optimizations can run together. If the weights fit on one GPU, measure a single-GPU baseline first, then compare two-GPU TP with two single-GPU replicas.
- **Troubleshooting.** For loading failures, check the architecture, weight format, and software and hardware support first. For an OOM error at startup, inspect the budgets for weights, workspaces, and CUDA Graphs. If capacity problems appear only with long requests or high concurrency, inspect KV blocks, admission, and preemption. For abnormal outputs, first align input tokens, templates, and sampling parameters, then check quantization error. For performance acceptance, replay the same workload as described in Section 11.13 and report quality, error rate, and TTFT/TPOT.

### Section 11.1.3: Engine Implementation Details

- vLLM compiles PyTorch models with `torch.compile` by default and uses both piecewise and full CUDA/HIP Graphs. `--enforce-eager` switches back to eager execution (11.10.5).
- The llama.cpp server enables `cache_prompt` by default. It compares each new request with the previous prompt in the slot and recomputes only the differing suffix.
- The DeepSpeed-FastGen [paper](https://arxiv.org/abs/2401.08671) reports up to 2.3× effective throughput, half the average latency, and token-level tail latency as low as 1/3.7 of the baseline. The baseline was an early version of vLLM without chunked prefill.

### Section 11.3.9: vLLM Scheduler Mechanisms, States, and Metric Names

The names come from `vllm/config/scheduler.py`, `vllm/v1/core/sched/scheduler.py`, and `vllm/v1/metrics/loggers.py` in v0.29.0 and may change across versions. See Section 11.10 for launch arguments controlling the token budget, concurrency cap, chunking, per-request chunk limit, and dequeue policy.

| Mechanism in Section 11.3 | Name in vLLM | Description |
| --- | --- | --- |
| Watermark | `watermark` | Fraction of KV blocks kept free during admission. The default of 0 disables it |
| Admit a request only if the entire prompt fits | `scheduler_reserve_full_isl` | Prevents overadmission with chunked prefill |
| In-flight limits | `max_num_queued_reqs`, `max_num_queued_tokens` | The former caps the total number of waiting and running requests. The latter caps the total number of prompt tokens in prefill. Neither is limited by default. New requests exceeding either limit receive HTTP 503 |
| State machine | `RequestStatus.WAITING`, `RUNNING`, `PREEMPTED`, `FINISHED_*` | Preemption resets `num_computed_tokens` to 0 and returns the request to the waiting queue, at the front under FCFS |
| Scheduling accounting | `num_computed_tokens`, `num_tokens_with_spec` | A source comment explains that the scheduler has no separate prefill and decode phases. The former counter simply catches up with the latter |
| Observability | `vllm:num_preemptions`, `vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc` | Correspond to the preemption count in Section 11.3.5 and the queuing region and capacity limit in Section 11.3.6 |

Reference for vLLM scheduler mechanisms, states, and metric names.

### Sections 11.4.1 and 11.4.3: KV Pool Parameters and Tensor Layout

- In vLLM, `gpu_memory_utilization` is the fraction `u` of GPU memory the engine may use. At startup, vLLM measures peak activation memory by running a forward pass with dummy inputs at maximum batch size, then allocates the remaining GPU memory to the KV pool.
- Before each forward pass, the engine computes a slot for every token in that step and passes the slots to the kernel as a one-dimensional array, called `slot_mapping` in vLLM.
- Tensor dimension order varies by backend. In vLLM's FlashAttention backend, each layer's cache tensor has shape `[num_blocks, n_kv, block_size, 2 × d_h]`, with K and V side by side along the last dimension. For Llama 3 8B, a 59.25 GB pool holds 28,252 blocks, so the shape is `[28252, 8, 16, 256]`. Each layer occupies 1.85 GB, for 59.25 GB across 32 layers.

### Sections 11.5.2, 11.5.6, and 11.5.7: Prefix Cache Implementation Details

- vLLM's [automatic prefix caching](https://github.com/vllm-project/vllm/blob/v0.29.0/docs/design/prefix_caching.md) uses SHA-256 by default. The documentation warns that switching to a faster noncryptographic hash increases collision risk. The maximum cache-hit length is `T − 1`, rounded down to a block boundary. A request can carry `cache_salt`, which enters the key for block 0. Requests for prompt log probabilities skip cache lookup. Adapter names and multimodal content hashes enter the block's additional keys. The cascade attention kernel designed specifically for shared prefixes is disabled by default.
- SGLang's prefix tree uses namespace keys to isolate branches for different adapters. See the entry for Section 11.11 for ordering policies.
- The SGLang gateway's [`cache_aware` policy](https://github.com/sgl-project/sglang/blob/v0.5.20/sgl-model-gateway/src/policies/cache_aware.rs) has four steps. It maintains an approximate prefix tree of raw characters for each instance, updating it only from requests the gateway itself has forwarded. For a new request, it computes the match ratio against each tree. If the ratio exceeds the threshold, it routes the request to that instance. Otherwise, it selects the instance with the fewest pending requests, breaking ties at random. The comment at the top of the source file still says “smallest tree size,” which does not match the implementation. It switches to shortest-queue routing when the difference between the maximum and minimum pending request counts exceeds an absolute threshold and the maximum exceeds a specified multiple of the minimum. In the background, it evicts leaves from the approximate trees using LRU. Default thresholds vary by version.
- vLLM Router, released in December 2025, provides a `consistent_hash` policy that applies consistent hashing to routing keys such as session or user IDs. It also supports Power of Two, round-robin, and random routing ([release announcement](https://vllm.ai/blog/2025-12-13-vllm-router-release)).

### Section 11.6: Multi-LoRA Implementation and Configuration in vLLM

The names below come from vLLM v0.29.0.

- Segment indices. [`LoRAKernelMeta`](https://github.com/vllm-project/vllm/blob/v0.29.0/vllm/lora/ops/triton_ops/lora_kernel_metadata.py) stores the indices shown at the bottom of Figure 11-13 in Section 11.6. `token_lora_mapping` gives the adapter ID for each token. `num_tokens_per_lora` gives the token count in each segment. `lora_token_start_loc` is its prefix sum with a leading 0, marking segment boundaries. vLLM leaves tokens in place and records the sorted row indices in `token_indices_sorted_by_lora_ids`. The kernel uses these indices to gather rows indirectly. The down- and up-projection kernels are in `lora_shrink_op.py` and `lora_expand_op.py` in the same directory. `vllm/lora/punica_wrapper/` wraps them for use by the linear layers.
- Static slots. [`create_lora_weights`](https://github.com/vllm-project/vllm/blob/v0.29.0/vllm/lora/layers/base_linear.py) allocates two sets of zero-filled tensors per layer, with one pair per slice for packed layers (`qkv_proj`, `gate_up_proj`). `lora_a_stacked` has shape `[max_loras, 1, max_lora_rank, d_in]`, and `lora_b_stacked` has shape `[max_loras, 1, d_out, max_lora_rank]`. `set_lora` copies the adapter's `A` and `B` into the upper-left corner of a slot. vLLM stores weights in output-by-input order, reversing the row and column convention in this book. The down-projection kernel reads the rank from the stacked tensor's shape, so every adapter uses `max_lora_rank` in computation.
- Scheduling constraint. When admitting waiting requests, the [scheduler](https://github.com/vllm-project/vllm/blob/v0.29.0/vllm/v1/core/sched/scheduler.py) skips a request if the batch already contains `max_loras` distinct adapters and the new request needs another one.
- S-LoRA's two kernels. Prefill uses MBGMM (Multi-size Batched Gather Matrix-Matrix Multiplication), and decode uses MBGMV (matrix-vector multiplication). Multi-size means that ranks can differ within a batch. Gather means that the kernel retrieves data page by page using the page table.

| Mechanism | Determining factor | vLLM v0.29.0 configuration option |
| --- | --- | --- |
| Maximum number of distinct adapters in one batch | Number of GPU memory slots | `max_loras`, default 1 |
| Rank reserved per slot | Padding overhead (11.6.6) | `max_lora_rank`, default 16. The [documentation](https://github.com/vllm-project/vllm/blob/v0.29.0/docs/features/lora.md) recommends setting it to the largest rank actually used |
| Number of adapters retained in host memory | Hit rate when swapping adapters in | `max_cpu_loras`, defaults to `max_loras` and cannot be smaller |
| Linear layers that receive the update branch | Kernel launch count and GPU memory for slots | `target_modules` (command-line option `--lora-target-modules`, for example, to keep only `o_proj` and `qkv_proj`) |
| Adapter sharding under tensor parallelism | Communication volume on the update branch | `fully_sharded_loras`, disabled by default. With it disabled, only half the computation on the update branch is sharded |

Mapping between vLLM's [`LoRAConfig`](https://github.com/vllm-project/vllm/blob/v0.29.0/vllm/config/lora.py) options and the mechanisms in Section 11.6. The master switch for multi-LoRA is `--enable-lora`.

### Section 11.7: Constrained Decoding Library Interfaces and Engine Integration

- XGrammar's Python API uses `GrammarCompiler` for compilation and built-in caching (`compile_json_schema`, `compile_regex`, `compile_grammar`). Each request has a `GrammarMatcher`. `fill_next_token_bitmask` fills the bitmask (11.7.1), `accept_token` advances the state after sampling, `find_jump_forward_string` implements jump-forward decoding (11.7.5), and `rollback` supports backtracking during speculative decoding (11.7.6). Since [v0.1.21](https://github.com/mlc-ai/xgrammar/releases/tag/v0.1.21) replaced the pushdown automaton with an Earley parser, rollback depth has been unlimited. `BatchGrammarMatcher` fills bitmasks in batches. `apply_token_bitmask_inplace` uses `indices` to process only selected rows. Tree-structured drafts use `traverse_draft_tree`. The implementation described in the paper uses a persistent stack for constant-time rollback. For each node, it adaptively stores an allowlist, a denylist, or a full bitmask, reducing the JSON grammar cache from 160 MB to 0.46 MB.
- outlines-core converts JSON Schema to a regular expression through `build_regex_from_schema`. It expands self-references according to `max_recursion_depth` (default 3). The precomputed `Index` stores destination states only for valid tokens.
- vLLM stores constraints in `SamplingParams.structured_outputs`. The backend defaults to `auto`. It first checks whether XGrammar can handle the constraint and falls back to `guidance` (llguidance) if not. It falls back to `outlines` instead if the schema uses features unsupported by `guidance` or the tokenizer is a non-tekken Mistral tokenizer. The logic is in `vllm/sampling_params.py`.
- SGLang selects the backend through `--grammar-backend` ([documentation](https://docs.sglang.io/docs/advanced_features/structured_outputs)). See the entry for Section 11.11 for accepted values.
- The llama.cpp [grammar documentation](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md) states that unsupported JSON Schema features are silently skipped. The schema constrains output only and is not inserted into the prompt, except for tool calls.

### Section 11.8.2: Names of Tensor-Parallel Linear Layers in Code

Megatron-LM implements the two sharding schemes as `ColumnParallelLinear` and `RowParallelLinear`. vLLM's Llama implementation follows the same approach:

- Column sharding. `qkv_proj` is a `QKVParallelLinear`, and `gate_up_proj` is a `MergedColumnParallelLinear`.
- Row sharding. `o_proj` and `down_proj` are `RowParallelLinear` modules, with an all-reduce at the end.
- Vocabulary sharding. The embedding is `VocabParallelEmbedding`, and the output is `ParallelLMHead`.

These class names reveal whether a matrix is column- or row-sharded and where all-reduce occurs.

### Section 11.8.8: vLLM Parallelism Arguments

| Argument | Meaning |
| --- | --- |
| `--tensor-parallel-size` | Degree of tensor parallelism |
| `--pipeline-parallel-size` | Degree of pipeline parallelism |
| `--data-parallel-size` | Degree of data parallelism, equal to the replica count for dense models |
| `--enable-expert-parallel` | When enabled, expert layers use expert parallelism with degree `TP × DP`. When disabled, expert layers use tensor sharding within the same `DP × TP` group |

Mapping between vLLM's parallelism arguments and the four multi-GPU approaches in Section 11.8 (v0.29.0). Each DP rank has `TP × PP` worker processes. Multiply by DP for the total.

### Section 11.9.7: Three Implementations of Disaggregated Deployment

- **vLLM** uses two vLLM instances and a connector. In the `--kv-transfer-config` launch argument, `kv_connector` selects the connector, and `kv_role` takes `kv_producer` (prefill instance) or `kv_consumer` (decode instance). The connector has two parts. The part running in the scheduler process decides which blocks to transfer. The part in each worker process performs the transfers and coordinates with the attention layers to store and retrieve data layer by layer. Request-level handoff information goes in `kv_transfer_params`, including fields such as `do_remote_decode` and `do_remote_prefill`. For the NIXL connector, `kv_load_failure_policy` controls transfer failures. The default, `fail`, reports an error. Only `recompute` triggers local recomputation on the decode side. The documentation marks this feature as experimental. The connector compatibility documentation calls configurations with different tensor parallelism degrees on the two sides Hetero TP.
- **NVIDIA Dynamo** coordinates routing through `PrefillRouter`. NIXL transfers KV data directly between GPU memories on the two sides. Handoff metadata varies by backend. vLLM passes block IDs and remote connection information. SGLang passes `bootstrap_info` for the RDMA handshake.
- **Mooncake** uses a global scheduler called Conductor, one Messenger process per node for transfers, and a KVCache pool built from CPU memory and SSDs.

<a id="impl-vllm"></a>

### Section 11.10: vLLM v0.29.0 Modules and Arguments

The following details come from the V1 engine in vLLM v0.29.0 (commit `98dff2a`), under `vllm/v1/`. V1 is the engine architecture's designation. The model runner that executes forward passes inside workers has two successive implementations whose numbering is independent of the engine's V1 designation.

**Eight steps in a request's lifecycle and the corresponding classes.**

1. Input processing. `Renderer` (`vllm/renderers/`, method `render_chat`) applies the template and tokenizes the input. `InputProcessor` validates sampling parameters, LoRA, and length, then produces an `EngineCoreRequest`.
2. Cross-process submission. `AsyncLLM` creates an output queue for the request. `EngineCoreClient` serializes it with msgpack and sends it to the engine core over a ZMQ socket. The transmitted data contains token IDs, sampling parameters, optional LoRA information, and a cache salt. It excludes the text itself.
3. Scheduling. The engine core's input thread places the request in `input_queue`. The main thread's busy loop, `run_busy_loop`, passes it to `Scheduler.add_request`. The loop body consists of `schedule()`, `execute_model()`, and `update_from_output()`. It uses `step_with_batch_queue()` when more than one batch can be in flight (asynchronous scheduling or pipeline parallelism) and `step()` otherwise. During batching, the scheduler requests blocks from `KVCacheManager` and produces a `SchedulerOutput`.
4. Dispatch. With multiple GPUs, `MultiprocExecutor` broadcasts the batch to all workers in one operation through a shared-memory message queue. With one GPU, `UniProcExecutor` creates the worker inside the engine core process.
5. Forward pass and sampling. `GPUModelRunner`.
6. Return. Only TP rank 0 of the last pipeline stage sends back the `ModelRunnerOutput`.
7. Update. `update_from_output()` records new tokens, checks stopping conditions, and releases blocks for completed requests. New token IDs return to the API server process through the output thread and ZMQ.
8. Detokenization and streaming output. `OutputProcessor`.

**Process count.** The [architecture documentation](https://github.com/vllm-project/vllm/blob/v0.29.0/docs/design/arch_overview.md) gives the process count as “number of API servers + number of engine cores + number of GPUs.” A single-node deployment with `-tp 4` has 6 processes. With data parallelism, each DP rank has an engine core, the number of API servers also defaults to the DP size, and one coordinator process is added. A deployment with `-tp 2 -dp 4` therefore has 4 + 4 + 8 + 1 = 17 processes. Throughput and latency deteriorate significantly when there are fewer physical CPU cores than processes. See the [CPU resources section of the optimization guide](https://github.com/vllm-project/vllm/blob/v0.29.0/docs/configuration/optimization.md#cpu-resources-for-gpu-deployments).

**GPU memory profiling at startup.** The engine first loads the weights. `profile_run` performs a forward pass with `max_num_batched_tokens` dummy tokens and records peak memory use. `determine_available_memory` in `gpu_worker.py` computes the KV budget in bytes using `M_KV = u × M_total − M_weights − M_peak − M_graph`, where `u` is `gpu_memory_utilization`, default 0.92. `kv_cache_utils.py` rounds the result down to a whole number of blocks. The engine allocates the memory in one operation and captures CUDA Graphs. Startup logs print `GPU KV cache size: N tokens` and `Maximum concurrency for <max_model_len> tokens per request: Kx`. The latter equals the block count divided by the number of blocks required for one maximum-length request. `--kv-cache-memory-bytes` bypasses profiling and specifies the KV budget directly in bytes.

**Default tiers for the per-step token budget and request limit** (online serving entry point):

| GPU memory | `max_num_batched_tokens` | `max_num_seqs` |
| --- | ---: | ---: |
| At least 160 GiB | 16,384 | 1,024 |
| At least 70 GiB, excluding A100 | 8,192 | 1,024 |
| All others | 2,048 | 256 |

`scheduler_reserve_full_isl` is enabled by default. Admission requires enough space for the entire input of a new request. `long_prefill_token_threshold` limits how much of the per-step budget a single request can consume.

**Request states in `RequestStatus`.** There are four waiting states: `WAITING` (ordinary queuing), `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` (waiting for grammar compilation), `WAITING_FOR_REMOTE_KVS` (waiting for remote KV data in a disaggregated deployment), and `WAITING_FOR_STREAMING_REQ` (waiting for the next segment of streaming input). The scheduler temporarily skips the last three so they do not block ordinary requests behind them. Requests in the batch are `RUNNING`. Preempted requests are `PREEMPTED`. Subsequent enum values indicate completion and record the reason.

**Scheduler internals.** The running and waiting queues are `running` and `waiting`. The scheduler requests blocks through `KVCacheManager.allocate_slots`. A return value of `None` triggers preemption and a retry. Admission also checks `max_loras`. In the batch description sent to workers, new requests carry complete `NewRequestData`, while existing requests carry only incremental `CachedRequestData`. Asynchronous scheduling (`async_scheduling`) tracks an output placeholder, `num_output_placeholders`, for each decode request. `get_grammar_bitmask` computes constrained decoding masks on the CPU and sends them to workers with `sample_tokens`.

**Block management data structures** (`vllm/v1/core/block_pool.py` and `kv_cache_utils.py`):

- `KVCacheBlock` stores the block number `block_id`, reference count `ref_cnt`, block hash, and two pointers to the preceding and following entries in the free list.
- `FreeKVCacheBlockQueue` is a doubly linked list of free blocks. The block objects themselves hold the pointers, so removing an entry from the middle takes O(1) time.
- `cached_block_hash_to_block` maps block hashes to blocks.
- `null_block` is block 0, reserved at startup solely as a placeholder. The number of allocatable blocks is `N_blocks − 1`.

`hash_block_tokens` computes the hash key from the parent block hash, the current block's tokens, and additional keys. This version includes a hash of the prompt embeddings in the additional keys. It also offers `xxhash`, which is faster but lacks collision resistance.

**Worker side.** `BlockTables` (`vllm/v1/worker/gpu/block_table.py`) holds `block_tables[max_num_reqs, max_blocks_per_request]` (int32, one table per KV group) and `slot_mappings[num_kv_groups, max_num_batched_tokens]` (int64). The Triton kernel `_compute_slot_mappings_kernel` computes the slots. During batching, `prepare_inputs` produces `input_ids`, `positions`, `slot_mapping`, and `query_start_loc`. The LM head selects only the rows specified by `logits_indices`. The default model runner is the second implementation (`vllm/v1/worker/gpu/model_runner.py`, design document `docs/design/model_runner_v2.md`). The first implementation, `gpu_model_runner.py`, remains in the source tree as a fallback for features the second implementation does not yet support. It was removed in v0.34.0.

**CUDA Graphs.** The default size list starts with `[1, 2, 4]`, adds every eighth value from 8 through 248, and then adds every sixteenth value starting at 256. The upper limit is `min(2 × max_num_seqs, 512)` (1,024 on data center Blackwell GPUs). With `max_num_seqs = 1,024`, the list contains 51 sizes. `cudagraph_mode` defaults to `FULL_AND_PIECEWISE`. Pure decode batches replay the full graph. Mixed batches replay piecewise graphs with attention outside the graph (see the [CUDA Graphs design document](https://github.com/vllm-project/vllm/blob/v0.29.0/docs/design/cuda_graphs.md)).

**Key launch arguments.**

| Argument | v0.29.0 default | What it controls |
| --- | --- | --- |
| `--gpu-memory-utilization` | 0.92 | Fraction of total GPU memory available to this instance, including weights |
| `--kv-cache-dtype` | `auto` (follows model precision) | Bytes per KV value. `fp8` doubles the block count |
| `--block-size` | 16 | Tokens per block |
| `--max-num-batched-tokens` | Based on GPU memory tier | Per-step token budget |
| `--max-num-seqs` | Based on GPU memory tier | Per-step request limit. Also determines the maximum CUDA Graph size |
| `--enable-chunked-prefill` | Enabled when the model supports it | When disabled, an entire prompt waits for the next step if it cannot fit in the remaining budget |
| `--long-prefill-token-threshold` | 0 (unlimited) | Maximum budget a single request can consume per step |
| `--scheduling-policy` | `fcfs` | Queue order and preemption targets. `priority` uses request priority |
| `--enable-prefix-caching` | Enabled when the model supports it | Whether to enable the block hash table |
| `--prefix-caching-hash-algo` | `sha256` | Hashing speed and collision resistance |
| `--async-scheduling` | Enabled when compatible | Overlap between scheduling and the forward pass |
| `cudagraph_mode` in `--compilation-config` | `FULL_AND_PIECEWISE` | Which batches replay full or piecewise graphs |
| `--enforce-eager` | Off | Disables all CUDA Graphs |
| `--tensor-parallel-size`, `--pipeline-parallel-size`, `--enable-expert-parallel` | 1, 1, off | Three forms of parallelism. Each DP rank has `TP × PP` workers |
| `--enable-lora`, `--max-loras`, `--max-lora-rank` | Off, 1, 16 | Adapter count and rank limits within a batch |
| `--structured-outputs-config` | Backend `auto` | Which backend computes grammar masks |
| `--kv-transfer-config` | None | KV connector, the shared path for disaggregated deployment and KV offloading |
| `--kv-offloading-size` | None | Adds a host-memory tier to the prefix cache through the KV connector |
| `--speculative-config` | None | Draft source and number of draft tokens per step |

Key launch arguments and defaults for vLLM v0.29.0, from the configuration classes under `vllm/config/` and `vllm/engine/arg_utils.py`.

<a id="impl-sglang"></a>

### Section 11.11: SGLang v0.5.20 Modules and Arguments

The following details come from the source code and documentation for [SGLang v0.5.20](https://github.com/sgl-project/sglang/tree/v0.5.20). The backend runtime is under `python/sglang/srt`.

**Frontend prompt call chain.** When the number of branches exceeds 1, `StreamExecutor.fork` first submits an `SglCommitLazy`. `RuntimeEndpoint` translates it into a `/generate` request with `max_new_tokens = 0`.

**The three backend components** (which communicate through ZMQ, as shown in `entrypoints/engine.py`):

| Component | Process | Responsibilities |
| --- | --- | --- |
| `TokenizerManager` | Main process, shared with the HTTP server | Tokenizes inputs and sends token IDs to the scheduler. Returns received text to the client |
| `Scheduler` | Child process | Receives requests, forms batches, executes forward passes, and processes results. Owns the prefix tree, GPU memory pool, and grammar manager |
| `DetokenizerManager` | Child process | Incrementally converts output token IDs back to text |

The three SGLang backend components. The four steps in the `Scheduler` main loop are `ingest_requests`, `get_next_batch_to_run`, `run_batch`, and `process_batch_result`, in that order. The default main loop is `event_loop_overlap`. `FutureMap` keeps the next batch's input tokens on the GPU.

**Three tables.** The `RadixAttention` class in the source (`layers/radix_attention.py`) is simply the model's attention layer. It delegates computation to backends such as FlashInfer, FlashAttention, and Triton. Prefix reuse logic resides in `mem_cache/`. The KV pool, `MHATokenToKVPool`, has a `k_buffer[N + page_size, n_kv, d_h]` and a matching `v_buffer` for each layer. The extra page is a placeholder. `req_to_token` (owned by `ReqToTokenPool`, int32, `[num_requests + 1, max_context_length]`) is a block table with a block size of 1. In `RadixCache` (`radix_cache.py`), each `TreeNode` stores `key` (a token segment), `value` (int64 slot indices), `children`, `lock_ref`, and `last_access_time`. A copy backed up to host memory is recorded in `host_value`. Tree operations correspond to `match_prefix`, `_split_node`, `insert`, `inc_lock_ref`/`dec_lock_ref`, `cache_unfinished_req`, `cache_finished_req`, and `evict`. The counters for evictable and protected entries are `evictable_size_` and `protected_size_`.

The default factory in v0.5.20 returns `UnifiedRadixCache`, which puts three cache types on the same tree: full attention, sliding windows, and Mamba state. `RadixCache` in `radix_cache.py` handles only full attention. At under a thousand lines, it is a good starting point for reading the implementation.

**Page size.** Enabling FlashMLA forces `page_size` to 64. TensorRT-LLM's MLA backend accepts only 32 or 64. When the page size exceeds 1, `RadixKey.page_aligned` truncates the key to a whole number of pages.

**Eviction policies and keys.** `--radix-eviction-policy` accepts `lru` (default), `lfu`, `slru`, and `priority`. They differ only in the heap's sort key. `lru` uses `last_access_time`, and `lfu` uses `(hit_count, last_access_time)`. `slru` puts nodes whose hit count reaches the threshold (default 2) into the protected segment. `RadixKey.extra_key` isolates keys. Requests using LoRA append the adapter ID to it. Multitenant deployments also have `cache_salt`. `--enable-hierarchical-cache` enables hierarchical caching (HiCache). External storage additionally requires `--hicache-storage-backend`.

**Ordering policies.** `--schedule-policy` defaults to `fcfs`. Cache-aware policies include `lpm`, `dfs-weight`, and `hrrn`. Cache-unaware policies include `fcfs`, `lof`, `random`, and `routing-key`. The command line also accepts `priority`, but the scheduler in this version does not recognize it and raises an error at initialization. For priority queuing, use `fcfs` or `lof` with `--enable-priority-scheduling`. With `lpm` or `hrrn`, the scheduler falls back to `fcfs` for the current iteration if the waiting queue exceeds 128 requests. The within-batch prefix check has a threshold of 32 tokens, and only these two policies use its result.

**Admission and retraction constants.** `PrefillAdder` tracks admission accounting (`--max-prefill-tokens` defaults to 16,384, with `--chunked-prefill-size` as a separate setting). The reservation factor `ρ`, or `new_token_ratio`, starts at `0.7 × schedule_conservativeness`, capped at 1. It decreases linearly on each decode step without retractions, reaching 0.14 times its initial value after 600 steps. The balance calculation caps `max_new_tokens` at 4,096 and adds one extra page for a new request. When `check_decode_mem` detects insufficient slots, `retract_decode` retracts requests. The default `--retraction-policy length` retracts requests with the fewest generated tokens first. After a retraction, the scheduler reestimates `ρ` as `(total_generated_tokens + 20 × num_requests) ÷ (total_max_new_tokens + 1)` and replaces the old value directly.

**Structured outputs.** `--grammar-backend` accepts `xgrammar` (default), `outlines`, `llguidance`, and `none`. `GrammarManager` looks up the compilation cache using `(type, grammar_string)` as the key. On a miss, it delegates compilation to a thread pool and places the request in `grammar_queue`. `SamplingBatchInfo.update_regex_vocab_mask` allocates the mask. After sampling, `grammar.accept_token` advances the state. With overlapping scheduling, sampling is deferred until `launch_batch_sample_if_needed`. Grammar objects still define `try_jump_forward` and `jump_and_retokenize`, but there are no call sites outside the `constrained/` directory.

**Key launch arguments.**

| Launch argument | Default | Corresponding mechanism |
| --- | --- | --- |
| `--disable-radix-cache` | Off | Disables the prefix tree and releases all slots when a request finishes |
| `--page-size` | 1 | Granularity of the KV pool and tree |
| `--radix-eviction-policy` | `lru` | Sort key for the eviction heap |
| `--enable-hierarchical-cache` | Off | Keeps a K/V backup in host memory |
| `--hicache-storage-backend` | None | Third-tier external storage shared across instances |
| `--schedule-policy` | `fcfs` | Waiting queue order |
| `--schedule-conservativeness` | 1.0 | Coefficient for the initial value of `ρ` |
| `--chunked-prefill-size` | Automatically determined by hardware | Chunk length for chunked prefill. −1 disables it |
| `--enable-mixed-chunk` | Off | Batches chunked prefill and decode together |
| `--mem-fraction-static` | Automatically determined by GPU memory | Fraction of GPU memory occupied by weights and the KV pool |
| `--disable-overlap-schedule` | Off | Disables overlapping scheduling |
| `--grammar-backend` | `xgrammar` | Constrained decoding backend |

Key launch arguments for SGLang v0.5.20.

### Section 11.13: vLLM Benchmark Arguments and Metric Names

**Benchmarking.** `vllm bench serve` uses `--request-rate` to specify the arrival rate. Arrivals follow a Poisson process by default, and `--burstiness` controls burstiness. With the default `--request-rate` of `inf`, all requests arrive simultaneously, measuring maximum throughput. `--max-concurrency` sets the closed-loop concurrency cap.

**Metrics worth retaining over time from the `/metrics` endpoint.**

- Gauges: `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc`.
- Counters: `vllm:num_preemptions`, `vllm:prefix_cache_queries` and `vllm:prefix_cache_hits` (hits divided by queries gives the hit rate), `vllm:prompt_tokens`, `vllm:generation_tokens`.
- Histograms: `vllm:time_to_first_token_seconds`, `vllm:inter_token_latency_seconds`, `vllm:request_time_per_output_token_seconds`, `vllm:request_queue_time_seconds`, `vllm:e2e_request_latency_seconds`.
- Multimodal metrics: `vllm:mm_cache_queries` and `vllm:mm_cache_hits` track the frontend processor cache. The scheduler's `EncoderCacheManager` manages the encoder output cache.

**Guardrail products.** Rule-based tools include NeMo Guardrails, which uses Colang to describe conversation constraints. Classifier-based tools include Llama Guard (3-8B for text and 4-12B for multimodal inputs). Gateway products include LiteLLM and Kong.

<a id="impl-models-frontiers"></a>

### Sections 12.1.3 and 12.1.7: BERT Configuration Keys and Module Tree

The following table lists the Hugging Face `BertConfig` keys that determine tensor shapes. Values come from `config.json` for `google-bert/bert-base-uncased` and the corresponding large model weights.

| Item | Configuration key | BERT-Base | BERT-Large |
| --- | --- | ---: | ---: |
| Number of layers L | `num_hidden_layers` | 12 | 24 |
| Hidden width H | `hidden_size` | 768 | 1,024 |
| Number of attention heads A | `num_attention_heads` | 12 | 16 |
| Feedforward intermediate width | `intermediate_size` | 3,072 | 4,096 |
| Vocabulary size | `vocab_size` | 30,522 | 30,522 |
| Position table rows | `max_position_embeddings` | 512 | 512 |
| Segment embedding rows | `type_vocab_size` | 2 | 2 |

Configuration keys for the two BERT sizes. The paper describes a vocabulary of 30,000 WordPiece tokens. The released weights have a `vocab_size` of 30,522.

The `BertModel` module tree:

- Embeddings: `embeddings.{word,position,token_type}_embeddings` and `embeddings.LayerNorm`.
- Each layer: `encoder.layer[i].attention.self.{query,key,value}`, `encoder.layer[i].attention.output.dense`, `encoder.layer[i].intermediate.dense`, `encoder.layer[i].output.dense`.
- Sentence-level output: `pooler.dense`.
- Pretraining heads: The MLM head consists of `cls.predictions.transform.dense`, `cls.predictions.transform.LayerNorm`, and `cls.predictions.decoder` (weights shared with the token embedding, plus a `[30522]` bias). The NSP head is `cls.seq_relationship`.

### Section 12.2.1: Configuration Differences Between RoBERTa and BERT

`RobertaModel` and `BertModel` have the same module tree structure. Only three configuration values that determine tensor shapes differ: `vocab_size=50265`, `type_vocab_size=1`, and `max_position_embeddings=514`. In addition, `layer_norm_eps` is 1e-5, compared with 1e-12 for BERT. The value 514 is intentional. Position numbering starts at `padding_idx + 1`, so the first two IDs are already taken. The BERT paper calls its tokenization method WordPiece. The RoBERTa paper describes it as “a character-level BPE vocabulary of size 30K.” Both refer to the same 30,522-row table.

### Section 12.2.2: ALBERT Configuration Keys

The configuration keys for `AlbertModel` are `embedding_size=128` (E), `num_hidden_groups=1` (number of sharing groups), and `inner_group_num=1`. The `E → H` projection is named `embeddings.embedding_hidden_mapping_in`. The `vocab_size` is 30,000, compared with BERT's 30,522.

### Section 12.2.3: ELECTRA Class Names and Released Configurations

The discriminator is `ElectraForPreTraining` (its binary classification head is `discriminator_predictions`), and the generator is `ElectraForMaskedLM`. The discriminator has no vocabulary output head. Using it for MLM requires attaching the latter's head separately. `google/electra-base-discriminator` has a `hidden_size` of 768. The corresponding `google/electra-base-generator` has a width of 256, or 1/3, within the paper's recommended range of 1/4 to 1/2. Both have an `embedding_size` of 768, consistent with sharing token embeddings between the generator and discriminator. `google/electra-small-discriminator` sets `embedding_size` to 128 and `hidden_size` to 256, using ALBERT's embedding factorization.

### Sections 12.3.2–12.3.4: Longformer and BigBird Configuration Keys, Position Tables, and Fallback Thresholds

- **Longformer.** `LongformerConfig.attention_window` is a list with one value per layer. All 12 layers in the released weights use 512. The forward pass also accepts `global_attention_mask` to specify which positions use global attention. Global attention has a separate set of projections, `Q_g / K_g / V_g`, learned independently of the window attention projections `Q_s / K_s / V_s`. The released configuration sets `max_position_embeddings` to 4,098, two rows beyond 4,096, following RoBERTa's position offset convention. The 4,096 rows come from copying the original 512 rows 8 times. Within each copy, adjacent position embeddings match the original table. Only the 7 boundaries between copies are discontinuous.
- **Three Longformer implementations.** The pure PyTorch loop implementation saves GPU memory but is very slow and serves only for testing. The chunked implementation supports attention without dilation and is used for pretraining and fine-tuning. A custom CUDA kernel generated with TVM was used in language modeling experiments. The paper's autoregressive language modeling experiments also used windows that grew with layer depth and dilation on a few heads. Neither feature was used in the pretrained encoder. The receptive field `L × w` reported in the paper approximates the combined width on both sides, rather than the propagation distance in one direction.
- **BigBird.** `BigBirdConfig.attention_type` accepts `"block_sparse"` or `"original_full"`, together with `block_size` and `num_random_blocks`. `google/bigbird-roberta-base` uses `block_size = 64`, `num_random_blocks = 3`, `max_position_embeddings = 4096`, and `vocab_size = 50358`. The paper's BigBird-itc variant, which designates some existing sequence tokens as global tokens, uses `g = 2 × b` global tokens and a window of `w = 3 × b`, where `b` is the block size.
- **Fallback threshold.** The `transformers` implementation requires a sequence length greater than `(5 + 2 × num_random_blocks) × block_size`, or 704 with the defaults. At or below that threshold, it prints a warning and switches `attention_type` back to `original_full`.

### Section 12.4.1: ModernBERT Configuration Keys

| Component | ModernBERT-base value | Configuration key |
| --- | --- | --- |
| Positional encoding | RoPE, θ = 160,000 for global layers and θ = 10,000 for local layers | `global_rope_theta`, `local_rope_theta` |
| Feedforward network | GeGLU, intermediate width 1,152, GLU up-projection width 2,304 | `intermediate_size` |
| Bias terms | Disabled everywhere except the final decoder linear layer | `attention_bias`, `mlp_bias`, `norm_bias` |
| Attention | One global layer every 3 layers. The others use a local sliding window of 128 tokens | `global_attn_every_n_layers`, `local_attention` |
| Number of layers | 22 | `num_hidden_layers` |
| Vocabulary size | 50,368 (a multiple of 64, including 83 reserved slots) | `vocab_size` |
| Sequence length | 8,192 | `max_position_embeddings` |
| Pooling | Mean (the configuration class defaults to `cls`) | `classifier_pooling` |

ModernBERT-base configuration keys, with values from `config.json` for `answerdotai/ModernBERT-base`. On loading, Transformers v5 converts the two θ values to `rope_parameters` and the global layer interval to `layer_types`. Global layers use FlashAttention 3, and local layers use FlashAttention 2 because FlashAttention 3 did not yet support sliding windows when the model was developed.

### Section 12.4.3: Pooling Configuration in sentence-transformers

`sentence-transformers` implements pooling as a separate module configured through `1_Pooling/config.json`. In the released `sentence-transformers/all-MiniLM-L6-v2` model, `pooling_mode_mean_tokens` is true and `pooling_mode_cls_token` is false. An L2 normalization module follows, making cosine similarity equivalent to the inner product. On classification data, Sentence-BERT concatenates two sentence vectors into `(u, v, |u − v|)` and applies softmax. On regression data, it optimizes cosine similarity directly.

### Section 13.1.6: Reasoning Token API Fields and Two Failure States

The following details follow the [OpenAI reasoning guide](https://developers.openai.com/api/docs/guides/reasoning). Field names and available levels may change with the API version.

- **Usage field.** The usage object's `output_tokens_details.reasoning_tokens` reports the number of reasoning tokens used by a request. They count toward output tokens.
- **Truncation status.** When generated tokens reach the context limit or `max_output_tokens`, the response status is `incomplete`. The model may have produced no visible tokens, yet input and reasoning tokens are still billed. The guide recommends initially reserving at least 25,000 tokens for reasoning and output.
- **Reasoning budget.** `reasoning.effort` offers several levels from `none` to `max`. It controls the reasoning budget rather than the type of strategy. Supported levels and defaults vary by model.

### Section 13.2.2: Llama 3 8B Configuration Fields, Modules, and Weight Shapes

The following table maps configuration fields to modules in Hugging Face's `LlamaDecoderLayer`. Weights are stored as `[output_dim, input_dim]`, the transpose of the `[rows, columns]` dataflow convention used in the main text.

| Field | Value | Corresponding module and weight shape |
| --- | ---: | --- |
| `num_hidden_layers` | 32 | `model.layers.0` through `.31` |
| `hidden_size` | 4,096 | Per-position vectors `x[T, 4096]` |
| `num_attention_heads` | 32 | `self_attn.q_proj.weight[4096, 4096]` |
| `num_key_value_heads` | 8 | `self_attn.k_proj.weight[1024, 4096]`, with the same shape for `v_proj` |
| `intermediate_size` | 14,336 | `mlp.gate_proj` and `up_proj` each have shape `[14336, 4096]`, with `down_proj[4096, 14336]` |
| `vocab_size` | 128,256 | `model.embed_tokens.weight[128256, 4096]` |
| `tie_word_embeddings` | `false` | Separate `lm_head.weight[128256, 4096]` |
| `rms_norm_eps` | 1e-05 | `input_layernorm` and `post_attention_layernorm` each have shape `[4096]` |
| `rope_theta` | 500,000 | Requires no parameters. Applied to q and k in every layer |
| `max_position_embeddings` | 8,192 | 131,072 starting with Llama 3.1 |

Mapping between Llama 3 8B configuration fields and module names. The 7B versions of Llama 1 and Llama 2 have an `intermediate_size` of 11,008, obtained by rounding $$\frac{8}{3} \times 4{,}096 = 10{,}922.67$$ up to a multiple of 256.

### Sections 13.4.1 and 13.4.3: BART's Mask Token and T5's Two Caches

- The BART paper writes the mask as `[MASK]`. The fairseq and Hugging Face implementations use the token `<mask>`.
- During generation, Hugging Face's `T5ForConditionalGeneration` stores encoder results in `encoder_outputs` for reuse across steps. It stores both decoder self-attention and cross-attention K/V in `past_key_values`, renamed `cache` in v5.24.0. `generate` computes `encoder_outputs` only at the first step.
- The `google-t5/t5-base` checkpoint contains three relative position bias tables, each with $$32 \times 12 = 384$$ values (32 relative distance buckets times 12 heads). The encoder has 1 table, and the decoder has 2. The decoder's second table belongs to cross-attention and is ignored as an extra key during loading.

<a id="impl-moe"></a>

### Section 14.2.1: Mapping the Six MoE Forward Steps to Frameworks

- Hugging Face Transformers implements DeepSeek-V3's MoE layer as `DeepseekV3MoE`. Its `gate` submodule handles steps 2 and 3 (scoring, sigmoid, top-k, and normalization), and `experts` handles step 5.
- In vLLM v0.29.0, the entry point is the factory function `FusedMoEFactory`. On the Triton path, `moe_align_block_size` sorts tokens by expert and aligns them into blocks (step 4), grouped GEMM kernels compute the experts (step 5), and the results are restored to token order and combined with their weights (step 6).
- Dropless implementations such as Megablocks use variable-length grouped GEMM. The kernel handles both permutation and variable lengths, without a capacity limit.

Relevant DeepSeek-V3 configuration keys (`config.json`): `hidden_size = 7168`, `intermediate_size = 18432` (dense FFNs in the first 3 layers), `moe_intermediate_size = 2048`, `n_routed_experts = 256`, `n_shared_experts = 1`, `num_experts_per_tok = 8`, `num_hidden_layers = 61`, and `first_k_dense_replace = 3`.

### Section 14.2.5: Execution-Side Load Balancing and Its SGLang Implementation

SGLang's Waterfill and LPLB come from [Improving DeepEP MoE Load Balance in SGLang with Waterfill and LPLB](https://www.lmsys.org/blog/2026-06-26-waterfill-lplb).

- **Waterfill** handles shared experts. A shared expert processes every token, so assigning it permanently to one GPU places an extra burden on that GPU. Waterfill turns the shared expert into a schedulable slot. Once the routed experts have been selected, it estimates the current load on each expert-parallel GPU and distributes shared expert work according to available capacity.
- **LPLB** (Linear-Programming-Based Load Balancer) handles redundant expert replicas. It solves a linear program for each layer and batch, splitting a logical expert's tokens among its physical replicas to minimize the peak load across GPUs. A conservation constraint ensures that it redistributes only existing traffic, creating or dropping no tokens.

Both methods preserve the router's top-k decisions. Waterfill changes only which GPU executes the shared expert. LPLB changes only which replica of the same logical expert receives each token. Outputs remain unchanged, so both methods can be enabled directly during inference. In the article's benchmark configuration (16 GPUs across two Hopper nodes, TP16-DP16-EP16), throughput improved by a single-digit percentage. LPLB requires redundant experts to be configured. Otherwise, it adds only overhead.

### Section 14.3.3: Constructor Arguments and Kernels in the Official Mamba Implementation

- In the `mamba_ssm` library, the four constructor arguments in `Mamba(d_model, d_state, d_conv, expand)` specify the block architecture's hyperparameters. Defaults are `d_state = 16`, `d_conv = 4`, and `expand = 2`. The scan kernel is `selective_scan_fn`.
- In the paper, $$f_\Delta$$ first projects to 1 dimension and then broadcasts to all channels. The official implementation generalizes this single dimension to a low-rank projection of width `dt_rank`.
- `mamba_simple.py` expresses causal convolution and SiLU on one line: `x = self.act(self.conv1d(x)[..., :seqlen])`.

### Section 14.3.7: State Shapes in Qwen3.5 Linear Layers

In Transformers, the recurrent state of `Qwen3_5MoeGatedDeltaNet` has shape `[batch, linear_num_value_heads, linear_key_head_dim, linear_value_head_dim]`. Each value head has one `[128, 128]` matrix. With 64 value heads per layer, each layer holds `64 × 128 × 128 = 1,048,576` values. Across 45 layers, the total is 47,185,920 values (about 90 MiB in BF16), independent of sequence length. Since `linear_num_key_heads = 16` is smaller than `linear_num_value_heads = 64`, the implementation broadcasts Query and Key using a fourfold `repeat_interleave`. This applies GQA-style sharing to linear layers, saving projection parameters while leaving state size unchanged.

### Section 14.4.4: Where Placeholder Replacement Occurs

In the LLaVA family, after the embedding lookup produces `inputs_embeds`, the host code replaces the rows corresponding to `<image>` placeholders with visual features from the projector. Qwen2-VL encloses the visual segment between `<|vision_start|>` and `<|vision_end|>`.

### Section 14.5.2: Source of the Qwen3 Chat Template

The six steps in Section 14.5.2 correspond to Jinja branches in `chat_template` in Qwen3's `tokenizer_config.json`. `<tool_call>` and `</tool_call>` are two added tokens in `added_tokens_decoder`, each with `special` set to `false`. Only control tokens such as `<|im_start|>` and `<|im_end|>` are marked `true` in that file.

### Section 14.5.6: MCP Message Fields and Transports

- Tool discovery uses `tools/list`. Each returned tool includes `name`, `description`, and `inputSchema`. Invocation uses `tools/call` with `name` and `arguments`. In the response, `content` contains the result, and `isError` indicates whether the tool itself encountered an error. Messages use JSON-RPC 2.0.
- The two standard transports are standard input/output (stdio) and Streamable HTTP. Streamable HTTP replaced the earlier HTTP+SSE transport, which is now deprecated. The specification retains a section on backward compatibility. Authorization is optional. HTTP-based transports should follow the OAuth 2.1 flow in the specification, while stdio should read credentials from the environment. Revision numbers and field sets evolve with the specification. Consult the current revision of the [specification](https://modelcontextprotocol.io/specification/latest).

### Section 14.7.3: Configuration Fields for Long Contexts

- In Hugging Face model configurations, `rope_scaling` (part of `rope_parameters` starting with Transformers v5) describes the context extension scheme. See the entries for Sections 4.3.5 and 4.3.6 in this appendix for the individual fields.
- `num_attention_heads` and `num_key_value_heads` determine the maximum degree of Ulysses sequence parallelism (no more than the number of KV heads without KV replication) and the KV bytes per token ([Section 10.2](../10_inference_optimization/10.2_kv_cache.md)).
- vLLM's `max_model_len` is the maximum permitted length of a single request. At startup, the engine checks that the KV pool can accommodate at least one request of that length and uses it to report maximum concurrency in the logs. KV memory is allocated in pages according to actual length ([Section 11.4](../11_serving/11.4_kv_memory_management.md)). The reported concurrency assumes every request reaches maximum length.

### Section 14.8.6: TransformerLens Hook Names and Shapes

TransformerLens 3.0 introduced `TransformerBridge.boot_transformers("gpt2")` as the recommended way to load a model, and 4.0 removed the older `HookedTransformer`. In both, `run_with_cache` caches all intermediate activations in a single forward pass. Retrieve them by hook name. Version 4.0 keeps the following names as aliases:

- `blocks.{l}.hook_resid_pre`, `hook_resid_mid`, `hook_resid_post`: Three positions in the residual stream, with shape `[batch, pos, d_model]`.
- `blocks.{l}.attn.hook_pattern`: Attention weights after softmax, with shape `[batch, head_index, query_pos, key_pos]`. This hook alone is sufficient to detect induction heads.
- `blocks.{l}.attn.hook_z`: The context read out by each head, with shape `[batch, pos, head_index, d_head]`.

Related resources include SAELens for training and analyzing SAEs, nnsight for intervention experiments, and Gemma Scope for publicly available SAE weights.
