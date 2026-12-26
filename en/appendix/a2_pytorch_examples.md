## A.2 PyTorch Implementation Examples

This appendix implements the core components of a Transformer in PyTorch. Afterward, use [A.6](a6_practice_path.md) to check hand-computed gradients, verify that training resumes exactly where it left off, confirm KV cache equivalence, and check post-training objectives. Then use [A.7](a7_framework_recipes.md) to move to open-source training frameworks and inference services.

### Scaled Dot-Product Attention

The following function explicitly distinguishes three types of masks. `is_causal` enables causal attention, `key_padding_mask` uses Boolean values to mark valid key positions, and `attn_mask` accepts either a Boolean visibility mask or an additive bias mask.

An FP16 dot product can overflow even when the scaled score fits. For FP16 and BF16 inputs, this example computes dot products, softmax, and weighted sums in FP32, then returns the output and weights in the input dtype.

```python
import torch
import torch.nn.functional as F
import math

def scaled_dot_product_attention(Q, K, V, attn_mask=None, key_padding_mask=None, is_causal=False):
    """Scaled dot-product attention.

    In a Boolean mask, True means the position is visible. An additive mask
    is added directly to the attention scores.
    """
    if Q.dim() not in (3, 4) or K.dim() != Q.dim() or V.dim() != Q.dim():
        raise ValueError("Q, K, V must all be 3D (B, L, D) or 4D (B, H, L, D)")

    d_k = Q.size(-1)
    dtype = torch.float32 if Q.dtype in (torch.float16, torch.bfloat16) else Q.dtype
    with torch.autocast(device_type=Q.device.type, enabled=False):
        scores = torch.matmul(Q.to(dtype), K.to(dtype).transpose(-2, -1)) / math.sqrt(d_k)

    if is_causal:
        q_len, k_len = Q.size(-2), K.size(-2)
        causal = torch.ones(q_len, k_len, dtype=torch.bool, device=Q.device).tril(diagonal=k_len - q_len)
        scores = scores.masked_fill(~causal, float("-inf"))

    if attn_mask is not None:
        if attn_mask.dim() == 2:
            attn_mask = attn_mask.reshape((1,) * (scores.dim() - 2) + attn_mask.shape)
        elif attn_mask.dim() == 3 and scores.dim() == 4:
            attn_mask = attn_mask[:, None, :, :]
        elif attn_mask.dim() != scores.dim():
            raise ValueError("attn_mask must broadcast to attention scores")

        attn_mask = attn_mask.to(device=scores.device)
        if attn_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        else:
            scores = scores + attn_mask.to(dtype=scores.dtype)

    if key_padding_mask is not None:
        if key_padding_mask.shape != (Q.size(0), K.size(-2)):
            raise ValueError("key_padding_mask must be (batch, key_len)")
        if scores.dim() == 3:
            valid_keys = key_padding_mask[:, None, :]
        else:
            valid_keys = key_padding_mask[:, None, None, :]
        valid_keys = valid_keys.to(device=scores.device, dtype=torch.bool)
        scores = scores.masked_fill(~valid_keys, float("-inf"))

    fully_masked = torch.isneginf(scores).all(dim=-1, keepdim=True)
    safe_scores = scores.masked_fill(fully_masked, 0.0)
    attn_weights = F.softmax(safe_scores, dim=-1)
    attn_weights = attn_weights.masked_fill(fully_masked, 0.0)
    with torch.autocast(device_type=Q.device.type, enabled=False):
        output = torch.matmul(attn_weights, V.to(dtype))
    return output.to(Q.dtype), attn_weights.to(Q.dtype)
```

### Multi-Head Attention

Multi-head attention requires `d_model` to be divisible by the number of attention heads so that the projected tensors can be split evenly across heads.

```python
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, Q, K, V, attn_mask=None, key_padding_mask=None, is_causal=False):
        batch_size = Q.size(0)
        # Project the inputs and split them into heads
        Q = self.W_q(Q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(K).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(V).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        # Compute attention
        out, _ = scaled_dot_product_attention(
            Q, K, V,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            is_causal=is_causal,
        )
        # Combine the heads
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.W_o(out)
```

### Feedforward Network

The following code uses `nn` and `F` imported earlier to show a minimal position-wise feedforward network.

```python
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))
```

### RMSNorm

Following the formula in [Section 3.6](../03_components/3.6_layer_norm.md), RMSNorm divides the input by its root mean square without subtracting the mean, then multiplies the result by a learnable gain. Like `LlamaRMSNorm` in Hugging Face (see [A.9](a9_impl_reference.md)), the forward pass converts the input to `float32` to compute the mean square and the inverse square root, then converts back to the input precision. This avoids overflow and underflow of squares in FP16 and insufficient precision in BF16.

```python
class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x):
        # Compute the RMS in FP32: squares overflow easily in FP16, and BF16 has too few
        # significant bits. Then restore the dtype
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * inv_rms).to(dtype=x.dtype) * self.weight
```

PyTorch 2.4 and later also provide a built-in `nn.RMSNorm`. With the same `eps`, it gives the same results as the implementation above, so you can use one to check the other. Its default `eps` is the machine epsilon of the precision used for the computation. FP16 and BF16 inputs are upcast to FP32 first, so for them it is about $$1.2\times10^{-7}$$. Pass `eps` explicitly when comparing.

### Rotary Position Embeddings (RoPE)

Following [Section 4.3](../04_position_encoding/4.3_rope.md), the code precomputes a table of angles using $$\theta_i = 10000^{-2i/d}$$ and applies a two-dimensional rotation to each pair of adjacent dimensions in Q and K.

```python
def rope_frequencies(d, max_len, base=10000.0, device=None):
    """Precompute rotation angles for each position and each 2D subspace."""
    if d % 2 != 0:
        raise ValueError("RoPE requires an even head dimension")
    i = torch.arange(0, d, 2, dtype=torch.float32, device=device)   # 0, 2, ..., d-2
    theta = base ** (-i / d)                         # (d/2,), i.e., 10000^(-2j/d) (i = 2j)
    m = torch.arange(max_len, dtype=torch.float32, device=device)   # Positions 0, 1, ..., max_len-1
    angles = torch.outer(m, theta)                   # (max_len, d/2)
    return angles.cos(), angles.sin()

def apply_rope(x, cos, sin):
    """Apply RoPE to Q or K with shape (..., seq_len, d)."""
    if x.size(-1) % 2 != 0:
        raise ValueError("RoPE requires an even head dimension")
    if cos.size(0) < x.size(-2):
        raise ValueError("RoPE table is shorter than the sequence")
    x1, x2 = x[..., 0::2], x[..., 1::2]              # Each adjacent pair of dimensions forms a 2D subspace
    c = cos[: x.size(-2)].to(device=x.device, dtype=x.dtype)
    s = sin[: x.size(-2)].to(device=x.device, dtype=x.dtype)
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s                 # Apply a 2D rotation in each subspace
    out[..., 1::2] = x1 * s + x2 * c
    return out
```

The following code verifies the key property from Section 4.3. After rotation, attention scores depend only on relative position.

```python
d = 8
cos, sin = rope_frequencies(d, max_len=64)
q, k = torch.randn(1, d), torch.randn(1, d)
rot = lambda v, pos: apply_rope(v, cos[pos:pos + 1], sin[pos:pos + 1])

s1 = rot(q, 3) @ rot(k, 1).T    # Positions (3, 1), relative distance 2
s2 = rot(q, 23) @ rot(k, 21).T  # Positions (23, 21), still a relative distance of 2
print(torch.allclose(s1, s2, atol=1e-5))  # True: The score varies only with m-n
```

Note that production implementations such as those in Llama and Hugging Face typically pair dimensions from the first and second halves (`rotate_half`) instead of interleaving adjacent dimensions as shown here. The two layouts are mathematically equivalent and differ only by a fixed permutation of dimensions. Trained weights are tied to a specific layout, however, so you cannot mix the two when porting weights.

### Modern Decoder Block

The preceding sections implement the multi-head attention and two-matrix feedforward network of the original Transformer. Since 2023, widely used open-weight decoders such as Llama 3, Mistral, and Qwen have generally switched to **pre-layer RMSNorm, grouped-query attention (GQA), RoPE, and SwiGLU** and removed the biases from most linear layers. See [Section 3.7](../03_components/3.7_full_architecture.md) and [Section 13.2](../13_decoder_models/13.2_llama.md).

The following implementation reuses `RMSNorm`, `apply_rope`, and `scaled_dot_product_attention` from above to assemble a minimal decoder block that supports both a full forward pass and incremental decoding with a cache:

```python
class SwiGLU(nn.Module):
    """Gated feedforward network with three matrices and no biases."""

    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class GroupedQueryAttention(nn.Module):
    """Grouped-query attention with a RoPE position offset and an incremental KV cache."""

    def __init__(self, d_model, n_heads, n_kv_heads):
        super().__init__()
        if d_model % n_heads != 0 or n_heads % n_kv_heads != 0:
            raise ValueError("d_model must be divisible by n_heads, and n_heads by n_kv_heads")
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.d_h = d_model // n_heads
        self.w_q = nn.Linear(d_model, n_heads * self.d_h, bias=False)
        self.w_k = nn.Linear(d_model, n_kv_heads * self.d_h, bias=False)
        self.w_v = nn.Linear(d_model, n_kv_heads * self.d_h, bias=False)
        self.w_o = nn.Linear(n_heads * self.d_h, d_model, bias=False)

    def forward(self, x, cos, sin, kv_cache=None, start_pos=0):
        bsz, seq_len, _ = x.shape
        q = self.w_q(x).view(bsz, seq_len, self.n_heads, self.d_h).transpose(1, 2)
        k = self.w_k(x).view(bsz, seq_len, self.n_kv_heads, self.d_h).transpose(1, 2)
        v = self.w_v(x).view(bsz, seq_len, self.n_kv_heads, self.d_h).transpose(1, 2)

        # Use only the angles for [start_pos, start_pos + seq_len) so that cached decoding
        # continues at the correct positions
        cos_slice = cos[start_pos : start_pos + seq_len]
        sin_slice = sin[start_pos : start_pos + seq_len]
        q = apply_rope(q, cos_slice, sin_slice)
        k = apply_rope(k, cos_slice, sin_slice)

        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)
        new_cache = (k, v)

        # Repeat K and V within each group to match the number of Q heads. This is for
        # teaching. Production kernels such as FlashAttention read K and V by group
        # without creating copies in GPU memory. In PyTorch,
        # F.scaled_dot_product_attention(..., enable_gqa=True) also passes grouped K and V
        # directly to the fused CUDA backends. The math backend still makes the copies.
        if self.n_rep > 1:
            k_full = k.repeat_interleave(self.n_rep, dim=1)
            v_full = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_full, v_full = k, v

        # This calls the scaled_dot_product_attention defined above. Its causal mask uses
        # diagonal = k_len - q_len to align with the lower-right corner, which supports
        # chunked prefill. The native F.scaled_dot_product_attention(..., is_causal=True)
        # aligns with the upper-left corner. With a nonempty kv_cache and seq_len > 1,
        # it would mask past positions incorrectly, so pass an explicit mask instead.
        out, _ = scaled_dot_product_attention(q, k_full, v_full, is_causal=(seq_len > 1))
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.d_h)
        return self.w_o(out), new_cache


class ModernDecoderBlock(nn.Module):
    """Llama-style decoder block with pre-normalization."""

    def __init__(self, d_model, n_heads, n_kv_heads, d_ff, eps=1e-5):
        super().__init__()
        self.attn_norm = RMSNorm(d_model, eps=eps)
        self.attn = GroupedQueryAttention(d_model, n_heads, n_kv_heads)
        self.ffn_norm = RMSNorm(d_model, eps=eps)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x, cos, sin, kv_cache=None, start_pos=0):
        attn_out, new_cache = self.attn(
            self.attn_norm(x), cos, sin, kv_cache=kv_cache, start_pos=start_pos
        )
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_cache
```

Two details need attention. First, RoPE must slice the angle table by `start_pos`. Otherwise, token-by-token decoding rotates every new token as if it were at position 0, and the results are wrong. Second, the cache stores the tensors for the `n_kv_heads` groups without copies and copies them within each group only just before the attention calculation. This preserves the cache savings of GQA. The code handles batches of equal-length sequences without padding. Production engines also need paged block tables and fused attention kernels (see [Section 10.3](../10_inference_optimization/10.3_flash_attention.md) and [Section 11.4](../11_serving/11.4_kv_memory_management.md)).

### Complete Experiment: Training, Saving, Loading, and Generation

The `examples/tiny_gpt.py` script in the source code for LLM Internals combines the preceding components into a tiny GPT that can train on a CPU. It has 2 layers with 2 attention heads each, a model dimension of 32, and a head dimension of 16. The model uses learnable positional embeddings, pre-LayerNorm, causal self-attention, GELU feedforward networks, and residual connections. Each layer has its own parameters. The model learns the Q/K/V projections during training and uses no identity transformations for them.

**The goal of this experiment is to understand the full training loop, not to train a general-purpose language model.** The dataset contains just four strings: `1+1=2。`, `1+2=3。`, `2+2=4。`, and `2+3=5。`. Each character is a token, and `<eos>` marks the end of a sequence. All four strings are used for training. There is no validation set. Correct generation shows only that the model has memorized these examples. It does not establish that the model can solve unseen addition problems.

#### 1. Prepare Inputs and Targets

For `2+3=5。`, first append the end-of-sequence token, then offset the input and target sequences by one token.

```text
Original: 2   +   3   =   5   。   <eos>
Input:    2   +   3   =   5   。
Target:   +   3   =   5   。  <eos>
```

Each input position predicts the next token. For example, the output at `=` predicts `5`, and the output at `5` predicts `。`. The causal mask prevents each position from reading inputs to its right. Even when the model processes the entire sequence at once during training, it cannot see the answer it must predict.

All four strings have the same length, so they form a single batch without padding. The vocabulary contains 9 tokens: the end-of-sequence token, `+`, the digits `1` through `5`, `=`, and `。`.

#### 2. Run the Forward Pass and Update Parameters

```text
Input token IDs [4, 6]
    ↓ Token embeddings + positional embeddings
Token vectors [4, 6, 32]
    ↓ Layer 1: Normalization → two-head attention → residual addition → normalization → MLP → residual addition
Intermediate vectors [4, 6, 32]
    ↓ Layer 2: Repeat the same structure with a separate set of parameters
Intermediate vectors [4, 6, 32]
    ↓ Final normalization + projection onto the vocabulary
Vocabulary scores at each position [4, 6, 9]
    ↓ Compute cross-entropy against target IDs [4, 6]
Scalar loss → backpropagation → gradient clipping → AdamW parameter update
```

In these shapes, `4` is the number of examples, `6` is the number of tokens per input, `32` is the dimension of each token representation, and `9` is the vocabulary size. In each layer, Q, K, and V each have shape `[4, 2, 6, 16]` after splitting into heads. The attention matrix has shape `[4, 2, 6, 6]`. Combining the two heads restores the shape to `[4, 6, 32]`.

Let $$p_{b,t}$$ denote the probability the model assigns to the correct target token at position $$t$$ in example $$b$$. The loss for this batch is

$$
\mathcal{L}=-\frac{1}{4\times 6}\sum_{b=1}^{4}\sum_{t=1}^{6}\log p_{b,t}.
$$

The higher the probability of the correct target, the lower the loss at that position. The `cross_entropy` function accepts raw scores and performs the necessary calculations internally. Do not apply softmax to `logits` beforehand. The following is the main loop from the full script, which defines `training_batch`, `TinyGPT`, and `adamw_param_groups`. The last one exempts normalization parameters, biases, and embeddings from weight decay.

```python
inputs, targets = training_batch()
model = TinyGPT()
optimizer = torch.optim.AdamW(adamw_param_groups(model, weight_decay=0.01), lr=0.003)
model.train()
for step in range(200):
    optimizer.zero_grad(set_to_none=True)  # Clear gradients from the previous update
    logits = model(inputs)               # [4, 6, 9]
    loss = F.cross_entropy(
        logits.reshape(-1, len(VOCAB)),  # [24, 9]: Predictions for 24 positions
        targets.reshape(-1),            # [24]: Correct token ID at each position
    )
    loss.backward()                     # Compute the loss gradient for each parameter
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()                     # Update parameters using the gradients
```

Each update uses all four training examples. Keep training and generation distinct. Training computes the loss at all positions simultaneously. Generation uses only the scores at the last position to select the next token.

#### 3. Run, Save, and Reload the Model

Run the following commands from the book’s source directory. They install the dependencies in an isolated environment. No pretrained model or dataset download is required. The example was tested with Python 3.11 and PyTorch 2.8.0.

```bash
python3.11 -m venv /tmp/llm-training-env
/tmp/llm-training-env/bin/python -m pip install torch==2.8.0 numpy
/tmp/llm-training-env/bin/python examples/tiny_gpt.py --checkpoint /tmp/tiny-gpt.pt
```

One CPU run produced the following output. The last few digits of the loss may vary slightly across environments.

```text
loss: 2.3766 -> 0.1184
generation: 2+3=5。
```

The training loss in this example cannot reach zero. For instance, two examples start with `1+`, but the next token is `1` in one and `2` in the other. The prefix alone does not tell the model which token is the target for the current example.

The script saves the parameters and vocabulary, creates a new model, loads the parameters, and runs generation. The following command loads the model without training it. If the checkpoint path already exists, the training command refuses to overwrite it. Use a new path instead.

```bash
/tmp/llm-training-env/bin/python examples/tiny_gpt.py --checkpoint /tmp/tiny-gpt.pt --load-only
```

The script saves parameters through `state_dict` and loads them with `weights_only=True`. The file is intended for inference in this example. It omits the optimizer state, so it cannot resume training exactly where it left off. Load files only from trusted sources. For details on saving and loading models, see the [official PyTorch tutorial](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html).

#### 4. Observe Token-by-Token Generation

```text
Input "2+3="    → Scores at the last position → Select "5"
Input "2+3=5"   → Scores at the last position → Select "。"
Input "2+3=5。" → Scores at the last position → Select <eos> → Stop
```

Each iteration passes the input through both layers before selecting one new token. The script appends that token to the input and starts the next iteration. During generation, the script uses `eval()` and `no_grad()` and leaves the parameters unchanged. It selects tokens greedily and stops when it encounters the end-of-sequence token, reaches the sequence length limit, or generates the maximum number of new tokens.

To keep the code easy to follow line by line, this experiment recomputes the full prefix at every iteration and **does not implement a KV cache**. It only illustrates autoregressive dependencies. Efficient decoding uses a cache, and each step takes only the latest token as input. See [Section 3.8](../03_components/3.8_gpt_inference_flow.md) for details.

The accompanying tests check the target offset, causal masking, parameter updates, loss reduction, output consistency before and after saving, and generation results.

```bash
/tmp/llm-training-env/bin/python -m unittest tests.test_tiny_gpt -v
```
