# Chapter 10: Inference Optimization from First Principles

Two quantities determine the cost of inference. How many bytes must the model read from GPU memory per token, and how many tokens can it produce per read? When decoding a single request, each step reads all the weights and the existing KV data for a single row of output, so memory bandwidth is the limit. During prefill, one read of the weights serves the entire prompt, so compute is the limit. For single-request decoding of Llama 3 8B in BF16 on an H100, reading the 16 GB of weights takes about 4.8 ms, while the computation takes only 0.016 ms. The compute units wait for data more than 99% of the time.

Quantization, pruning, and KV compression reduce the number of bytes read. Batching and speculative decoding let each read serve more tokens. FlashAttention reduces transfers between on-chip memory and GPU main memory. KV caching avoids redundant computation.

This chapter answers five questions in turn:

- What limits inference, compute or memory access? Why does the answer differ for prefill and decode? ([Section 10.1](10.1_bottleneck.md))
- What makes the KV cache worth the substantial GPU memory and bandwidth it consumes? ([Section 10.2](10.2_kv_cache.md))
- Why is computing attention still slow after compressing K and V? ([Section 10.3](10.3_flash_attention.md))
- How do the trade-offs differ between reducing the bit width of each value and reducing the number of parameters? ([Section 10.4](10.4_quantization.md), [Section 10.5](10.5_pruning_distillation.md))
- Can each forward pass produce more tokens without changing a single weight? ([Section 10.6](10.6_speculative_decoding.md))

On a first reading, you can focus on the conclusions about idle time during execution in Section 10.1.4 and how FlashAttention adapts to new hardware in Sections 10.3.4 and 10.3.6. Sequence parallelism in Section 10.3.5 extends the same tiling strategy to multiple GPUs. [Section 14.7](../14_future_trends/14.7_long_context.md) gives the full cost analysis.
