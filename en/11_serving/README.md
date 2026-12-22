# Chapter 11: Inference Engines and Production Deployment

In the model used throughout this chapter, each decoding step reads the weights once for the whole batch and the key and value (KV) entries once per request. For Llama 3 8B on an H100 with 1,000 tokens of context per request, each step reads `16.06 + 0.131 × B` GB. As batch size B increases from 1 to 32, the time per step rises only from 4.8 ms to 6.0 ms, while total throughput climbs from about 200 to about 5,300 tokens per second. Larger batches make each step slower, yet total throughput continues to rise. Engine design affects both throughput and latency. Continuous batching keeps the batch full. Paged KV management allows larger batches. Chunked prefill caps the duration of each step. Prefix reuse reduces both computation and storage. Quantization and multi-GPU execution change the curve’s two coefficients. The scheduler determines where on the curve the system operates.

Chapter 10 covered individual techniques such as KV caching, quantization, and speculative decoding. Moving from research to a product requires integrating them into a runtime that can serve hundreds or thousands of requests simultaneously. On the [technology map](../01_introduction/1.0_technology_map.md), this chapter connects inference execution, model serving, and the underlying resources. The worked examples throughout the chapter share a set of constants listed in [11.1.1](11.1_engines_overview.md). No prior knowledge of the relevant systems concepts is required. They are introduced where needed. [11.2.3](11.2_continuous_batching.md) covers paging and fragmentation in operating systems, [11.3.6](11.3_scheduler_loop.md) covers utilization in queueing theory, and [Section 9.4](../09_decoding/9.4_constrained.md) covers automata for constrained decoding. The companion [serving experiments in A.7](../appendix/a7_framework_recipes.md) explain how to run vLLM and SGLang locally, apply a common workload, and verify the metrics. The appendix also collects the implementation comparisons moved out of individual sections.

The fourteen sections fall into four groups, each organized around a question.

Mechanisms:

- Where would `model.generate()` run into bottlenecks if used directly in production? ([Section 11.1](11.1_engines_overview.md))
- When requests in the same batch generate outputs of vastly different lengths, how can short requests avoid waiting idly for long ones? ([Section 11.2](11.2_continuous_batching.md))
- Which requests participate in each round, and how many tokens does the engine process for each? When GPU memory runs short, which requests does it preempt, and how does it resume them? ([Section 11.3](11.3_scheduler_loop.md))
- How large is the KV pool? How does the engine allocate, share, and reclaim blocks? When the pool fills up, should the engine swap entries out or recompute them? ([Section 11.4](11.4_kv_memory_management.md))
- When two requests start with the same sequence of tokens, how does the engine find and reuse the KV entries for that sequence? ([Section 11.5](11.5_prefix_reuse.md))

Extensions:

- When dozens of LoRA adapters share one base model, how can the engine process them all in a single batch? ([Section 11.6](11.6_multi_lora_serving.md))
- How can the engine determine within a few milliseconds which tokens are currently valid and guarantee that the output conforms to the grammar? ([Section 11.7](11.7_constrained_decoding.md))
- How can a model be partitioned when it does not fit on one GPU? How much communication per token does each partitioning strategy require? ([Section 11.8](11.8_multi_gpu_inference.md))
- Prefill is compute-intensive, and decoding is memory-intensive. What resource mismatch arises when they share a GPU? ([Section 11.9](11.9_disaggregated_serving.md))

Case studies:

- What design decisions did vLLM and SGLang make when implementing these mechanisms? Where do their designs converge, and where do they diverge? ([Section 11.10](11.10_vllm_internals.md), [Section 11.11](11.11_sglang_internals.md). See [Appendix A.9](../appendix/a9_impl_reference.md#impl-inference-serving) for module names and launch parameters.)

Engineering:

- Which metrics should guide the choice among GPUs, TPUs, and other accelerators? ([Section 11.12](11.12_hardware.md))
- Which metrics tell you whether a production service performs well enough? ([Section 11.13](11.13_best_practices.md))
- How do CUDA and Triton kernels and NCCL communication implement tensor operations on GPUs? What overhead do kernel fusion and computational graphs each reduce? ([Section 11.14](11.14_gpu_software.md)) This section brings together the concepts of kernels, CUDA Graphs, and NCCL used earlier in the chapter. You can consult it as soon as you encounter these terms in earlier sections.
