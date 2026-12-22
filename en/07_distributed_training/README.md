# Chapter 7: Large-Scale Distributed Training

A single GPU lacks the memory and compute needed to train models with hundreds of billions of parameters. Distributed training divides the work across GPUs. Each approach partitions a different part of the workload, such as parameters, gradients, optimizer states, activations, or computation within a layer. The following sections compare the communication each approach requires, how much can overlap with computation, and which interconnect should carry the traffic.

- [Section 7.1](7.1_data_parallel.md): Why is averaging gradients across GPUs equivalent to training with a large batch?
- [Section 7.2](7.2_zero.md): How can we eliminate the redundancy of replicating model states on every GPU?
- [Section 7.3](7.3_model_tensor_parallel.md): If we split a layer’s weights across GPUs, what is the minimum number of communication operations per layer?
- [Section 7.4](7.4_pipeline_hybrid.md): If we partition the model by layer instead, how can we reduce the fraction of time lost to pipeline bubbles? What do context and expert parallelism cost in communication?
- [Section 7.5](7.5_activation_checkpointing.md): If activations still don’t fit, can we recompute them on demand instead of storing them?
- [Section 7.6](7.6_mixed_precision.md): Halving the bit width can speed up training. How do we handle gradient underflow?
- [Section 7.7](7.7_checkpoint.md): If the GPU count changes on restart, can we still reconstruct the states saved to disk?

This chapter repeatedly draws on one hardware fact. Within a node (one server), NVLink connects 8 GPUs at 450 GB/s per GPU in each direction. Between nodes, network interfaces provide 50 GB/s per GPU in each direction, a ninefold difference. In Sections 7.3 and 7.4, this gap determines which forms of parallelism to use within a node and which to use across nodes.

For hands-on practice, first complete the [training recovery experiment in A.6](../appendix/a6_practice_path.md), then follow [A.7](../appendix/a7_framework_recipes.md) to integrate DDP, FSDP2, and distributed training frameworks. Before scaling to more GPUs, verify loss normalization, restored state, and the single-GPU baseline.
