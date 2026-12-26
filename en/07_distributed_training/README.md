# Chapter 7: Large-Scale Distributed Training

Training is split across GPUs so that the model fits and runs faster. The price is that data must travel between GPUs. **Every form of parallelism trades communication for memory or speed.**

First, why the model does not fit. An H100 has a nominal 80 GB of memory (actually 80 GiB, or about 85.9 GB). The mixed-precision training state of Llama 3 8B already takes 128.5 GB, and that of the 70B model takes 1,129 GB, before counting activations for long sequences. Next, how expensive it is to move data. On a typical 8-GPU node, fourth-generation NVLink provides 450 GB/s per GPU in each direction. A 400 Gb/s network interface between nodes provides only 50 GB/s, a ninefold difference. Rack-scale interconnects such as GB200 NVL72 extend the high-bandwidth range from 8 GPUs to 72. This gap largely determines what to split, how to split it, and which links should carry the traffic.

Using one set of example models and one cluster, this chapter answers these questions:

- [Section 7.1](7.1_data_parallel.md): Why does placing a full copy of the model on each GPU speed up training, and how many GPUs can this use?
- [Section 7.2](7.2_zero.md): Storing the same model state on every GPU is wasteful. How can GPUs share it, and when should they not split everything?
- [Section 7.3](7.3_model_tensor_parallel.md): How are the weights of a single layer split across GPUs, and why does this usually stay within one node?
- [Section 7.4](7.4_pipeline_hybrid.md): When a model is split by layer into a pipeline, where does idle time come from? How do the forms of parallelism fit together?
- [Section 7.5](7.5_activation_checkpointing.md): When intermediate results from the forward pass do not fit, should they be recomputed or moved to host memory?
- [Section 7.6](7.6_mixed_precision.md): When training with 16 bits or fewer, what still needs 32 bits?
- [Section 7.7](7.7_checkpoint.md): With tens of thousands of GPUs, training is interrupted every few hours. How often should checkpoints be saved, and how does training recover?

For hands-on practice, first complete the [training recovery experiment in A.6](../appendix/a6_practice_path.md), then follow [A.7](../appendix/a7_framework_recipes.md) to integrate DDP, FSDP2, and distributed training frameworks. Before scaling to more GPUs, verify global token-level loss normalization, checkpoint recovery, and the single-GPU baseline.
