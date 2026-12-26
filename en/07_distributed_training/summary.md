## Chapter Summary

**To choose a form of parallelism, consider how many bytes it sends and whether that communication can overlap with computation, then place it on a link with suitable bandwidth.**

Table 7-22 summarizes what each technique partitions, what it costs in communication, and which links suit it.

| Technique | What it partitions or reduces | Communication cost | Can communication overlap with computation? | Where to place it in the interconnect hierarchy |
| --- | --- | --- | --- | --- |
| Data parallelism (DP) | Data per GPU (model states remain unpartitioned) | One gradient AllReduce per step, about $$2\Psi$$ per GPU (hierarchical when a node has several GPUs in the group) | Yes, with the backward pass | Outermost level, across nodes |
| ZeRO-1/2 | Optimizer states and gradients | $$2\Psi$$ with one microbatch ($$3\Psi$$ if ZeRO-1 uses AllReduce) | Yes | Outermost level |
| ZeRO-3/FSDP | Parameters as well | $$3\Psi$$ with one microbatch, $$3m\Psi$$ when accumulating $$m$$ microbatches and resharding after each | With prefetching, but not with a single NIC and small batches | Preferably within a node. Use HSDP if the model fits with 8-way sharding |
| Tensor parallelism (TP) | Parameters, computation, and most activations in each layer | 4 activation AllReduces per layer ($$8\frac{t-1}{t}sbh$$ elements per GPU) | Very little | High-bandwidth NVLink domain (8-GPU node or NVL72) |
| Sequence parallelism (SP) | LayerNorm and dropout activations that TP leaves unpartitioned | Same byte count, with AllReduce split into Reduce-Scatter and All-Gather | Same as tensor parallelism | High-bandwidth NVLink domain |
| Context parallelism (CP) | Attention activations and computation along the sequence dimension | Ring passes $$K, V$$ (linear in $$s$$). Ulysses uses All-to-All (falls as $$1/c$$ but is limited by the head count) | Ring can overlap for long sequences. Ulysses is on the critical path | Ulysses within the high-bandwidth domain, Ring across nodes |
| Expert parallelism (EP) | Routed expert weights and feedforward computation in MoE layers | Four All-to-Alls per layer, forward and backward (about $$4k\frac{e-1}{e}\cdot 2bsh$$ bytes) | Hard in a unidirectional pipeline, possible with DualPipe | High-bandwidth domain first. Across nodes, use node-limited routing and DualPipe |
| Pipeline parallelism (PP) | Number of layers per GPU | Point-to-point transfers at stage boundaries, one set of activations ($$2bsh$$ bytes) per transfer | Yes, at the cost of a bubble of $$(p-1)/m$$ | Across nodes |
| Activation recomputation | Activations | None. Extra computation is about 33% for full recomputation and at most 2.7% for selective (GPT-3 175B) | Not applicable | Not applicable |
| Activation offloading | Activations | Transfers between host and GPU | Requires a high-bandwidth interconnect and pipelined scheduling | Host interconnect (such as NVLink-C2C) |
| Mixed precision | Bit width of activations, communication, and computation | No extra communication, smaller messages | Not applicable | Not applicable |

Table 7-22: 5D parallelism and techniques for memory and precision.

- **Data parallelism (Section 7.1).** Averaging gradients weighted by valid tokens is equivalent to a large batch. Synchronizing 16.06 GB of gradients across 64 GPUs takes about 133 ms when 8 NICs per node share the traffic and 0.63 s when each ring uses only one NIC per node. The strictest limit is model state at 16 bytes per parameter. Even the 8B model requires 128.5 GB.
- **ZeRO and FSDP (Section 7.2).** Sharding optimizer states, gradients, and parameters in turn reduces model state per GPU to $$4\Psi + 12\Psi/K$$, $$2\Psi + 14\Psi/K$$, and $$16\Psi/K$$. The parameter All-Gather in ZeRO-3 is on the critical path and slows computation with a single NIC, small batches, or many accumulation steps.
- **Tensor and sequence parallelism (Section 7.3).** The MLP splits by column and then by row, and attention splits by head. The four AllReduces per layer are on the critical path. They take about 15% of compute time over NVLink and 139% over a single NIC, so tensor parallelism belongs within a high-bandwidth domain. Sequence parallelism divides the activations that TP cannot split by $$t$$ without adding bytes.
- **Pipeline and hybrid parallelism (Section 7.4).** The bubble costs $$(p-1)/m$$ of ideal compute time. 1F1B leaves it unchanged and only reduces activation sets from $$m$$ to at most $$p$$. Long sequences use CP, which pairs segments from both ends to balance causal computation. MoE models use EP, with node-limited routing, FP8 dispatch, and DualPipe to handle All-to-All.
- **Activation recomputation (Section 7.5).** In this example, one checkpoint per layer gives the lowest estimated memory peak and adds about one-third more computation. Selective recomputation discards the attention matrices that FlashAttention never saves. When comparing efficiency, check whether the figure is MFU or HFU and which peak is in the denominator.
- **Mixed precision (Section 7.6).** BF16 removes the need for loss scaling but not for FP32 master weights, so model state still takes 16 bytes per parameter. For FP8 and NVFP4, scaling granularity and accumulation precision matter most.
- **Checkpoints and fault tolerance (Section 7.7).** The optimal checkpoint interval is $$\sqrt{2\delta M}$$. Sharded, asynchronous saves shorten the pause $$\delta$$. Recording metadata by logical tensor allows recovery on a different topology. Hangs, slow nodes, and silent data corruption require timeouts, per-GPU monitoring, and comparisons across replicas.

Start with FSDP or HSDP, then add TP, CP/EP, and PP in that order if the model does not fit. For activations, use a fused attention kernel first, then recompute some or all layers if needed. Compute in BF16, keep master weights and optimizer states in FP32, and save sharded checkpoints asynchronously. Pretrained weights can only continue text. [Chapter 8](../08_alignment/README.md) covers how to teach the model to follow instructions and respond according to human preferences.

### Self-Test

After reading this chapter, you should be able to answer the following questions without consulting the text. If you get stuck, the references in parentheses point you to the relevant sections.

1. Two GPUs process 100 and 300 valid tokens, with loss sums of 250 and 600, respectively. What do you get if you average first on each GPU and then across GPUs? What do you get if you average over all tokens globally? Under DDP, what should each GPU backpropagate to obtain the gradient of the global token average? (Section 7.1.2 in [Section 7.1](7.1_data_parallel.md))
2. For pure DP on 64 GPUs in a rail-optimized cluster of 8 nodes × 8 GPUs, why is hierarchical AllReduce nearly 5 times as fast as a flat ring with a single NIC per GPU? When must DP across nodes be calculated as a flat ring at 50 GB/s per GPU? (Section 7.1.4 in [Section 7.1](7.1_data_parallel.md))
3. Llama 3 70B has 1,128.9 GB of model state, including 141.1 GB of 16-bit parameters. With `K = 128`, how much does each GPU store under ZeRO-2 and ZeRO-3? Why can ZeRO-2 never fit the model into the 80 GiB (about 85.9 GB) of a single H100, no matter how many GPUs you add? When a step accumulates $$m$$ microbatches, how many times the communication volume of DDP does ZeRO-3 need if it reshards after each one? (Sections 7.2.2 and 7.2.4 in [Section 7.2](7.2_zero.md))
4. Why must you partition the first linear layer of an MLP by column and the second by row? What does the rule “TP ≤ 8” assume? On a GB200 NVL72, what still limits the TP degree? (Sections 7.3.2 and 7.3.5 in [Section 7.3](7.3_model_tensor_parallel.md))
5. With `p = 8` and `m = 16`, what fraction of ideal compute time does the bubble represent? What fraction of total step time? DeepSeek-V3 trained on 2,048 GPUs with `PP = 16`, `EP = 64`, and `TP = 1`. What were its attention and expert DP degrees, and what did DualPipe cost in memory? (Sections 7.4.1, 7.4.3, and 7.4.6 in [Section 7.4](7.4_pipeline_hybrid.md))
6. Which term in the per-layer activation formula $$sbh(34 + 5as/h)$$ grows quadratically with sequence length? Selective recomputation repeats only forward attention. Why is the extra computation $$s/(18h)$$, and why is the paper’s ratio of $$1 + s/(6h)$$ conservative? (Sections 7.5.1 and 7.5.4 in [Section 7.5](7.5_activation_checkpointing.md))
7. Starting with weight `w = 1.0`, what value do you get after adding an update of `10⁻⁴` at each of 1,000 consecutive steps in FP16, BF16, and FP32, respectively? BF16 eliminates the need for loss scaling. Why does it still require FP32 master weights? (Sections 7.6.3 and 7.6.5 in [Section 7.6](7.6_mixed_precision.md))
8. With a cluster MTBF of 3 hours and a 30 s pause per save, what is the optimal checkpoint interval? At that interval, what percentage of time goes to saving checkpoints and redoing lost work combined? (Section 7.7.2 in [Section 7.7](7.7_checkpoint.md))

---

> 📝 **Found an error or have a suggestion?** Please open an [issue](https://github.com/yeasy/llm_internals/issues) or submit a [PR](https://github.com/yeasy/llm_internals/pulls).
