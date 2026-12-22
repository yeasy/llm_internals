## Chapter Summary

The same two examples, Llama 3 8B and 70B on 512 H100 GPUs, illustrate the savings, costs, and limits of each technique.

| Technique | What it partitions or reduces | Communication cost | Can communication overlap with computation? | Where to place it in the interconnect hierarchy |
| --- | --- | --- | --- | --- |
| Data parallelism | Data per GPU (model states remain unpartitioned) | One gradient AllReduce per step, about 2Ψ per GPU | Yes, hidden behind the backward pass | Outermost level, across nodes |
| ZeRO-1/2 | Optimizer states and gradients | Same as data parallelism, 2Ψ | Yes | Outermost level |
| ZeRO-3/FSDP | Parameters as well | 3Ψ, with the extra parameter All-Gather on the critical path | With prefetching, but small per-GPU batches leave too little computation to hide it | Preferably within a node. Use HSDP if the model fits with 8-way sharding |
| Tensor parallelism | Parameters, computation, and most activations in each layer | 4 activation AllReduces per layer | Very little | NVLink within a node |
| Sequence parallelism | Activations that tensor parallelism leaves unpartitioned | Same byte count, with AllReduce split into two steps | Same as tensor parallelism | Within a node |
| Pipeline parallelism | Number of layers per GPU | Point-to-point transfers at stage boundaries, one set of activations per transfer | Yes, at the cost of pipeline bubbles | Across nodes |
| Activation recomputation | Activations | None, but requires about one-third more computation | Not applicable | Not applicable |
| Activation offloading | Activations | Transfers between host and GPU | Worthwhile only if computation can hide the transfers | Host interconnect |
| Mixed precision | Bit width of activations, communication, and computation | No extra communication, smaller messages | Not applicable | Not applicable |

**GPU memory limits data parallelism.** When all GPUs use the same denominator, the average gradient exactly equals the gradient of the full batch. The bandwidth term for ring AllReduce is independent of the GPU count, so it scales to thousands of GPUs. The communication-to-computation ratio depends only on per-GPU compute throughput, link bandwidth, and tokens per GPU per step. It is independent of model size and was about 16% in the example above. Model states impose the hard limit at 16 bytes per parameter. Even the 8B model requires 128.5 GB.

**ZeRO partitions only redundant state. Its first two stages add no communication.** The three stages reduce model state per GPU to $$4\Psi + 12\Psi/K$$, $$2\Psi + 14\Psi/K$$, and $$16\Psi/K$$, respectively. The 70B model can never fit with ZeRO-1 or ZeRO-2 (at least 141 GB per GPU). With ZeRO-3, fetching a layer takes 34 ms and computing it takes 35 ms, just enough to hide the transfer across nodes. A smaller per-GPU batch leaves too little computation to hide it. Use HSDP for models that fit when sharded within a single node. For models such as 70B that still do not fit, apply model parallelism first.

**Keep tensor parallelism within a node.** For one microbatch of Llama 3 70B, tensor-parallel communication takes about 15% of compute time over NVLink and 139% over the network interfaces between nodes. If the model fits after sharding, tensor parallelism is unnecessary. Sequence parallelism also divides the remaining $$10sbh$$ of unpartitioned activations by $$t$$.

**Pipeline bubbles cost $$(p-1)/m$$ of the ideal compute time.** 1F1B saves GPU memory but leaves the bubble unchanged. At $$m \ge 4p$$, the bubble is negligible. Communication volume and the extent to which communication can overlap with computation together determine the layout: tensor parallelism within nodes, pipeline parallelism across nodes, and data parallelism at the outermost level. For long sequences, context parallelism pairs segments from both ends to balance the causal workload. For MoE models, expert parallelism needs four All-to-All operations per layer for the forward and backward passes, and DualPipe hides them behind the computation of the opposite direction at the cost of twice the parameter memory.

**Recomputing one layer at a time is the most cost-effective approach.** A GPT-style layer stores $$sbh(34 + 5as/h)$$ of activations. A Llama 3 8B layer stores about $$41sbh$$ (27 with fused SwiGLU). Full recomputation adds one-third more computation. Selective recomputation saves 70% of activation memory for 2.7% more computation. FlashAttention already avoids storing those same tensors. Recomputation leaves HFU largely unchanged but lowers MFU. Before interpreting utilization figures, check what they measure and which denominator they use.

**Halving the bit width does not halve model state.** Loss scaling or BF16 prevents small gradients from underflowing. Only FP32 master weights keep small updates from rounding away. Model states still require 16 bytes per parameter. For 8-bit and 4-bit formats, the key factors are scaling granularity and accumulation precision. NVFP4 uses an effective 4.5 bits per element.

**The checkpoint interval depends on MTBF and the pause required to save a checkpoint.** The optimal interval is $$\sqrt{2\delta M}$$. With a cluster MTBF of about 3.09 hours and a 60 s pause for synchronous saves, the optimal interval is about 19 minutes. Asynchronous saves cut the pause to 5 s and the interval to about 5.6 minutes, reducing overhead from 10.4% to 3.0%. Yet a 10-minute restart adds another 5.4%, more than the combined cost of saving checkpoints and redoing lost work.

**Current defaults.** First check whether the model fits after sharding. If it does, use FSDP (or HSDP if 8-way sharding suffices and cross-node communication is too slow). Otherwise, add up to 8-way tensor parallelism within each node, then use pipeline parallelism as needed. Allocate the remaining GPUs to data parallelism with ZeRO-1. Fused attention kernels are a prerequisite. If activations still do not fit, recompute whole layers. Use BF16 for computation and FP32 for parameter updates and optimizer states. At very large scales, use FP32 for gradient reduction as well. Write checkpoints in shards, save them asynchronously in two phases, and record metadata by logical tensor. Use timeouts, per-GPU monitoring, and comparisons across replicas to catch silent failures.

All seven sections addressed how training runs. The checkpoint saved in Section 7.7 contains trained weights, yet no step has taught the model to answer a question directly.

### Self-Test

After reading this chapter, you should be able to answer the following questions without consulting the text. If you get stuck, the references in parentheses point you to the relevant sections.

1. Two GPUs process 100 and 300 valid tokens, with loss sums of 250 and 600, respectively. What do you get if you average first on each GPU and then across GPUs? What do you get if you average over all tokens globally? Under DDP, what should each GPU backpropagate to obtain the gradient of the global token average? (Section 7.1.2 in [Section 7.1](7.1_data_parallel.md))
2. Why does the amount of data each GPU sends in ring AllReduce approach $$2M$$ regardless of the GPU count? With 1,024 GPUs, why does the latency term dominate the time for a 25 MiB bucket? (Sections 7.1.3 and 7.1.4 in [Section 7.1](7.1_data_parallel.md))
3. Llama 3 70B has 1,128.9 GB of model state, including 141.1 GB of 16-bit parameters. With `K = 128`, how much does each GPU store under ZeRO-2 and ZeRO-3? Why can ZeRO-2 never fit the model into 80 GB per GPU, no matter how many GPUs you add? (Sections 7.2.2 and 7.2.4 in [Section 7.2](7.2_zero.md))
4. Why must you partition the first linear layer of an MLP by column and the second by row? If you reverse the order, at what step does the computation go wrong? Why does each layer require exactly 4 AllReduces? (Sections 7.3.2 and 7.3.3 in [Section 7.3](7.3_model_tensor_parallel.md))
5. With `p = 8` and `m = 16`, what fraction of ideal compute time does the bubble represent? What fraction of total step time? If you switch to 1F1B and increase $$m$$ to 64, how many sets of activations does the first stage hold at once? DeepSeek-V3 trained on 2,048 GPUs with `PP = 16`, `EP = 64`, and `TP = 1`. What were its attention and expert DP degrees, and what did DualPipe cost in memory? (Sections 7.4.1, 7.4.2, 7.4.3, 7.4.5, and 7.4.6 in [Section 7.4](7.4_pipeline_hybrid.md))
6. Which term in the per-layer activation formula $$sbh(34 + 5as/h)$$ grows quadratically with sequence length? Which tensors does selective recomputation discard, and why does it add only about 2.7% more computation? (Sections 7.5.1 and 7.5.4 in [Section 7.5](7.5_activation_checkpointing.md))
7. Starting with weight `w = 1.0`, what value do you get after adding an update of `10⁻⁴` at each of 1,000 consecutive steps in FP16, BF16, and FP32, respectively? BF16 eliminates the need for loss scaling. Why does it still require FP32 master weights? (Sections 7.6.3 and 7.6.5 in [Section 7.6](7.6_mixed_precision.md))
8. With a cluster MTBF of 3 hours and a 30 s pause per save, what is the optimal checkpoint interval? At that interval, what percentage of time goes to saving checkpoints and redoing lost work combined? (Section 7.7.2 in [Section 7.7](7.7_checkpoint.md))

---

> 📝 **Found an error or have a suggestion?** Please open an [issue](https://github.com/yeasy/llm_internals/issues) or submit a [PR](https://github.com/yeasy/llm_internals/pulls).
