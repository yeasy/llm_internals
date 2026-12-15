# 第十一章：推理引擎与生产部署

在线大模型服务贯穿全章的核心判断只有一条：Decode 阶段每生成一个词元都要把全部模型权重完整读取一遍，这笔固定访存开销只能靠扩大并发批来摊薄，而扩大批量又受限于 KV 显存容量、Prefill 与 Decode 的资源错配以及 CPU 侧控制开销。

一组具体数字足以说明其中的服务冲突。Llama 3 8B 在单张 H100 上、每条请求带 1,000 词元上下文时，批大小 $$B$$ 从 1 扩到 32，单步耗时只从 4.8 ms 增至 6.0 ms，总吞吐却从约 200 词元/秒跃升至约 5,300 词元/秒。但若按最大长度 8,192 静态预分配显存，53.94 GB 的 KV 池只能塞下 50 条并发；而一旦同一批里挤进一条 8,192 词元的 Prefill，其余 32 位用户的下一个词元就会被拖慢到百毫秒以上。连续批处理、分页显存、分块 Prefill、前缀复用、多卡并行、分离式部署与词元感知路由，都是为了在这条吞吐与延迟曲线上把工作点推向物理极限。

本章在[技术全景图](../01_introduction/1.0_technology_map.md)中衔接推理执行、在线服务与底层资源，全章算例共用 [11.1 节](11.1_engines_overview.md)的一组常量，实操实验集中于[附录 A.7](../appendix/a7_framework_recipes.md)，引擎参数与符号对照见[附录 A.9](../appendix/a9_impl_reference.md#impl-inference-serving)。全章十四节按四组推进：

- **核心机制（11.1–11.5）**：依次剖析推理引擎骨架（[11.1 节](11.1_engines_overview.md)）、连续批处理（[11.2 节](11.2_continuous_batching.md)）、调度循环与分块 Prefill（[11.3 节](11.3_scheduler_loop.md)）、分页 KV 显存管理与抢占（[11.4 节](11.4_kv_memory_management.md)），以及块哈希与前缀树两条前缀复用路线（[11.5 节](11.5_prefix_reuse.md)）。
- **场景扩展（11.6–11.9）**：展开多 LoRA 同批服务（[11.6 节](11.6_multi_lora_serving.md)）、约束解码掩码重叠（[11.7 节](11.7_constrained_decoding.md)）、张量/流水线/专家并行（[11.8 节](11.8_multi_gpu_inference.md)），以及分离式 Prefill-Decode 架构（[11.9 节](11.9_disaggregated_serving.md)）。
- **引擎实例（11.10–11.11）**：以 vLLM（[11.10 节](11.10_vllm_internals.md)）和 SGLang（[11.11 节](11.11_sglang_internals.md)）为例，剖析进程拆分、显存准入、零开销重叠调度与 CUDA Graph 捕获等端到端取舍。
- **硬件与生产（11.12–11.14）**：建立 GPU、TPU 与专用加速器的定量选型与成本算式（[11.12 节](11.12_hardware.md)），梳理 Goodput 压测、容量规划、KV 事件路由、推理模型与训推一体强化学习采样等生产实践（[11.13 节](11.13_best_practices.md)）。[11.14 节](11.14_gpu_software.md)汇总了内核融合、CUDA Graph 与 NCCL 等 GPU 软件栈基础，阅读前文遇到这些概念时可随时提前查阅。
