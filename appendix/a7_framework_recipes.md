## A.7 开源框架工程实践

本附录把第 7、8、11 章的机制接到三条工作流：先用本地数据完成一次可检查的微调，再按瓶颈扩展训练，最后比较服务质量与成本。正文各章迁出的源码类名、配置键与启动参数独立收录于 [A.9](a9_impl_reference.md)。判断依据是相同任务、相同预算下的实验结果，不是框架名称。

[工单转 JSON 实验](#ticket-json-lab)在 Apple Silicon 上跑过完整的训练和评测。CUDA 配方和服务压测按各自环境准备，完整脚本与接入片段分别标明。保存依赖版本和启动命令，按自己的任务验收。

### A.7.1 先冻结实验契约 <a href="#a7-experiment-setup" id="a7-experiment-setup"></a>

准备一个已安装兼容依赖的 Linux/CUDA 环境。训练环境需要 PyTorch、Transformers、Datasets、PEFT、TRL；两个服务端分别使用各自受支持的环境，压测客户端固定为第三个环境。不要把多个引擎的依赖强行装进同一环境。模型必须已经在本地，具有权重、配置、分词器；本例不启用远程模型代码。

在实验主终端执行以下初始化，将示例绝对路径替换成实际目录。`HF_HUB_OFFLINE` 使缺少缓存成为明确错误；`local_files_only=True` 进一步约束下面的 Transformers 加载调用，见[离线运行说明](https://huggingface.co/docs/transformers/installation#offline-mode)。

```bash
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export MODEL_DIR=/absolute/path/to/local-small-causal-lm
export DATA_DIR=/absolute/path/to/local-data
export RUN_DIR=/absolute/path/to/new-experiment
test -d "$MODEL_DIR" && test -d "$DATA_DIR" || exit 1
mkdir "$RUN_DIR" || exit 1  # 要求父目录已存在，拒绝复用已有实验目录
python -m pip freeze > "$RUN_DIR/environment.txt"
nvidia-smi > "$RUN_DIR/gpu.txt"
```

同一次实验的其他终端只需重复上述 `export`，指向已创建的目录，不再执行 `mkdir`。不同训练配置使用新的实验目录；服务端与客户端环境清单分别保存，例如 `vllm-environment.txt`、`sglang-environment.txt` 和 `client-environment.txt`，不要覆盖主终端记录。

这里选能在一张卡容纳的小型、非量化因果语言模型；BF16 路线要求硬件支持 BF16。模型结构还必须在所用服务引擎支持范围内。目录名称不代表参数量，也不构成显存保证。

每次实验留下四组内容：模型权重与分词器的校验值，数据版本及划分，全部非默认配置，质量和资源测量结果。训练集、调参验证集、最终测试集按来源或任务实体隔离；逐行随机切分不能保证近重复或同源样本隔离，样本少时更需检查。

预先填写验收表，阈值来自业务要求，不从测试结果反推：

| 门禁 | 最小对照与证据 | 不合格时的动作 |
| --- | --- | --- |
| 正确性 | 少量样本的标签、掩码、输出；保存后重载一致 | 暂停扩展训练，先修数据流 |
| 质量 | 原模型、SFT、候选方法在同一保留集的逐题结果 | 查退化任务与数据分布，不只追 loss |
| 资源 | 有效训练词元/秒、峰值显存、GPU 小时 | 对照 profiler 找瓶颈，再改一个因素 |
| 服务 | 错误率、TTFT/TPOT 分位数、输出吞吐、质量 | 在满足质量与延迟约束下比较成本 |
| 恢复 | 中断重启后的步数、优化器与采样位置 | 未通过恢复演练不扩大训练预算 |

“能跑完十步”只通过冒烟检查。它不能证明收敛、泛化、偏好提升或可用容量。

### A.7.2 本地 SFT 与 LoRA：先验证学了什么 <a href="#cuda-sft-recipe" id="cuda-sft-recipe"></a>

本例在一张 NVIDIA GPU 上微调已有的指令模型。先按 [A.7.1](#a7-experiment-setup) 设置目录和环境变量。把审核过的问答写入本地的 `train.jsonl` 与 `valid.jsonl`，每行用 `prompt` 存放用户消息，用 `completion` 存放助手的示范回答。下面是一条样本。

```json
{"prompt":[{"role":"user","content":"把梯度累积解释成一句中文。"}],"completion":[{"role":"assistant","content":"梯度累积把多个小批次的梯度加起来，再进行一次参数更新。"}]}
```

TRL 根据模型的聊天模板把这些消息变成词元，再只对 `completion` 计损失。这个脚本接受单轮问答，可用于有聊天模板的纯文本因果语言模型，例如 [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)。若用有思考模式的模型，可按模型卡说明在每条样本的 `chat_template_kwargs` 里设定模式，推理时也用同一模式。数据与模板接口分别见 [TRL 数据格式](https://huggingface.co/docs/trl/dataset_formats)和 [SFTTrainer v1.7.0 的实现](https://github.com/huggingface/trl/blob/v1.7.0/trl/trainer/sft_trainer.py)。

下面是完整的 `sft_local.py`。依赖已准备好；默认只运行十步。它检查长度、明确 loss 的监督范围、评估并保存模型；不负责数据采集。

```python
import os
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

set_seed(42)
model_dir = Path(os.environ["MODEL_DIR"]).resolve(strict=True)
data_dir = Path(os.environ["DATA_DIR"]).resolve(strict=True)
run_dir = Path(os.environ["RUN_DIR"])
max_length = int(os.environ.get("MAX_LENGTH", "512"))
if max_length < 1:
    raise ValueError("MAX_LENGTH 必须为正整数")
if (run_dir / "sft").exists() or (run_dir / "sft-final").exists():
    raise FileExistsError("请使用新的实验目录，避免覆盖或混合结果")
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
if tok.eos_token is None:
    raise ValueError("本例要求分词器定义 eos_token")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"
data = load_dataset("json", data_files={
    "train": str(data_dir / "train.jsonl"),
    "validation": str(data_dir / "valid.jsonl"),
})
for split in data:
    if not len(data[split]):
        raise ValueError(f"{split}: 数据为空")
    for index, row in enumerate(data[split], start=1):
        prompt, answer = row["prompt"], row["completion"]
        for messages, role in ((prompt, "user"), (answer, "assistant")):
            if (not isinstance(messages, list) or len(messages) != 1
                    or not isinstance(messages[0], dict)
                    or messages[0].get("role") != role
                    or not isinstance(messages[0].get("content"), str)
                    or not messages[0]["content"].strip()):
                raise ValueError(f"{split} 第 {index} 条须为单轮问答")
        template_options = row.get("chat_template_kwargs") or {}
        prompt_ids = tok.apply_chat_template(
            prompt, add_generation_prompt=True, tokenize=True,
            return_dict=True, **template_options,
        )["input_ids"]
        full_ids = tok.apply_chat_template(
            prompt + answer, tokenize=True, return_dict=True, **template_options,
        )["input_ids"]
        if len(full_ids) > max_length:
            raise ValueError(f"{split} 第 {index} 条有 {len(full_ids)} 个词元，超过 {max_length}")
        if full_ids[:len(prompt_ids)] != prompt_ids or len(full_ids) == len(prompt_ids):
            raise ValueError(f"{split} 第 {index} 条的聊天模板无法分出回答位置")
model = AutoModelForCausalLM.from_pretrained(
    model_dir, local_files_only=True, dtype=torch.bfloat16,
)
model.config.use_cache = False
use_lora = os.environ.get("USE_LORA", "1") == "1"
lora = LoraConfig(
    task_type="CAUSAL_LM", r=8, lora_alpha=16,
    lora_dropout=0.0, target_modules="all-linear", bias="none",
) if use_lora else None
args = SFTConfig(
    output_dir=str(run_dir / "sft"), max_steps=10,
    per_device_train_batch_size=1, gradient_accumulation_steps=4,
    per_device_eval_batch_size=1, learning_rate=2e-5,
    max_length=max_length, packing=False, completion_only_loss=True,
    bf16=True, fp16=False, logging_steps=1,
    save_strategy="no", report_to="none", seed=42,
)
trainer = SFTTrainer(
    model=model, args=args, train_dataset=data["train"],
    eval_dataset=data["validation"], processing_class=tok,
    peft_config=lora,
)
batch = next(iter(trainer.get_train_dataloader()))
labels = batch["labels"]
assert (labels != -100).any(dim=1).all(), "存在没有监督词元的样本"
print("首个训练批的监督文本：")
print(tok.decode(labels[0][labels[0] != -100].tolist()))
print("可训练参数：", sum(p.numel() for p in trainer.model.parameters()
                           if p.requires_grad))
torch.cuda.reset_peak_memory_stats()
trainer.train()
print(trainer.evaluate())
print("peak_allocated_bytes:", torch.cuda.max_memory_allocated())
trainer.save_model(str(run_dir / "sft-final"))
if trainer.is_world_process_zero():
    tok.save_pretrained(run_dir / "sft-final")
```

保存脚本后，在同一终端运行。默认上限 512 词元用于短问答，换成论文摘要时用 `MAX_LENGTH` 设置能放下正文、模板和目标摘要的预算。全参数对照使用新的输出目录，避免覆盖第一次结果。

```bash
python sft_local.py
USE_LORA=0 RUN_DIR=/absolute/path/to/full-tuning-control python sft_local.py
```

脚本中的学习率、秩与步数是冒烟配置，不是任务最优值。LoRA 只训练低秩增量，激活和基座前向成本仍在；`all-linear` 的支持与排除规则见 [PEFT LoRA 接口](https://huggingface.co/docs/peft/package_reference/lora)。正式比较应固定样本顺序、有效训练词元数和评测集，再分别给两种方法相同的调参预算，而不是要求它们共用一个最优学习率。

**验收。** 首批打印的监督文本应包含答案而不包含问题；再抽查边界样本的 EOS、特殊词元与实际截断结果。十步内 loss 与梯度须有限，验证集可评估，LoRA 可训练参数应少于总参数。随后选一个小训练子集检验能否过拟合；若做不到，先检查监督标签、优化器和数据，再扩大数据量。

LoRA 保存的是 adapter，不能当成完整权重目录直接交给任何服务引擎。以下是独立的重载片段，使用原始本地基座；对应 [PEFT 模型加载接口](https://huggingface.co/docs/peft/package_reference/peft_model)。对保存前后模型输入同一批词元，比较 logits 或确定性解码结果，再评估保留集。

```python
import os
from pathlib import Path
from transformers import AutoModelForCausalLM
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(
    os.environ["MODEL_DIR"], local_files_only=True,
)
restored = PeftModel.from_pretrained(
    base, str(Path(os.environ["RUN_DIR"]) / "sft-final"),
    local_files_only=True,
).eval()
```

#### 合并 SFT 适配器 <a href="#sft-adapter-merge" id="sft-adapter-merge"></a>

如果下一阶段需要完整的 SFT 权重，确认重载结果后执行下面的代码。它适用于本节的非量化基座。合并后再用同一批提示核对输出。[PEFT 合并接口](https://huggingface.co/docs/peft/package_reference/peft_model#peft.PeftModel.merge_and_unload)

```python
from transformers import AutoTokenizer

run_dir = Path(os.environ["RUN_DIR"])
merged_dir = run_dir / "sft-merged"
merged_dir.mkdir()
restored.merge_and_unload(safe_merge=True).save_pretrained(merged_dir)
AutoTokenizer.from_pretrained(
    run_dir / "sft-final", local_files_only=True,
).save_pretrained(merged_dir)
```

**排障。** loss 为零先查所有 labels 是否被屏蔽；OOM 先减长度与微批，再评估激活检查点；目标模块不匹配先打印模型模块名，不随意替换名字。若训练 loss 下降但保留集变差，回到 [8.5 节](../08_alignment/8.5_practice.md)检查遗忘、污染与风格模仿。本例关闭中间检查点，只适合短实验；正式长任务必须补齐并演练[训练状态恢复](../07_distributed_training/7.7_checkpoint.md)。

<a id="distributed-frameworks"></a>

### A.7.3 从 DDP 到分片：由内存账单决定

**目标与环境。** 先在单机多卡保持更新语义，再减少每卡模型状态。DDP 复制模型并同步梯度；FSDP2 分片参数、梯度与优化器状态。选择前先区分峰值来自状态、激活还是临时工作区，见 [7.2 节](../07_distributed_training/7.2_zero.md)。激活已经占主导时，分片并不直接解决主要问题。

若单卡容纳完整模型，可以把前述单卡脚本作为 DDP 起点，由 Trainer 管理分布式训练。两卡、每卡微批 1、累积 4 的名义全局批量是 8；与单卡比较时须相应调整累积步数，不能把扩大批量的效果误算成并行收益。

```bash
torchrun --standalone --nproc_per_node=2 sft_local.py
```

对自己编写的训练循环，下面是**集成片段，不是完整脚本**。调用者必须提供各 rank 相同初始化的模型与分片后的 DataLoader；`blocks` 必须由目标架构明确提供，不能猜测属性路径。调用点位于创建模型之后、优化器之前；二选一，不能叠加 DDP 与 FSDP2。接口与初始化顺序见 [DDP 教程](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html)和 [FSDP2 教程](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)。

```python
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.fsdp import fully_shard

local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
dist.init_process_group("nccl")

def prepare(model, blocks, mode):
    if mode == "ddp":
        model = DDP(model.cuda(local_rank), device_ids=[local_rank])
    elif mode == "fsdp2":
        for block in blocks:
            fully_shard(block)  # 由内向外，形成逐层通信单元
        fully_shard(model)
    else:
        raise ValueError(mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    return model, optimizer

# 后续接原训练循环；所有 rank 完成后调用 dist.destroy_process_group()。
```

**输入契约。** 分布式采样器必须按 rank 分配数据，每轮更新 shuffle 的 epoch；每卡参与相同数量的 collective。梯度累积还要处理最后不足一组的微批。有效 token 数不同时，“先各卡取平均，再对卡取平均”不等于全局 token 平均，必须按 [7.1 节](../07_distributed_training/7.1_data_parallel.md)的分母统一损失权重。

**验收。** 关闭 dropout，在同一个很小的全局批上，对照单卡与多卡一步更新；比较全局 loss、参数更新范数和容差内差异。再量稳态 step 时间与每卡峰值显存。FSDP2 必须额外验证分片检查点能恢复；不要用普通 rank 0 保存逻辑直接假定拿到了完整权重，参见 [Distributed Checkpoint](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html)。

**故障定位。** 启动即 OOM 查模型加载与首个 all-gather；反向 OOM 查激活、预取与分片单元大小；偶发卡死查首个报错 rank、数据迭代长度和 collective 次序；扩卡变慢查通信暴露时间与数据供给。只把整个模型包成一个 FSDP 单元，会失去逐层释放与重叠的主要收益。

#### Megatron-Core：把并行布局接到训练循环

[Megatron-Core](https://docs.nvidia.com/megatron-core/developer-guide/latest/)提供可组合的 Transformer 层、并行通信、流水线调度和分布式优化器；Megatron-LM 是使用这些构件的参考训练实现。它适合需要张量并行（TP）、流水线并行（PP）、上下文并行（CP）或专家并行（EP）的模型与集群，不能只给前面的 Trainer 加一个开关就完成迁移。并行机制见第 7 章，这里关注构件如何形成完整任务。

**输入与运行路径。** 先准备模型结构、分词器、数据划分、精度和并行配置；从头预训练可随机初始化，微调则需要映射到目标架构的预训练权重。Megatron-LM 的经典预训练数据路径将文本预处理为 `.bin`/`.idx`，不是直接把前述 SFT JSONL 当成训练输入，见[快速入门](https://docs.nvidia.com/megatron-core/developer-guide/latest/get-started/quickstart.html)。启动器创建各 rank，初始化通信组；模型按 TP/PP 等布局实例化，数据加载器按数据并行（DP）分样本；流水线调度器组织微批的前向与反向，优化器完成同步后的更新，检查点系统保存各 rank 的状态。先沿官方最小训练循环接通这条路径，再接真实数据与完整模型。

**拓扑示例。** 对不启用 CP、EP 的稠密模型，16 卡可组成 `TP=4、PP=2、DP=2`：每个副本有两段流水线，每段四卡切张量，两个副本读取不同样本。这只是可检查的布局示意，不是通用最优配置。TP 优先放在高带宽互连域内；PP 要评估阶段负载与微批数量，长序列激活压力再考虑 CP，MoE 才评估 EP，依据[并行策略](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html)与[性能指南](https://docs.nvidia.com/nemo/megatron-bridge/latest/performance-guide.html)。扩卡后先确认实际通信组与预期一致，再测暴露的通信时间、流水线空泡和有效词元吞吐。

**检查点与导出。** 分布式训练检查点用于恢复模型、优化器及训练进度；完整恢复还要保存并核对随机数与数据采样状态，见 [7.7 节](../07_distributed_training/7.7_checkpoint.md)。能否换拓扑续训，还受[优化器检查点格式](https://docs.nvidia.com/megatron-core/developer-guide/latest/api-guide/core/dist_checkpointing.html)与[数据加载状态](https://docs.nvidia.com/nemo/megatron-bridge/latest/training/checkpointing.html)限制，不能从“支持分片加载”推断全部状态可任意重分片。交给 vLLM、SGLang 或 TensorRT-LLM 前，要另行导出目标格式；[Megatron Bridge](https://docs.nvidia.com/nemo/megatron-bridge/latest/bridge-tech-details.html)为受支持架构处理配置、参数名称、QKV 布局与并行分片的转换。导出后用相同输入词元比较 logits 或确定性输出，并在保留集复评；文件能加载不等于转换正确。

**验收与排障。** 先做小批的一步更新对照和同拓扑中断恢复，再扩大规模。loss 异常先查词元、掩码与损失分母；启动长时间等待先查[数据索引构建与共享缓存](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/data-loading.html)；计算卡死查首个报错 rank、通信组与 collective 次序；GPU 空等查流水线不均衡、微批不足与数据供给。多种并行同时打开会扩大排查空间，应逐项加入并留下对照。

#### DeepSpeed：按状态开销选择 ZeRO 与卸载

**输入与运行路径。** 保留已有 PyTorch 模型与数据处理，增加 DeepSpeed 配置，明确微批、梯度累积、精度、优化器和 `zero_optimization`。自写循环通过 `deepspeed.initialize` 得到 engine，前向后由 engine 的 `backward` 与 `step` 管理梯度同步和更新，见[训练入口](https://www.deepspeed.ai/getting-started/)。Trainer 集成则传入 `deepspeed` 配置，由 Trainer 驱动；两条路径不要混用。使用集成支持的 `"auto"` 对齐批量、学习率等共同字段，或确保显式值一致，并核对最终生效配置，见 [Transformers 集成指南](https://huggingface.co/docs/transformers/deepspeed)。

**选择示例。** 权重可常驻但训练状态超预算时，先评估 ZeRO-1/2；参数本身也成为瓶颈时再评估 ZeRO-3。[ZeRO](https://www.deepspeed.ai/tutorials/zero/)的三个阶段依次分片优化器状态、梯度和参数，ZeRO-3 在计算时按需收集参数。若优化器仍挤占显存，可试 `offload_optimizer` 的 CPU 卸载；参数卸载 `offload_param` 属于 ZeRO-3 路径，见[集成配置](https://huggingface.co/docs/transformers/deepspeed)。例如，ZeRO-2 已能放下模型时，先比较有无 CPU 优化器卸载的峰值显存与 step 时间；容量收益必须连同 CPU 内存、计算及数据传输成本一起衡量，见 [ZeRO-Offload](https://www.deepspeed.ai/tutorials/zero-offload/)。激活占主导时，仍回到长度、微批和重算策略，不能只升 ZeRO 阶段。

**保存与交付。** engine 的训练检查点包含分片状态，原生 `save_checkpoint` 要由所有进程参与，单独让 rank 0 调用会等待其他 rank。用于推理时，要另存常规模型权重；ZeRO-3 的 16 位权重保存需按集成配置收集分片，或用[官方权重恢复工具](https://deepspeed.readthedocs.io/en/latest/model-checkpointing.html)从 ZeRO 检查点恢复完整 `state_dict`，并预算 CPU 内存。再配齐模型配置与分词器，重载复评，不能把任意一个 rank 的文件当完整模型。

**验收与排障。** 对照相同有效批量的一步更新，验证检查点恢复和推理导出两条路径；同时量显存、主机内存与稳态 step 时间。初始化 OOM 查分片加载是否真正生效；卸载后变慢查 CPU 优化器、主机内存与传输；保存卡死查所有 rank 是否进入同一保存调用。单卡或 DDP 已满足预算时，保留较简单的路径；选择框架的依据是瓶颈与完整交付成本。

### A.7.4 DPO、PPO 与 GRPO：先检查学习信号

**选择依据。** 有可靠的成对偏好、但没有可信在线奖励时先做 DPO；能自动验证答案且愿意支付在线采样成本时再实验 GRPO。两者都必须与相同起点的 SFT 对照，不能拿不同数据、不同基座的最终分数归因于算法。

#### 离线偏好优化 <a href="#dpo-recipe" id="dpo-recipe"></a>

把同一条用户消息和两份助手回答写入 `preference.jsonl`。`chosen` 是审核者更认可的回答，`rejected` 是较差的回答。

```json
{"prompt":[{"role":"user","content":"用一句话解释 KV cache。"}],"chosen":[{"role":"assistant","content":"KV cache 缓存已处理词元的键和值，供后续解码复用。"}],"rejected":[{"role":"assistant","content":"KV cache 会省去所有注意力计算。"}]}
```

在新脚本中复用单卡 SFT 示例的导入、目录、模型和 LoRA 设置，跳过 SFT 的数据检查和训练。让 `MODEL_DIR` 指向已通过评测的完整本地 SFT 权重，另设新的 `RUN_DIR`。这段代码在 SFT 权重上新建 LoRA，冻结的 SFT 起点是参考策略。数据与配置见 [DPOTrainer](https://huggingface.co/docs/trl/dpo_trainer)。

```python
from trl import DPOConfig, DPOTrainer

assert lora is not None, "本片段要求在完整 SFT 权重上新建 LoRA"
preference = load_dataset("json", data_files=str(
    data_dir / "preference.jsonl"), split="train")
dpo = DPOTrainer(
    model=model, processing_class=tok, peft_config=lora,
    train_dataset=preference,
    args=DPOConfig(
        output_dir=str(run_dir / "dpo"), max_steps=10,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        learning_rate=5e-6, beta=0.1, max_length=512,
        bf16=True, fp16=False, report_to="none", save_strategy="no",
    ),
)
dpo.train()
dpo.save_model(str(run_dir / "dpo-final"))
```

训练结束后，`dpo-final` 保存新适配器。评测时把它加载到同一份 SFT 权重上。若原始 SFT 只保存了适配器，先按上面的[合并步骤](#sft-adapter-merge)保存并检查完整权重。

**验收与排障。** 在独立偏好集评估盲测胜率、长度分布及通用能力回退；胜率差异附样本量与不确定性。偏好 accuracy 上升而真实回答变差时，检查长度偏差和 chosen/rejected 质量。先统计截断后是否仍保留两个答案的区别；两个答案都截成相同文本时，扩大训练不能修复监督信号。

#### 在本机跑一轮 PPO <a href="#ppo-capital-recipe" id="ppo-capital-recipe"></a>

这个例子用一个小 Transformer 回答首都问题。`prompt` 是模型读到的题目，`answer` 是判分程序核对用的标准答案。小模型每次生成两个词元，每个词元是一个汉字，可取“巴、黎、里、昂、马、赛、柏、林”中的任一个。它可以生成“巴林”这样的组合，到判分时才知道答得对不对。

在本书源码仓库根目录，用已经安装 PyTorch 的 Python 执行下列命令。

```bash
WORK="$(mktemp -d)"
cat > "$WORK/capital.jsonl" <<'JSONL'
{"prompt":"法国的首都是什么？","answer":"巴黎"}
{"prompt":"德国的首都是什么？","answer":"柏林"}
JSONL
python examples/ppo_capitals.py "$WORK/capital.jsonl" --batches 30
```

例如第一次抽到“巴”时，就把“巴”接到题目后面，预测下一个字。如果又抽到“黎”，就保存两个位置的概率，判分程序看到“巴黎”后给 1 分。训练时，把“题目 + 巴”重新送进 Transformer，一次前向就能重算这两个位置的概率。题目最后一个位置预测“巴”，“巴”的位置预测“黎”。

##### 分数怎样进入训练损失 <a href="#ppo-reward-loss" id="ppo-reward-loss"></a>

Transformer 的输入是题目和已经生成的词元。整条回答的 1 分留给训练程序。假设价值模型在“巴”和“黎”两个生成位置都预测能拿 0.5 分，那么实际得分减去预测，两个位置就各有 +0.5 的优势。如果整条得 0 分，在相同预测下，两个优势都是 −0.5。

下面摘出语言模型的更新，并展开了脚本里的 `clipped_policy_loss`。 `actions` 是模型实际生成的两个词元， `old_values` 是采样时价值模型给两个位置的预测。

```python
advantages = (reward[:, None] - old_values).detach()
new_logp = response_policy(actor, prefixes, start).log_prob(actions)
ratio = (new_logp - old_logp.detach()).exp()
clipped = ratio.clamp(0.8, 1.2)
loss = -torch.minimum(ratio * advantages, clipped * advantages).mean()
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

反向传播是对损失求导。SFT 从标准答案里取出正确词元来算损失。这个 PPO 例子先用标准答案给整条回答打分，再取模型**实际生成的词元**来算损失。比如模型生成“巴林”时，损失用的是“巴”和“林”的概率，判分程序返回的 0 分则通过 `advantages` 乘进损失。

只看生成“巴”这个位置对一个参数的影响。假设输出层有个权重 $$w$$ 对应的输入特征是 0.5，所以它对“巴”的原始分数的贡献是 $$0.5w$$。第一次更新前，“巴”的当前概率和旧概率都是 0.20，比值是 1。旧概率是采样时记下来的常数，当前概率仍然会随 $$w$$ 改变。由 softmax 的导数和上面的损失，在比值为 1 时，这一项的梯度为

$$
\frac{\partial L}{\partial w} = -A(1-p)\times 0.5.
$$

代入 $$p=0.20$$，优势为 +0.5 时，梯度是 −0.20。用学习率 0.1 做梯度下降，就把 $$w$$ 加 0.02。优势为 −0.5 时，梯度变成 +0.20，这次就把 $$w$$ 减 0.02。整批训练时，程序会合并所有生成位置对同一个参数的梯度。

每批每题生成 96 份答案，用于三次更新，然后重新采样。完整脚本还根据实际得分计算价值模型的损失，并调用优化器修改参数。

一次 CPU 实跑中，第一道题前四次生成了“黎黎、赛昂、昂里、里赛”。第一条的两个字在采样时的概率分别为 8.08% 和 9.34%，整条得 0 分。第一批法国题答对 1 次。跑完 30 批后，生成“巴黎”的概率从 0.93% 升到 99.20%，生成“柏林”的概率从 0.65% 升到 99.42%。这里测的是两道训练题上连续生成正确两个字的概率。

要给已有语言模型跑 PPO，可以用 [verl 的单卡 PPO 示例](https://verl.readthedocs.io/en/latest/start/quickstart.html)。它从 Qwen2.5-0.5B-Instruct 开始，让模型自己生成数学题的答案，再由程序核对。先用官方脚本准备训练和验证的 Parquet 文件，再运行文档里的 `python3 -m verl.trainer.main_ppo` 配方。换自己的任务时，要替换数据和判分规则，并指定生成模型和价值模型的起始权重。GPU 示例按官方文档核对，本地实跑的是上面的 CPU 例子。

#### 用程序打分做一次 GRPO <a href="#grpo-capital-recipe" id="grpo-capital-recipe"></a>

先从“法国的首都是什么？”看数据怎么准备。把问题写进 `prompt`，把正确答案写进 `answer`。模型只看问题，`answer` 留给评分程序。模型每次答完，程序把答案两端的空白去掉，只在答案恰好是“巴黎”时给 1 分，其余给 0 分。

把多道题整理成 `capital_train.jsonl`，放进 `DATA_DIR`。下面是一行样例和它的判分结果。

```json
{"prompt":[{"role":"user","content":"只写中文城市名。法国的首都是什么？"}],"answer":"巴黎"}
```

模型若生成“巴黎、里昂、巴黎、马赛”这四条回答，评分就是 1、0、1、0。TRL 的 `GRPOTrainer` 负责生成答案、调用判分函数、比较同一道题的四个分数，再更新模型。下一批用更新后的模型生成。

##### 在 CPU 上算一次参数更新 <a href="#capital-reward-update" id="capital-reward-update"></a>

下面复现 [8.2 节的算例](../08_alignment/8.2_rlhf.md#score-to-update)。三座城市用 0、1、2 表示。把代码保存为 `capital_update.py`，在装有 PyTorch 的环境里运行 `python capital_update.py`。这里训练的参数就是三个城市的 logits。

```python
import torch

logits = torch.nn.Parameter(torch.zeros(3))
sampled = torch.tensor([0, 1, 0, 2])  # 巴黎、里昂、巴黎、马赛
rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])
advantages = (rewards - rewards.mean()) / rewards.std(correction=0)

optimizer = torch.optim.SGD([logits], lr=0.4)
log_probs = logits.log_softmax(dim=0)[sampled]
loss = -(advantages * log_probs).mean()
loss.backward()
optimizer.step()

probs = logits.detach().softmax(dim=0)
print([round(100 * p, 2) for p in probs.tolist()])  # [40.3, 29.85, 29.85]
```

手算用总体标准差，四个分数 1、0、1、0 的标准差为 0.5，优势为 +1、−1、+1、−1。下例采用 [TRL v1.7.0 的组内缩放](https://github.com/huggingface/trl/blob/v1.7.0/trl/trainer/grpo_trainer.py)，分母是样本标准差加一个很小的数，同一组的优势约为 +0.866、−0.866、+0.866、−0.866。

**接到自己的模型上。** 下面的代码替换[单卡 SFT 示例](#cuda-sft-recipe)的训练部分。在新的脚本和进程中，用同样的环境变量读取已会按要求回答的本地模型，保留示例中读取目录、加载分词器和模型、设置 LoRA 的代码，跳过 SFT 的数据加载和训练。加上下列代码后执行 `python grpo_local.py`。先跑十步检查流程，完整模型和生成时的内存都要留出来。

```python
from trl import GRPOConfig, GRPOTrainer

capital_data = load_dataset("json", data_files=str(
    data_dir / "capital_train.jsonl"), split="train")


def exact_reward(completions, answer, **kwargs):
    return [float(messages[0]["content"].strip() == target.strip())
            for messages, target in zip(completions, answer)]


grpo = GRPOTrainer(
    model=model, processing_class=tok, peft_config=lora,
    reward_funcs=exact_reward, train_dataset=capital_data,
    args=GRPOConfig(
        output_dir=str(run_dir / "grpo"), max_steps=10,
        per_device_train_batch_size=4, num_generations=4,
        gradient_accumulation_steps=1, max_completion_length=32,
        learning_rate=1e-6, beta=0.04, scale_rewards="group", loss_type="grpo",
        bf16=True, fp16=False, report_to="none", save_strategy="no",
        use_vllm=False, remove_unused_columns=False,
    ),
)
grpo.train()
grpo.save_model(str(run_dir / "grpo-final"))
```

上例用聊天消息格式的 `prompt`，评分函数从生成的助手消息里取文本。有效批量要能被每道题的生成数整除。`loss_type="grpo"` 先按每份回答的有效词元取平均，对应 [8.2 节的原始 GRPO 公式](../08_alignment/8.2_rlhf.md#rl-verifiable-rewards)。TRL v1.7.0 默认用 `"dapo"`，把批内有效词元合在一起取平均。`beta=0.04` 用来约束模型偏离训练起点的程度。GPU 配方按 [TRL v1.7.0 接口](https://huggingface.co/docs/trl/v1.7.0/grpo_trainer)核对。

**先查判分，再试训练。** 把答对、答错、空白和带解释的答案交给评分函数，逐项核对。这个评分规则适用于要求只输出标准城市名的练习。若允许别名或完整句子，应先调整规则。模型每次都答对，或每次都答错，同一组的分数就无法区分好坏。先看题是不是太简单或太难，再看采样有没有产生不同答案。

**训练后用没见过的题复测。** 用相同的提示和生成设置比较原模型与训练后的模型。训练时记录全对组和全错组的比例、回答长度和截断比例。奖励变高而新题正确率没有提高时，先查评分规则和数据有没有泄漏。

#### 把报修消息转成 JSON <a href="#ticket-json-lab" id="ticket-json-lab"></a>

本实验将非结构化报修工单转为包含两个字段的 JSON 对象：`category` 表示故障类别，取 `network`（网络）、`account`（账号）或 `hardware`（设备）；`priority` 表示优先级，故障影响多人或导致工作完全中断且无替代方案时取 `high`，其余取 `normal`。方法选择见[第八章](../08_alignment/README.md)。

##### 准备数据

训练前先把工单分开，以便用模型没见过的写法检验结果。在本书源码仓库根目录运行下列命令，生成 108 条训练样本、6 条验证样本和 18 条测试样本。三组分别使用不同的故障描述和影响描述。工单都是专为这个小实验编写的。

```bash
WORK="$(mktemp -d)"
python3 examples/ticket_post_training.py prepare "$WORK/data"
```

`train.jsonl` 的每一行是一条训练样本。用户消息给出规则和工单，助手消息把标准 JSON 答案写在文本字段里。训练时模型学习直接生成这段文本。

```json
{"messages":[{"role":"user","content":"把工单转成 JSON 对象，只输出 category 和 priority 两个字段。网络连接问题归为 network，账号登录与权限问题归为 account，设备故障归为 hardware。影响多人或导致工作完全中断且没有替代方案时，priority 为 high，其余为 normal。\n工单：办公 Wi-Fi 连不上。整个部门都受影响。"},{"role":"assistant","content":"{\"category\":\"network\",\"priority\":\"high\"}"}]}
```

##### 准备在本机运行的模型

可以在搭载 Apple 芯片（Apple Silicon）的 Mac 上完成实验。[MLX LM](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md) 提供了在这种机器上运行和微调语言模型的工具。这里用 Python 3.11，下载通义千问指令模型 [Qwen2.5-0.5B-Instruct 的 MLX 4 位权重](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit)。已有兼容环境时可从下载模型开始。

```bash
python3.11 -m venv "$WORK/venv"
. "$WORK/venv/bin/activate"
python -m pip install "mlx==0.32.1" "mlx-lm==0.31.3"
hf download mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --revision a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3 \
  --include '*.json' --include '*.safetensors' --include 'merges.txt' --include '*.jinja' \
  --local-dir "$WORK/model"
```

##### 先测原模型

在动手训练前，先把原模型的表现记录下来，之后才知道微调带来了什么变化。这个实验的训练设置已经定好，所以可以先保存原模型在测试集上的回答。做自己的任务时，可以先用验证集找错，最终测试集留到模型选好以后。

```bash
python examples/ticket_post_training.py predict "$WORK/data/test.jsonl" \
  --model "$WORK/model" --output "$WORK/base.jsonl"
python examples/ticket_post_training.py score "$WORK/data/test.jsonl" "$WORK/base.jsonl"
```

##### 用 SFT 和 LoRA 做微调

用工单和标准答案做监督微调（SFT）。训练时只更新附加到模型上的少量参数，也就是 LoRA 适配器。在同一终端训练 80 步。`--mask-prompt` 让模型读到提示词，只在助手回答的位置计算损失。训练结束后，适配器保存在 `$WORK/adapter/adapters.safetensors`。

```bash
mlx_lm.lora --model "$WORK/model" --train --data "$WORK/data" \
  --fine-tune-type lora --mask-prompt --num-layers 8 --batch-size 2 \
  --iters 80 --learning-rate 1e-4 --max-seq-length 256 --seed 42 \
  --steps-per-eval 40 --val-batches -1 --adapter-path "$WORK/adapter"
```

##### 用同一批工单复测

从保存的文件加载适配器，再回答一遍同一份测试集。两次都采用贪心解码，即每一步选择概率最高的词元。预测文件按测试集顺序保存模型原文，每行是一个 JSON 字符串。

```bash
python examples/ticket_post_training.py predict "$WORK/data/test.jsonl" \
  --model "$WORK/model" --adapter "$WORK/adapter" --output "$WORK/tuned.jsonl"
python examples/ticket_post_training.py score "$WORK/data/test.jsonl" "$WORK/tuned.jsonl"
```

先检查模型原文能否直接解析成没有重复键的 JSON 对象，再看字段是否符合约定。类别和优先级分别计分，都除以测试工单总数。格式符合约定、两个字段也都正确，才算整条通过。下表是一次本地实测的结果。

| 模型 | JSON 对象 | 字段符合约定 | 类别正确 | 优先级正确 | 整条通过 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原模型 | 0/18 | 0/18 | 0/18 | 0/18 | 0/18 |
| 加载适配器 | 18/18 | 18/18 | 18/18 | 9/18 | 9/18 |

原模型的 18 份回答都用了 Markdown 代码块，原文因此无法直接解析。去掉代码块后，原模型答对了 11 条的类别和 10 条的优先级。微调后可以直接读取 JSON，但模型把所有工单都判成了 `normal`，漏掉了紧急工单。下一轮可在验证集上分开看 `high` 和 `normal`，再决定补哪些示范。若用这 18 条的表现来决定怎样改模型，就把它们留作回归集，并另备一批未见工单做最终验收。

##### 客服工单的六个字段：给三个示例，还是做微调？ <a href="#ticket-six-fields" id="ticket-six-fields"></a>

顾客发来一条消息，客服系统要从中提取意图、订单号、商品、紧急程度、情绪和是否转人工。给模型看三条标注好的工单，能做到什么程度？作者在 Colab 上用 Qwen2.5-1.5B-Instruct 做了一次对照实验。三组都用相同的字段规则和 JSON 格式样例，回答同一批 300 条合成工单。第二组在提示中另加三条标注工单，第三组用 2,000 条合成工单做 LoRA 监督微调，训练两轮。测试集另用一组句式、商品名和订单号写法。下表列出这次实验报告的结果。

| 设置 | 六字段全对 | 订单号正确率 | 紧急程度正确率 | 情绪正确率 |
| --- | ---: | ---: | ---: | ---: |
| 原模型，零样本 | 55/300（18.3%） | 82.7% | 63.3% | 61.3% |
| 原模型，另给三个固定示例 | 86/300（28.7%） | 81.3% | 74.0% | 71.3% |
| LoRA 微调，零样本提示 | 273/300（91.0%） | 92.7% | 100% | 100% |

微调比给三个示例多答对 187 条工单，六字段全对率高出 62.3 个百分点。剩下 27 条工单中，22 条错在订单号。遇到 `【4726…】` 时，模型曾把订单号填成 `null`。遇到 `#E2026…` 时，模型又把开头的 `#` 一起抄进了答案。测试集中有 160 条带订单号，都用了训练示范里没出现过的写法，其中至少 138 条仍抽对了订单号。下一轮可以补充带括号和井号的训练示范，再用新留出的工单检验这两种错误是否减少。

这里的“六字段全对”按提取后的值计分。评分程序先从回答中截取花括号包住的文本，再解析 JSON，所以带 Markdown 围栏的回答也可能得分。如果标准答案的订单号为 `null`，模型漏写这个键也会计对。前面的报修实验要求整段回答能直接解析、字段齐全。若下游接口有同样的要求，应对三组原始回答按这套规则重新计分。

##### 换成自己的模型和任务 <a href="#own-model-sft" id="own-model-sft"></a>

迁移到自有结构化提取任务（如从订单通知提取订单号与状态）时，先收集覆盖不同表述的真实样例与审核答案，按 MLX LM 格式写成每行一条的 JSONL，包含任务要求、输入消息与目标文本：

```json
{"messages":[{"role":"user","content":"从订单消息提取订单号和状态，只返回包含 order_id 和 status 的 JSON。订单 A102 已签收。"},{"role":"assistant","content":"{\"order_id\":\"A102\",\"status\":\"已签收\"}"}]}
```

把训练样本放到 `train.jsonl`，用来挑选训练设置的样本放到 `valid.jsonl`，最终验收用的样本放到 `test.jsonl`。为同一种状态准备不同说法，分文件时把同一订单的近重复记录放在同一组。测试样本使用训练时没见过的订单。检查用的提示里保留任务要求和订单内容，让模型自己生成答案。

下面沿用上面准备好的 MLX LM 环境。把 `MODEL_DIR` 改成 MLX LM 支持的本地指令模型目录，目录应包含权重、配置和分词器文件，并且能用聊天模板处理上面的消息。把 `DATA_DIR` 改成放这三个文件的目录。先用验证集里的一条订单试答，保存原模型的输出。

```bash
MODEL_DIR=/path/to/your-mlx-model
DATA_DIR=/path/to/your-jsonl-data
RUN_DIR="$(mktemp -d)"
PROMPT='从订单消息提取订单号和状态，只返回包含 order_id 和 status 的 JSON。订单 B207 正在配送。'
mlx_lm.generate --model "$MODEL_DIR" --prompt "$PROMPT" --max-tokens 64 --temp 0
```

用训练文件做一次小规模试跑。以下配置沿用上述工单实验的模型和参数规模，先执行 10 步，确认能读入数据、算出损失和保存适配器。若更换模型或答案长度，检查它支持的层数、上下文长度和微调方式。训练、验证样本连同模板都要放进 `--max-seq-length`。

```bash
mlx_lm.lora --model "$MODEL_DIR" --train --data "$DATA_DIR" \
  --fine-tune-type lora --mask-prompt --num-layers 8 --batch-size 2 \
  --iters 10 --learning-rate 1e-4 --max-seq-length 256 --seed 42 \
  --steps-per-eval 5 --val-batches -1 --adapter-path "$RUN_DIR/adapter"
```

权重和适配器配置都保存在 `$RUN_DIR/adapter`。把这个目录传给 `--adapter-path`，就能让原模型带着适配器回答同一个提示。执行成功说明加载流程通了。要判断训练效果，用同一份验证集比较微调前后，选好方案后再测独立测试集。

```bash
mlx_lm.generate --model "$MODEL_DIR" --adapter-path "$RUN_DIR/adapter" \
  --prompt "$PROMPT" --max-tokens 64 --temp 0
```

单轮 `user` 加 `assistant` 的短答任务可以沿用上面的 `predict` 命令批量生成。把模型、适配器和 `test.jsonl` 的路径换成自己的。订单示例可以分别比较 JSON 格式、订单号和状态。工单的 `score` 命令读取 `category` 和 `priority`，换了字段要按新任务写评分规则。

##### 用 Qwen 写论文摘要 <a href="#qwen-paper-summary" id="qwen-paper-summary"></a>

这个例子输入论文正文，输出一段中文摘要。摘要要交代研究问题、方法、主要结果和原文说明的局限。先用合成的短正文走完数据准备、微调和验收，再换成自己的论文。实验用上文同一个 Qwen2.5-0.5B-Instruct 的 MLX 4 位权重。

**准备正文和摘要。** `examples/data/paper_summaries.jsonl` 每篇论文只占一行。给同一篇论文的预印本和发表版分配同一个 `paper_id`，选用其中一版。按节提取材料时，先把选出的段落并进同一条记录的 `body`。若目的是让模型从正文总结，就从输入移除论文自带的摘要。抽查提取后的正文，确认表格的数字仍能对应到单位、分组和比较对象。

```json
{"paper_id":"train-pdf","split":"train","body":"研究比较了两种 PDF 表格提取方法。研究者标注了 120 篇英文论文的表格，并比较两种方法提取正确的比例。方法 A 的准确率为 89%，方法 B 为 81%。实验未覆盖扫描件。","summary":"研究在 120 篇英文论文上比较了两种 PDF 表格提取方法。方法 A 的准确率为 89%，比方法 B 高 8 个百分点。实验未纳入扫描件，结果能否推广到扫描文档仍待验证。"}
```

下列命令在本书源码仓库根目录运行。若已有上面的 MLX LM 环境和模型目录，可以跳过安装与下载，把 `MODEL_DIR` 设为现有目录。

```bash
PAPER_WORK="$(mktemp -d)"
python3.11 -m venv "$PAPER_WORK/venv"
. "$PAPER_WORK/venv/bin/activate"
python -m pip install "mlx==0.32.1" "mlx-lm==0.31.3"
MODEL_DIR="$PAPER_WORK/model"
hf download mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --revision a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3 \
  --include '*.json' --include '*.safetensors' --include 'merges.txt' --include '*.jinja' \
  --local-dir "$MODEL_DIR"

python examples/paper_summary.py prepare examples/data/paper_summaries.jsonl \
  "$PAPER_WORK/data" --model "$MODEL_DIR" --max-seq-length 512
```

脚本把正文放进用户消息，把审核过的摘要放进助手消息，分别写出 `train.jsonl`、`valid.jsonl` 和 `test.jsonl`。它按模型的聊天模板计算长度，超过预算的样本会报错。512 词元适合本例的短正文。处理真实论文时，先测正文和目标摘要加上模板的长度，再选训练预算。篇幅超过可用上下文时，可以按节先摘取证据，再用证据生成摘要。训练和推理应采用同一种输入整理方式。

**先测原模型，再训练。** 此例的训练配置已定好，因此可以先保存原模型在测试集上的输出。换自己的数据时，用验证集找错误、挑设置，最终测试集留到方案定下以后。生成只使用用户消息，参考摘要留给验收。两个模型用相同的提示和输出长度上限。换成真实论文时，先检查这个上限会不会截断摘要。

```bash
python examples/paper_summary.py predict "$PAPER_WORK/data/test.jsonl" \
  --model "$MODEL_DIR" --output "$PAPER_WORK/base.jsonl" \
  --max-input-tokens 384 --max-new-tokens 128

mlx_lm.lora --model "$MODEL_DIR" --train --data "$PAPER_WORK/data" \
  --fine-tune-type lora --mask-prompt --num-layers 8 --batch-size 2 \
  --iters 30 --learning-rate 1e-4 --max-seq-length 512 --seed 42 \
  --steps-per-eval 15 --val-batches -1 --adapter-path "$PAPER_WORK/adapter"

python examples/paper_summary.py predict "$PAPER_WORK/data/test.jsonl" \
  --model "$MODEL_DIR" --adapter "$PAPER_WORK/adapter" \
  --output "$PAPER_WORK/tuned.jsonl" --max-input-tokens 384 --max-new-tokens 128
```

**按原文验收。** 逐篇看两个模型的摘要。数一数有多少说法得不到原文支持，再数漏了几项必须覆盖的信息。已经提到但写错的信息只计在第一项。把人工核对结果按 `paper_id` 分别写进 `base-review.jsonl` 和 `tuned-review.jsonl`。下列两行是一次实跑后填的适配器评分。脚本按论文编号核对三份文件，汇总空输出、问题数和通过的摘要数。

```jsonl
{"paper_id":"test-water","unsupported_claims":2,"missed_key_points":1}
{"paper_id":"test-museum","unsupported_claims":0,"missed_key_points":0}
```

```bash
python examples/paper_summary.py review "$PAPER_WORK/data/test.jsonl" \
  "$PAPER_WORK/base.jsonl" "$PAPER_WORK/base-review.jsonl"
python examples/paper_summary.py review "$PAPER_WORK/data/test.jsonl" \
  "$PAPER_WORK/tuned.jsonl" "$PAPER_WORK/tuned-review.jsonl"
```

这次实跑用了 8 篇训练正文、2 篇验证正文和 2 篇测试正文。验证损失在第 15 步从 2.215 降到 1.901，第 30 步回升到 2.122。漏水检测的摘要里，原模型把比较检出次数写成了记录失败次数。加载适配器后，模型又把“未测量不漏水时的误报率”写成“未测量漏水时的误报率”，并漏掉了各做 50 次模拟漏水的实验规模。两种模型都只通过了 1 篇。真实论文的摘要质量需要用更大的一批独立样本测量。

**有可靠的判分再加 GRPO。** 先在验证集上试评分器，让同一篇论文的几份候选摘要同时包含正确、漏写和误报的版本，核对判分能否把它们区分开。可以先做一个容易核验的任务，例如同时输出关键结论的数值、单位和证据段落编号，再用这些字段核验结果。自由文本中的推断仍要和原文核对。奖励若只看格式或文字重合，模型可能得高分却遗漏主要发现。

要在 NVIDIA 上比较 SFT 与 SFT 加 GRPO，可用[单卡 SFT 示例](#cuda-sft-recipe)训练同样的问答数据。把生成的每条 `messages` 中的用户消息放进 `prompt`，助手消息放进 `completion`，两个字段都用数组包住。随后从 SFT 权重启动 [GRPO 配方](#grpo-capital-recipe)，把正文留在 `prompt`，把训练用的证据标注放进额外字段，由评分函数读取并为每份生成结果打分。若 SFT 用 PEFT 保存为适配器，先按[合并步骤](#sft-adapter-merge)得到完整权重。验收时用同一批留出论文比较两个模型。实跑覆盖上面的 MLX 流程，GPU 配方按 TRL 官方文档核对。公开的长文训练结果见 [Highlight-Then-Summarize](https://arxiv.org/html/2609.31382)。

##### 通过 API 提交 Gemini 监督微调作业 <a href="#gemini-sft-job" id="gemini-sft-job"></a>

若需把训练托管到云平台，可在 Google Cloud 上提交 Gemini 监督微调作业。数据脚本会把同一批训练样本另存为 `gemini_train.jsonl`。Gemini 的[文本训练数据格式](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/tuning/text)用 `contents` 和 `parts` 表示消息内容，助手角色写成 `model`。下面的用户指令已缩短，实际文件保留完整指令。

```json
{"contents":[{"role":"user","parts":[{"text":"把工单转成 JSON。工单：办公 Wi-Fi 连不上。整个部门都受影响。"}]},{"role":"model","parts":[{"text":"{\"category\":\"network\",\"priority\":\"high\"}"}]}]}
```

先准备已开通计费和相应 API 的 Google Cloud 项目，以及存放训练数据的 Cloud Storage 存储桶，并通过[应用默认凭据](https://docs.cloud.google.com/docs/authentication/set-up-adc-local-dev-environment)授予提交作业与调用推理端点的权限。下面上传合成训练集；评测时只向推理 API 发送工单与指令，标准答案留在本机。

```bash
export GOOGLE_CLOUD_PROJECT=your-project
export GOOGLE_CLOUD_LOCATION=us
export GOOGLE_GENAI_USE_ENTERPRISE=True
TRAIN_URI=gs://your-bucket/ticket-lab/gemini_train.jsonl
python -m pip install --upgrade google-genai
gcloud storage cp "$WORK/data/gemini_train.jsonl" "$TRAIN_URI"
```

将下列代码保存为 `ticket_gemini.py`。脚本通过 `--base-model` 接收支持监督微调的 Gemini 模型 ID（具体可用型号以 [A.5](a5_volatile_facts.md) 与官方支持列表为准），不硬编码易过期的模型代号。`submit` 提交训练并打印作业名，`check` 查询状态并在成功后返回调优端点，供原模型与调优模型按相同推理配置对比。接口见 [Gemini 监督微调文档](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/tuning/supervised-tuning/use)。

```python
import argparse
import json
from pathlib import Path

from google import genai
from google.genai import types

parser = argparse.ArgumentParser()
parser.add_argument("action", choices=("submit", "check"))
parser.add_argument("resource", help="训练数据 URI 或作业名")
parser.add_argument(
    "--base-model",
    help="支持监督微调的基座模型 ID（以附录 A.5 与官方支持列表为准）",
)
parser.add_argument("--test", type=Path)
parser.add_argument("--output-dir", type=Path)
args = parser.parse_args()
if (args.test is None) != (args.output_dir is None):
    parser.error("--test 和 --output-dir 必须一起提供")
if args.action == "submit" and args.test is not None:
    parser.error("评测参数只用于 check")
if (args.action == "submit" or args.test is not None) and not args.base_model:
    parser.error("submit 与带 --test 的 check 必须指定 --base-model")

if args.action == "submit":
    with genai.Client(http_options=types.HttpOptions(api_version="v1beta1")) as client:
        job = client.tunings.tune(
            base_model=args.base_model,
            training_dataset=types.TuningDataset(gcs_uri=args.resource),
            config=types.CreateTuningJobConfig(tuned_model_display_name="ticket-json"),
        )
    print(job.name)
else:
    with genai.Client(http_options=types.HttpOptions(api_version="v1")) as client:
        job = client.tunings.get(name=args.resource)
        print(job.state)
        if job.state in {"JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}:
            raise SystemExit(f"作业 {job.name} 失败或终止：{job.error}")
        if job.state != "JOB_STATE_SUCCEEDED":
            raise SystemExit(0)
        if not job.tuned_model or not job.tuned_model.endpoint:
            raise RuntimeError(f"作业 {job.name} 未返回推理端点")
        endpoint = job.tuned_model.endpoint
        print(endpoint)
        if args.test is not None:
            if args.output_dir.exists():
                raise FileExistsError(args.output_dir)
            with args.test.open(encoding="utf-8") as stream:
                prompts = [json.loads(line)["messages"][0]["content"] for line in stream]
            config = types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
            )
            predictions = {}
            for name, model in (("base", args.base_model), ("tuned", endpoint)):
                predictions[name] = [
                    client.models.generate_content(model=model, contents=prompt, config=config).text or ""
                    for prompt in prompts
                ]
            args.output_dir.mkdir()
            for name, outputs in predictions.items():
                with (args.output_dir / f"{name}.jsonl").open("x", encoding="utf-8") as stream:
                    for output in outputs:
                        print(json.dumps(output, ensure_ascii=False), file=stream)
```

提交前先查 [A.5](a5_volatile_facts.md) 与[官方模型和地区微调支持页](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/tuning/supervised-tuning)，确认 `BASE_MODEL` 为当前受支持的可用 ID。提交后把返回的完整作业名填入 `JOB`，待作业成功后再带评测参数运行，两份输出使用本地实验的同一评分脚本核对微调前后变化。

```bash
BASE_MODEL="gemini-3.8-flash"  # 替换为附录 A.5 与官方微调页确认的当前可用模型 ID
python ticket_gemini.py submit "$TRAIN_URI" --base-model "$BASE_MODEL"
JOB="projects/your-project/locations/us/tuningJobs/your-job-id"
python ticket_gemini.py check "$JOB"
python ticket_gemini.py check "$JOB" --base-model "$BASE_MODEL" \
  --test "$WORK/data/test.jsonl" --output-dir "$WORK/gemini"
python examples/ticket_post_training.py score "$WORK/data/test.jsonl" "$WORK/gemini/base.jsonl"
python examples/ticket_post_training.py score "$WORK/data/test.jsonl" "$WORK/gemini/tuned.jsonl"
```

Gemini 托管整套训练作业，提交后由平台完成调度与训练；执行前务必确认目标模型和部署区域均在当前支持范围内。

##### Tinker <a href="#tinker-training" id="tinker-training"></a>

如果需要自己决定每轮怎样采样、怎样算损失，可以用 [Tinker](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/trainingclient/)。先选一个服务支持的起始模型。Tinker 负责提供和管理算力，把采样、计算梯度和更新参数分别做成可调用的接口。读者可以自己把这些操作接成训练循环，也可以从 [Tinker Cookbook](https://tinker-docs.thinkingmachines.ai/cookbook/quickstart/) 的现成配方起步。训练后的 LoRA 适配器可以[下载并转换为推理框架支持的格式](https://tinker-docs.thinkingmachines.ai/cookbook/deployment/basics/)。

### A.7.5 用同一客户端比较两个服务引擎

**目标与环境。** 在同一张空闲 GPU 上依次启动 vLLM、SGLang，使用同一份完整本地权重、分词器、精度、上下文上限与请求序列。这里只绑定本机回环地址。先选两者共同支持的标准模型；量化、多模态、投机解码与 adapter 服务属于后续独立实验。

在 vLLM 服务环境运行下面命令；先从日志确认权重精度、KV 类型、最大长度与可用 KV 容量。参数依据 [vLLM serve](https://docs.vllm.ai/en/latest/cli/serve/)。

```bash
vllm serve "$MODEL_DIR" --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 2048 \
  --gpu-memory-utilization 0.8 --no-enable-prefix-caching
```

完成第一轮并停止该服务后，在 SGLang 环境运行第二个命令；参数依据 [SGLang 服务配置](https://docs.sglang.io/docs/advanced_features/server_arguments)。两种内存比例参数的管理范围不完全相同，数值相等不表示实际显存相等；同时记录峰值占用与 KV 容量。

```bash
python -m sglang.launch_server --model-path "$MODEL_DIR" \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --context-length 2048 --mem-fraction-static 0.8 --disable-radix-cache
```

两轮均用固定版本的 SGLang 压测客户端，通过同一个 OpenAI-compatible completions 协议测量。下面的 `--backend vllm` 选择该协议客户端，并不要求被测服务只能是 vLLM；接口定义见[压测指南](https://docs.sglang.io/docs/developer_guide/bench_serving)。随机词元负载在本地生成，不下载公共数据集。

```bash
export ENGINE=vllm  # 第二轮改为 sglang
for RATE in 1 2 4; do
  python -m sglang.bench_serving \
    --backend vllm --base-url http://127.0.0.1:8000 \
    --model "$MODEL_DIR" --tokenizer "$MODEL_DIR" \
    --dataset-name random-ids --random-input-len 256 --random-output-len 64 \
    --random-range-ratio 1 --num-prompts 200 --seed 42 \
    --request-rate "$RATE" --max-concurrency 64 --warmup-requests 10 \
    --extra-request-body '{"temperature":0}' \
    --output-file "$RUN_DIR/${ENGINE}-${RATE}.jsonl" --output-details
done
```

`random-ids` 使用本地随机整数词元；不要换成 `random`，后者在缺少本地数据时可能下载 ShareGPT，见[官方数据生成实现](https://github.com/sgl-project/sglang/blob/main/python/sglang/benchmark/datasets/random.py)。词元解码成文本再重新分词后，长度可能变化，应以服务端实际计数核对。

这是容量冒烟负载。固定长度、强制输出预算的随机请求只回答性能问题，不能回答真实质量或生产容量。正式比较再增加本地脱敏的请求轨迹，保留输入/输出长度分布、到达时间、共享前缀与取消行为；确认两端实际处理的 token 数一致。禁用前缀缓存用于第一轮消融，再启用缓存并重放相同真实前缀；冷缓存与热缓存分开报告。

固定并发上限会限制实际到达率。出现客户端等待时，不能把目标 `request-rate` 当成服务已承接的速率；同时记录实际发出率、完成率、失败数与客户端 CPU/网络负载。每个测点先预热，再重复运行，保留各轮结果与运行顺序，不能挑最快的一轮。

### A.7.6 把指标变成可诊断的结论

设请求 $$i$$ 的发送时间为 $$t_{i,0}$$，首个输出词元到达为 $$t_{i,1}$$，末个输出词元到达为 $$t_{i,n_i}$$，输出词元数为 $$n_i$$。客户端口径下：

$$
\mathrm{TTFT}_i=t_{i,1}-t_{i,0},\qquad
\mathrm{TPOT}_i=\frac{t_{i,n_i}-t_{i,1}}{n_i-1}\quad(n_i>1).
$$

单词元响应没有 TPOT，应单列而非填零。p95 TTFT 是请求 TTFT 样本的第 95 百分位；p95 TPOT 是请求内平均出词时间的第 95 百分位。它们都不是“95% 的词元间隔”，一次流式返回多个词元时更要保留分块计时口径，详见 [11.13 节](../11_serving/11.13_best_practices.md)。

若测量窗口长度为 $$T$$，成功完成请求集合为 $$S$$，输出吞吐定义为 $$Q_{\mathrm{out}}=\sum_{i\in S}n_i/T$$。同时报告失败率与在途未完成数，不能把失败请求直接丢掉制造高吞吐。“p95 吞吐”只有在定义了固定窗口的吞吐时间序列后才有意义；通常更有用的是指定到达率下的 p95 延迟和整体吞吐。

质量由冻结测试集的任务指标衡量；性能配置改变后仍要重测。显存同时记录引擎的 KV 池容量、设备进程占用及训练张量峰值，它们不是同一指标。成本用完成同一合格工作量所需 GPU 小时衡量；云端再乘实际资源单价，重试、失败和预热都计入预算。

| 观察 | 首先验证的原因 | 单因素对照 |
| --- | --- | --- |
| 低负载 TTFT 已高 | 长输入、分词、冷启动或 prefill 慢 | 相同输出长度，缩短输入 |
| 到达率升高后 p95 TTFT 激增 | 排队、KV 不足导致抢占 | 降到达率，观察队列与抢占 |
| TTFT 正常、TPOT 高 | decode 带宽、批内竞争或通信 | 固定输入，改变并发与输出长度 |
| 峰值吞吐高但错误率上升 | 超时、过载、客户端瓶颈 | 加入失败与取消，重算合格吞吐 |
| 显存下降但质量退化 | 量化误差、截断、模板不一致 | 恢复精度/长度/模板，逐项消融 |

一次可交付实验应能回答：为什么采用该方法，收益出现在哪类输入，代价转移到什么资源，哪些测试能推翻结论。只有质量、延迟与预算同时达标的配置，才进入下一轮规模实验。

### A.7.7 专家决策与排障清单

工程经验的价值在于缩小搜索空间。以下清单把前文机制转成排查顺序；它不承诺通用最优参数，也不以本文配方代替目标环境的验证。

#### 训练：先排除无效工作，再减少资源开销

| 何时采用 | 先看什么 | 常见误区 |
| --- | --- | --- |
| 扩大数据或训练步数 | 抽看高损失样本，核验来源重复、答案截断、监督词元占比；按任务分层看退化 | 把格式噪声造成的高 loss 当成知识不足 |
| 微批受显存限制，采用梯度累积 | 对齐有效词元分母、更新次数和学习率进度；检查尾部不足一组的批次 | 批量数字相同就认为更新等价；累积更大就一定更快 |
| 使用 AMP 与激活检查点 | 先找非有限值首次出现的位置；确认峰值是否来自激活，再决定重算范围 | 把全模型强制转低精度当成 AMP；把激活重算当作训练状态恢复 |

有梯度缩放时，一个累积窗口内保持缩放因子不变，累积结束后再反缩放、裁剪和更新，见 [PyTorch AMP 示例](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)。激活检查点以重算换内存；同名的持久化检查点解决中断恢复，两者分别见 [7.5 节](../07_distributed_training/7.5_activation_checkpointing.md)与 [7.7 节](../07_distributed_training/7.7_checkpoint.md)。

#### 后训练：按监督信号选方法

有正确示范而模型不会遵循任务时，先做 SFT；显存或多任务维护预算有限时，再评估 LoRA。LoRA 是参数更新方式，可与 SFT、DPO 组合，不是另一种监督信号。有可信偏好对时考虑 DPO；能构造可靠在线奖励并承担采样成本时考虑 GRPO，参见 [8.5 节](../08_alignment/8.5_practice.md)。

先看失败题是否真正缺能力，再看标签与奖励能否区分好坏。DPO 要检查被截断的偏好差异；GRPO 要同时看奖励方差、输出长度和独立正确率，参见 [DPO](https://huggingface.co/docs/trl/dpo_trainer)与 [GRPO](https://huggingface.co/docs/trl/grpo_trainer)接口。格式得分上涨、答案更长或组内全同分，都不能单独证明能力增长；为奖励设计反例，比继续调学习率更能发现失真。

#### 推理：让优化匹配请求分布

| 何时采用 | 先看什么 | 常见误区 |
| --- | --- | --- |
| 重复长前缀多，启用前缀缓存 | 可复用词元比例、命中率与冷/热 TTFT | 期望它加速新词元解码 |
| 权重或 KV 容量紧张，评估量化 | 两类内存分别占多少、硬件内核支持、长输入质量 | 位宽更低就必然更快 |
| 单卡容量不足或需降低延迟，评估 TP | 通信时间、互连与同卡数多副本对照 | GPU 数翻倍就应吞吐翻倍 |
| 长 prefill 干扰流式尾延迟，评估 PD 分离 | KV 传输、两侧队列及资源配比 | 默认它会提高吞吐 |
| 解码延迟是主要约束，评估投机 | 接受率、草稿与验证开销，低/高并发分别比较 | 只报接受率，不报端到端收益 |

这些边界对应 [vLLM 前缀缓存](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)、[量化支持](https://docs.vllm.ai/en/latest/features/quantization/)、[并行部署](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/)、[PD 分离](https://docs.vllm.ai/en/latest/features/disagg_prefill/)和[投机解码](https://docs.vllm.ai/en/latest/features/speculative_decoding/)。按 [11.13 节](../11_serving/11.13_best_practices.md)先固定服务目标，再逐项加入优化；若复杂度增加而合格请求成本未降，应保留较简单的配置。

正文第 2 至第 14 章涉及的各框架源码类名、配置键与版本锁定参数，集中对照见 [A.9 主流框架实现与配置对照](a9_impl_reference.md)。
