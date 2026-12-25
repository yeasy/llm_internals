## A.7 开源框架工程实践

本附录把第 7、8、11 章的机制接到三条工程工作流：先用本地数据完成一次可检查的微调，再按显存与通信瓶颈扩展分布式训练，最后用统一客户端比较推理服务的质量与成本。选择框架时，以相同任务、相同预算下的实测结果为准。正文各章迁出的源码类名、配置键与启动参数收录于 [A.9](a9_impl_reference.md)。

CUDA 训练配方与服务压测各用独立环境，完整脚本与集成片段分别标明。这些 GPU 配方按官方文档与源码核对过接口，未在本书环境中实跑；动手前先保存依赖版本与启动命令，并按业务目标预设验收门槛。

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
| 质量 | 原模型、SFT、候选方法在同一保留集的逐题结果 | 查退化任务与数据分布，不只看 loss |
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
grad_accum = int(os.environ.get("GRAD_ACCUM", "4"))
if max_length < 1 or grad_accum < 1:
    raise ValueError("MAX_LENGTH 与 GRAD_ACCUM 必须为正整数")
local_rank = int(os.environ.get("LOCAL_RANK", "0"))
if local_rank == 0 and ((run_dir / "sft").exists() or (run_dir / "sft-final").exists()):
    raise FileExistsError("请使用新的实验目录，避免覆盖或混合结果")
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
if tok.eos_token is None:
    raise ValueError("本例要求分词器定义 eos_token")
if tok.pad_token is None:
    # 不要让 pad_token 与 eos_token 相同：按词元编号屏蔽填充位的 collator 会把真正的 EOS 一并屏蔽。
    vocab = tok.get_vocab()
    for candidate in ("<|finetune_right_pad_id|>", "<|pad|>", "<pad>"):
        if candidate in vocab and vocab[candidate] != tok.eos_token_id:
            tok.pad_token = candidate
            break
if tok.pad_token_id is None or tok.pad_token_id == tok.eos_token_id:
    raise ValueError("请指定独立的填充词元，其 ID 必须与结束词元不同")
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
use_lora = os.environ.get("USE_LORA", "1") == "1"
# LoRA 的基座冻结，可用 BF16；全参数训练的参数兼作主权重，须为 FP32。
model = AutoModelForCausalLM.from_pretrained(
    model_dir, local_files_only=True,
    dtype=torch.bfloat16 if use_lora else torch.float32,
)
model.config.use_cache = False
# LoRA 的学习率通常比全参数微调高约一个数量级，见 8.4 节。
default_lr = 2e-4 if use_lora else 2e-5
lr = float(os.environ.get("LEARNING_RATE", str(default_lr)))
lora = LoraConfig(
    task_type="CAUSAL_LM", r=16, lora_alpha=32,
    lora_dropout=0.0, target_modules="all-linear", bias="none",
) if use_lora else None
args = SFTConfig(
    output_dir=str(run_dir / "sft"), max_steps=10,
    per_device_train_batch_size=1, gradient_accumulation_steps=grad_accum,
    per_device_eval_batch_size=1, learning_rate=lr,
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

脚本中的学习率、秩与步数是冒烟配置，不是任务最优值。脚本用 `bf16=True` 开启自动混合精度：全参数对照以 FP32 加载权重，若改用 BF16 加载，学习率 $$2\times10^{-5}$$ 的小更新会大量被舍入吞掉，见 [7.6 节](../07_distributed_training/7.6_mixed_precision.md)。LoRA 只训练低秩增量，激活和基座前向成本仍在；`all-linear` 的支持与排除规则见 [PEFT LoRA 接口](https://huggingface.co/docs/peft/package_reference/lora)。正式比较应固定样本顺序、有效训练词元数和评测集，再分别给两种方法相同的调参预算，而不是要求它们共用一个最优学习率。

**验收。** 首批打印的监督文本应包含答案而不包含问题；再抽查边界样本的 EOS、特殊词元与实际截断结果。十步内 loss 与梯度须有限，验证集可评估，LoRA 可训练参数应少于总参数。随后选一个小训练子集检验能否过拟合；若做不到，先检查监督标签、优化器和数据，再扩大数据量。

LoRA 保存的是 adapter，不能当成完整权重目录直接交给任何服务引擎。以下是独立的重载片段，使用原始本地基座；对应 [PEFT 模型加载接口](https://huggingface.co/docs/peft/package_reference/peft_model)。对保存前后模型输入同一批词元，比较 logits 或确定性解码结果，再评估保留集。

```python
import os
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(
    os.environ["MODEL_DIR"], local_files_only=True, dtype=torch.bfloat16,
)
restored = PeftModel.from_pretrained(
    base, str(Path(os.environ["RUN_DIR"]) / "sft-final"),
    local_files_only=True,
).eval()
```

<a id="sft-adapter-merge"></a>

#### 合并 SFT 适配器

如果下一阶段需要完整 SFT 权重，确认重载结果后再合并。本片段适用于非量化基座，合并结果沿用基座的加载精度，因此重载时应显式指定 `dtype`：Transformers v4 省略该参数时按 FP32 加载，导出的文件会大一倍；v5 起默认沿用检查点中记录的精度。若要减小合并的舍入误差，可在 FP32 下计算 $$W_0 + (\alpha/r)AB$$，再转回 BF16。合并后，用同一批提示在目标推理引擎上重跑保留集评测，并比较合并权重与动态加载 LoRA 的贪心输出。接口见 [PEFT 合并说明](https://huggingface.co/docs/peft/package_reference/tuners#peft.tuners.tuners_utils.BaseTuner.merge_and_unload)。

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

若单卡容纳完整模型，可以把前述单卡脚本作为 DDP 起点，由 Trainer 管理分布式训练。与单卡比较时，用 `GRAD_ACCUM` 把累积步数减半，使名义全局批量不变，以免把扩大批量的效果算作并行收益：

```bash
GRAD_ACCUM=2 torchrun --standalone --nproc_per_node=2 sft_local.py
```

对自己编写的训练循环，下面是**集成片段，不是完整脚本**。调用者必须提供各 rank 相同初始化的模型与分片后的 DataLoader；`blocks` 必须由目标架构明确提供，不能猜测属性路径。调用点位于创建模型之后、优化器之前；二选一，不能叠加 DDP 与 FSDP2。若主机内存容不下每个进程各建一份完整模型，应先在 `with torch.device("meta"):` 下建立空骨架，经 `fully_shard` 切分后再调用 `to_empty()` 并加载分片权重。模型参数应以 FP32 传入。`fsdp2` 分支的混合精度策略以 BF16 计算、以 FP32 归约梯度；`ddp` 分支没有这项设置，训练循环要用 `torch.autocast("cuda", dtype=torch.bfloat16)` 包住前向与损失计算，两条分支的计算精度才一致。接口与初始化顺序见 [DDP 教程](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html)和 [FSDP2 教程](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)。

```python
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
dist.init_process_group("nccl")

def prepare(model, blocks, mode):
    if mode == "ddp":
        model = DDP(model.cuda(local_rank), device_ids=[local_rank])
    elif mode == "fsdp2":
        mp = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
        )
        for block in blocks:
            fully_shard(block, mp_policy=mp)  # 由内向外，形成逐层通信单元
        fully_shard(model, mp_policy=mp)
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

[Megatron-Core](https://docs.nvidia.com/megatron) 提供可组合的 Transformer 层、并行通信、流水线调度和分布式优化器；Megatron-LM 是使用这些构件的参考训练实现。它适合需要张量并行（TP）、流水线并行（PP）、上下文并行（CP）或专家并行（EP）的模型与集群，不能只给前面的 Trainer 加一个开关就完成迁移。并行机制见第 7 章，这里关注构件如何形成完整任务。

**输入与运行路径。** 先准备模型结构、分词器、数据划分、精度和并行配置；从头预训练可随机初始化，微调则需要映射到目标架构的预训练权重。Megatron-LM 的经典预训练数据路径将文本预处理为 `.bin`/`.idx`，不是直接把前述 SFT JSONL 当成训练输入，见[快速入门](https://docs.nvidia.com/megatron/quickstart)。启动器创建各 rank，初始化通信组；模型按 TP/PP 等布局实例化，数据加载器按数据并行（DP）分样本；流水线调度器组织微批的前向与反向，优化器完成同步后的更新，检查点系统保存各 rank 的状态。先沿官方最小训练循环接通这条路径，再接真实数据与完整模型。

**拓扑示例。** 对不启用 CP、EP 的稠密模型，16 卡可组成 `TP=4、PP=2、DP=2`：每个副本有两段流水线，每段四卡切张量，两个副本读取不同样本。这只是可检查的布局示意，不是通用最优配置。TP 优先放在高带宽互连域内；PP 要评估阶段负载与微批数量，长序列激活压力再考虑 CP，MoE 才评估 EP，依据[并行策略](https://docs.nvidia.com/megatron/parallelism-guide)与[性能指南](https://docs.nvidia.com/nemo/megatron-bridge/latest/performance-guide.html)。扩卡后先确认实际通信组与预期一致，再测暴露的通信时间、流水线空泡和有效词元吞吐。

**检查点与导出。** 分布式训练检查点用于恢复模型、优化器及训练进度；完整恢复还要保存并核对随机数与数据采样状态，见 [7.7 节](../07_distributed_training/7.7_checkpoint.md)。能否换拓扑续训，还受[优化器检查点格式](https://docs.nvidia.com/megatron/api-guide/core/dist-checkpointing)与[数据加载状态](https://docs.nvidia.com/nemo/megatron-bridge/latest/training/checkpointing.html)限制，不能从“支持分片加载”推断全部状态可任意重分片。交给 vLLM、SGLang 或 TensorRT-LLM 前，要另行导出目标格式；[Megatron Bridge](https://docs.nvidia.com/nemo/megatron-bridge/latest/bridge-tech-details.html)为受支持架构处理配置、参数名称、QKV 布局与并行分片的转换。导出后用相同输入词元比较 logits 或确定性输出，并在保留集复评；文件能加载不等于转换正确。

**验收与排障。** 先做小批的一步更新对照和同拓扑中断恢复，再扩大规模。loss 异常先查词元、掩码与损失分母；启动长时间等待先查[数据索引构建与共享缓存](https://docs.nvidia.com/megatron/data-loading)；计算卡死查首个报错 rank、通信组与 collective 次序；GPU 空等查流水线不均衡、微批不足与数据供给。多种并行同时打开会扩大排查空间，应逐项加入并留下对照。

#### DeepSpeed：按状态开销选择 ZeRO 与卸载

**输入与运行路径。** 保留已有 PyTorch 模型与数据处理，增加 DeepSpeed 配置，明确微批、梯度累积、精度、优化器和 `zero_optimization`。自写循环通过 `deepspeed.initialize` 得到 engine，前向后由 engine 的 `backward` 与 `step` 管理梯度同步和更新，见[训练入口](https://www.deepspeed.ai/getting-started/)。Trainer 集成则传入 `deepspeed` 配置，由 Trainer 驱动；两条路径不要混用。使用集成支持的 `"auto"` 对齐批量、学习率等共同字段，或确保显式值一致，并核对最终生效配置，见 [Transformers 集成指南](https://huggingface.co/docs/transformers/deepspeed)。

**选择示例。** 权重可常驻但训练状态超预算时，先评估 ZeRO-1/2；参数本身也成为瓶颈时再评估 ZeRO-3。[ZeRO](https://www.deepspeed.ai/tutorials/zero/)的三个阶段依次分片优化器状态、梯度和参数，ZeRO-3 在计算时按需收集参数。若优化器仍挤占显存，可试 `offload_optimizer` 的 CPU 卸载；参数卸载 `offload_param` 属于 ZeRO-3 路径，见[集成配置](https://huggingface.co/docs/transformers/deepspeed)。例如，ZeRO-2 已能放下模型时，先比较有无 CPU 优化器卸载的峰值显存与 step 时间；容量收益必须连同 CPU 内存、计算及数据传输成本一起衡量，见 [ZeRO-Offload](https://www.deepspeed.ai/tutorials/zero-offload/)。激活占主导时，仍回到长度、微批和重算策略，不能只升 ZeRO 阶段。

**保存与交付。** engine 的训练检查点包含分片状态，原生 `save_checkpoint` 要由所有进程参与，单独让 rank 0 调用会等待其他 rank。用于推理时，要另存常规模型权重；ZeRO-3 的 16 位权重保存需按集成配置收集分片，或用[官方权重恢复工具](https://deepspeed.readthedocs.io/en/latest/model-checkpointing.html)从 ZeRO 检查点恢复完整 `state_dict`，并预算 CPU 内存。再配齐模型配置与分词器，重载复评，不能把任意一个 rank 的文件当完整模型。

**验收与排障。** 对照相同有效批量的一步更新，验证检查点恢复和推理导出两条路径；同时量显存、主机内存与稳态 step 时间。初始化 OOM 查分片加载是否真正生效；卸载后变慢查 CPU 优化器、主机内存与传输；保存卡死查所有 rank 是否进入同一保存调用。单卡或 DDP 已满足预算时，保留较简单的路径；选择框架的依据是瓶颈与完整交付成本。

### A.7.4 DPO、PPO 与 GRPO：先检查学习信号

**选择依据。** 有可靠的成对偏好、但没有可信在线奖励时先做 DPO；能自动验证答案且愿意支付在线采样成本时再实验 GRPO。两者都必须与相同起点的 SFT 对照，不能拿不同数据、不同基座的最终分数归因于算法。

<a id="dpo-recipe"></a>

#### 离线偏好优化

把同一条用户消息和两份助手回答写入 `preference_train.jsonl` 与 `preference_valid.jsonl`。`chosen` 是审核者更认可的回答，`rejected` 是较差的回答。

```json
{"prompt":[{"role":"user","content":"用一句话解释 KV cache。"}],"chosen":[{"role":"assistant","content":"KV cache 缓存已处理词元的键和值，供后续解码复用。"}],"rejected":[{"role":"assistant","content":"KV cache 会省去所有注意力计算。"}]}
```

在新脚本中复用单卡 SFT 示例的导入、目录、模型和 LoRA 设置，让 `MODEL_DIR` 指向已通过评测的完整本地 SFT 权重，另设新的 `RUN_DIR`。传入 `peft_config=lora` 且不另传 `ref_model` 时，`DPOTrainer` 通过临时禁用适配器（`disable_adapter()`）复用冻结基座充当参考策略，省去双倍权重显存；若做全参数 DPO，则必须为参考模型预留独立显存或预先离线缓存参考对数概率。数据与配置见 [DPOTrainer](https://huggingface.co/docs/trl/dpo_trainer)。

```python
from trl import DPOConfig, DPOTrainer

assert lora is not None, "本片段要求在完整 SFT 权重上新建 LoRA"
preference = load_dataset("json", data_files={
    "train": str(data_dir / "preference_train.jsonl"),
    "validation": str(data_dir / "preference_valid.jsonl"),
})
dpo = DPOTrainer(
    model=model, processing_class=tok, peft_config=lora,
    train_dataset=preference["train"], eval_dataset=preference["validation"],
    args=DPOConfig(
        output_dir=str(run_dir / "dpo"), max_steps=50,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        learning_rate=5e-6, beta=0.1,
        max_length=512,  # 提示与回答合计；超长时从末尾截断
        bf16=True, fp16=False, logging_steps=5,
        eval_strategy="steps", eval_steps=10,
        save_strategy="steps", save_steps=10, load_best_model_at_end=True,
        report_to="none",
    ),
)
dpo.train()
dpo.save_model(str(run_dir / "dpo-final"))
```

训练结束后，`dpo-final` 保存验证损失最低的检查点对应的适配器。若改用长度归一化的损失，$$\beta$$ 须相应调大，见 [8.3.5 节](../08_alignment/8.3_dpo.md)。

**验收与排障。** 训练时同时记录 `rewards/chosen`、`rewards/rejected`、`rewards/margins` 与 `logps/chosen` 四条曲线。若 `rewards/margins` 上涨而 `logps/chosen` 持续下降，就发生了[似然位移](../08_alignment/8.3_dpo.md)：差距来自劣回答被压得更低，优回答的概率并未提高。此时可尝试调大 $$\beta$$、降低学习率或加入少量 SFT 损失。还要核对截断是否裁掉了 `chosen` 与 `rejected` 的差异段，并在独立保留集上评估盲测胜率、长度分布与通用能力回退。

<a id="rl-step-verify"></a>
<a id="capital-reward-update"></a>

#### 三词元单步策略梯度核验

接入在线 RL 框架前，先用一小段 PyTorch 核对 [8.2.1 节](../08_alignment/8.2_rlhf.md#score-to-update)中标量奖励如何反传。它只验证张量计算，不是真实的 RL 任务：

```python
import torch

logits = torch.nn.Parameter(torch.zeros(3))
sampled = torch.tensor([0, 1, 0, 2])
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

手算采用总体标准差（0.5），得到优势 $$[+1, -1, +1, -1]$$；[TRL v1.7.0](https://github.com/huggingface/trl/blob/v1.7.0/trl/trainer/grpo_trainer.py) 默认除以样本标准差加 $$10^{-4}$$，同一组优势约为 $$[+0.866, -0.866, +0.866, -0.866]$$，更新方向一致。

<a id="grpo-countdown-recipe"></a>
<a id="grpo-capital-recipe"></a>

#### 用确定性 AST 验证器做 Countdown RLVR

RLVR 需要两个条件：题目有多条推导路径，验证器能防作弊。封闭式事实题（如“某国首都”）不合适：模型若已记住答案，整组全对；若不知道，又几乎不可能采样到正确答案，两种情况下组内奖励方差都为零。常用的小型任务是 **Countdown（目标数四则运算）**：给定一组正整数与目标值（例如用 `[3, 3, 8, 8]` 算出 `24`），要求模型把表达式写在 `<answer>...</answer>` 中，每个给定整数恰好使用一次，且只用加减乘除。

仓库中的脚本 `examples/rlvr_countdown_verifier.py` 只用标准库，演示验证器的四项基本要求：① **禁用 `eval()`**，用 `ast.parse` 解析后只对白名单内的节点求值，拦截代码注入；② **校验输入数字的多重集**，拦截直接写目标数 `24` 或重复用数 `8+8+8` 的作弊；③ **使用精确有理数 `Fraction`**，避免 `8 / (3 - 8 / 3)` 因浮点误差得到 `23.99999999999999` 而误判为错；④ **只接受唯一的 `<answer>` 块**，防止罗列多个候选答案。在仓库根目录运行，可核对五类作弊或异常输入的判定，以及 GRPO 与 Dr.GRPO 的优势差异：

```bash
python3 examples/rlvr_countdown_verifier.py
```

下面把同一个验证函数接入 TRL 的 `GRPOTrainer`。片段沿用单卡 SFT 示例的导入、目录、模型和 LoRA 设置，在完整 SFT 或指令权重上运行；脚本放在仓库根目录，才能导入 `examples`。`use_vllm=True` 需另装 vLLM（TRL v1.7.0 支持 0.14.0 至 0.23.0），不要与 A.7.5 的服务环境共用；更大规模的采样可改用 [verl 的异步训练模式](https://verl.readthedocs.io/en/latest/advance/v1_async_trainer.html)，系统问题见 [8.7 节](../08_alignment/8.7_online_rl_systems.md)。

```python
from trl import GRPOConfig, GRPOTrainer
from examples.rlvr_countdown_verifier import verify_countdown

countdown_data = load_dataset("json", data_files=str(
    data_dir / "countdown_train.jsonl"), split="train")


def countdown_reward(completions, numbers, target, **kwargs):
    scores = []
    for messages, nums, tgt in zip(completions, numbers, target):
        text = messages[0]["content"] if isinstance(messages, list) else str(messages)
        reward, _ = verify_countdown(text, nums, tgt)
        scores.append(reward)
    return scores


grpo = GRPOTrainer(
    model=model, processing_class=tok, peft_config=lora,
    reward_funcs=countdown_reward, train_dataset=countdown_data,
    args=GRPOConfig(
        output_dir=str(run_dir / "grpo"), max_steps=100,
        per_device_train_batch_size=8, num_generations=8,
        gradient_accumulation_steps=2, max_completion_length=512,
        learning_rate=5e-6, beta=0.0, scale_rewards="group", loss_type="dapo",
        bf16=True, fp16=False, report_to="none", save_strategy="steps",
        save_steps=25, use_vllm=True, remove_unused_columns=False,
    ),
)
grpo.train()
grpo.save_model(str(run_dir / "grpo-final"))
```

每条 `countdown_train.jsonl` 记录包含 `prompt`、`numbers` 与 `target` 字段。`loss_type="dapo"` 是 TRL v1.7.0 的默认值，对批内全部有效词元统一归一化，避免 [8.2.4 节](../08_alignment/8.2_rlhf.md#rl-verifiable-rewards)的长度偏置；每组采样 8 条，使组内均值与方差的估计更稳定。需要价值模型与 GAE 的完整 PPO，可参考 [verl 的 GSM8K 配方](https://verl.readthedocs.io/en/latest/start/quickstart.html)（`python3 -m verl.trainer.main_ppo`）。

**先攻击自己的验证器。** 开训前，用空串、多标签、除零、分数与小数的等价写法、超长重复和注入代码对验证器做单元测试。开训后持续监控四项指标：组内全对或全错的比例（决定有效梯度占比）、回答长度漂移、截断率，以及留出题集上的无偏 pass@$$k$$。若奖励上涨而留出集 pass@1 停滞，先查验证器漏洞和训练分布是否过窄。

<a id="own-model-sft"></a>

#### 微调前置门禁、数据模板核查与灰度上线清单

许多微调需求可以用更简单的办法解决。立项前先对照下表：

| 业务诉求 | 优先工程方案 | 何时才真正启动微调 |
| --- | --- | --- |
| 固定字段 JSON / 枚举抽取 | 推理引擎[约束解码](../11_serving/11.7_constrained_decoding.md)（`json_schema`）加现成强基座 | 高并发下需要降低成本，把大模型或 API 的能力蒸馏到 1.5B–7B 的小模型 |
| 私有知识、实时政策或文档问答 | 向量检索（[12.4 节](../12_encoder_models/12.4_modern_retrieval.md)）与工具调用 | 领域术语与推理习惯严重偏离预训练分布，检索后仍频繁误用 |
| 规则与风格指令遵循不稳 | 精简系统提示、少量高质量示范或切换更强模型 | 数千词元固定规则造成过高前缀延迟，需内化进权重 |
| 复杂数学、代码与多步工具推理 | 推理模型加合理思考预算（[9.5 节](../09_decoding/9.5_test_time_scaling.md)） | 提示已触顶，且能构造防作弊确定性验证器执行 RLVR |

确需微调时，逐项完成以下五项检查：

1. **聊天模板与特殊词元**：多轮 SFT 用 `assistant_only_loss=True` 时，聊天模板须含 `{% generation %}` 标记，而许多模型自带的模板没有。TRL 会为 Qwen3 等已收录的模型族自动换用训练模板，其他模型需要自行补写，或改用按角色标记定位的 collator（见 [8.1.2 节](../08_alignment/8.1_sft.md)）。对带 `<think>...</think>` 的推理模型，还要约定多轮历史是否保留旧轮次的思考内容。清洗数据时，剔除用户输入中伪造的角色结束符，以及合成数据中残留的拒答套话和截断的句子。
2. **序列打包与样本隔离**：TRL 启用 `packing=True` 时，默认策略 `bfd` 为每条样本重置 `position_ids`，由注意力实现据此识别样本边界；`wrapped` 把样本连成一条词元流，不做隔离。TRL v1.7.0 只对 FlashAttention 系列实现保证 `bfd` 的隔离，其他实现会给出跨样本污染的警告。开训前用两条短样本检查：改动前一条，不应改变后一条的 logits（见 [8.1.4 节](../08_alignment/8.1_sft.md)）。
3. **混入通用数据防退化**：垂直任务的训练集不宜只含单一格式的样本，应混入一部分通用指令、多轮对话、代码与安全数据，以减轻原有能力的退化。InstructGPT 用 SFT 为 PPO 准备初始模型时混入 10% 的预训练语料，理由是有助于后续 PPO 训练，这一比例可作参考；具体比例由独立的回归集确定（见 [8.5.1 节](../08_alignment/8.5_practice.md)）。
4. **按验证集选检查点，测试集只用一次**：训练多轮时设 `eval_strategy="steps"`，保留验证指标最优的检查点；验证损失反弹后，不要直接采用最后一步的权重。根据某个集合的错例补过数据后，该集合就只能当验证集用，最终放行依据另行封存的测试集和配对回归集（见 [8.5.5 节](../08_alignment/8.5_practice.md)）。
5. **分步上线**：离线通过后，先用影子流量检查真实分布下的输出长度、TTFT/TPOT 与解析失败率，再做小流量灰度发布，最后用 A/B 实验比较采纳率、重试率与转人工率；把线上错例脱敏后补入回归集。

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

两轮均用固定版本的 SGLang 压测客户端，通过同一个 OpenAI-compatible completions 协议测量。下面的 `--backend vllm` 选择该协议客户端，并不要求被测服务只能是 vLLM；接口定义见[压测指南](https://docs.sglang.io/docs/developer_guide/server_traffic)。随机词元负载在本地生成，不下载公共数据集。命令按 SGLang v0.5.20 编写；v1.0.0 删除了旧入口 `sglang.bench_serving`，v1.0.1 又把模块改名为 `sglang.benchmark.server_traffic`，本例所用参数不变。

```bash
export ENGINE=vllm  # 第二轮改为 sglang
for RATE in 1 2 4; do
  python -m sglang.benchmark.serving \
    --backend vllm --base-url http://127.0.0.1:8000 \
    --model "$MODEL_DIR" --tokenizer "$MODEL_DIR" \
    --dataset-name random-ids --random-input-len 256 --random-output-len 64 \
    --random-range-ratio 1 --num-prompts 200 --seed 42 \
    --request-rate "$RATE" --max-concurrency 64 --warmup-requests 10 \
    --extra-request-body '{"temperature":0}' \
    --output-file "$RUN_DIR/${ENGINE}-${RATE}.jsonl" --output-details
done
```

`random-ids` 使用本地随机整数词元；不要换成 `random`，后者在缺少本地数据时可能下载 ShareGPT，见[官方数据生成实现](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/benchmark/datasets/random.py)。词元解码成文本再重新分词后，长度可能变化，应以服务端实际计数核对。

这是容量冒烟负载。固定长度、强制输出预算的随机请求只回答性能问题，不能回答真实质量或生产容量。正式比较再增加本地脱敏的请求轨迹，保留输入/输出长度分布、到达时间、共享前缀与取消行为；确认两端实际处理的 token 数一致。第一轮禁用前缀缓存作为对照，再启用缓存并重放相同的真实前缀；冷缓存与热缓存分开报告。

固定并发上限会限制实际到达率。出现客户端等待时，不能把目标 `request-rate` 当成服务已承接的速率；同时记录实际发出率、完成率、失败数与客户端 CPU/网络负载。每个测点先预热，再重复运行，保留各轮结果与运行顺序，不能挑最快的一轮。

### A.7.6 把指标变成可诊断的结论

设请求 $$i$$ 的发送时间为 $$t_{i,0}$$，首个输出词元到达为 $$t_{i,1}$$，末个输出词元到达为 $$t_{i,n_i}$$，输出词元数为 $$n_i$$。客户端口径下：

$$
\mathrm{TTFT}_i=t_{i,1}-t_{i,0},\qquad
\mathrm{TPOT}_i=\frac{t_{i,n_i}-t_{i,1}}{n_i-1}\quad(n_i>1).
$$

单词元响应没有 TPOT，应单列而非填零。p95 TTFT 是请求 TTFT 样本的第 95 百分位；p95 TPOT 是请求内平均出词时间的第 95 百分位。它们都不是“95% 的词元间隔”，一次流式返回多个词元时更要保留分块计时口径，详见 [11.13 节](../11_serving/11.13_best_practices.md)。

若测量窗口长度为 $$T$$，成功完成请求集合为 $$S$$，输出吞吐定义为 $$Q_{\mathrm{out}}=\sum_{i\in S}n_i/T$$。同时报告失败率与在途未完成数，不能剔除失败请求来抬高吞吐。“p95 吞吐”只有在定义了固定窗口的吞吐时间序列后才有意义；通常更有用的是指定到达率下的 p95 延迟和整体吞吐。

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

以下清单把前文机制转成排查顺序，用来缩小搜索空间；其中没有通用的最优参数，配方仍须在目标环境中验证。

#### 训练：先排除无效工作，再减少资源开销

| 何时采用 | 先看什么 | 常见误区 |
| --- | --- | --- |
| 扩大数据或训练步数 | 抽看高损失样本，核验来源重复、答案截断、监督词元占比；按任务分层看退化 | 把格式噪声造成的高 loss 当成知识不足 |
| 微批受显存限制，采用梯度累积 | 对齐有效词元分母、更新次数和学习率进度；检查尾部不足一组的批次 | 批量数字相同就认为更新等价；累积更大就一定更快 |
| 使用 AMP 与激活检查点 | 先找非有限值首次出现的位置；确认峰值是否来自激活，再决定重算范围 | 把全模型强制转低精度当成 AMP；把激活重算当作训练状态恢复 |

有梯度缩放时，一个累积窗口内保持缩放因子不变，累积结束后再反缩放、裁剪和更新，见 [PyTorch AMP 示例](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)。激活检查点以重算换内存；同名的持久化检查点解决中断恢复，两者分别见 [7.5 节](../07_distributed_training/7.5_activation_checkpointing.md)与 [7.7 节](../07_distributed_training/7.7_checkpoint.md)。

#### 后训练：按监督信号选方法

有正确示范而模型不会遵循任务时，先做 SFT；显存或多任务维护预算有限时，再评估 LoRA。LoRA 是参数更新方式，可与 SFT、DPO 组合，不是另一种监督信号。有可信偏好对时考虑 DPO；能构造可靠在线奖励并承担采样成本时考虑 GRPO，参见 [8.3.2 节](../08_alignment/8.3_dpo.md)。

先看失败题是否真正缺能力，再看标签与奖励能否区分好坏。DPO 要检查被截断的偏好差异；GRPO 要同时看奖励方差、输出长度和独立正确率，参见 [DPO](https://huggingface.co/docs/trl/dpo_trainer)与 [GRPO](https://huggingface.co/docs/trl/grpo_trainer)接口。格式得分上涨、答案更长或组内全同分，都不能单独证明能力增长；要发现这类失真，应为奖励设计反例，而不是继续调学习率。

#### 推理：让优化匹配请求分布

| 何时采用 | 先看什么 | 常见误区 |
| --- | --- | --- |
| 重复长前缀多，启用前缀缓存 | 可复用词元比例、命中率与冷/热 TTFT | 期望它加速新词元解码 |
| 权重或 KV 容量紧张，评估量化 | 两类内存分别占多少、硬件内核支持、长输入质量 | 位宽更低就必然更快 |
| 单卡容量不足或需降低延迟，评估 TP | 通信时间、互连与同卡数多副本对照 | GPU 数翻倍就应吞吐翻倍 |
| 长 prefill 干扰流式尾延迟，评估 PD 分离 | KV 传输、两侧队列及资源配比 | 默认它会提高吞吐 |
| 解码延迟是主要约束，评估投机 | 接受率、草稿与验证开销，低/高并发分别比较 | 只报接受率，不报端到端收益 |

这些边界对应 [vLLM 前缀缓存](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)、[量化支持](https://docs.vllm.ai/en/latest/features/quantization/)、[并行部署](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/)、[PD 分离](https://docs.vllm.ai/en/latest/features/disagg_prefill/)和[投机解码](https://docs.vllm.ai/en/latest/features/speculative_decoding/)。按 [11.13 节](../11_serving/11.13_best_practices.md)先固定服务目标，再逐项加入优化；若复杂度增加而合格请求成本未降，应保留较简单的配置。

正文各章涉及的框架源码类名、配置键与锁定版本的参数，集中对照见 [A.9 主流框架实现与配置对照](a9_impl_reference.md)。
