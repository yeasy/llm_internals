## A.7 Engineering Practices for Open-Source Frameworks

This appendix applies the mechanisms in Chapters 7, 8, and 11 to three engineering workflows. First, complete one fine-tuning run on local data whose results you can check. Next, scale out distributed training according to the memory and communication bottlenecks. Finally, compare the quality and cost of inference services with a single client. Choose a framework based on measured results for the same task and budget. [A.9](a9_impl_reference.md) collects the source code class names, configuration keys, and launch arguments moved out of the main chapters.

The CUDA training recipes and the serving benchmarks each use a separate environment. Complete scripts and integration snippets are labeled as such. The interfaces in these GPU recipes were checked against the official documentation and source code, but the recipes were not run in this book’s environment. Before you start, record the dependency versions and launch commands, and set acceptance thresholds based on your business goals.

### A.7.1 Freeze the Experiment Setup First <a href="#a7-experiment-setup" id="a7-experiment-setup"></a>

Prepare a Linux/CUDA environment with compatible dependencies installed. The training environment requires PyTorch, Transformers, Datasets, PEFT, and TRL. Give each of the two servers its own supported environment, and use a fixed third environment for the benchmark client. Do not force the dependencies of multiple engines into a single environment. The model must already be available locally, including its weights, configuration, and tokenizer. This example does not enable remote model code.

Run the following initialization commands in the main experiment terminal. Replace the example absolute paths with your actual directories. `HF_HUB_OFFLINE` makes a missing cache an explicit error. `local_files_only=True` further restricts the Transformers loading calls below. See the [offline mode instructions](https://huggingface.co/docs/transformers/installation#offline-mode).

```bash
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export MODEL_DIR=/absolute/path/to/local-small-causal-lm
export DATA_DIR=/absolute/path/to/local-data
export RUN_DIR=/absolute/path/to/new-experiment
test -d "$MODEL_DIR" && test -d "$DATA_DIR" || exit 1
mkdir "$RUN_DIR" || exit 1  # The parent directory must exist. Do not reuse an experiment directory.
python -m pip freeze > "$RUN_DIR/environment.txt"
nvidia-smi > "$RUN_DIR/gpu.txt"
```

In other terminals for the same experiment, repeat only the `export` commands above, pointing to the directories already created. Do not run `mkdir` again. Use a new experiment directory for each training configuration. Save separate environment inventories for the servers and client, such as `vllm-environment.txt`, `sglang-environment.txt`, and `client-environment.txt`, and do not overwrite the main terminal’s records.

Choose a small, unquantized causal language model that fits on one GPU. The BF16 configuration requires hardware that supports BF16. The serving engines must also support the model architecture. A directory name tells you neither the parameter count nor whether the model will fit in GPU memory.

Keep four sets of records for every experiment: checksums for the model weights and tokenizer, the dataset version and splits, all nondefault settings, and measurements of quality and resource use. Separate the training, tuning validation, and final test sets by source or task entity. A random split by row does not guarantee that near-duplicates or examples from the same source land in the same split. Small datasets need this check even more.

Fill out the acceptance table in advance. Derive the thresholds from business requirements, not from the test results.

| Acceptance criterion | Minimum comparison and evidence | Action if the criterion is not met |
| --- | --- | --- |
| Correctness | Labels, masks, and outputs for a few examples. Consistent results after saving and reloading | Pause scaling and fix the data pipeline first |
| Quality | Per-example results for the original model, SFT, and candidate methods on the same held-out set | Investigate tasks that regressed and the data distribution. Look beyond loss |
| Resources | Effective training tokens per second, peak GPU memory, GPU-hours | Use a profiler to identify the bottleneck, then change one factor |
| Serving | Error rate, TTFT/TPOT percentiles, output throughput, quality | Compare costs subject to quality and latency requirements |
| Recovery | Step count, optimizer state, and sampling position after interruption and restart | Keep the training budget unchanged until a recovery drill succeeds |

Completing ten steps passes only a smoke test. It does not demonstrate convergence, generalization, improved preferences, or usable capacity.

### A.7.2 Local SFT and LoRA: First Verify What the Model Learned <a href="#cuda-sft-recipe" id="cuda-sft-recipe"></a>

This example fine-tunes an existing instruction model on one NVIDIA GPU. First, set up the directories and environment variables as described in [A.7.1](#a7-experiment-setup). Write reviewed question-answer pairs to local `train.jsonl` and `valid.jsonl` files. Each line stores the user message in `prompt` and the assistant’s demonstration answer in `completion`. Here is one example.

```json
{"prompt":[{"role":"user","content":"Explain gradient accumulation in one sentence."}],"completion":[{"role":"assistant","content":"Gradient accumulation adds up gradients from several small batches before updating the parameters once."}]}
```

TRL converts these messages to tokens using the model’s chat template, then computes loss only on `completion`. This script accepts single-turn question-answer pairs and works with text-only causal language models that have a chat template, such as [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). For a model with a thinking mode, follow the model card to set the mode in each example’s `chat_template_kwargs`. Use the same mode during inference. For the data and template interfaces, see [TRL dataset formats](https://huggingface.co/docs/trl/dataset_formats) and the [SFTTrainer v1.7.0 implementation](https://github.com/huggingface/trl/blob/v1.7.0/trl/trainer/sft_trainer.py).

The complete `sft_local.py` follows. It assumes the dependencies are installed and runs only ten steps by default. It checks sequence lengths, makes explicit which tokens contribute to the loss, evaluates the model, and saves it. It does not handle data collection.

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
    raise ValueError("MAX_LENGTH and GRAD_ACCUM must be positive integers")
local_rank = int(os.environ.get("LOCAL_RANK", "0"))
if local_rank == 0 and ((run_dir / "sft").exists() or (run_dir / "sft-final").exists()):
    raise FileExistsError("Use a new experiment directory to avoid overwriting or mixing results")
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
if tok.eos_token is None:
    raise ValueError("This example requires the tokenizer to define eos_token")
if tok.pad_token is None:
    # Keep pad_token distinct from eos_token. Collators that mask padding by token ID would also mask the real EOS.
    vocab = tok.get_vocab()
    for candidate in ("<|finetune_right_pad_id|>", "<|pad|>", "<pad>"):
        if candidate in vocab and vocab[candidate] != tok.eos_token_id:
            tok.pad_token = candidate
            break
if tok.pad_token_id is None or tok.pad_token_id == tok.eos_token_id:
    raise ValueError("Choose a dedicated padding token with an ID distinct from EOS")
tok.padding_side = "right"
data = load_dataset("json", data_files={
    "train": str(data_dir / "train.jsonl"),
    "validation": str(data_dir / "valid.jsonl"),
})
for split in data:
    if not len(data[split]):
        raise ValueError(f"{split}: empty dataset")
    for index, row in enumerate(data[split], start=1):
        prompt, answer = row["prompt"], row["completion"]
        for messages, role in ((prompt, "user"), (answer, "assistant")):
            if (not isinstance(messages, list) or len(messages) != 1
                    or not isinstance(messages[0], dict)
                    or messages[0].get("role") != role
                    or not isinstance(messages[0].get("content"), str)
                    or not messages[0]["content"].strip()):
                raise ValueError(f"{split} example {index} must be a single-turn question-answer pair")
        template_options = row.get("chat_template_kwargs") or {}
        prompt_ids = tok.apply_chat_template(
            prompt, add_generation_prompt=True, tokenize=True,
            return_dict=True, **template_options,
        )["input_ids"]
        full_ids = tok.apply_chat_template(
            prompt + answer, tokenize=True, return_dict=True, **template_options,
        )["input_ids"]
        if len(full_ids) > max_length:
            raise ValueError(f"{split} example {index} has {len(full_ids)} tokens, exceeding {max_length}")
        if full_ids[:len(prompt_ids)] != prompt_ids or len(full_ids) == len(prompt_ids):
            raise ValueError(f"The chat template cannot identify the answer span in {split} example {index}")
use_lora = os.environ.get("USE_LORA", "1") == "1"
# LoRA freezes the base model, so BF16 is fine. With full fine-tuning the parameters double as master weights and must be FP32.
model = AutoModelForCausalLM.from_pretrained(
    model_dir, local_files_only=True,
    dtype=torch.bfloat16 if use_lora else torch.float32,
)
model.config.use_cache = False
# LoRA usually uses a learning rate about an order of magnitude higher than full fine-tuning. See Section 8.4.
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
assert (labels != -100).any(dim=1).all(), "At least one example has no supervised tokens"
print("Supervised text in the first training batch:")
print(tok.decode(labels[0][labels[0] != -100].tolist()))
print("Trainable parameters:", sum(p.numel() for p in trainer.model.parameters()
                           if p.requires_grad))
torch.cuda.reset_peak_memory_stats()
trainer.train()
print(trainer.evaluate())
print("peak_allocated_bytes:", torch.cuda.max_memory_allocated())
trainer.save_model(str(run_dir / "sft-final"))
if trainer.is_world_process_zero():
    tok.save_pretrained(run_dir / "sft-final")
```

Save the script and run it in the same terminal. The default limit of 512 tokens suits short question-answer pairs. For paper summaries, use `MAX_LENGTH` to allow enough tokens for the body, template, and target summary. Use a new output directory for the full-parameter control run to avoid overwriting the first run’s results.

```bash
python sft_local.py
USE_LORA=0 RUN_DIR=/absolute/path/to/full-tuning-control python sft_local.py
```

The learning rate, rank, and step count in this script are smoke-test settings. They are not optimal values for the task. The script enables automatic mixed precision with `bf16=True`. The full-parameter control run loads its weights in FP32. If you load them in BF16 instead, rounding discards many of the small updates that a learning rate of $$2\times10^{-5}$$ produces. See [Section 7.6](../07_distributed_training/7.6_mixed_precision.md). LoRA trains only a low-rank update, but the costs of activations and the base model’s forward pass remain. See the [PEFT LoRA API](https://huggingface.co/docs/peft/package_reference/lora) for the support and exclusion rules for `all-linear`. For a formal comparison, fix the example order, effective training token count, and evaluation set. Then give each method the same tuning budget instead of requiring both to share one optimal learning rate.

**Acceptance checks.** The supervised text printed for the first batch should contain the answer and exclude the question. Then spot-check EOS tokens, special tokens, and actual truncation on boundary cases. Loss and gradients must remain finite throughout the ten steps, evaluation on the validation set must run, and the number of trainable LoRA parameters should be smaller than the total parameter count. Next, check whether the model can overfit a small training subset. If it cannot, inspect the supervision labels, optimizer, and data before increasing the dataset size.

LoRA saves an adapter. You cannot hand it to any serving engine as if it were a complete weights directory. The following standalone snippet reloads the adapter onto the original local base model. See the [PEFT model loading API](https://huggingface.co/docs/peft/package_reference/peft_model). Feed the same batch of tokens to the model before saving and after reloading, and compare logits or deterministic decoding results. Then evaluate on the held-out set.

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

#### Merge the SFT Adapter

If the next stage requires complete SFT weights, confirm the reload results before merging. This snippet applies to an unquantized base model. The merged weights keep the precision in which the base model was loaded, so set `dtype` explicitly when reloading. Without it, Transformers v4 loads the model in FP32 and the exported files double in size. Since v5, the default is the precision recorded in the checkpoint. To reduce rounding error during the merge, compute $$W_0 + (\alpha/r)AB$$ in FP32 and then convert to BF16. After merging, rerun the held-out evaluation in the target inference engine with the same prompts, and compare the greedy outputs of the merged weights with those of the dynamically loaded LoRA adapter. See the [PEFT merge API](https://huggingface.co/docs/peft/package_reference/tuners#peft.tuners.tuners_utils.BaseTuner.merge_and_unload).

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

**Troubleshooting.** If loss is zero, first check whether all labels are masked. For an out-of-memory (OOM) error, reduce the sequence length and microbatch size before considering activation checkpointing. If target modules do not match, print the model’s module names first and do not substitute names by guesswork. If training loss falls but held-out performance deteriorates, return to [Section 8.5](../08_alignment/8.5_practice.md) and check for forgetting, contamination, and style imitation. This example disables intermediate checkpoints and is suitable only for short experiments. Before a real long-running job, add and rehearse [training state recovery](../07_distributed_training/7.7_checkpoint.md).

<a id="distributed-frameworks"></a>

### A.7.3 From DDP to Sharding: Let Memory Use Guide the Choice

**Goal and environment.** First, preserve update semantics across multiple GPUs on one machine. Then reduce the model state stored on each GPU. DDP replicates the model and synchronizes gradients. FSDP2 shards parameters, gradients, and optimizer state. Before choosing, determine whether model state, activations, or temporary workspaces account for peak memory use. See [Section 7.2](../07_distributed_training/7.2_zero.md). If activations already dominate memory use, sharding does not directly solve the main problem.

If the full model fits on one GPU, use the preceding single-GPU script as a starting point for DDP and let Trainer manage distributed training. When comparing two GPUs with one, use `GRAD_ACCUM` to halve the accumulation steps so that the nominal global batch size stays the same. Otherwise, the effect of a larger batch would be counted as a gain from parallelism.

```bash
GRAD_ACCUM=2 torchrun --standalone --nproc_per_node=2 sft_local.py
```

For a custom training loop, the following is an **integration snippet, not a complete script**. The caller must supply a model initialized identically on every rank and a sharded DataLoader. `blocks` must come explicitly from the target architecture. Do not guess the attribute path. Call this code after creating the model and before creating the optimizer. Choose either DDP or FSDP2. Do not combine them. If host memory cannot hold a full copy of the model for every process, first build an empty skeleton under `with torch.device("meta"):`. Then shard it with `fully_shard`, call `to_empty()`, and load the sharded weights. Pass in a model with FP32 parameters. The mixed-precision policy in the `fsdp2` branch computes in BF16 and reduces gradients in FP32. The `ddp` branch has no such setting, so the training loop must wrap the forward pass and loss computation in `torch.autocast("cuda", dtype=torch.bfloat16)` for the two branches to compute at the same precision. See the [DDP tutorial](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html) and [FSDP2 tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) for the interfaces and initialization order.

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
            fully_shard(block, mp_policy=mp)  # Work from the inside out to form per-layer communication units.
        fully_shard(model, mp_policy=mp)
    else:
        raise ValueError(mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    return model, optimizer

# Continue with the original training loop. Call dist.destroy_process_group() after all ranks finish.
```

**Input requirements.** The distributed sampler must partition data by rank, and its shuffle epoch must be updated at every epoch. Every GPU must participate in the same number of collective operations. Gradient accumulation must also handle a final incomplete group of microbatches. When effective token counts differ, averaging first on each GPU and then across GPUs yields a different result from the global token average. Use the denominator in [Section 7.1](../07_distributed_training/7.1_data_parallel.md) to weight losses consistently.

**Acceptance checks.** Disable dropout and compare one single-GPU update with one multi-GPU update on the same very small global batch. Compare the global loss and parameter update norms, and check that differences stay within tolerance. Then measure steady-state step time and peak memory per GPU. For FSDP2, also verify recovery from sharded checkpoints. Do not assume that ordinary rank 0 saving logic captures the full weights. See [Distributed Checkpoint](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html).

**Troubleshooting.** For an OOM error at startup, inspect model loading and the first all-gather. For an OOM error during backpropagation, inspect activations, prefetching, and sharding unit size. For intermittent hangs, check the first rank to report an error, data iterator lengths, and collective operation order. If adding GPUs slows training, check exposed communication time, meaning communication that does not overlap computation, and the data supply. Wrapping the entire model in a single FSDP unit forfeits most of the benefits of releasing parameters layer by layer and overlapping communication with computation.

#### Megatron-Core: Integrate the Parallel Layout into the Training Loop

[Megatron-Core](https://docs.nvidia.com/megatron) provides composable Transformer layers, parallel communication, pipeline scheduling, and distributed optimizers. Megatron-LM is a reference training implementation built from these components. Megatron-Core suits models and clusters that require tensor parallelism (TP), pipeline parallelism (PP), context parallelism (CP), or expert parallelism (EP). Migrating to it takes more than adding an option to the preceding Trainer example. Chapter 7 covers the parallel mechanisms. Here, the focus is on assembling the components into a complete training job.

**Inputs and execution path.** Prepare the model architecture, tokenizer, data splits, precision, and parallel configuration. Pretraining from scratch can start with random initialization. Fine-tuning requires pretrained weights mapped to the target architecture. The classic Megatron-LM pretraining pipeline preprocesses text into `.bin`/`.idx` files. It does not directly accept the preceding SFT JSONL files as training input. See the [quickstart](https://docs.nvidia.com/megatron/quickstart). The launcher creates the ranks and initializes communication groups. The model is instantiated according to the TP, PP, and any other parallel layout. The data loader distributes examples across data-parallel (DP) ranks. The pipeline scheduler coordinates forward and backward passes for microbatches, the optimizer applies updates after synchronization, and the checkpoint system saves each rank’s state. First get this path working with the official minimal training loop, then connect real data and the full model.

**Topology example.** For a dense model with CP and EP disabled, 16 GPUs can use `TP=4, PP=2, DP=2`. Each replica has two pipeline stages, with tensors split across four GPUs per stage. The two replicas read different examples. This layout only illustrates a configuration you can check. It is not a universally optimal setting. Place TP within a high-bandwidth interconnect domain first. For PP, evaluate stage balance and the number of microbatches. Consider CP when long sequences put pressure on activation memory, and evaluate EP only for MoE models. See the [parallelism strategies](https://docs.nvidia.com/megatron/parallelism-guide) and [performance guide](https://docs.nvidia.com/nemo/megatron-bridge/latest/performance-guide.html). After adding GPUs, first confirm that the actual communication groups match the intended layout. Then measure exposed communication time, pipeline bubbles, and effective token throughput.

**Checkpoints and export.** Distributed training checkpoints restore the model, optimizer, and training progress. Full recovery also requires saving and verifying random number generator and data sampling states. See [Section 7.7](../07_distributed_training/7.7_checkpoint.md). Whether training can resume with a different topology also depends on the [optimizer checkpoint format](https://docs.nvidia.com/megatron/api-guide/core/dist-checkpointing) and [data loader state](https://docs.nvidia.com/nemo/megatron-bridge/latest/training/checkpointing.html). Support for loading shards does not imply that all state can be resharded arbitrarily. Export the model separately in the target format before handing it to vLLM, SGLang, or TensorRT-LLM. For supported architectures, [Megatron Bridge](https://docs.nvidia.com/nemo/megatron-bridge/latest/bridge-tech-details.html) converts configurations, parameter names, QKV layouts, and parallel shards. After export, compare logits or deterministic outputs for identical input tokens and reevaluate on the held-out set. A file that loads has not necessarily been converted correctly.

**Acceptance checks and troubleshooting.** Before scaling up, compare a single update on a small batch and test interruption and recovery with the same topology. For abnormal loss, inspect tokens, masks, and the loss denominator first. For long startup delays, check [data index construction and shared caches](https://docs.nvidia.com/megatron/data-loading). For hangs during computation, check the first rank to report an error, communication groups, and collective operation order. For idle GPUs, check pipeline imbalance, insufficient microbatches, and the data supply. Enabling several forms of parallelism at once makes diagnosis harder. Add them one at a time and keep a comparison for each.

#### DeepSpeed: Choose ZeRO and Offloading Based on State Memory Use

**Inputs and execution path.** Keep the existing PyTorch model and data processing pipeline. Add a DeepSpeed configuration that specifies the microbatch size, gradient accumulation, precision, optimizer, and `zero_optimization`. In a custom loop, obtain an engine through `deepspeed.initialize`. After the forward pass, use the engine’s `backward` and `step` methods to manage gradient synchronization and updates. See the [training entry point](https://www.deepspeed.ai/getting-started/). With the Trainer integration, pass a `deepspeed` configuration and let Trainer drive training. Do not mix the two paths. Use `"auto"` where the integration supports it to align shared fields such as batch size and learning rate, or make sure the explicit values agree. Then check the configuration that actually takes effect. See the [Transformers integration guide](https://huggingface.co/docs/transformers/deepspeed).

**Selection example.** If weights can remain resident but training state exceeds the memory budget, evaluate ZeRO-1/2 first. Evaluate ZeRO-3 when the parameters themselves become a bottleneck. The three [ZeRO](https://www.deepspeed.ai/tutorials/zero/) stages shard optimizer state, gradients, and parameters in turn. ZeRO-3 gathers parameters on demand during computation. If the optimizer still consumes too much GPU memory, try CPU offloading through `offload_optimizer`. Parameter offloading through `offload_param` is part of the ZeRO-3 path. See the [integration configuration](https://huggingface.co/docs/transformers/deepspeed). For example, if the model already fits with ZeRO-2, first compare peak GPU memory and step time with and without CPU optimizer offloading. Weigh capacity gains against the costs of CPU memory, computation, and data transfers. See [ZeRO-Offload](https://www.deepspeed.ai/tutorials/zero-offload/). When activations dominate memory use, go back to sequence length, microbatch size, and the recomputation strategy. Raising the ZeRO stage alone is not enough.

**Saving and delivery.** The engine’s training checkpoint contains sharded state. All processes must participate in the native `save_checkpoint` call. Calling it only on rank 0 leaves that rank waiting for the others. Save conventional model weights separately for inference. To save 16-bit weights under ZeRO-3, gather the shards according to the integration configuration. Alternatively, use the [official weight recovery utility](https://deepspeed.readthedocs.io/en/latest/model-checkpointing.html) to reconstruct a complete `state_dict` from a ZeRO checkpoint, and budget for CPU memory. Include the model configuration and tokenizer, then reload and reevaluate. Do not treat the file from any single rank as a complete model.

**Acceptance checks and troubleshooting.** Compare one update at the same effective batch size, and verify both the checkpoint recovery path and the inference export path. Also measure GPU memory, host memory, and steady-state step time. For an OOM error during initialization, check whether sharded loading actually took effect. If offloading slows training, inspect the CPU optimizer, host memory, and transfers. If saving hangs, check whether all ranks entered the same save call. Keep the simpler path when a single GPU or DDP already meets the budget. Choose a framework based on the bottleneck and the total cost of delivering a working model.

### A.7.4 DPO, PPO, and GRPO: Check the Learning Signal First

**Selection criteria.** Start with DPO when you have reliable preference pairs but no trustworthy online reward. Experiment with GRPO when answers can be verified automatically and the cost of online sampling is acceptable. Compare both methods against an SFT baseline with the same starting point. Do not attribute differences in final scores to the algorithm when the data or base models differ.

<a id="dpo-recipe"></a>

#### Offline Preference Optimization

Write one user message and two assistant answers per line to `preference_train.jsonl` and `preference_valid.jsonl`. `chosen` holds the answer the reviewer prefers, and `rejected` holds the worse one.

```json
{"prompt":[{"role":"user","content":"Explain the KV cache in one sentence."}],"chosen":[{"role":"assistant","content":"The KV cache stores the keys and values of processed tokens for reuse in subsequent decoding steps."}],"rejected":[{"role":"assistant","content":"The KV cache eliminates all attention computation."}]}
```

In a new script, reuse the imports, directory settings, model, and LoRA configuration from the single-GPU SFT example. Point `MODEL_DIR` to the complete local SFT weights that passed evaluation, and set a new `RUN_DIR`. When you pass `peft_config=lora` without a `ref_model`, `DPOTrainer` temporarily disables the adapter (`disable_adapter()`) and uses the frozen base as the reference policy, so GPU memory does not have to hold the weights twice. For full-parameter DPO, you must either reserve separate GPU memory for a reference model or cache the reference log probabilities offline in advance. See [DPOTrainer](https://huggingface.co/docs/trl/dpo_trainer) for the data format and configuration.

```python
from trl import DPOConfig, DPOTrainer

assert lora is not None, "This snippet requires a new LoRA adapter on the complete SFT weights"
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
        max_length=512,  # Prompt plus answer. Longer sequences are cut at the end.
        bf16=True, fp16=False, logging_steps=5,
        eval_strategy="steps", eval_steps=10,
        save_strategy="steps", save_steps=10, load_best_model_at_end=True,
        report_to="none",
    ),
)
dpo.train()
dpo.save_model(str(run_dir / "dpo-final"))
```

After training, `dpo-final` contains the adapter from the checkpoint with the lowest validation loss. If you switch to a length-normalized loss, increase $$\beta$$ accordingly. See [Section 8.3.5](../08_alignment/8.3_dpo.md).

**Acceptance checks and troubleshooting.** During training, log four curves: `rewards/chosen`, `rewards/rejected`, `rewards/margins`, and `logps/chosen`. If `rewards/margins` rises while `logps/chosen` keeps falling, [likelihood displacement](../08_alignment/8.3_dpo.md) has occurred. The gap comes from pushing the probability of the rejected answer down further, while the probability of the preferred answer has not increased. Try a larger $$\beta$$, a lower learning rate, or a small SFT loss term. Also check whether truncation removes the segment where `chosen` and `rejected` differ. On an independent held-out set, evaluate blind win rate, length distribution, and regressions in general capabilities.

<a id="rl-step-verify"></a>
<a id="capital-reward-update"></a>

#### Verify a One-Step Policy Gradient Update on Three Tokens

Before connecting to an online RL framework, use a short piece of PyTorch to check how the scalar reward in [Section 8.2.1](../08_alignment/8.2_rlhf.md#score-to-update) feeds into backpropagation. The code verifies only the tensor computation and is not a real RL task.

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

The hand calculation uses the population standard deviation (0.5), which gives the advantages $$[+1, -1, +1, -1]$$. By default, [TRL v1.7.0](https://github.com/huggingface/trl/blob/v1.7.0/trl/trainer/grpo_trainer.py) divides by the sample standard deviation plus $$10^{-4}$$. The same group’s advantages are then approximately $$[+0.866, -0.866, +0.866, -0.866]$$, and the update direction is the same.

<a id="grpo-countdown-recipe"></a>
<a id="grpo-capital-recipe"></a>

#### Countdown RLVR with a Deterministic AST Verifier

RLVR has two requirements. The problem must allow more than one path to a solution, and the verifier must resist cheating. Closed-ended factual questions, such as the capital of a country, are a poor fit. If the model has already memorized the answer, the whole group is correct. If it does not know the answer, it will almost never sample the right one. In both cases, the rewards within a group have zero variance. A common small task is **Countdown**, which asks for arithmetic that reaches a target number. Given a set of positive integers and a target value, such as reaching `24` from `[3, 3, 8, 8]`, the model must write an expression inside `<answer>...</answer>`. It must use each given integer exactly once and only addition, subtraction, multiplication, and division.

The repository script `examples/rlvr_countdown_verifier.py` uses only the standard library and demonstrates four basic requirements for a verifier. First, **never call `eval()`**. Parse with `ast.parse` and evaluate only allowlisted nodes, which blocks code injection. Second, **check the multiset of input numbers**, which blocks cheating by writing the target `24` directly or reusing a number, as in `8+8+8`. Third, **use exact `Fraction` arithmetic**. In floating point, `8 / (3 - 8 / 3)` evaluates to `23.99999999999999` and would be marked wrong. Fourth, **accept exactly one `<answer>` block**, so the model cannot list several candidate answers. Run the script from the repository root to check how it judges five kinds of cheating or malformed input and how GRPO and Dr. GRPO advantages differ.

```bash
python3 examples/rlvr_countdown_verifier.py
```

The following snippet connects the same verification function to TRL’s `GRPOTrainer`. It reuses the imports, directories, model, and LoRA settings from the single-GPU SFT example and starts from complete SFT or instruction-tuned weights. Save the script in the repository root so that it can import `examples`. `use_vllm=True` requires vLLM to be installed as well (TRL v1.7.0 supports vLLM 0.14.0 through 0.23.0). Do not share this environment with the serving environment in A.7.5. For sampling at larger scale, consider [verl’s asynchronous training modes](https://verl.readthedocs.io/en/latest/advance/v1_async_trainer.html). See [Section 8.7](../08_alignment/8.7_online_rl_systems.md) for the systems issues.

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

Each record in `countdown_train.jsonl` contains the fields `prompt`, `numbers`, and `target`. `loss_type="dapo"` is the default in TRL v1.7.0. It normalizes over all valid tokens in the batch together, which avoids the length bias described in [Section 8.2.4](../08_alignment/8.2_rlhf.md#rl-verifiable-rewards). Sampling eight responses per group makes the estimates of the group mean and variance more stable. For full PPO with a value model and GAE, see [verl’s GSM8K recipe](https://verl.readthedocs.io/en/latest/start/quickstart.html) (`python3 -m verl.trainer.main_ppo`).

**Attack your own verifier first.** Before training, unit test it with empty strings, multiple tags, division by zero, equivalent fractions and decimals, excessively long repetitions, and injected code. Once training starts, keep monitoring four metrics: the share of groups that are all correct or all wrong (which determines the share of useful gradient), drift in response length, the truncation rate, and unbiased pass@$$k$$ on a held-out problem set. If rewards rise while held-out pass@1 stalls, first check for holes in the verifier and for a training distribution that is too narrow.

<a id="own-model-sft"></a>

#### Fine-Tuning Checklist: Entry Gates, Data Template Checks, and Staged Launch

Many requests for fine-tuning have a simpler solution. Consult the following table before starting a project.

| Need | Try first | When to fine-tune |
| --- | --- | --- |
| JSON with fixed fields or extraction into enumerated values | [Constrained decoding](../11_serving/11.7_constrained_decoding.md) in the inference engine (`json_schema`) with a strong off-the-shelf model | You need to cut costs at high concurrency by distilling a large model or API into a 1.5B–7B model |
| Questions about private knowledge, current policies, or documents | Vector retrieval ([Section 12.4](../12_encoder_models/12.4_modern_retrieval.md)) and tool calls | Domain terminology and reasoning conventions differ greatly from the pretraining distribution, and the model still misuses them after retrieval |
| Inconsistent adherence to rules and style instructions | A shorter system prompt, a few high-quality examples, or a stronger model | Fixed rules take up thousands of tokens and make prefix latency too high, so they must move into the weights |
| Complex math, code, or multistep reasoning with tools | A reasoning model with an appropriate thinking budget ([Section 9.5](../09_decoding/9.5_test_time_scaling.md)) | Prompting has reached its limit, and you can build a deterministic verifier that resists cheating for RLVR |

If you do need to fine-tune, work through the following five checks one by one.

1. **Chat template and special tokens.** For multi-turn SFT with `assistant_only_loss=True`, the chat template must contain `{% generation %}` tags, and many models ship templates without them. TRL swaps in a training template for model families it knows, such as Qwen3. For other models, add the tags yourself or use a collator that locates answers by role markers. See [Section 8.1.2](../08_alignment/8.1_sft.md). For reasoning models with `<think>...</think>`, also decide whether earlier turns keep their reasoning. When cleaning the data, remove forged end-of-turn tokens from user input, and leftover refusal boilerplate and truncated sentences from synthetic data.
2. **Packing and example isolation.** With `packing=True`, TRL’s default `bfd` strategy restarts `position_ids` for each example, and the attention implementation uses them to find the boundaries. The `wrapped` strategy joins the examples into one token stream and does not isolate them. TRL v1.7.0 guarantees `bfd` isolation only with the FlashAttention family of implementations and warns of cross-example contamination with others. Before training, test with two short examples. Changing the first should leave the logits of the second unchanged. See [Section 8.1.4](../08_alignment/8.1_sft.md).
3. **General data to limit regressions.** The training set for a specialized task should not contain only one format. Mix in some general instructions, multi-turn conversations, code, and safety data to reduce the loss of existing capabilities. InstructGPT mixed in 10% pretraining data when it used SFT to prepare the initial model for PPO, on the grounds that the mix helped the later PPO training. That figure can serve as a reference, but use an independent regression set to choose the actual proportion. See [Section 8.5.1](../08_alignment/8.5_practice.md).
4. **Select checkpoints on the validation set and use the test set once.** For training over several epochs, set `eval_strategy="steps"` and keep the checkpoint with the best validation metric. Once validation loss starts to rise again, do not simply take the weights from the last step. After you add data in response to errors on a set, that set can serve only as a validation set. Base the final release decision on a separately sealed test set and a paired regression set. See [Section 8.5.5](../08_alignment/8.5_practice.md).
5. **Launch in stages.** After the model passes offline evaluation, use shadow traffic to check output length, TTFT/TPOT, and the parsing failure rate on the real distribution. Then run a canary release on a small share of traffic. Finally, compare the rates of acceptance, retries, and escalation to human agents in an A/B test. Anonymize errors found in production and add them to the regression set.

### A.7.5 Compare Two Serving Engines with the Same Client

**Goal and environment.** Start vLLM and SGLang one after the other on the same idle GPU. Use the same complete local weights, tokenizer, precision, context limit, and request sequence for both. This setup binds only to the local loopback address. Start with a standard model that both engines support. Leave quantization, multimodal inputs, speculative decoding, and adapter serving to later, separate experiments.

Run the following command in the vLLM serving environment. Once the service starts, first check the logs for weight precision, KV data type, maximum length, and available KV capacity. The arguments follow the [vLLM serve documentation](https://docs.vllm.ai/en/latest/cli/serve/).

```bash
vllm serve "$MODEL_DIR" --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 2048 \
  --gpu-memory-utilization 0.8 --no-enable-prefix-caching
```

After completing the first round and stopping the service, run the second command in the SGLang environment. The arguments follow the [SGLang server configuration documentation](https://docs.sglang.io/docs/advanced_features/server_arguments). The two memory fraction settings do not cover exactly the same allocations, so equal values do not imply equal GPU memory use. Record both peak memory use and KV capacity.

```bash
python -m sglang.launch_server --model-path "$MODEL_DIR" \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --context-length 2048 --mem-fraction-static 0.8 --disable-radix-cache
```

Use a fixed version of the SGLang benchmark client for both rounds, measuring through the same OpenAI-compatible completions protocol. The `--backend vllm` option below selects the client for that protocol and does not require the server under test to be vLLM. See the [benchmarking guide](https://docs.sglang.io/docs/developer_guide/server_traffic) for the interface definition. The random token workload is generated locally without downloading a public dataset. The command is written for SGLang v0.5.20. Version 1.0.0 removed the older `sglang.bench_serving` entry point, and version 1.0.1 renamed the module to `sglang.benchmark.server_traffic`. The arguments used here did not change.

```bash
export ENGINE=vllm  # Change to sglang for the second round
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

`random-ids` uses locally generated random integer token IDs. Do not switch to `random`, which may download ShareGPT when local data is missing. See the [official data generation implementation](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/benchmark/datasets/random.py). Decoding tokens to text and tokenizing that text again can change the length. Verify lengths against the server’s actual counts.

This workload is a capacity smoke test. Random requests with fixed lengths and enforced output budgets answer only performance questions. They say nothing about real quality or production capacity. For a formal comparison, add local, anonymized request traces that preserve input and output length distributions, arrival times, shared prefixes, and cancellation behavior. Confirm that both engines actually process the same number of tokens. Use the first round, with prefix caching disabled, as the control. Then enable caching and replay the same real prefixes. Report cold-cache and warm-cache results separately.

A fixed concurrency cap limits the actual arrival rate. When the client has to wait, do not treat the target `request-rate` as the rate the server has sustained. Record the actual send rate, completion rate, failure count, and client CPU and network load. Warm up before each measurement point, repeat the runs, and keep the results of every run along with the execution order. Do not pick only the fastest run.

### A.7.6 Turn Metrics into Diagnostic Findings

Let $$t_{i,0}$$ be the time request $$i$$ is sent, $$t_{i,1}$$ the arrival time of its first output token, $$t_{i,n_i}$$ the arrival time of its last output token, and $$n_i$$ its output token count. From the client’s perspective,

$$
\mathrm{TTFT}_i=t_{i,1}-t_{i,0},\qquad
\mathrm{TPOT}_i=\frac{t_{i,n_i}-t_{i,1}}{n_i-1}\quad(n_i>1).
$$

A single-token response has no TPOT. Report it separately instead of assigning zero. The p95 TTFT is the 95th percentile of the per-request TTFT samples. The p95 TPOT is the 95th percentile of the average time per output token within each request. Neither measures the 95th percentile of individual intertoken intervals. When a stream returns several tokens at once, it is even more important to state that timing is measured per chunk. See [Section 11.13](../11_serving/11.13_best_practices.md).

For a measurement window of duration $$T$$ and a set $$S$$ of successfully completed requests, define output throughput as $$Q_{\mathrm{out}}=\sum_{i\in S}n_i/T$$. Report the failure rate and the number of unfinished requests in flight as well. Do not drop failed requests to inflate throughput. “p95 throughput” is meaningful only after defining a throughput time series over fixed windows. The p95 latency and overall throughput at a specified arrival rate are usually more useful.

Measure quality with task-specific metrics on a frozen test set. Reevaluate quality after changing performance settings. For GPU memory, record the engine’s KV pool capacity, the device memory occupied by the process, and the peak memory of training tensors. These are distinct metrics. Measure cost in GPU-hours required to complete the same amount of work that meets acceptance criteria. In the cloud, multiply by the actual resource prices. Include retries, failures, and warmup in the budget.

| Observation | Causes to check first | Single-factor comparison |
| --- | --- | --- |
| TTFT is already high at low load | Long inputs, tokenization, cold starts, or slow prefill | Shorten the input while keeping output length fixed |
| p95 TTFT surges as the arrival rate rises | Queuing or preemption due to insufficient KV capacity | Lower the arrival rate and observe queues and preemption |
| TTFT is normal but TPOT is high | Decode bandwidth, contention within the batch, or communication | Fix the input and vary concurrency and output length |
| Peak throughput is high but the error rate rises | Timeouts, overload, or a client bottleneck | Include failures and cancellations, then recompute throughput for requests that meet requirements |
| GPU memory use falls but quality deteriorates | Quantization error, truncation, or inconsistent templates | Restore precision, length, and templates, ablating them one at a time |

An experiment is ready to hand over when it can answer four questions. Why was this method chosen? Which inputs benefit? Which resources absorb the cost? Which tests could overturn the conclusion? Only configurations that meet the quality, latency, and budget requirements at the same time move on to the next, larger experiment.

### A.7.7 Expert Decision and Troubleshooting Checklists

The following checklists turn the preceding mechanisms into a troubleshooting order that narrows the search space. They contain no universally optimal parameters, and every recipe must still be verified in the target environment.

#### Training: Eliminate Ineffective Work Before Reducing Resource Use

| When to use it | What to check first | Common mistakes |
| --- | --- | --- |
| Increase the dataset size or training steps | Inspect high-loss examples. Check for duplicate sources, truncated answers, and the proportion of supervised tokens. Break results down by task to find regressions | Mistaking high loss caused by formatting noise for a lack of knowledge |
| Use gradient accumulation when GPU memory limits microbatch size | Align effective token denominators, update counts, and learning rate schedules. Check incomplete groups at the end | Assuming equal batch sizes guarantee equivalent updates or that more accumulation is always faster |
| Use AMP and activation checkpointing | Find where nonfinite values first appear. Determine whether activations cause the memory peak before choosing what to recompute | Treating a blanket conversion to low precision as AMP or confusing activation recomputation with training state recovery |

When using gradient scaling, keep the scale factor constant throughout an accumulation window. Unscale, clip, and update only after accumulation finishes. See the [PyTorch AMP examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html). Activation checkpointing trades recomputation for memory. Persistent checkpoints share the name but handle recovery after interruption. See [Section 7.5](../07_distributed_training/7.5_activation_checkpointing.md) and [Section 7.7](../07_distributed_training/7.7_checkpoint.md), respectively.

#### Post-Training: Choose a Method Based on the Supervision Signal

Start with SFT when correct demonstrations are available but the model cannot follow the task instructions. Evaluate LoRA when GPU memory or the budget for maintaining multiple tasks is limited. LoRA is a parameter update method that can be combined with SFT or DPO, not another kind of supervision signal. Consider DPO when reliable preference pairs are available. Consider GRPO when you can construct a reliable online reward and afford the cost of sampling. See [Section 8.3.2](../08_alignment/8.3_dpo.md).

First, determine whether failed examples reveal a genuine capability gap. Then check whether the labels and rewards distinguish good answers from bad ones. For DPO, check whether truncation removes the differences behind preferences. For GRPO, examine reward variance, output length, and independently measured accuracy together. See the [DPO](https://huggingface.co/docs/trl/dpo_trainer) and [GRPO](https://huggingface.co/docs/trl/grpo_trainer) APIs. Higher formatting scores, longer answers, or identical scores throughout a group are not evidence of a capability gain on their own. To find such distortions, design counterexamples for the reward instead of continuing to tune the learning rate.

#### Inference: Match Optimizations to the Request Distribution

| When to use it | What to check first | Common mistakes |
| --- | --- | --- |
| Enable prefix caching when long prefixes recur frequently | Proportion of reusable tokens, hit rate, and cold/warm TTFT | Expecting it to accelerate decoding of new tokens |
| Evaluate quantization when weight or KV capacity is tight | How much memory each one uses, hardware kernel support, and quality on long inputs | Assuming a lower bit width is always faster |
| Evaluate TP when one GPU lacks capacity or latency must fall | Communication time, interconnect, and a comparison with multiple replicas on the same number of GPUs | Expecting twice as many GPUs to double throughput |
| Evaluate prefill/decode disaggregation when long prefills hurt streaming tail latency | KV transfers, queues on both sides, and resource allocation | Assuming it will increase throughput |
| Evaluate speculative decoding when decode latency is the main constraint | Acceptance rate and drafting and verification costs. Compare low and high concurrency separately | Reporting only acceptance rate without end-to-end gains |

These boundaries correspond to [vLLM prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/), [quantization support](https://docs.vllm.ai/en/latest/features/quantization/), [parallel deployment](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/), [prefill/decode disaggregation](https://docs.vllm.ai/en/latest/features/disagg_prefill/), and [speculative decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/). Follow [Section 11.13](../11_serving/11.13_best_practices.md) to fix serving objectives first, then add optimizations individually. If complexity increases without reducing the cost per request that meets the requirements, keep the simpler configuration.

For the framework source class names, configuration keys, and version-pinned parameters mentioned in the main chapters, see [A.9 Framework Implementation and Configuration Reference](a9_impl_reference.md).
