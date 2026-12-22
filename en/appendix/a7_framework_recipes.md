## A.7 Engineering Practices for Open-Source Frameworks

This appendix applies the mechanisms in Chapters 7, 8, and 11 to three workflows. First, fine-tune a model on local data and verify the results. Next, scale training based on the bottleneck. Finally, compare serving quality and cost. Choose a framework based on measured results for the same task and budget. [Appendix A.9](a9_impl_reference.md) collects the source code identifiers, configuration keys, and launch arguments moved out of the main chapters.

The [ticket-to-JSON experiment](#ticket-json-lab) completed a full training and evaluation run on Apple Silicon. The CUDA recipes and serving benchmarks each need their own environment. Their interfaces were checked against the official documentation and source code, but they were not run for this book. Complete scripts and integration snippets are labeled separately. Record dependency versions and launch commands, and verify results against your own task requirements.

### A.7.1 Define and Freeze the Experiment Setup <a href="#a7-experiment-setup" id="a7-experiment-setup"></a>

Prepare a Linux/CUDA environment with compatible dependencies installed. The training environment requires PyTorch, Transformers, Datasets, PEFT, and TRL. Give each of the two servers its own supported environment, and use a fixed third environment for the benchmark client. Avoid installing dependencies for multiple engines in a single environment. The model must already be available locally, including its weights, configuration, and tokenizer. This example disables remote model code.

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

In other terminals for the same experiment, repeat only the `export` commands above, pointing to the directories already created. Do not run `mkdir` again. Use a new experiment directory for each training configuration. Save separate environment inventories for the servers and client, such as `vllm-environment.txt`, `sglang-environment.txt`, and `client-environment.txt`. Preserve the main terminal's records.

Choose a small, unquantized causal language model that fits on one GPU. The BF16 configuration requires hardware that supports BF16. The serving engines must also support the model architecture. A directory name tells you neither the parameter count nor whether the model will fit in GPU memory.

Keep four sets of records for every experiment: checksums for the model weights and tokenizer, the dataset version and splits, all nondefault settings, and measurements of quality and resource use. Separate the training, tuning validation, and final test sets by source or task entity. Randomly splitting individual rows does not guarantee that near-duplicates or examples from the same source stay together. Check this carefully, especially with small datasets.

Fill out the acceptance table in advance. Derive thresholds from business requirements, independently of the test results.

| Acceptance criterion | Minimum comparison and evidence | Action if the criterion is not met |
| --- | --- | --- |
| Correctness | Labels, masks, and outputs for a few examples. Consistent results after saving and reloading | Pause scaling and fix the data pipeline first |
| Quality | Per-example results for the original model, SFT, and candidate methods on the same held-out set | Investigate tasks that regressed and the data distribution. Look beyond loss |
| Resources | Effective training tokens per second, peak GPU memory, GPU-hours | Use a profiler to identify the bottleneck, then change one factor |
| Serving | Error rate, TTFT/TPOT percentiles, output throughput, quality | Compare costs subject to quality and latency requirements |
| Recovery | Step count, optimizer state, and sampling position after interruption and restart | Keep the training budget unchanged until a recovery drill succeeds |

Completing ten steps passes only a smoke test. It establishes nothing about convergence, generalization, preference gains, or usable capacity.

### A.7.2 Local SFT and LoRA: Verify What the Model Learned First <a href="#cuda-sft-recipe" id="cuda-sft-recipe"></a>

This example fine-tunes an existing instruction model on one NVIDIA GPU. First, set up the directories and environment variables as described in [A.7.1](#a7-experiment-setup). Write reviewed question-answer pairs to local `train.jsonl` and `valid.jsonl` files. Each line stores the user message in `prompt` and the assistant's demonstration answer in `completion`. Here is one example.

```json
{"prompt":[{"role":"user","content":"Explain gradient accumulation in one sentence."}],"completion":[{"role":"assistant","content":"Gradient accumulation adds up gradients from several small batches before updating the parameters once."}]}
```

TRL converts these messages to tokens using the model's chat template, then computes loss only on `completion`. This script accepts single-turn question-answer pairs and works with text-only causal language models that have a chat template, such as [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). For a model with a thinking mode, follow the model card to set the mode in each example's `chat_template_kwargs`. Use the same mode during inference. For the data and template interfaces, see [TRL dataset formats](https://huggingface.co/docs/trl/dataset_formats) and the [SFTTrainer v1.7.0 implementation](https://github.com/huggingface/trl/blob/v1.7.0/trl/trainer/sft_trainer.py).

The complete `sft_local.py` follows. It assumes the dependencies are installed and runs only ten steps by default. It checks sequence lengths, specifies which tokens contribute to the loss, evaluates the model, and saves it. Data collection is outside its scope.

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
# LoRA usually uses a learning rate about ten times that of full fine-tuning. See Section 8.4.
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

Save the script and run it in the same terminal. The default limit of 512 tokens suits short question-answer pairs. For paper summaries, use `MAX_LENGTH` to allow enough tokens for the body, template, and target summary. Use a new output directory for the full-parameter fine-tuning baseline to preserve the first run's results.

```bash
python sft_local.py
USE_LORA=0 RUN_DIR=/absolute/path/to/full-tuning-control python sft_local.py
```

The learning rate, rank, and step count in this script are smoke-test settings. They are not tuned for the task. The script enables automatic mixed precision with `bf16=True`. The full-parameter baseline loads its weights in FP32. If you load them in BF16 instead, rounding discards many of the small updates that a learning rate of $$2\times10^{-5}$$ produces. See [Section 7.6](../07_distributed_training/7.6_mixed_precision.md). LoRA trains only low-rank updates, but activations and the base model's forward pass still incur costs. See the [PEFT LoRA API](https://huggingface.co/docs/peft/package_reference/lora) for the support and exclusion rules for `all-linear`. For a formal comparison, fix the example order, effective training token count, and evaluation set. Give both methods the same tuning budget and let each use its own optimal learning rate.

**Acceptance checks.** The supervised text printed for the first batch should contain the answer and exclude the question. Spot-check EOS tokens, special tokens, and actual truncation on boundary cases. Loss and gradients must remain finite throughout the ten steps. Validation must run successfully, and LoRA should have fewer trainable parameters than total parameters. Next, check whether the model can overfit a small training subset. If it cannot, inspect the supervision labels, optimizer, and data before increasing the dataset size.

LoRA saves an adapter. Serving engines cannot generally use it as a complete model weights directory. The following standalone snippet reloads the adapter with the original local base model. See the [PEFT model loading API](https://huggingface.co/docs/peft/package_reference/peft_model). Feed the same batch of tokens to the model before saving and after reloading. Compare logits or deterministic decoding results, then evaluate on the held-out set.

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

#### Merge the SFT Adapter <a href="#sft-adapter-merge" id="sft-adapter-merge"></a>

If the next stage requires complete SFT weights, verify the reloaded model and then run the following code. It applies to an unquantized base model. The merged weights keep the precision in which the base model was loaded, so set `dtype` explicitly when reloading. Without it, Transformers v4 loads the model in FP32 and the exported files double in size. Since v5, the default is the precision recorded in the checkpoint. To reduce rounding error during the merge, compute $$W_0 + (\alpha/r)AB$$ in FP32 and then convert to BF16. After merging, rerun the held-out evaluation in the target inference engine with the same prompts, and compare the greedy outputs of the merged weights with those of the dynamically loaded LoRA adapter. See the [PEFT merge API](https://huggingface.co/docs/peft/package_reference/tuners#peft.tuners.tuners_utils.BaseTuner.merge_and_unload).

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

**Troubleshooting.** If loss is zero, first check whether all labels are masked. For an out-of-memory (OOM) error, reduce the sequence length and microbatch size before considering activation checkpointing. If target modules do not match, print the model's module names before changing them. If training loss falls but held-out performance deteriorates, return to [Section 8.5](../08_alignment/8.5_practice.md) and check for forgetting, contamination, and style imitation. This example disables intermediate checkpoints and is suitable only for short experiments. For long training jobs, implement and rehearse [training state recovery](../07_distributed_training/7.7_checkpoint.md).

<a id="distributed-frameworks"></a>

### A.7.3 From DDP to Sharding: Let Memory Use Guide the Choice

**Goal and environment.** First, preserve update semantics across multiple GPUs on one machine. Then reduce the model state stored on each GPU. DDP replicates the model and synchronizes gradients. FSDP2 shards parameters, gradients, and optimizer state. Before choosing, determine whether model state, activations, or temporary workspaces account for peak memory use. See [Section 7.2](../07_distributed_training/7.2_zero.md). If activations already dominate memory use, sharding does little to address the main bottleneck directly.

If the full model fits on one GPU, use the preceding single-GPU script as a starting point for DDP and let Trainer manage distributed training. When comparing two GPUs with one, use `GRAD_ACCUM` to halve the accumulation steps so that the nominal global batch size stays the same. Otherwise, you may attribute the effects of a larger batch to parallelism.

```bash
GRAD_ACCUM=2 torchrun --standalone --nproc_per_node=2 sft_local.py
```

For a custom training loop, the following is an **integration snippet, not a complete script**. The caller must supply a model initialized identically on every rank and a sharded DataLoader. The target architecture must explicitly provide `blocks`. Do not guess the attribute path. Call this code after creating the model and before creating the optimizer. Choose either DDP or FSDP2. Do not combine them. If host memory cannot hold a full copy of the model for every process, first build an empty skeleton under `with torch.device("meta"):`. Then shard it with `fully_shard`, call `to_empty()`, and load the sharded weights. The mixed-precision policy in the snippet computes in BF16 and reduces gradients in FP32, so pass in a model with FP32 parameters. See the [DDP tutorial](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html) and [FSDP2 tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) for the interfaces and initialization order.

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

**Input requirements.** The distributed sampler must partition data by rank and update the shuffle epoch each epoch. Every GPU must participate in the same number of collective operations. Gradient accumulation must also handle a final incomplete group of microbatches. When effective token counts differ, averaging first on each GPU and then across GPUs yields a different result from the global token average. Use the denominator in [Section 7.1](../07_distributed_training/7.1_data_parallel.md) to weight losses consistently.

**Acceptance checks.** Disable dropout and compare one update on a single GPU and multiple GPUs using the same very small global batch. Compare global loss, parameter update norms, and differences against the specified tolerance. Then measure steady-state step time and peak memory per GPU. For FSDP2, also verify recovery from sharded checkpoints. Ordinary rank 0 saving logic may not capture the full weights. See [Distributed Checkpoint](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html).

**Troubleshooting.** For an OOM error at startup, inspect model loading and the first all-gather. For an OOM error during backpropagation, inspect activations, prefetching, and sharding unit size. For intermittent hangs, check the first rank to report an error, data iterator lengths, and collective operation order. If adding GPUs slows training, measure communication time that does not overlap computation and check the data supply. Wrapping the entire model in a single FSDP unit forfeits most of the benefits of releasing parameters layer by layer and overlapping communication with computation.

#### Megatron-Core: Integrate the Parallel Layout into the Training Loop

[Megatron-Core](https://docs.nvidia.com/megatron) provides composable Transformer layers, parallel communication, pipeline scheduling, and distributed optimizers. Megatron-LM is a reference training implementation built from these components. Megatron-Core suits models and clusters that require tensor parallelism (TP), pipeline parallelism (PP), context parallelism (CP), or expert parallelism (EP). Migration requires more than enabling an option in the preceding Trainer example. Chapter 7 covers the parallel mechanisms. Here, the focus is on assembling the components into a complete training job.

**Inputs and execution path.** Prepare the model architecture, tokenizer, data splits, precision, and parallel configuration. Pretraining from scratch can start with random initialization. Fine-tuning requires pretrained weights mapped to the target architecture. The classic Megatron-LM pretraining pipeline preprocesses text into `.bin`/`.idx` files. It does not directly accept the preceding SFT JSONL files as training input. See the [quickstart](https://docs.nvidia.com/megatron/quickstart). The launcher creates the ranks and initializes communication groups. The model is instantiated according to the TP/PP layout and other parallel settings. The data loader distributes examples across data-parallel (DP) ranks. The pipeline scheduler coordinates forward and backward passes for microbatches, the optimizer applies updates after synchronization, and the checkpoint system saves each rank's state. Get this path working with the official minimal training loop before introducing real data and the full model.

**Topology example.** For a dense model with CP and EP disabled, 16 GPUs can use `TP=4, PP=2, DP=2`. Each replica has two pipeline stages, with tensors split across four GPUs per stage. The two replicas read different examples. This layout is easy to verify, but its optimality depends on the workload. Prefer high-bandwidth interconnect domains for TP. For PP, evaluate stage balance and the number of microbatches. Consider CP when long sequences put pressure on activation memory. Evaluate EP for MoE models. See the [parallelism strategies](https://docs.nvidia.com/megatron/parallelism-guide) and [performance guide](https://docs.nvidia.com/nemo/megatron-bridge/latest/performance-guide.html). After adding GPUs, first confirm that the actual communication groups match the intended layout. Then measure exposed communication time, pipeline bubbles, and effective token throughput.

**Checkpoints and export.** Distributed training checkpoints restore the model, optimizer, and training progress. Full recovery also requires saving and verifying random number generator and data sampling states. See [Section 7.7](../07_distributed_training/7.7_checkpoint.md). Whether training can resume with a different topology also depends on the [optimizer checkpoint format](https://docs.nvidia.com/megatron/api-guide/core/dist-checkpointing) and [data loader state](https://docs.nvidia.com/nemo/megatron-bridge/latest/training/checkpointing.html). Support for loading shards does not imply that every state can be arbitrarily resharded. Export the model separately in the target format before handing it to vLLM, SGLang, or TensorRT-LLM. For supported architectures, [Megatron Bridge](https://docs.nvidia.com/nemo/megatron-bridge/latest/bridge-tech-details.html) converts configurations, parameter names, QKV layouts, and parallel shards. After export, compare logits or deterministic outputs for identical input tokens and reevaluate on the held-out set. Successful loading alone does not establish that the conversion was correct.

**Acceptance checks and troubleshooting.** Before scaling up, compare a single update on a small batch and test interruption and recovery with the same topology. For abnormal loss, inspect tokens, masks, and the loss denominator first. For long startup delays, check [data index construction and shared caches](https://docs.nvidia.com/megatron/data-loading). For hangs during computation, check the first rank to report an error, communication groups, and collective operation order. For idle GPUs, check pipeline imbalance, insufficient microbatches, and the data supply. Enabling several forms of parallelism at once makes diagnosis harder. Add them individually and retain comparison results.

#### DeepSpeed: Choose ZeRO and Offloading Based on State Memory Use

**Inputs and execution path.** Keep the existing PyTorch model and data processing pipeline. Add a DeepSpeed configuration that specifies the microbatch size, gradient accumulation, precision, optimizer, and `zero_optimization`. In a custom loop, obtain an engine through `deepspeed.initialize`. After the forward pass, use the engine's `backward` and `step` methods to manage gradient synchronization and updates. See the [training entry point](https://www.deepspeed.ai/getting-started/). With the Trainer integration, pass a `deepspeed` configuration and let Trainer drive training. Keep the two paths separate. Use `"auto"` where the integration supports it to align shared fields such as batch size and learning rate. Otherwise, make the explicit values consistent. Verify the effective configuration. See the [Transformers integration guide](https://huggingface.co/docs/transformers/deepspeed).

**Selection example.** If weights can remain resident but training state exceeds the memory budget, evaluate ZeRO-1/2 first. Evaluate ZeRO-3 when the parameters themselves become a bottleneck. The three [ZeRO](https://www.deepspeed.ai/tutorials/zero/) stages progressively shard optimizer state, gradients, and parameters. ZeRO-3 gathers parameters on demand during computation. If the optimizer still consumes too much GPU memory, try CPU offloading through `offload_optimizer`. Parameter offloading through `offload_param` is part of the ZeRO-3 path. See the [integration configuration](https://huggingface.co/docs/transformers/deepspeed). For example, if the model already fits with ZeRO-2, first compare peak GPU memory and step time with and without CPU optimizer offloading. Weigh capacity gains against the costs of CPU memory, computation, and data transfers. See [ZeRO-Offload](https://www.deepspeed.ai/tutorials/zero-offload/). When activations dominate memory use, revisit sequence length, microbatch size, and recomputation. Increasing the ZeRO stage alone will not address the bottleneck.

**Saving and delivery.** The engine's training checkpoint contains sharded state. All processes must participate in the native `save_checkpoint` call. Calling it only on rank 0 leaves that rank waiting for the others. Save conventional model weights separately for inference. To save 16-bit weights under ZeRO-3, gather the shards according to the integration configuration. Alternatively, use the [official weight recovery utility](https://deepspeed.readthedocs.io/en/latest/model-checkpointing.html) to reconstruct a complete `state_dict` from a ZeRO checkpoint, and budget for CPU memory. Include the model configuration and tokenizer, then reload and reevaluate. A file from any single rank is insufficient as a complete model.

**Acceptance checks and troubleshooting.** Compare one update at the same effective batch size. Verify both checkpoint recovery and inference export. Measure GPU memory, host memory, and steady-state step time. For an OOM error during initialization, check whether sharded loading actually took effect. If offloading slows training, inspect the CPU optimizer, host memory, and transfers. If saving hangs, check whether all ranks entered the same save call. Keep the simpler path when a single GPU or DDP already meets the budget. Choose a framework based on the bottleneck and the total cost of delivering a working model.

### A.7.4 DPO, PPO, and GRPO: Check the Learning Signal First

**Selection criteria.** Start with DPO when you have reliable preference pairs but no trustworthy online reward. Experiment with GRPO when answers can be verified automatically and the cost of online sampling is acceptable. Compare both methods against an SFT baseline with the same starting point. Differences in final scores across different datasets or base models cannot establish the effect of the algorithm.

#### Offline Preference Optimization <a href="#dpo-recipe" id="dpo-recipe"></a>

Write one user message and two assistant answers per line to `preference_train.jsonl` and `preference_valid.jsonl`. `chosen` holds the answer the reviewer prefers, and `rejected` holds the inferior answer.

```json
{"prompt":[{"role":"user","content":"Explain the KV cache in one sentence."}],"chosen":[{"role":"assistant","content":"The KV cache stores the keys and values of processed tokens for reuse in subsequent decoding steps."}],"rejected":[{"role":"assistant","content":"The KV cache eliminates all attention computation."}]}
```

In a new script, reuse the imports, directory settings, model, and LoRA configuration from the single-GPU SFT example. Skip the SFT data checks and training. Point `MODEL_DIR` to the complete local SFT weights that passed evaluation, and set a new `RUN_DIR`. This snippet creates a fresh LoRA adapter on the SFT weights. When you pass `peft_config=lora` without a `ref_model`, `DPOTrainer` temporarily disables the adapter (`disable_adapter()`) and uses the frozen base as the reference policy, so no second copy of the weights is needed. For full-parameter DPO, reserve memory for a separate reference model or compute the reference log probabilities in advance. See [DPOTrainer](https://huggingface.co/docs/trl/dpo_trainer) for the data format and configuration.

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

After training, `dpo-final` contains the adapter from the checkpoint with the lowest validation loss. Load it onto the same SFT weights for evaluation. If you switch to a length-normalized loss, increase $$\beta$$ accordingly. See [Section 8.3.5](../08_alignment/8.3_dpo.md). If the original SFT run saved only an adapter, first follow the [merge procedure](#sft-adapter-merge) above to save and verify the complete weights.

**Acceptance checks and troubleshooting.** During training, log `rewards/chosen`, `rewards/rejected`, `rewards/margins`, and `logps/chosen`. If `rewards/margins` rises while `logps/chosen` keeps falling, you are seeing [likelihood displacement](../08_alignment/8.3_dpo.md). The gap comes from pushing the inferior answer down, and the preferred answer has not become more likely. Try a larger $$\beta$$, a lower learning rate, or a small SFT loss term. On an independent preference set, evaluate blind win rate, response length distribution, and regressions in general capabilities. Report sample sizes and uncertainty alongside differences in win rates. If preference accuracy rises while actual answers deteriorate, inspect length bias and the quality of `chosen` and `rejected` answers. First, measure how often the differences between the two answers survive truncation. If both answers truncate to identical text, scaling up training cannot repair the supervision signal.

#### Run PPO Locally <a href="#ppo-capital-recipe" id="ppo-capital-recipe"></a>

This example uses a small Transformer to answer questions about capital cities. `prompt` contains the question the model sees. `answer` contains the reference answer for the scoring program. The model generates two tokens per answer. Each token is one Chinese character from the set “巴, 黎, 里, 昂, 马, 赛, 柏, 林.” The model can generate combinations such as “巴林” (Bahrain). It learns whether the answer is correct only when the scoring program evaluates it.

The scripts for this example and for the ticket and paper experiments below were removed from the current version of the repository. In a full clone of this book's source repository, restore them from the last commit that contains them. Run the command from the repository root.

```bash
git restore --source=f97c8158a31947ebb9d576319a1ed8f272bd2326 -- \
  examples/ppo_capitals.py examples/ticket_post_training.py \
  examples/paper_summary.py examples/data/paper_summaries.jsonl
```

Then run the following commands from the same directory with a Python installation that includes PyTorch.

```bash
WORK="$(mktemp -d)"
cat > "$WORK/capital.jsonl" <<'JSONL'
{"prompt":"What is the capital of France?","answer":"巴黎"}
{"prompt":"What is the capital of Germany?","answer":"柏林"}
JSONL
python examples/ppo_capitals.py "$WORK/capital.jsonl" --batches 30
```

Suppose the first sampled character is “巴.” Append “巴” to the question and predict the next character. If the model then samples “黎,” record the probabilities at both positions. The scoring program sees “巴黎” (Paris) and awards 1 point. During training, feed “question + 巴” back into the Transformer. One forward pass recomputes the probabilities at both positions. The last position of the question predicts “巴,” and the position containing “巴” predicts “黎.”

##### How the Score Enters the Training Loss <a href="#ppo-reward-loss" id="ppo-reward-loss"></a>

The Transformer receives the question and the tokens generated so far. The training program retains the score of 1 for the complete answer. Suppose the value model predicts a score of 0.5 at both generation positions, “巴” and “黎.” Subtracting the prediction from the actual score gives an advantage of +0.5 at each position. If the complete answer scores 0, the same predictions give an advantage of −0.5 at both positions.

The following excerpt shows the language model update with the script's `clipped_policy_loss` expanded inline. `actions` contains the two tokens the model actually generated. `old_values` contains the value model's predictions at the two positions during sampling.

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

Backpropagation differentiates the loss. SFT computes loss using the correct tokens from the reference answer. This PPO example first uses the reference answer to score the complete response, then computes loss using the **tokens the model actually generated**. For example, when the model generates “巴林,” the loss uses the probabilities of “巴” and “林.” The score of 0 from the scoring program enters the loss through the multiplicative `advantages` term.

Consider how the position that generated “巴” affects a single parameter. Suppose an output-layer weight $$w$$ has an input feature of 0.5. Its contribution to the raw score for “巴” is $$0.5w$$. Before the first update, the current and old probabilities of “巴” are both 0.20, so their ratio is 1. The old probability is a constant recorded during sampling. The current probability still varies with $$w$$. From the derivative of softmax and the loss above, the gradient of this term when the ratio is 1 is

$$
\frac{\partial L}{\partial w} = -A(1-p)\times 0.5.
$$

Substituting $$p=0.20$$ and an advantage of +0.5 gives a gradient of −0.20. Gradient descent with a learning rate of 0.1 increases $$w$$ by 0.02. With an advantage of −0.5, the gradient becomes +0.20, so the update decreases $$w$$ by 0.02. During full-batch training, the program combines the gradients from all generation positions for the same parameter.

Each batch contains 96 generated answers per question. The program uses them for three updates before sampling again. The complete script also computes the value model's loss from the actual scores and calls the optimizer to update the parameters.

In one CPU run, the first four answers to the first question were “巴林, 黎马, 里黎, 黎林.” The two characters in the first answer had sampling probabilities of 23.89% and 10.28%, respectively. The complete answer scored 0. None of the 96 answers to the France question in the first batch was correct. After 30 batches, the probability of generating “巴黎” rose from 1.66% to 99.31%, and the probability of generating “柏林” (Berlin) rose from 0.97% to 99.29%. These measurements are the probabilities of generating both correct characters in sequence on the two training questions.

To run PPO on an existing language model, try [verl's single-GPU PPO example](https://verl.readthedocs.io/en/latest/start/quickstart.html). It starts with Qwen2.5-0.5B-Instruct, lets the model answer GSM8K math problems, and checks the answers programmatically. First, use the official script to prepare the training and validation Parquet files. Then run the `python3 -m verl.trainer.main_ppo` recipe in the documentation. For your own task, replace the data and scoring rules and specify the starting weights for the generation and value models. The GPU example was checked against the official documentation. The CPU example above was run locally.

#### Run GRPO with Programmatic Scoring <a href="#grpo-capital-recipe" id="grpo-capital-recipe"></a>

Start with “What is the capital of France?” to see how to prepare the data. Put the question in `prompt` and the correct answer in `answer`. The model sees only the question. The scoring program uses `answer`. After each response, the program strips leading and trailing whitespace. It awards 1 point only if the answer is exactly “巴黎” (Paris). All other answers score 0.

Collect several questions in `capital_train.jsonl` and place the file in `DATA_DIR`. Here is one example row, followed by its scoring results.

```json
{"prompt":[{"role":"user","content":"Write only the city name in Chinese. What is the capital of France?"}],"answer":"巴黎"}
```

If the model generates four answers, “巴黎, 里昂, 巴黎, 马赛” (Paris, Lyon, Paris, Marseille), the scores are 1, 0, 1, 0. TRL's `GRPOTrainer` generates the answers, calls the scoring function, compares the four scores for the same question, and updates the model. The updated model generates the next batch.

##### Compute One Parameter Update on the CPU <a href="#capital-reward-update" id="capital-reward-update"></a>

The following code reproduces the [worked example in Section 8.2](../08_alignment/8.2_rlhf.md#score-to-update). The three cities are represented by 0, 1, and 2. Save the code as `capital_update.py` and run `python capital_update.py` in an environment with PyTorch installed. The trainable parameters here are the logits for the three cities.

```python
import torch

logits = torch.nn.Parameter(torch.zeros(3))
sampled = torch.tensor([0, 1, 0, 2])  # Paris, Lyon, Paris, Marseille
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

The manual calculation uses the population standard deviation. For the four scores 1, 0, 1, 0, it is 0.5, giving advantages of +1, −1, +1, −1. The next example uses [within-group scaling in TRL v1.7.0](https://github.com/huggingface/trl/blob/v1.7.0/trl/trainer/grpo_trainer.py). The denominator is the sample standard deviation plus $$10^{-4}$$. The advantages for the same group are approximately +0.866, −0.866, +0.866, −0.866.

**Use your own model.** The following code replaces the training portion of the [single-GPU SFT example](#cuda-sft-recipe). In a new script and process, use the same environment variables to load a local model that can already follow the response instructions. Keep the code that reads the directories, loads the tokenizer and model, and configures LoRA. Skip the SFT data loading and training. Add the following code and run `python grpo_local.py`. Start with ten steps to check the pipeline. Allow enough memory for both the full model and generation.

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

This example uses chat messages for `prompt`. The scoring function extracts text from the generated assistant message. The effective batch size must be divisible by the number of generations per question. `loss_type="grpo"` first averages over the valid tokens in each response, following the [original GRPO formula in Section 8.2](../08_alignment/8.2_rlhf.md#rl-verifiable-rewards). TRL v1.7.0 defaults to `"dapo"`, which averages over all valid tokens in the batch together. `beta=0.04` constrains how far the model moves from its starting point. The GPU recipe was checked against the [TRL v1.7.0 API](https://huggingface.co/docs/trl/v1.7.0/grpo_trainer).

**Check scoring before training.** Pass correct, incorrect, blank, and explanatory answers to the scoring function and verify each result. This rule suits exercises that require only the canonical city name. Adjust it first if aliases or complete sentences are acceptable. If the model always answers correctly or always answers incorrectly, the scores within a group cannot distinguish better answers from worse ones. First, check whether the questions are too easy or too difficult. Then check whether sampling produces different answers.

**Retest on unseen questions after training.** Compare the original and trained models using identical prompts and generation settings. During training, record the proportions of all-correct and all-incorrect groups, response lengths, and truncation rates. If rewards rise without an improvement in accuracy on new questions, first inspect the scoring rules and check for data leakage.

#### Countdown: RLVR with a Deterministic Verifier <a href="#grpo-countdown-recipe" id="grpo-countdown-recipe"></a>

The capital city task is useful for tracing the data flow, but closed-ended recall is a poor fit for RLVR. If the model already knows the answer, the whole group is correct. If it does not, it will almost never sample the right answer. Either way, the rewards in a group have zero variance. RLVR needs problems with more than one path to a solution and a verifier that resists cheating. A common small task is **Countdown**. Given several positive integers and a target, such as reaching `24` from `[3, 3, 8, 8]`, the model writes an expression inside `<answer>...</answer>`. It must use each integer exactly once and only addition, subtraction, multiplication, and division.

The script `examples/rlvr_countdown_verifier.py` uses only the standard library and shows four basic requirements for a verifier. First, **never call `eval()`**. Parse with `ast.parse` and evaluate only allowlisted nodes, which blocks code injection. Second, **check the multiset of input numbers**, which blocks writing the target `24` directly or reusing a number, as in `8+8+8`. Third, **use exact `Fraction` arithmetic**. In floating point, `8 / (3 - 8 / 3)` evaluates to `23.99999999999999` and would be marked wrong. Fourth, **accept exactly one `<answer>` block**, so the model cannot list several candidates. Run the script from the repository root to see how it handles five kinds of cheating or malformed input and how GRPO and Dr. GRPO advantages differ.

```bash
python3 examples/rlvr_countdown_verifier.py
```

The following snippet connects the same verifier to TRL's `GRPOTrainer`. It reuses the imports, directories, model, and LoRA settings from the single-GPU SFT example and starts from complete SFT or instruction-tuned weights. Save the script in the repository root so that it can import `examples`. `use_vllm=True` requires a separate vLLM installation. TRL v1.7.0 supports versions 0.14.0 through 0.23.0, so do not reuse the serving environment from A.7.5. For sampling at larger scale, consider [verl's asynchronous training modes](https://verl.readthedocs.io/en/latest/advance/v1_async_trainer.html). See [Section 8.7](../08_alignment/8.7_online_rl_systems.md) for the systems issues.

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

Each record in `countdown_train.jsonl` has the fields `prompt`, `numbers`, and `target`. The default `loss_type="dapo"` in TRL v1.7.0 averages over all valid tokens in the batch and avoids the length bias described in [Section 8.2.4](../08_alignment/8.2_rlhf.md#rl-verifiable-rewards). Eight samples per group make the estimates of the group mean and variance more stable.

**Attack your own verifier first.** Before training, unit test it with empty strings, multiple tags, division by zero, equivalent fractions and decimals, long repetitions, and injected code. During training, monitor the share of groups that are all correct or all wrong, drift in response length, the truncation rate, and unbiased pass@$$k$$ on held-out problems. If rewards rise while held-out pass@1 stalls, check first for holes in the verifier and for training data that is too narrow.

#### Convert Support Requests to JSON <a href="#ticket-json-lab" id="ticket-json-lab"></a>

Someone reports, “I can't connect to the office Wi-Fi.” The person handling the request needs to know what kind of problem it is and whether it requires immediate attention. A record of such a request is also called a ticket. This experiment pairs each support request with a correct answer and teaches the model to respond with two JSON fields. `category` identifies the problem as `network`, `account`, or `hardware`. `priority` indicates urgency. Use `high` if the problem affects multiple people or completely stops work with no workaround. Otherwise, use `normal`. See [Chapter 8](../08_alignment/README.md) for guidance on choosing a method.

##### Prepare the Data

Split the tickets before training so you can test the model on unfamiliar wording. After restoring the script as described in [the PPO example](#ppo-capital-recipe), run the following commands from the repository root to generate 108 training examples, 6 validation examples, and 18 test examples. Each split uses different descriptions of the problems and their impact. All tickets were written specifically for this small experiment, in Chinese. The examples below are translated.

```bash
WORK="$(mktemp -d)"
python3 examples/ticket_post_training.py prepare "$WORK/data"
```

Each line of `train.jsonl` contains one training example. The user message gives the rules and the ticket. The assistant message stores the reference JSON answer in its text field. During training, the model learns to generate this text directly.

```json
{"messages":[{"role":"user","content":"Convert the ticket to a JSON object. Output only the category and priority fields. Classify network connectivity issues as network, account login and access issues as account, and equipment failures as hardware. Set priority to high if the problem affects multiple people or completely stops work with no workaround. Otherwise, set it to normal.\nTicket: I can't connect to the office Wi-Fi. The entire department is affected."},{"role":"assistant","content":"{\"category\":\"network\",\"priority\":\"high\"}"}]}
```

##### Prepare a Model to Run Locally

You can run this experiment on a Mac with Apple Silicon. [MLX LM](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md) provides tools for running and fine-tuning language models on these machines. This example uses Python 3.11 and downloads the [MLX 4-bit weights for the Qwen2.5-0.5B-Instruct model](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit). If you already have a compatible environment, start with the model download.

```bash
python3.11 -m venv "$WORK/venv"
. "$WORK/venv/bin/activate"
python -m pip install "mlx==0.32.1" "mlx-lm==0.31.3"
hf download mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --revision a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3 \
  --include '*.json' --include '*.safetensors' --include 'merges.txt' --include '*.jinja' \
  --local-dir "$WORK/model"
```

##### Evaluate the Original Model First

Record the original model's performance before training so you can measure what fine-tuning changes. The training settings for this experiment are already fixed, so you can save the original model's test-set answers now. For your own tasks, use the validation set to identify errors and reserve the final test set until you have selected a model.

```bash
python examples/ticket_post_training.py predict "$WORK/data/test.jsonl" \
  --model "$WORK/model" --output "$WORK/base.jsonl"
python examples/ticket_post_training.py score "$WORK/data/test.jsonl" "$WORK/base.jsonl"
```

##### Fine-Tune with SFT and LoRA

Use the tickets and reference answers for supervised fine-tuning (SFT). Training updates only a small set of parameters added to the model, the LoRA adapter. Run 80 training steps in the same terminal. `--mask-prompt` lets the model read the prompt while computing loss only at assistant response positions. After training, the adapter is saved to `$WORK/adapter/adapters.safetensors`.

```bash
mlx_lm.lora --model "$WORK/model" --train --data "$WORK/data" \
  --fine-tune-type lora --mask-prompt --num-layers 8 --batch-size 2 \
  --iters 80 --learning-rate 1e-4 --max-seq-length 256 --seed 42 \
  --steps-per-eval 40 --val-batches -1 --adapter-path "$WORK/adapter"
```

##### Retest on the Same Tickets

Load the saved adapter and answer the same test set again. Both runs use greedy decoding, which selects the highest-probability token at every step. The prediction files preserve the model's raw responses in test-set order, with one JSON string per line.

```bash
python examples/ticket_post_training.py predict "$WORK/data/test.jsonl" \
  --model "$WORK/model" --adapter "$WORK/adapter" --output "$WORK/tuned.jsonl"
python examples/ticket_post_training.py score "$WORK/data/test.jsonl" "$WORK/tuned.jsonl"
```

First, check whether the raw response parses directly as a JSON object without duplicate keys. Then check whether the fields meet the specification. Score category and priority separately, using the total number of test tickets as the denominator for both. A ticket passes only if the format meets the specification and both fields are correct. The following table shows the results of one local run.

| Model | JSON object | Valid fields | Correct category | Correct priority | Complete pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original model | 0/18 | 0/18 | 0/18 | 0/18 | 0/18 |
| With adapter | 18/18 | 18/18 | 18/18 | 9/18 | 9/18 |

The original model wrapped all 18 answers in Markdown code blocks, so none of the raw responses parsed directly. After removing the code fences, the original model got 11 categories and 10 priorities right. After fine-tuning, the JSON parsed directly, but the model classified every ticket as `normal` and missed all urgent tickets. In the next round, examine `high` and `normal` separately on the validation set before deciding which demonstrations to add. If you use performance on these 18 tickets to decide how to change the model, keep them as a regression set and prepare a new set of unseen tickets for final acceptance.

##### Six Fields in Customer Support Tickets: Three Examples or Fine-Tuning? <a href="#ticket-six-fields" id="ticket-six-fields"></a>

A customer sends a message. The support system must extract the intent, order number, product, urgency, sentiment, and whether to transfer the request to a human. How well can a model do with three labeled tickets? The author ran a comparison on Colab using Qwen2.5-1.5B-Instruct. All three groups received the same field rules and sample JSON format and answered the same 300 synthetic tickets. The second group received three additional labeled tickets in the prompt. The third group underwent two epochs of supervised LoRA fine-tuning on 2,000 synthetic tickets. The test set used a separate set of sentence patterns, product names, and order number formats. The following table shows the reported results.

| Setting | All six fields correct | Order number accuracy | Urgency accuracy | Sentiment accuracy |
| --- | ---: | ---: | ---: | ---: |
| Original model, zero-shot | 55/300 (18.3%) | 82.7% | 63.3% | 61.3% |
| Original model, three additional fixed examples | 86/300 (28.7%) | 81.3% | 74.0% | 71.3% |
| LoRA fine-tuning, zero-shot prompt | 273/300 (91.0%) | 92.7% | 100% | 100% |

Fine-tuning yielded 187 more fully correct tickets than providing three examples, a gain of 62.3 percentage points in six-field accuracy. Of the remaining 27 tickets, 22 had order number errors. For `【4726…】`, the model sometimes returned `null` for the order number. For `#E2026…`, it copied the leading `#` into the answer. The test set included 160 tickets with order numbers, all in formats absent from the training demonstrations. The model still extracted at least 138 of them correctly. The next round could add training demonstrations with brackets and number signs, then use newly held-out tickets to check whether both types of errors decline.

Here, “all six fields correct” is scored on the extracted values. The scoring program first extracts the text enclosed in braces and then parses the JSON, so answers with Markdown fences can still earn credit. If the reference order number is `null`, omitting the key also counts as correct. The preceding support request experiment required the entire response to parse directly and contain every field. If the downstream API has the same requirements, rescore the raw responses from all three groups under those rules.

##### Use Your Own Model and Task <a href="#own-model-sft" id="own-model-sft"></a>

Suppose you want an existing model to extract order numbers and statuses from order notifications. Collect examples of actual wording and reviewed answers. With MLX LM, write each demonstration as one line of JSONL. Each line first gives the task requirements and order message, followed by the text the model should generate. Here is a sample format.

```json
{"messages":[{"role":"user","content":"Extract the order number and status from the order message. Return only JSON containing order_id and status. Order A102 has been delivered and signed for."},{"role":"assistant","content":"{\"order_id\":\"A102\",\"status\":\"Delivered and signed for\"}"}]}
```

Put training examples in `train.jsonl`, examples for selecting training settings in `valid.jsonl`, and final acceptance examples in `test.jsonl`. Include several ways to express each status. When splitting the files, keep near-duplicate records for the same order together. Use orders unseen during training for the test set. Keep the task requirements and order details in the evaluation prompt and let the model generate the answer.

The following commands reuse the MLX LM environment prepared above. Set `MODEL_DIR` to a local instruction model directory supported by MLX LM. It must contain the weights, configuration, and tokenizer files and support a chat template that can process the messages above. Set `DATA_DIR` to the directory containing the three data files. First, try one order from the validation set and save the original model's output.

```bash
MODEL_DIR=/path/to/your-mlx-model
DATA_DIR=/path/to/your-jsonl-data
RUN_DIR="$(mktemp -d)"
PROMPT='Extract the order number and status from the order message. Return only JSON containing order_id and status. Order B207 is out for delivery.'
mlx_lm.generate --model "$MODEL_DIR" --prompt "$PROMPT" --max-tokens 64 --temp 0
```

Run a small trial on the training file. The following configuration uses the same model and parameter scale as the ticket experiment above. Start with 10 steps to confirm that the script can read the data, compute loss, and save an adapter. If you change the model or answer length, check the supported layer count, context length, and fine-tuning method. Both training and validation examples must fit within `--max-seq-length`, including the template.

```bash
mlx_lm.lora --model "$MODEL_DIR" --train --data "$DATA_DIR" \
  --fine-tune-type lora --mask-prompt --num-layers 8 --batch-size 2 \
  --iters 10 --learning-rate 1e-4 --max-seq-length 256 --seed 42 \
  --steps-per-eval 5 --val-batches -1 --adapter-path "$RUN_DIR/adapter"
```

The adapter weights and configuration are saved in `$RUN_DIR/adapter`. Pass this directory to `--adapter-path` to have the original model answer the same prompt with the adapter loaded. A successful run confirms that loading works. To assess training effectiveness, compare the models before and after fine-tuning on the same validation set. Once you have selected a configuration, evaluate it on the independent test set.

```bash
mlx_lm.generate --model "$MODEL_DIR" --adapter-path "$RUN_DIR/adapter" \
  --prompt "$PROMPT" --max-tokens 64 --temp 0
```

For short, single-turn tasks with one `user` message and one `assistant` message, reuse the preceding `predict` command for batch generation. Substitute your own model, adapter, and `test.jsonl` paths. For the order example, compare JSON formatting, order numbers, and statuses separately. The ticket `score` command reads `category` and `priority`. When the fields change, write scoring rules for the new task.

##### Summarize Papers with Qwen <a href="#qwen-paper-summary" id="qwen-paper-summary"></a>

This example takes the body of a paper as input and produces a one-paragraph summary in Chinese. The summary should cover the research question, method, main results, and limitations stated in the paper. First, complete data preparation, fine-tuning, and acceptance testing with short synthetic texts. Then substitute your own papers. The experiment uses the same MLX 4-bit weights for Qwen2.5-0.5B-Instruct as above.

**Prepare the paper bodies and summaries.** Each paper occupies one line in `examples/data/paper_summaries.jsonl`. Assign the same `paper_id` to a paper's preprint and published version, and use one version. When extracting material by section, combine the selected paragraphs in the `body` field of a single record. If the goal is to summarize the body, remove the paper's own abstract from the input. Spot-check the extracted text to confirm that numbers from tables still correspond to the correct units, groups, and comparison targets.

```json
{"paper_id":"train-pdf","split":"train","body":"The study compared two methods for extracting tables from PDFs. The researchers annotated tables in 120 English-language papers and compared the proportion of correct extractions for the two methods. Method A achieved 89% accuracy and method B achieved 81%. The experiment did not cover scanned documents.","summary":"The study compared two PDF table extraction methods on 120 English-language papers. Method A achieved 89% accuracy, 8 percentage points higher than method B. The experiment excluded scanned documents, so whether the results generalize to scans remains to be verified."}
```

The data file is in Chinese, and the record above is a translation. After restoring the script and data file as described in [the PPO example](#ppo-capital-recipe), run the following commands from the repository root. If you already have the MLX LM environment and model directory described above, skip installation and downloading and set `MODEL_DIR` to the existing directory.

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

The script puts the paper body in the user message and the reviewed summary in the assistant message. It writes `train.jsonl`, `valid.jsonl`, and `test.jsonl` separately. It computes lengths using the model's chat template and reports an error for any example that exceeds the budget. A limit of 512 tokens suits the short texts in this example. For real papers, measure the combined length of the body, target summary, and template before choosing a training budget. If the text exceeds the available context, first extract evidence by section, then generate a summary from that evidence. Prepare inputs the same way during training and inference.

**Evaluate the original model, then train.** The training configuration for this example is fixed, so you can save the original model's test-set outputs first. With your own data, use the validation set to find errors and select settings. Reserve the final test set until the configuration is fixed. Generation uses only the user message. The reference summary is reserved for evaluation. Both models receive identical prompts and output length limits. For real papers, first check whether the limit truncates summaries.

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

**Evaluate against the source text.** Review both models' summaries for each paper. Count unsupported claims, then count required points the summary omitted. Count information that the summary mentions incorrectly only under unsupported claims. Record the manual reviews by `paper_id` in `base-review.jsonl` and `tuned-review.jsonl`, respectively. The following two lines show the adapter scores recorded after an actual run. The script matches the three files by paper ID and summarizes empty outputs, issue counts, and the number of summaries that passed.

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

This run used 8 training texts, 2 validation texts, and 2 test texts. Validation loss fell from 2.215 to 1.901 at step 15, then rose to 2.122 at step 30. In the leak detection summary, the original model described a comparison of detection counts as a record of failure counts. With the adapter loaded, the model changed “the false-positive rate was not measured when there was no leak” to “the false-positive rate was not measured when there was a leak.” It also omitted the experiment's scale of 50 simulated leaks per condition. Each model passed on only 1 paper. Measuring summary quality on real papers requires a larger independent sample.

**Add GRPO only when scoring is reliable.** First, test the scorer on the validation set. For the same paper, prepare several candidate summaries, including correct versions, versions with omissions, and versions with false claims. Check whether the scorer distinguishes them. You can start with a task that is easy to verify, such as requiring the numerical value, unit, and evidence paragraph number for each key finding, then checking the results against those fields. Inferences in free text still require comparison with the source. If the reward measures only formatting or textual overlap, the model may earn a high score while omitting the main findings.

To compare SFT with SFT plus GRPO on NVIDIA hardware, use the [single-GPU SFT example](#cuda-sft-recipe) to train on the same question-answer data. For each generated `messages` record, put the user message in `prompt` and the assistant message in `completion`. Wrap both fields in arrays. Then start the [GRPO recipe](#grpo-capital-recipe) from the SFT weights. Keep the paper body in `prompt` and put the training evidence annotations in additional fields. The scoring function reads these fields and scores each generated response. If PEFT saved the SFT model as an adapter, first follow the [merge procedure](#sft-adapter-merge) to obtain complete weights. Compare the two models on the same held-out papers. The MLX workflow above was run locally. The GPU recipe was checked against the official TRL documentation. For published results on long-document training, see [Highlight-Then-Summarize](https://arxiv.org/html/2609.31382).

##### Submit a Gemini Supervised Fine-Tuning Job Through the API <a href="#gemini-sft-job" id="gemini-sft-job"></a>

To delegate training to a cloud platform, submit a Gemini supervised fine-tuning job on Google Cloud. The data preparation script saves another copy of the same training examples as `gemini_train.jsonl` for this job. Gemini's [text training data format](https://docs.cloud.google.com/gemini/platform/models/capabilities/tuning/text) uses `contents` and `parts` to represent messages and their contents. The assistant role is `model`. The user instruction below is abbreviated. The actual file retains the complete instruction.

```json
{"contents":[{"role":"user","parts":[{"text":"Convert the ticket to JSON. Ticket: I can't connect to the office Wi-Fi. The entire department is affected."}]},{"role":"model","parts":[{"text":"{\"category\":\"network\",\"priority\":\"high\"}"}]}]}
```

Prepare a Google Cloud project with billing and the required APIs enabled, along with a Cloud Storage bucket for the training data. The identity running the script needs permission to submit jobs and call inference endpoints. Google's client identifies it through [Application Default Credentials](https://docs.cloud.google.com/docs/authentication/set-up-adc-local-dev-environment). The following commands upload the synthetic training set to the bucket. During evaluation, send only the tickets and instructions to the inference API. Keep the reference answers local.

```bash
export GOOGLE_CLOUD_PROJECT=your-project
export GOOGLE_CLOUD_LOCATION=us
export GOOGLE_GENAI_USE_ENTERPRISE=True
TRAIN_URI=gs://your-bucket/ticket-lab/gemini_train.jsonl
python -m pip install --upgrade google-genai
gcloud storage cp "$WORK/data/gemini_train.jsonl" "$TRAIN_URI"
```

Save the following code as `ticket_gemini.py`. The script uses Google's Python SDK to select Gemini 3.5 Flash, which supports supervised fine-tuning. `submit` submits the training job and prints its name. `check` retrieves its status. Once the job succeeds, the platform returns a callable address, the tuned model's inference endpoint. You can then have the original and tuned models answer the same tickets with identical inference settings. See the [Gemini supervised fine-tuning documentation](https://docs.cloud.google.com/gemini/platform/models/capabilities/tuning/supervised-tuning/use) for the API.

```python
import argparse
import json
from pathlib import Path

from google import genai
from google.genai import types

base_model = "gemini-3.5-flash"
parser = argparse.ArgumentParser()
parser.add_argument("action", choices=("submit", "check"))
parser.add_argument("resource", help="Training data URI or job name")
parser.add_argument("--test", type=Path)
parser.add_argument("--output-dir", type=Path)
args = parser.parse_args()
if (args.test is None) != (args.output_dir is None):
    parser.error("--test and --output-dir must be provided together")
if args.action == "submit" and args.test is not None:
    parser.error("Evaluation arguments are only valid with check")

if args.action == "submit":
    with genai.Client(http_options=types.HttpOptions(api_version="v1beta1")) as client:
        job = client.tunings.tune(
            base_model=base_model,
            training_dataset=types.TuningDataset(gcs_uri=args.resource),
            config=types.CreateTuningJobConfig(tuned_model_display_name="ticket-json"),
        )
    print(job.name)
else:
    with genai.Client(http_options=types.HttpOptions(api_version="v1")) as client:
        job = client.tunings.get(name=args.resource)
        print(job.state)
        if job.state in {"JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}:
            raise SystemExit(f"Job {job.name} failed or terminated: {job.error}")
        if job.state != "JOB_STATE_SUCCEEDED":
            raise SystemExit(0)
        if not job.tuned_model or not job.tuned_model.endpoint:
            raise RuntimeError(f"Job {job.name} returned no inference endpoint")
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
            for name, model in (("base", base_model), ("tuned", endpoint)):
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

Submit the job once and assign the full job name returned to `JOB`. While the job is running, use only the status query. Once it succeeds, add the evaluation arguments to the query command. Score the two output files separately using the local experiment's scoring rules. This comparison measures how fine-tuning changes Gemini's own performance.

```bash
python ticket_gemini.py submit "$TRAIN_URI"
JOB="projects/your-project/locations/us/tuningJobs/your-job-id"
python ticket_gemini.py check "$JOB"
python ticket_gemini.py check "$JOB" \
  --test "$WORK/data/test.jsonl" --output-dir "$WORK/gemini"
python examples/ticket_post_training.py score "$WORK/data/test.jsonl" "$WORK/gemini/base.jsonl"
python examples/ticket_post_training.py score "$WORK/data/test.jsonl" "$WORK/gemini/tuned.jsonl"
```

Gemini provides a complete training job. Once you supply the data and configuration, the platform runs the training. Before submitting, check [whether the model and region support fine-tuning](https://docs.cloud.google.com/gemini/platform/models/capabilities/tuning/supervised-tuning).

##### Tinker <a href="#tinker-training" id="tinker-training"></a>

If you need to control sampling and loss computation in each iteration, use [Tinker](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/trainingclient/). First, select a starting model supported by the service. Tinker provisions and manages compute resources and exposes separate APIs for sampling, computing gradients, and updating parameters. You can assemble these operations into your own training loop or start with a recipe from the [Tinker Cookbook](https://tinker-docs.thinkingmachines.ai/cookbook/quickstart/). After training, you can [download the LoRA adapter and convert it to a format supported by an inference framework](https://tinker-docs.thinkingmachines.ai/cookbook/deployment/basics/).

#### Checks Before Fine-Tuning and Before Launch <a href="#fine-tuning-checklist" id="fine-tuning-checklist"></a>

Many requests for fine-tuning have a simpler solution. Consult the following table before starting a project.

| Need | Try first | When to fine-tune |
| --- | --- | --- |
| JSON with fixed fields or extraction into enumerated values | [Constrained decoding](../11_serving/11.7_constrained_decoding.md) in the inference engine (`json_schema`) with a strong existing model | You need to cut costs at high concurrency by distilling a large model or API into a 1.5B–7B model |
| Questions about private knowledge, current policies, or documents | Vector retrieval ([Section 12.4](../12_encoder_models/12.4_modern_retrieval.md)) and tool calls | Domain terminology and reasoning conventions differ greatly from the pretraining distribution, and the model still misuses them after retrieval |
| Inconsistent adherence to rules and style instructions | A shorter system prompt, a few high-quality examples, or a stronger model | Fixed rules take up thousands of tokens and make prefix latency too high, so they must move into the weights |
| Complex math, code, or multistep reasoning with tools | A reasoning model with an appropriate thinking budget ([Section 9.5](../09_decoding/9.5_test_time_scaling.md)) | Prompting has reached its limit, and you can build a deterministic verifier that resists cheating for RLVR |

If you do need to fine-tune, complete these five checks.

1. **Chat template and special tokens.** For multi-turn SFT with `assistant_only_loss=True`, the chat template must contain `{% generation %}` tags, and many models ship templates without them. TRL swaps in a training template for model families it knows, such as Qwen3. For other models, add the tags yourself or use a collator that locates answers by role markers. See [Section 8.1.2](../08_alignment/8.1_sft.md). For reasoning models with `<think>...</think>`, also decide whether earlier turns keep their reasoning. When cleaning the data, remove forged end-of-turn tokens from user input, and leftover refusal boilerplate and truncated sentences from synthetic data.
2. **Packing and example isolation.** With `packing=True`, TRL's default `bfd` strategy restarts `position_ids` for each example, and the attention implementation uses them to find the boundaries. The `wrapped` strategy joins the examples into one token stream and does not isolate them. TRL v1.7.0 vouches for `bfd` isolation only with the FlashAttention variants and warns of cross-contamination with other implementations. Before training, test with two short examples. Changing the first should leave the logits of the second unchanged. See [Section 8.1.4](../08_alignment/8.1_sft.md).
3. **General data to limit regressions.** Avoid a training set with only one narrow format. Mix in some general instructions, multi-turn conversations, code, and safety data to reduce the loss of existing capabilities. InstructGPT mixed 10% pretraining data into the SFT run that produced its PPO starting point because the mix helped the later PPO training. That figure is a useful reference for the proportion. Use an independent regression set to choose the proportion. See [Section 8.5.1](../08_alignment/8.5_practice.md).
4. **Select checkpoints on the validation set and use the test set once.** For training over several epochs, set `eval_strategy="steps"` and keep the checkpoint with the best validation metric. If validation loss has started to rise, do not simply take the weights from the last step. Once you add data in response to errors on a set, that set can serve only as a validation set. Base the release decision on a separate sealed test set and a paired regression set. See [Section 8.5.5](../08_alignment/8.5_practice.md).
5. **Launch in stages.** After offline evaluation, use shadow traffic to check output length, TTFT/TPOT, and parsing failures on the real distribution. Then run a small canary release. Finally, compare acceptance, retry, and human handoff rates in an A/B test. Anonymize errors found in production and add them to the regression set.

### A.7.5 Compare Two Serving Engines with the Same Client

**Goal and environment.** Start vLLM and SGLang in succession on the same idle GPU. Use identical complete local weights, tokenizer, precision, context limit, and request sequence. Bind only to the local loopback address. Start with a standard model that both engines support. Reserve quantization, multimodal inputs, speculative decoding, and adapter serving for separate experiments.

Run the following command in the vLLM serving environment. First, check the logs for weight precision, KV data type, maximum length, and available KV capacity. The arguments follow the [vLLM serve documentation](https://docs.vllm.ai/en/latest/cli/serve/).

```bash
vllm serve "$MODEL_DIR" --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 2048 \
  --gpu-memory-utilization 0.8 --no-enable-prefix-caching
```

After completing the first round and stopping the service, run the second command in the SGLang environment. The arguments follow the [SGLang server configuration documentation](https://docs.sglang.io/docs/advanced_features/server_arguments). The two memory fraction settings govern slightly different allocations. Identical values do not imply identical GPU memory use. Record both peak memory use and KV capacity.

```bash
python -m sglang.launch_server --model-path "$MODEL_DIR" \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --context-length 2048 --mem-fraction-static 0.8 --disable-radix-cache
```

Use a fixed version of the SGLang benchmark client for both rounds, measuring through the same OpenAI-compatible completions protocol. The `--backend vllm` option below selects the client for that protocol. The server under test can be either engine. See the [benchmarking guide](https://docs.sglang.io/docs/developer_guide/server_traffic) for the interface definition. The random token workload is generated locally without downloading a public dataset. The command is written for SGLang v0.5.20. Version 1.0.0 removed the older `sglang.bench_serving` entry point, and version 1.0.1 renamed the module to `sglang.benchmark.server_traffic`. The arguments used here did not change.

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

`random-ids` uses locally generated random integer token IDs. Do not substitute `random`, which may download ShareGPT when local data is missing. See the [official data generation implementation](https://github.com/sgl-project/sglang/blob/v0.5.20/python/sglang/benchmark/datasets/random.py). Decoding tokens to text and tokenizing that text again can change the length. Verify lengths against the server's actual counts.

This workload is a capacity smoke test. Random requests with fixed lengths and enforced output budgets measure performance only. They cannot establish real-world quality or production capacity. For a formal comparison, add locally anonymized request traces that preserve input and output length distributions, arrival times, shared prefixes, and cancellation behavior. Confirm that both engines actually process the same number of tokens. Disable prefix caching for the first ablation, then enable it and replay the same real prefixes. Report cold-cache and warm-cache results separately.

A fixed concurrency cap limits the actual arrival rate. When the client has to wait, the target `request-rate` no longer represents the rate the server accepts. Record the actual send rate, completion rate, failure count, and client CPU and network load. Warm up at each measurement point, repeat the runs, and retain every result and the execution order. Do not select only the fastest run.

### A.7.6 Turn Metrics into Diagnostic Findings

Let $$t_{i,0}$$ be the time request $$i$$ is sent, $$t_{i,1}$$ the arrival time of its first output token, $$t_{i,n_i}$$ the arrival time of its last output token, and $$n_i$$ its output token count. From the client's perspective,

$$
\mathrm{TTFT}_i=t_{i,1}-t_{i,0},\qquad
\mathrm{TPOT}_i=\frac{t_{i,n_i}-t_{i,1}}{n_i-1}\quad(n_i>1).
$$

A single-token response has no TPOT. Report it separately instead of assigning zero. The p95 TTFT is the 95th percentile of the per-request TTFT samples. The p95 TPOT is the 95th percentile of the average time per output token within each request. Neither measures the 95th percentile of individual intertoken intervals. When a streaming chunk contains several tokens, preserve the distinction between chunk and token timing. See [Section 11.13](../11_serving/11.13_best_practices.md).

For a measurement window of duration $$T$$ and a set $$S$$ of successfully completed requests, define output throughput as $$Q_{\mathrm{out}}=\sum_{i\in S}n_i/T$$. Report the failure rate and number of unfinished requests in flight as well. Dropping failed requests can give a misleading impression of high throughput. “p95 throughput” is meaningful only after defining a throughput time series over fixed windows. The p95 latency and overall throughput at a specified arrival rate are usually more useful.

Measure quality with task-specific metrics on a frozen test set. Reevaluate quality after changing performance settings. For GPU memory, record the engine's KV pool capacity, device memory occupied by the process, and peak memory allocated to training tensors. These are distinct metrics. Measure cost in GPU-hours required to complete the same amount of work that meets acceptance criteria. In the cloud, multiply by the actual resource rates. Include retries, failures, and warmup in the budget.

| Observation | Causes to check first | Single-factor comparison |
| --- | --- | --- |
| TTFT is already high at low load | Long inputs, tokenization, cold starts, or slow prefill | Shorten the input while keeping output length fixed |
| p95 TTFT surges as the arrival rate rises | Queuing or preemption due to insufficient KV capacity | Lower the arrival rate and observe queues and preemption |
| TTFT is normal but TPOT is high | Decode bandwidth, contention within the batch, or communication | Fix the input and vary concurrency and output length |
| Peak throughput is high but the error rate rises | Timeouts, overload, or a client bottleneck | Account for failures and cancellations, then recompute throughput for requests that meet requirements |
| GPU memory use falls but quality deteriorates | Quantization error, truncation, or inconsistent templates | Restore precision, length, and template settings one at a time |

A complete experiment should answer four questions. Why choose this method? Which inputs benefit? Which resources bear the additional costs? Which tests could disprove the conclusion? Advance only configurations that meet quality, latency, and budget requirements simultaneously to the next scaling experiment.

### A.7.7 Expert Decision and Troubleshooting Checklists

Engineering experience helps narrow the search space. The following checklists turn the preceding mechanisms into a diagnostic sequence. They offer no universally optimal settings. Verify each recipe in the target environment.

#### Training: Eliminate Ineffective Work Before Reducing Resource Use

| When to use it | What to check first | Common mistakes |
| --- | --- | --- |
| Increase the dataset size or training steps | Inspect high-loss examples. Check for duplicate sources, truncated answers, and the proportion of supervised tokens. Examine regressions by task | Mistaking high loss caused by formatting noise for a lack of knowledge |
| Use gradient accumulation when GPU memory limits microbatch size | Align effective token denominators, update counts, and learning rate schedules. Check incomplete groups at the end | Assuming equal batch sizes guarantee equivalent updates or that more accumulation is always faster |
| Use AMP and activation checkpointing | Find where nonfinite values first appear. Determine whether activations cause the memory peak before choosing what to recompute | Treating a blanket conversion to low precision as AMP or confusing activation recomputation with training state recovery |

When using gradient scaling, keep the scale factor constant throughout an accumulation window. Unscale, clip, and update only after accumulation finishes. See the [PyTorch AMP examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html). Activation checkpointing trades recomputation for memory. Persistent checkpoints serve a different purpose, recovery after interruption. See [Section 7.5](../07_distributed_training/7.5_activation_checkpointing.md) and [Section 7.7](../07_distributed_training/7.7_checkpoint.md), respectively.

#### Post-Training: Choose a Method Based on the Supervision Signal

Start with SFT when correct demonstrations are available but the model cannot follow the task instructions. Evaluate LoRA when GPU memory or the budget for maintaining multiple tasks is limited. LoRA is a parameter update method that can be combined with SFT or DPO. It supplies no separate supervision signal. Consider DPO when reliable preference pairs are available. Consider GRPO when you can construct a reliable online reward and afford sampling. See [Section 8.5](../08_alignment/8.5_practice.md).

First, determine whether failed examples reveal a genuine capability gap. Then check whether the labels and rewards distinguish good answers from bad ones. For DPO, check whether truncation removes the differences behind preferences. For GRPO, examine reward variance, output length, and independently measured accuracy together. See the [DPO](https://huggingface.co/docs/trl/dpo_trainer) and [GRPO](https://huggingface.co/docs/trl/grpo_trainer) APIs. Higher formatting scores, longer answers, or identical scores throughout a group cannot individually establish a capability gain. Designing counterexamples for the reward function exposes distortions more effectively than further learning rate tuning.

#### Inference: Match Optimizations to the Request Distribution

| When to use it | What to check first | Common mistakes |
| --- | --- | --- |
| Enable prefix caching when long prefixes recur frequently | Proportion of reusable tokens, hit rate, and cold/warm TTFT | Expecting it to accelerate decoding of new tokens |
| Evaluate quantization when weight or KV capacity is tight | Memory consumption of each, hardware kernel support, and quality on long inputs | Assuming a lower bit width always runs faster |
| Evaluate TP when one GPU lacks capacity or latency must fall | Communication time, interconnect, and a comparison with multiple replicas on the same number of GPUs | Expecting twice as many GPUs to double throughput |
| Evaluate prefill/decode disaggregation when long prefills hurt streaming tail latency | KV transfers, queues on both sides, and resource allocation | Assuming it will increase throughput |
| Evaluate speculative decoding when decode latency is the main constraint | Acceptance rate and drafting and verification costs. Compare low and high concurrency separately | Reporting only acceptance rate without end-to-end gains |

These considerations correspond to [vLLM prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/), [quantization support](https://docs.vllm.ai/en/latest/features/quantization/), [parallel deployment](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/), [prefill/decode disaggregation](https://docs.vllm.ai/en/latest/features/disagg_prefill/), and [speculative decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/). Follow [Section 11.13](../11_serving/11.13_best_practices.md) to fix serving objectives first, then add optimizations individually. If complexity increases without reducing the cost per request that meets the requirements, keep the simpler configuration.

[Appendix A.9](a9_impl_reference.md) lists the framework source classes, configuration keys, and version-pinned parameters mentioned in the main chapters.
