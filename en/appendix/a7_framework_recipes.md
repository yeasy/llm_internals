## A.7 Engineering Practices for Open-Source Frameworks

This appendix applies the mechanisms in Chapters 7, 8, and 11 to three workflows. First, fine-tune a model on local data and verify the results. Next, scale training based on the bottleneck. Finally, compare serving quality and cost. Section A.7.8 collects source code identifiers, configuration keys, and launch arguments moved here from the main chapters. Base decisions on experimental results for the same task and budget, regardless of the framework.

The [ticket-to-JSON experiment](#ticket-json-lab) completed a full training and evaluation run on Apple Silicon. The CUDA recipes and serving benchmarks require their respective environments. Complete scripts and integration snippets are labeled separately. Record dependency versions and launch commands, and verify results against your own task requirements.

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
{"prompt":[{"role":"user","content":"Explain gradient accumulation in one sentence in Chinese."}],"completion":[{"role":"assistant","content":"Gradient accumulation adds up gradients from several small batches before updating the parameters once."}]}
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
if max_length < 1:
    raise ValueError("MAX_LENGTH must be a positive integer")
if (run_dir / "sft").exists() or (run_dir / "sft-final").exists():
    raise FileExistsError("Use a new experiment directory to avoid overwriting or mixing results")
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
if tok.eos_token is None:
    raise ValueError("This example requires the tokenizer to define eos_token")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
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

The learning rate, rank, and step count in this script are smoke-test settings. They have yet to be optimized for the task. LoRA trains only low-rank updates, but activations and the base model's forward pass still incur costs. See the [PEFT LoRA API](https://huggingface.co/docs/peft/package_reference/lora) for the support and exclusion rules for `all-linear`. For a formal comparison, fix the example order, effective training token count, and evaluation set. Give both methods the same tuning budget and let each use its own optimal learning rate.

**Acceptance checks.** The supervised text printed for the first batch should contain the answer and exclude the question. Spot-check EOS tokens, special tokens, and actual truncation on boundary cases. Loss and gradients must remain finite throughout the ten steps. Validation must run successfully, and LoRA should have fewer trainable parameters than total parameters. Next, check whether the model can overfit a small training subset. If it cannot, inspect the supervision labels, optimizer, and data before increasing the dataset size.

LoRA saves an adapter. Serving engines cannot generally use it as a complete model weights directory. The following standalone snippet reloads the adapter with the original local base model. See the [PEFT model loading API](https://huggingface.co/docs/peft/package_reference/peft_model). Feed the same batch of tokens to the model before saving and after reloading. Compare logits or deterministic decoding results, then evaluate on the held-out set.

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

#### Merge the SFT Adapter <a href="#sft-adapter-merge" id="sft-adapter-merge"></a>

If the next stage requires complete SFT weights, verify the reloaded model and then run the following code. It applies to the unquantized base model used in this section. After merging, check the outputs again with the same prompts. See the [PEFT merge API](https://huggingface.co/docs/peft/package_reference/peft_model#peft.PeftModel.merge_and_unload).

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

If the full model fits on one GPU, use the preceding single-GPU script as a starting point for DDP and let Trainer manage distributed training. With two GPUs, a microbatch size of 1 per GPU, and 4 accumulation steps, the nominal global batch size is 8. Adjust the accumulation steps accordingly when comparing against a single GPU. Otherwise, you may attribute the effects of a larger batch to parallelism.

```bash
torchrun --standalone --nproc_per_node=2 sft_local.py
```

For a custom training loop, the following is an **integration snippet, not a complete script**. The caller must supply a model initialized identically on every rank and a sharded DataLoader. The target architecture must explicitly provide `blocks`. Do not guess the attribute path. Call this code after creating the model and before creating the optimizer. Choose either DDP or FSDP2. Do not combine them. See the [DDP tutorial](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html) and [FSDP2 tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) for the interfaces and initialization order.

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
            fully_shard(block)  # Work from the inside out to form per-layer communication units.
        fully_shard(model)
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

[Megatron-Core](https://docs.nvidia.com/megatron-core/developer-guide/latest/) provides composable Transformer layers, parallel communication, pipeline scheduling, and distributed optimizers. Megatron-LM is a reference training implementation built from these components. Megatron-Core suits models and clusters that require tensor parallelism (TP), pipeline parallelism (PP), context parallelism (CP), or expert parallelism (EP). Migration requires more than enabling an option in the preceding Trainer example. Chapter 7 covers the parallel mechanisms. Here, the focus is on assembling the components into a complete training job.

**Inputs and execution path.** Prepare the model architecture, tokenizer, data splits, precision, and parallel configuration. Pretraining from scratch can start with random initialization. Fine-tuning requires pretrained weights mapped to the target architecture. The classic Megatron-LM pretraining pipeline preprocesses text into `.bin`/`.idx` files. It does not directly accept the preceding SFT JSONL files as training input. See the [quickstart](https://docs.nvidia.com/megatron-core/developer-guide/latest/get-started/quickstart.html). The launcher creates the ranks and initializes communication groups. The model is instantiated according to the TP/PP layout and other parallel settings. The data loader distributes examples across data-parallel (DP) ranks. The pipeline scheduler coordinates forward and backward passes for microbatches, the optimizer applies updates after synchronization, and the checkpoint system saves each rank's state. Get this path working with the official minimal training loop before introducing real data and the full model.

**Topology example.** For a dense model with CP and EP disabled, 16 GPUs can use `TP=4, PP=2, DP=2`. Each replica has two pipeline stages, with tensors split across four GPUs per stage. The two replicas read different examples. This layout is easy to verify, but its optimality depends on the workload. Prefer high-bandwidth interconnect domains for TP. For PP, evaluate stage balance and the number of microbatches. Consider CP when long sequences put pressure on activation memory. Evaluate EP for MoE models. See the [parallelism strategies](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html) and [performance guide](https://docs.nvidia.com/nemo/megatron-bridge/latest/performance-guide.html). After adding GPUs, first confirm that the actual communication groups match the intended layout. Then measure exposed communication time, pipeline bubbles, and effective token throughput.

**Checkpoints and export.** Distributed training checkpoints restore the model, optimizer, and training progress. Full recovery also requires saving and verifying random number generator and data sampling states. See [Section 7.7](../07_distributed_training/7.7_checkpoint.md). Whether training can resume with a different topology also depends on the [optimizer checkpoint format](https://docs.nvidia.com/megatron-core/developer-guide/latest/api-guide/core/dist_checkpointing.html) and [data loader state](https://docs.nvidia.com/nemo/megatron-bridge/latest/training/checkpointing.html). Support for loading shards does not imply that every state can be arbitrarily resharded. Export the model separately in the target format before handing it to vLLM, SGLang, or TensorRT-LLM. For supported architectures, [Megatron Bridge](https://docs.nvidia.com/nemo/megatron-bridge/latest/bridge-tech-details.html) converts configurations, parameter names, QKV layouts, and parallel shards. After export, compare logits or deterministic outputs for identical input tokens and reevaluate on the held-out set. Successful loading alone does not establish that the conversion was correct.

**Acceptance checks and troubleshooting.** Before scaling up, compare a single update on a small batch and test interruption and recovery with the same topology. For abnormal loss, inspect tokens, masks, and the loss denominator first. For long startup delays, check [data index construction and shared caches](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/data-loading.html). For hangs during computation, check the first rank to report an error, communication groups, and collective operation order. For idle GPUs, check pipeline imbalance, insufficient microbatches, and the data supply. Enabling several forms of parallelism at once makes diagnosis harder. Add them individually and retain comparison results.

#### DeepSpeed: Choose ZeRO and Offloading Based on State Memory Use

**Inputs and execution path.** Keep the existing PyTorch model and data processing pipeline. Add a DeepSpeed configuration that specifies the microbatch size, gradient accumulation, precision, optimizer, and `zero_optimization`. In a custom loop, obtain an engine through `deepspeed.initialize`. After the forward pass, use the engine's `backward` and `step` methods to manage gradient synchronization and updates. See the [training entry point](https://www.deepspeed.ai/getting-started/). With the Trainer integration, pass a `deepspeed` configuration and let Trainer drive training. Keep the two paths separate. Use `"auto"` where the integration supports it to align shared fields such as batch size and learning rate. Otherwise, make the explicit values consistent. Verify the effective configuration. See the [Transformers integration guide](https://huggingface.co/docs/transformers/deepspeed).

**Selection example.** If weights can remain resident but training state exceeds the memory budget, evaluate ZeRO-1/2 first. Evaluate ZeRO-3 when the parameters themselves become a bottleneck. The three [ZeRO](https://www.deepspeed.ai/tutorials/zero/) stages progressively shard optimizer state, gradients, and parameters. ZeRO-3 gathers parameters on demand during computation. If the optimizer still consumes too much GPU memory, try CPU offloading through `offload_optimizer`. Parameter offloading through `offload_param` is part of the ZeRO-3 path. See the [integration configuration](https://huggingface.co/docs/transformers/deepspeed). For example, if the model already fits with ZeRO-2, first compare peak GPU memory and step time with and without CPU optimizer offloading. Weigh capacity gains against the costs of CPU memory, computation, and data transfers. See [ZeRO-Offload](https://www.deepspeed.ai/tutorials/zero-offload/). When activations dominate memory use, revisit sequence length, microbatch size, and recomputation. Increasing the ZeRO stage alone will not address the bottleneck.

**Saving and delivery.** The engine's training checkpoint contains sharded state. All processes must participate in the native `save_checkpoint` call. Calling it only on rank 0 leaves that rank waiting for the others. Save conventional model weights separately for inference. To save 16-bit weights under ZeRO-3, gather the shards according to the integration configuration. Alternatively, use the [official weight recovery utility](https://deepspeed.readthedocs.io/en/latest/model-checkpointing.html) to reconstruct a complete `state_dict` from a ZeRO checkpoint, and budget for CPU memory. Include the model configuration and tokenizer, then reload and reevaluate. A file from any single rank is insufficient as a complete model.

**Acceptance checks and troubleshooting.** Compare one update at the same effective batch size. Verify both checkpoint recovery and inference export. Measure GPU memory, host memory, and steady-state step time. For an OOM error during initialization, check whether sharded loading actually took effect. If offloading slows training, inspect the CPU optimizer, host memory, and transfers. If saving hangs, check whether all ranks entered the same save call. Keep the simpler path when a single GPU or DDP already meets the budget. Choose a framework based on the bottleneck and the total cost of delivering a working model.

### A.7.4 DPO, PPO, and GRPO: Check the Learning Signal First

**Selection criteria.** Start with DPO when you have reliable preference pairs but no trustworthy online reward. Experiment with GRPO when answers can be verified automatically and the cost of online sampling is acceptable. Compare both methods against an SFT baseline with the same starting point. Differences in final scores across different datasets or base models cannot establish the effect of the algorithm.

#### Offline Preference Optimization <a href="#dpo-recipe" id="dpo-recipe"></a>

Write one user message and two assistant answers to `preference.jsonl`. `chosen` holds the answer the reviewer prefers, and `rejected` holds the inferior answer.

```json
{"prompt":[{"role":"user","content":"Explain the KV cache in one sentence."}],"chosen":[{"role":"assistant","content":"The KV cache stores the keys and values of processed tokens for reuse in subsequent decoding steps."}],"rejected":[{"role":"assistant","content":"The KV cache eliminates all attention computation."}]}
```

In a new script, reuse the imports, directory settings, model, and LoRA configuration from the single-GPU SFT example. Skip the SFT data checks and training. Point `MODEL_DIR` to the complete local SFT weights that passed evaluation, and set a new `RUN_DIR`. This snippet creates a fresh LoRA adapter on the SFT weights. The frozen starting SFT model serves as the reference policy. See [DPOTrainer](https://huggingface.co/docs/trl/dpo_trainer) for the data format and configuration.

```python
from trl import DPOConfig, DPOTrainer

assert lora is not None, "This snippet requires a new LoRA adapter on the complete SFT weights"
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

After training, `dpo-final` contains the new adapter. Load it onto the same SFT weights for evaluation. If the original SFT run saved only an adapter, first follow the [merge procedure](#sft-adapter-merge) above to save and verify the complete weights.

**Acceptance checks and troubleshooting.** On an independent preference set, evaluate blind win rate, response length distribution, and regressions in general capabilities. Report sample sizes and uncertainty alongside differences in win rates. If preference accuracy rises while actual answers deteriorate, inspect length bias and the quality of `chosen` and `rejected` answers. First, measure how often the differences between the two answers survive truncation. If both answers truncate to identical text, scaling up training cannot repair the supervision signal.

#### Run PPO Locally <a href="#ppo-capital-recipe" id="ppo-capital-recipe"></a>

This example uses a small Transformer to answer questions about capital cities. `prompt` contains the question the model sees. `answer` contains the reference answer for the scoring program. The model generates two tokens per answer. Each token is one Chinese character from the set “巴, 黎, 里, 昂, 马, 赛, 柏, 林.” The model can generate combinations such as “巴林” (Bahrain). It learns whether the answer is correct only when the scoring program evaluates it.

From the root of this book's source repository, run the following commands with a Python installation that includes PyTorch.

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

In one CPU run, the first four answers to the first question were “黎黎, 赛昂, 昂里, 里赛.” The two characters in the first answer had sampling probabilities of 8.08% and 9.34%, respectively. The complete answer scored 0. The model answered the France question correctly once in the first batch. After 30 batches, the probability of generating “巴黎” rose from 0.93% to 99.20%, and the probability of generating “柏林” (Berlin) rose from 0.65% to 99.42%. These measurements are the probabilities of generating both correct characters in sequence on the two training questions.

To run PPO on an existing language model, try [verl's single-GPU PPO example](https://verl.readthedocs.io/en/latest/start/quickstart.html). It starts with Qwen2.5-0.5B-Instruct, lets the model generate answers to math problems, and checks them programmatically. First, use the official script to prepare the training and validation Parquet files. Then run the `python3 -m verl.trainer.main_ppo` recipe in the documentation. For your own task, replace the data and scoring rules and specify the starting weights for the generation and value models. The GPU example was checked against the official documentation. The CPU example above was run locally.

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

The manual calculation uses the population standard deviation. For the four scores 1, 0, 1, 0, it is 0.5, giving advantages of +1, −1, +1, −1. The next example uses [within-group scaling in TRL v1.7.0](https://github.com/huggingface/trl/blob/v1.7.0/trl/trainer/grpo_trainer.py). The denominator is the sample standard deviation plus a small constant. The advantages for the same group are approximately +0.866, −0.866, +0.866, −0.866.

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

#### Convert Support Requests to JSON <a href="#ticket-json-lab" id="ticket-json-lab"></a>

Someone reports, “I can't connect to the office Wi-Fi.” The person handling the request needs to know what kind of problem it is and whether it requires immediate attention. A record of such a request is also called a ticket. This experiment pairs each support request with a correct answer and teaches the model to respond with two JSON fields. `category` identifies the problem as `network`, `account`, or `hardware`. `priority` indicates urgency. Use `high` if the problem affects multiple people or completely stops work with no workaround. Otherwise, use `normal`. See [Chapter 8](../08_alignment/README.md) for guidance on choosing a method.

##### Prepare the Data

Split the tickets before training so you can test the model on unfamiliar wording. From the root of this book's source repository, run the following commands to generate 108 training examples, 6 validation examples, and 18 test examples. Each split uses different descriptions of the problems and their impact. All tickets were written specifically for this small experiment.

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

Run the following commands from the root of this book's source repository. If you already have the MLX LM environment and model directory described above, skip installation and downloading and set `MODEL_DIR` to the existing directory.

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

To delegate training to a cloud platform, submit a Gemini supervised fine-tuning job on Google Cloud. The data preparation script saves another copy of the same training examples as `gemini_train.jsonl` for this job. Gemini's [text training data format](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/tuning/text) uses `contents` and `parts` to represent messages and their contents. The assistant role is `model`. The user instruction below is abbreviated. The actual file retains the complete instruction.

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

Save the following code as `ticket_gemini.py`. The script uses Google's Python SDK to select Gemini 3.5 Flash, which supports supervised fine-tuning. `submit` submits the training job and prints its name. `check` retrieves its status. Once the job succeeds, the platform returns a callable address, the tuned model's inference endpoint. You can then have the original and tuned models answer the same tickets with identical inference settings. See the [Gemini supervised fine-tuning documentation](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/tuning/supervised-tuning/use) for the API.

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

Gemini provides a complete training job. Once you supply the data and configuration, the platform runs the training. Before submitting, check [whether the model and region support fine-tuning](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/tuning/supervised-tuning).

##### Tinker <a href="#tinker-training" id="tinker-training"></a>

If you need to control sampling and loss computation in each iteration, use [Tinker](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/trainingclient/). First, select a starting model supported by the service. Tinker provisions and manages compute resources and exposes separate APIs for sampling, computing gradients, and updating parameters. You can assemble these operations into your own training loop or start with a recipe from the [Tinker Cookbook](https://tinker-docs.thinkingmachines.ai/cookbook/quickstart/). After training, you can [download the LoRA adapter and convert it to a format supported by an inference framework](https://tinker-docs.thinkingmachines.ai/cookbook/deployment/basics/).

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

Use a fixed version of the SGLang benchmark client for both rounds, measuring through the same OpenAI-compatible completions protocol. The `--backend vllm` option below selects the client for that protocol. The server under test can be either engine. See the [benchmarking guide](https://docs.sglang.io/docs/developer_guide/bench_serving) for the interface definition. Generate the random token workload locally without downloading a public dataset.

```bash
export ENGINE=vllm  # Change to sglang for the second round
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

`random-ids` uses locally generated random integer token IDs. Do not substitute `random`, which may download ShareGPT when local data is missing. See the [official data generation implementation](https://github.com/sgl-project/sglang/blob/main/python/sglang/benchmark/datasets/random.py). Decoding tokens to text and tokenizing that text again can change the length. Verify lengths against the server's actual counts.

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

### A.7.8 Implementation Reference for the Main Chapters

The main chapters focus on design decisions and their rationale. Source code class names, configuration keys, launch arguments, defaults, and version-specific details change across releases. This section collects them in subsection order. Entries with a version number apply to that version. Unversioned entries describe the behavior of each framework's main branch at the time of writing. Defaults and field names often change across versions. Check the official documentation after upgrading a framework.

#### Section 2.1.5: Attention Projection Names in Common Implementations

| Implementation | Module names | Weight shapes | Bias |
| --- | --- | --- | --- |
| Hugging Face Llama | `q_proj`, `k_proj`, `v_proj`, `o_proj` (`nn.Linear`) | `q_proj` is `[n_h × d_h, d_model]`. `k_proj` and `v_proj` are `[n_kv × d_h, d_model]` | Controlled by `config.attention_bias`, which is `False` for the Llama family |
| Hugging Face GPT-2 | `c_attn`, `c_proj` (`Conv1D`) | `c_attn` fuses Q/K/V into one `[768, 3 × 768]` matrix. The forward pass splits the result into three parts with `split` | Yes |

Attention weights in two common implementations. `nn.Linear` stores weights in output-by-input order, the transpose of the `[input, output]` layout used for $$XW$$ in the main text. GPT-2's `Conv1D` stores weights as `[input, output]` and fuses the three projections into one matrix. One matrix multiplication computes Q, K, and V. With GQA, the output widths of `k_proj` and `v_proj` depend on `n_kv` rather than `n_h`.

To determine the width of each head, Hugging Face first reads `head_dim` from the configuration. If it is absent, the implementation falls back to `hidden_size // num_attention_heads`. Qwen3-4B sets `hidden_size` to 2560, `num_attention_heads` to 32, and `head_dim` to 128. Since `32 × 128 = 4096` differs from 2560, `o_proj` projects the result back to 2560.

#### Section 2.2.6: Mapping PyTorch `scaled_dot_product_attention` to the Four Steps in the Main Text

The signature is `scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False)`.

| Step in the main text | API counterpart | Key points |
| --- | --- | --- |
| Input Q, K, V | `query` has shape `[..., Hq, L, E]`, `key` has shape `[..., H, S, E]`, and `value` has shape `[..., H, S, Ev]` | A common layout is `[B, n_h, T, d_h]`. `L` is the number of queries and `S` the number of key-value pairs. They need not match. This `S` follows PyTorch's notation and is unrelated to the score matrix $$S$$ in the main text. `E` is $$d_k$$, and `Ev` is $$d_v$$ |
| Scale factor $$1/\sqrt{d_k}$$ | `scale` | Defaults to $$1/\sqrt{E}$$, where $$E$$ is the last dimension of `query`. A custom value supports scaling schemes such as μP |
| Add a mask before softmax | `attn_mask` or `is_causal=True` | In a Boolean mask, `True` means the position participates in attention, the opposite of the `masked_fill` convention. Floating-point masks are added directly to the scores. Neither mask type can be combined with `is_causal` |
| Dropout after softmax | `dropout_p` | Applies to attention weights after softmax and before multiplication by $$V$$ |
| Fewer K/V heads than Q heads | `enable_gqa=True` | See Section 2.3.7 in the main text |

The function selects among several backends, including fused implementations that avoid writing the `[L, S]` score matrix back to GPU memory and a straightforward mathematical implementation. The latter keeps intermediate results in FP32 for half-precision inputs. Hugging Face's eager Llama attention implementation writes softmax as `softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)`. It computes in FP32 and then converts back to the original precision.

#### Section 2.4.3: Mask Conversion in Hugging Face

Hugging Face's masking utilities convert a Boolean mask to a floating-point mask with `0.0` at visible positions and `torch.finfo(dtype).min` at masked positions. They then add it to the scores. Using a very small finite value in place of $$-\infty$$ prevents half-precision `inf` values from turning into `NaN` in subsequent operations.

#### Section 2.4.7: Kernel Interface for Variable-Length Packing

FlashAttention's variable-length interface, `flash_attn_varlen_func`, represents boundaries with `cu_seqlens`, the prefix sums of sequence lengths. The kernel processes each segment separately, so it never computes scores across segments. It needs no explicit `[n, n]` block-diagonal mask and skips masked blocks. Resetting `position_ids` changes only the positional encoding. It cannot enforce visibility boundaries.

#### Section 3.1.5: Inspecting a Real Tokenizer

Four entries in Hugging Face's `tokenizer.json` are worth inspecting:

- `model.vocab` maps tokens to IDs.
- `model.merges` is the ordered merge table that supplies the ranks in Section 3.1.3.
- `pre_tokenizer` contains the pretokenization regular expression from Section 3.1.4.
- `added_tokens` lists special tokens and their IDs.

tiktoken organizes tokenizers by encoding name. Common encodings include `gpt2`, `cl100k_base`, and `o200k_base`, with `n_vocab` values of 50,257, 100,277, and 200,019, respectively. The official tiktoken README reports speeds 3 to 6 times those of comparable open-source tokenizers.

GPT-2's vocabulary file uses `bytes_to_unicode` to map the 256 byte values one-to-one to 256 printable Unicode characters. BPE then operates on the mapped characters. The vocabulary file therefore appears to contain only visible characters, although the underlying units are still bytes. The pretokenization regular expressions are in `tiktoken_ext/openai_public.py` in the tiktoken repository. SentencePiece enables byte fallback through the `byte_fallback` option.

#### Section 3.2.7: Module Names for Embeddings and the LM Head

| Framework / model | Input embedding | Position embedding | Final normalization | Output projection | Relevant configuration fields |
| --- | --- | --- | --- | --- | --- |
| PyTorch | `nn.Embedding(num_embeddings, embedding_dim)`, weights `[V, d]` | — | — | — | `sparse=True` enables sparse row gradients |
| HF Llama | `model.embed_tokens` | None (RoPE) | `model.norm` | `lm_head` | `vocab_size`, `hidden_size`, `tie_word_embeddings` |
| HF GPT-2 | `wte` | `wpe` | `ln_f` | Tied to `wte` | Same as above |

The HF implementation of Gemma 2 multiplies embeddings by `config.hidden_size ** 0.5`. `LlamaModel` in the Llama family applies no scaling.

With tensor parallelism, the embedding table is sharded by row along `V`. Each GPU holds only its own range. Results for IDs outside that range are zeroed before an all-reduce (see Section 7.3). Vocabulary sizes are often padded to a multiple that makes the shards even. For the logits tensor `[B, T, V]`, Llama 3 8B with `B = 4`, `T = 8192`, and BF16 requires `4 × 8192 × 128256 × 2 = 8,405,385,216` bytes of GPU memory, about 7.8 GiB.

#### Sections 3.4.5 and 3.4.7: FFN Fields and Module Names

To inspect a model's FFN, look at `hidden_act` for the activation function. Gemma uses `hidden_activation`. A gating projection in the MLP class, either `gate_proj` or `gate_up_proj` stored jointly with the up projection, indicates a gated FFN. In MoE models, a field such as `first_k_dense_replace` gives the number of initial dense layers. It is 3 for DeepSeek-V3 and 1 for Kimi K2.

HF's `LlamaMLP` defines three projections, `gate_proj`, `up_proj`, and `down_proj`. `config.hidden_act` selects the activation (`"silu"` for the Llama family), `config.intermediate_size` sets the intermediate width, and `config.mlp_bias` controls bias. The forward computation is `down_proj(act_fn(gate_proj(x)) * up_proj(x))`. The gate branch receives the activation. Swapping the names of the two branches is mathematically equivalent. Inference engines often concatenate `gate_proj` and `up_proj` horizontally into one matrix, compute both outputs in a single matrix multiplication, and split the result. This saves one kernel launch and one additional read of `x`. The exact names vary by engine version.

Several activation fields have the following meanings:

| Field | Meaning |
| --- | --- |
| `gelu_new` | The tanh approximation to GELU (GPT-2) |
| `gelu_pytorch_tanh` | The same approximation. Gemma applies it to the gate branch, yielding GeGLU |
| `silu` | Swish₁, the gating activation in SwiGLU |
| `relu2` | Squared ReLU, $$\max(0, z)^2$$ (Nemotron-4) |

Phi-4 stores `W_gate` and `W_up` horizontally concatenated into a `[d, 2d_ff]` matrix. The algorithm is unchanged. Although the gpt-oss configuration specifies `silu`, the implementation makes three additional changes. The gate uses $$z\,\sigma(1.702z)$$ and first caps its input at 7. The other branch clips its input to ±7 and then adds 1.

#### Section 3.5.6: Residual Connections in Layer Implementations

HF's `LlamaDecoderLayer.forward` contains two occurrences each of `residual = hidden_states` and `hidden_states = residual + hidden_states`. The first pair surrounds `input_layernorm` and attention. The second surrounds `post_attention_layernorm` and `mlp`. When reading a new model's layer implementation, find these two pairs of statements first to determine where normalization occurs.

#### Section 3.6.8: Normalization Module Names, $$\epsilon$$, and Parameterization

| Model | Module | Parameters and initialization | $$\epsilon$$ field | Names within a layer |
| --- | --- | --- | --- | --- |
| HF Llama | `LlamaRMSNorm` | One `weight`, initialized to all ones | `rms_norm_eps`, set to `1e-5` for Llama 2/3 | `input_layernorm` (before attention), `post_attention_layernorm` (before the FFN), `model.norm` (final) |
| HF Gemma 2 | `Gemma2RMSNorm` | `weight` initialized to all zeros. The forward pass scales by `(1.0 + weight)` | Similar field | Also includes `pre_feedforward_layernorm` and `post_feedforward_layernorm` |
| HF GPT-2 | `LayerNorm` | `weight`, `bias` | `layer_norm_epsilon` | `ln_1`, `ln_2`, `ln_f` |

`LlamaRMSNorm.forward` first converts the input to `torch.float32`. After computing the mean square and `rsqrt`, it converts the result back to the original dtype. Gemma 2's `(1.0 + weight)` parameterization is mathematically equivalent to a $$\gamma$$ initialized to 1. However, weight decay acts around 0 instead of 1, changing the regularization behavior. Ignoring this distinction when porting weights throws off the scale of the entire model.

#### Section 3.7.4: Modern Layer Settings in `config.json`

Several settings in the third column of Table 3-12 correspond to fields in `config.json`: `hidden_act` (FFN activation), `rms_norm_eps` (RMSNorm), `intermediate_size` (FFN width), `rope_theta` (RoPE), `num_key_value_heads` (GQA), `attention_bias` and `mlp_bias` (biases), and `tie_word_embeddings` (weight tying).

The bias row is easy to remember backward. The original Transformer's multihead attention projections have no bias. Only the FFN, $$\max(0, xW_1+b_1)W_2+b_2$$, has two bias terms. The GPT-2 family added biases to the attention projections. In the HF implementation, these projections use `Conv1D`, which always has a `bias` parameter.

#### Section 3.7.5: GQA Implementation

When computing attention scores, each K/V group is replicated $$n_h / n_{kv}$$ times to pair with its corresponding query heads. The HF implementation performs this step in `repeat_kv`. To determine whether a model uses GQA, check whether `num_key_value_heads` is smaller than `num_attention_heads`.

#### Section 4.2.5: Configuration Keys for Learned Position Tables and OPT's Position Offset

| Model | Position table configuration key | Module name | Notes |
| --- | --- | --- | --- |
| GPT-2 | `n_positions` (equivalently, `max_position_embeddings`) | `transformer.wpe`, alongside the token embedding `transformer.wte` | Adds only the token and position embeddings |
| BERT | `max_position_embeddings` | `embeddings.position_embeddings` | Also has segment embeddings `token_type_embeddings` (`type_vocab_size` is 2). The sum of all three embeddings passes through LayerNorm and Dropout |

When decoding with a KV cache, the position ID of a new token is `arange(1) + past_seen_tokens`. GPT-2 uses this implementation.

OPT's position table has length $$L_{\mathrm{max}} + 2$$. Every position ID receives an offset of 2 at lookup. The expression `cumsum(attention_mask) * attention_mask - 1` computes position IDs while skipping left padding. The extra multiplication by the mask is essential. Without it, positions whose mask is 0 inherit the preceding cumulative sum instead of all mapping to −1. Copying `position_ids` directly from another model introduces a two-position error.

#### Section 4.3.5: Piecewise Scaling in Llama 3.1

Llama 3.1's `rope_scaling` specifies `rope_type = "llama3"`, `factor = 8`, `low_freq_factor = 1`, `high_freq_factor = 4`, and `original_max_position_embeddings = 8192`. Let $$s = 8$$, $$f_{\text{lo}} = 1$$, $$f_{\text{hi}} = 4$$, and $$L_0 = 8192$$. Pairs with wavelength $$\lambda < L_0/f_{\text{hi}} = 2048$$ remain unchanged. For pairs with $$\lambda > L_0/f_{\text{lo}} = 8192$$, divide the frequency by 8. Between the two thresholds, interpolate linearly using the wavelength as follows:

$$w_i = \frac{L_0/\lambda_i - f_{\text{lo}}}{f_{\text{hi}} - f_{\text{lo}}}, \qquad \theta_i' = (1 - w_i)\frac{\theta_i}{s} + w_i \theta_i$$

With $$b = 500{,}000$$ and $$d_h = 128$$, pairs 0 through 28 remain unchanged, pairs 29 through 34 fall in the transition region, and pairs 35 through 63 have their frequencies divided by 8. Consider pair 32 in the transition region. Here, $$\theta = 1.414 \times 10^{-3}$$, $$\lambda = 4{,}443$$, $$w_{32} = (8192/4443 - 1)/(4 - 1) = 0.281$$, and $$\theta' = 0.719 \times \theta/8 + 0.281\,\theta = 5.248 \times 10^{-4}$$. The effective divisor is only 2.69. A comment in Meta's reference implementation says these constants came from a grid search.

#### Section 4.3.6: RoPE Configuration Keys and Implementation Details

| Configuration key | Meaning | Example values |
| --- | --- | --- |
| `rope_theta` | Base $$b$$ | `500000.0` for Llama 3. GPT-NeoX calls it `rotary_emb_base` and sets it to `10000` |
| `rope_scaling` | Scaling scheme and parameters | `rope_type` takes a key from `ROPE_INIT_FUNCTIONS`: `linear`, `dynamic`, `yarn`, `longrope`, `llama3`, or `proportional`. If omitted, `default` uses the original formula without scaling |
| `max_position_embeddings` | Maximum declared supported position | 131072 for Llama 3.1 |
| `partial_rotary_factor` | Rotate only the first fraction of each head's dimensions | GPT-NeoX calls it `rotary_pct`. The 20B model uses 0.25 |

Common RoPE configuration keys from the models' published `config.json` files and Transformers' `modeling_rope_utils.py`.

- **Pairing layout.** Hugging Face's `rotate_half` pairs the first half with the second half (dimensions 0 and 64, 1 and 65, and so on). The cosine and sine tables are concatenated from `[T, d_h/2]` to `[T, d_h]`. Converting Meta's original weights to HF format requires corresponding row permutations of `q_proj` and `k_proj`.
- **FP32 cosine and sine tables.** The Transformers Llama implementation explicitly disables automatic mixed precision while computing these tables, then converts the results back to the activation dtype.
- **Shapes.** `Q[T, d_h] ⊙ cos[T, d_h] → [T, d_h]`. Each cosine and sine table contains `[T, d_h/2]` distinct entries, duplicated to `[T, d_h]` to align with Q.

#### Section 4.4.1: ALiBi Implementation

The bias is a constant tensor independent of content, added to the mask with shape `[n_h, T, T]`. Since adding a constant to a row leaves softmax unchanged, the implementation needs only key positions. BLOOM constructs a tensor of shape `[B × n_h, 1, T]` containing only key positions and broadcasts it across the query dimension. FlashAttention supports this bias natively through `alibi_slopes`, which accepts FP32 slopes of shape `(n_h,)` or `(B, n_h)`.

#### Section 4.4.2: Bucketing T5 Relative Position Biases

| Relative distance | 0 | 1 | 15 | 16 | 17 | 20 | 24 | 32 | 64 | 96 | 128 and above |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bucket ID | 0 | 1 | 15 | 16 | 16 | 17 | 19 | 21 | 26 | 29 | 31 |

T5 relative distance buckets (32 buckets, maximum distance 128, causal direction), calculated using Transformers' `_relative_position_bucket` rules. The first 16 buckets correspond one-to-one to distances 0 through 15. The remaining 16 cover distances 16 through 127, with widths that grow logarithmically. All distances of 128 or more fall into bucket 31. The configuration keys are `relative_attention_num_buckets` and `relative_attention_max_distance`.

#### Section 4.4.3: Configuring Hybrid Position Schemes Across Layers

- **Llama 4.** `no_rope_layers` indicates which layers use RoPE. `no_rope_layer_interval` defaults to 4, omitting RoPE every fourth layer. `attention_chunk_size` defaults to 8192. Layers with RoPE use chunked local attention. SmolLM3 uses the same configuration keys.
- **Cohere Command family** (`cohere2` architecture). The layer type determines whether to call `apply_rotary_pos_emb`. Sliding-window layers apply RoPE, while global layers omit it.
- **Partial rotation.** The configuration key is `partial_rotary_factor`. GPT-NeoX calls it `rotary_pct`.
- **Gemma 3.** Sliding-window and global layers each have their own $$\theta$$. Global layers use 1,000,000, and sliding-window layers use 10,000.

#### Section 5.1.7: Label Shifting and Ignore Markers in Causal Language Models

Hugging Face's causal language model interface accepts a single `labels` tensor with the same length as `input_ids`. The loss function performs the shift. It first pads the right side of `labels` with one −100, then takes `labels[..., 1:]` to align with the logits. For `A B C D`, the logits have 4 rows. Padding produces `A B C D −100`. Removing the first entry gives `B C D −100`, aligned row by row with the 4 logits rows. The fourth row contributes no loss, leaving 3 supervised positions. Cross-entropy defaults to `ignore_index` of −100. Marked positions contribute to neither the numerator nor the denominator.

#### Section 5.2.7: Default Parameters for MLM Mask Allocation

BERT's official `create_pretraining_data.py` defaults to `max_seq_length = 128`, `masked_lm_prob = 0.15`, and `max_predictions_per_seq = 20` ($$128 \times 0.15 = 19.2$$ rounded up). Hugging Face's `DataCollatorForLanguageModeling` expresses the 80/10/10 rule with three parameters: `mlm_probability = 0.15`, `mask_replace_prob = 0.8`, and `random_replace_prob = 0.1`. The remaining 0.1 stays unchanged. It samples masks on the fly for each batch, a form of dynamic masking.

#### Section 5.3.2: T5 Sentinel Tokens

Sentinels are special tokens added to the vocabulary. They correspond to no wordpiece. T5's SentencePiece vocabulary has 32,000 entries. Hugging Face's `T5Tokenizer` appends `extra_ids = 100` sentinels by default, starting with `<extra_id_0>`. The `vocab_size` in `t5-base`'s `config.json` is 32128, obtained by rounding 32,100 up for alignment. During training, `T5ForConditionalGeneration` shifts `labels` to the right to obtain `decoder_input_ids`.

#### Section 6.1.5: Muon in Megatron

NVIDIA Megatron Core provides a **layer-wise distributed optimizer** for Muon. It assigns an entire layer to one data-parallel process, allowing that process to compute the layer's orthogonalization without extra communication. This resolves the conflict between elementwise sharding in ZeRO/FSDP and orthogonalization's need for a complete matrix. The corresponding Megatron-LM command-line arguments are as follows:

| Argument | Meaning |
| --- | --- |
| `--optimizer muon` | Select Muon |
| `--muon-num-ns-steps` | Number of Newton-Schulz iterations, default 5 |
| `--muon-scalar-optimizer` | Optimizer for one-dimensional parameters, default `adam` |

#### Section 6.2.4: Learning Rate Schedule Names in Frameworks

- Hugging Face `transformers.optimization` provides `get_cosine_schedule_with_warmup`, `get_linear_schedule_with_warmup`, `get_inverse_sqrt_schedule`, `get_cosine_with_min_lr_schedule_with_warmup`, and `get_wsd_schedule`. Select the schedule through `lr_scheduler_type`. The WSD enum value is `SchedulerType.WARMUP_STABLE_DECAY`.
- Megatron-LM accepts `constant`, `linear`, `cosine`, `inverse-square-root`, and `WSD` for `--lr-decay-style`. `--min-lr` specifies the final value. `--lr-warmup-iters` or `--lr-warmup-fraction` specifies warmup duration. For WSD, `--lr-wsd-decay-style` (`exponential`, `linear`, `cosine`, or `minus_sqrt`) and `--lr-wsd-decay-iters` control the decay phase separately.

#### Sections 6.3.2 and 6.3.6: Distributed Gradient Clipping and Soft-Cap Configuration

- When tensor parallelism, pipeline parallelism, or FSDP shards parameters, computing the global norm requires reducing the sum of squares across GPUs before taking the square root. FSDP provides its own `clip_grad_norm_` method. Megatron-LM specifies the threshold with `--clip-grad` (default 1.0) and performs cross-group reduction inside the distributed optimizer. `torch.nn.utils.clip_grad_norm_()` returns the total norm before clipping, which can serve directly as a monitoring metric.
- In Hugging Face's Gemma 2 configuration, the soft-cap fields are `attn_logit_softcapping` (default 50.0) and `final_logit_softcapping` (default 30.0). FlashAttention's Python API provides the `softcap` argument for attention-layer soft-capping.

#### Section 6.4.2: Sequence Boundaries in Packed Inputs

FlashAttention's variable-length interface describes packed sequence boundaries using `cu_seqlens`, the cumulative starting offsets of the sequences. This is equivalent to a block-diagonal attention mask. Resetting `position_ids` restarts position numbering at 0 but does not prevent attention across examples.

#### Sections 7.1.4 and 7.1.5: NCCL and DDP

- NCCL's [`NCCL_ALGO` environment variable](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) lists algorithms such as Ring and Tree. By default, NCCL selects an algorithm automatically based on the topology.
- DDP ([documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)) groups parameters into buckets in reverse `model.parameters()` order. `bucket_cap_mb` controls bucket size and defaults to 25 MiB.
- The `no_sync()` context manager accumulates gradients locally during backward passes inside its scope. The first backward pass after leaving the context synchronizes them together.
- `find_unused_parameters=True` traverses the autograd graph at each step to identify parameters that produce no gradient in that step and marks them ready in advance. Models with conditional branches need this option. It costs one additional graph traversal per step.
- `gradient_as_bucket_view=True` makes gradient tensors direct views into the buckets, saving a copy equal in size to the gradients.

#### Section 7.2: DeepSpeed ZeRO and FSDP2 Interfaces

DeepSpeed ([configuration documentation](https://www.deepspeed.ai/docs/config-json/)):

| Configuration option | Corresponding mechanism |
| --- | --- |
| `zero_optimization.stage` | 0 through 3: disabled, shard optimizer state, also shard gradients, then also shard parameters |
| `overlap_comm` | Whether gradient reduction overlaps backward computation |
| `reduce_bucket_size` | Number of elements per reduction. Serves the same purpose as a DDP bucket |
| `reduce_scatter` | Use Reduce-Scatter instead of AllReduce for ZeRO-1 gradient reduction. Enabled by default |
| `stage3_prefetch_bucket_size` | Parameter prefetch buffer size. Smaller values save GPU memory but make computation more likely to wait for communication |
| `stage3_max_live_parameters` | Maximum number of full parameters resident on each GPU at once, the second term in the peak memory formula in Section 7.2.3 |
| `offload_optimizer`, `offload_param` | ZeRO-Offload/Infinity offloading. The latter applies only to stage 3 |

PyTorch FSDP2 (`fully_shard`, [documentation](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)):

- At initialization, `model.parameters()` entries change in place from `torch.Tensor` to `DTensor` sharded along dimension 0. Before the forward and backward passes, a pre-hook performs All-Gather and converts them back to ordinary tensors. A post-hook then releases the unsharded parameters.
- Each call to `fully_shard(module)` forms a communication group whose parameters are retrieved with a single All-Gather. The documentation calls for bottom-up, layer-by-layer application. Wrapping only the outermost module is insufficient.
- `reshard_after_forward` set to `True` implements standard ZeRO-3. With `False`, parameters remain resident after the forward pass, eliminating the backward All-Gather and bringing communication volume back to 2Ψ. The root unit defaults to `False`. An integer reshards parameters into a smaller group after the forward pass, such as 8 GPUs within a node.
- In `MixedPrecisionPolicy`, `param_dtype` sets the precision for All-Gather and computation, while `reduce_dtype` sets the precision for gradient reduction. The sharded parameters retain high precision and double as master weights.
- HSDP uses a two-dimensional device mesh. Dimension 0 represents nodes, and dimension 1 represents GPUs within a node. Parameter placement is `(Replicate(), Shard(0))`, sharding along mesh dimension 1 and replicating along dimension 0. Full sharding on a one-dimensional mesh uses `(Shard(0),)`. The 0 in `Shard(0)` refers to dimension 0 of the parameter tensor itself, independently of the mesh dimension numbering.

#### Section 7.3: Tensor Parallelism Source Code and Interfaces

- Megatron-LM implements f and g from Section 7.3.3 as two `torch.autograd.Function` classes in `megatron/core/tensor_parallel/mappings.py`: `_CopyToModelParallelRegion` (identity forward, `_reduce` backward) and `_ReduceFromModelParallelRegion` (the reverse). The layer definitions in `megatron/core/tensor_parallel/layers.py` include `ColumnParallelLinear`, `RowParallelLinear`, and `VocabParallelEmbedding`. `VocabParallelCrossEntropy` computes cross-entropy over sharded logits. `tensor_model_parallel_size` sets the degree of parallelism, and `sequence_parallel` enables sequence parallelism. `tp_comm_overlap` divides communication into smaller operations and interleaves them with matrix multiplications in the same layer. It requires sequence parallelism.
- Native PyTorch provides `parallelize_module` in `torch.distributed.tensor.parallel`, along with `ColwiseParallel`, `RowwiseParallel`, `SequenceParallel`, and `loss_parallel` for computing cross-entropy over sharded logits ([documentation](https://docs.pytorch.org/docs/stable/distributed.tensor.parallel.html)).

#### Section 7.5: Recomputation Interfaces

- PyTorch's `torch.utils.checkpoint.checkpoint` defaults to `preserve_rng_state=True`, saving and restoring random number generator state at checkpoints. The [documentation](https://docs.pytorch.org/docs/stable/checkpoint.html) recommends the `use_reentrant=False` implementation.
- Megatron-LM's `CudaRNGStatesTracker` gives dropout different seeds across GPUs inside tensor-parallel regions and identical seeds outside them.
- Megatron-LM uses `recompute_granularity` to select the granularity. `selective` recomputes the submodules specified by `recompute_modules` (default `core_attn`). `full` recomputes entire layers. `recompute_method` determines which layers participate. `uniform` divides layers into equal groups and saves one checkpoint per group. `block` recomputes only a specified number of layers per pipeline stage and saves the remaining layers as usual.

#### Section 7.6: AMP Interfaces and Defaults

- `torch.amp.GradScaler` defaults to an `init_scale` of 65,536, `backoff_factor` of 0.5, `growth_factor` of 2.0, and `growth_interval` of 2,000 steps ([documentation](https://docs.pytorch.org/docs/stable/amp.html)).
- When combining gradient accumulation and clipping, finish `scaler.scale(loss).backward()` for all microbatches. Call `scaler.unscale_(optimizer)` once, then monitor and clip the gradient norm. Finish with `scaler.step(optimizer)` and `scaler.update()`.
- On CUDA, `torch.autocast` uses the specified low precision for matrix multiplication, convolution, `linear`, and similar operations. It uses FP32 for `softmax`, `log_softmax`, `layer_norm`, `cross_entropy`, `exp`, `log`, `pow`, `sum`, `norm`, and others. Another group of operations uses the widest input type. Operations outside the rules follow their inputs. The lists vary by device backend. CUDA's list does not directly apply to CPUs. Explicit `dtype` arguments and in-place operations also have exceptions. With native AMP, avoid manually calling `.half()` or `.bfloat16()` on the model.

#### Section 7.7.3: Distributed Checkpointing (DCP)

In `torch.distributed.checkpoint` ([documentation](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)), `save` has each rank save only its local shards, producing at least one file per rank per checkpoint. `async_save` first copies the state to a staging area, which defaults to pinned CPU memory, then writes it from a separate thread. Any state object implementing `state_dict` and `load_state_dict` can be saved alongside the others. Data loader position and random number generator state can use this interface.

#### Section 8.1.2: Three Data Formats and Masking Options in TRL SFTTrainer (v1.7.0)

**Advanced framework reference.** The rest of this subsection covers TRL-specific options. Other frameworks use different names. You can skip this material on a first reading. The [TRL `SFTTrainer` documentation](https://huggingface.co/docs/trl/sft_trainer) distinguishes the following cases, corresponding to the [v1.7.0 implementation](https://github.com/huggingface/trl/blob/v1.7.0/trl/trainer/sft_trainer.py). The defaults below apply to text data without precomputed `labels`.

- **Language modeling format.** A single `text` field or a complete `messages` list. By default, loss covers all valid targets in the sequence. The presence of `user` and `assistant` roles does not automatically restrict training to answers.
- **Prompt-completion format.** Separate `prompt` and `completion` fields. With the default `completion_only_loss=None`, training covers only the completion. Set `completion_only_loss=False` to disable this prompt mask.
- **Assistant-only training.** Conversational data requires explicitly setting `assistant_only_loss=True`. The template must mark assistant generation spans with `{% generation %}` and `{% endgeneration %}`. TRL can automatically substitute a training template with these markers for some supported model families. Verify other templates yourself. If completion masking is also enabled, training covers only the intersection of the two masks.

**This choice determines which turns receive supervision in a multiturn conversation.** The recipe in Section 8.1.2 uses complete `messages` with an assistant mask. It can train on several assistant turns, producing multiple noncontiguous loss spans. If the history goes into `prompt` and the final answer into `completion`, completion-only training supervises only the final turn. Before training, inspect an actual batch and compare `input_ids` with `labels` token by token. Check whether user and system positions are −100, whether the intended assistant turns remain, and whether answer-ending tokens still receive supervision.

#### Section 8.3.5: TRL DPOTrainer Configuration Options

TRL's `DPOTrainer` exposes $$\beta$$, the loss variant, and precomputation of reference log probabilities as configuration options. Parameter names change across versions, but the underlying choices remain the same: **one $$\beta$$, one loss function shape, and whether to persist the reference log probabilities.**

#### Section 9.1.2: The Two Processor Groups in vLLM's Sampler and Where It Computes logprobs

> [!NOTE]
> **Advanced vLLM implementation details.** The vLLM sampler divides processors into two groups based on whether they can change the argmax. It first applies processors that can affect greedy decoding, then routes each request to either the greedy or random sampling path. By default, it computes `logprobs` after the grammar mask but before the remaining operations in ① and before ②③④. Unconstrained requests receive the model's original distribution. Constrained requests receive the distribution with invalid tokens masked out. Neither is the distribution actually used for sampling.

#### Section 9.1.3: Llama 3's Two Stop Token IDs and HF's unfinished_sequences

**A model can have multiple stop tokens.** Llama 3's [official tokenizer](https://github.com/meta-llama/llama3/blob/main/llama/tokenizer.py) defines `stop_tokens = {<|end_of_text|>, <|eot_id|>}`. Special tokens follow the 128,000 base tokens. The former is the second special token, ID 128001. The latter is the tenth, ID 128009. `<|end_of_text|>` marks the end of the entire text, while `<|eot_id|>` marks the end of a conversation turn. The chat template appends the latter to each message. A chat model selects `<|eot_id|>` when it finishes a turn. If the stop set contains only `<|end_of_text|>`, the loop continues, and the model keeps generating until it reaches the length limit. Most cases of a model that “won't stop” arise from this kind of configuration error.

**Sequences that finish early in a batch.** In static batching, sequences that finish early must continue occupying their slots. Hugging Face's `generate()` tracks them with an `unfinished_sequences` vector. Finished rows receive `pad_token_id` in every subsequent iteration, and the entire batch waits for the longest sequence. Continuous batching removes completed sequences immediately and fills their slots with new requests (see [Section 11.2](../11_serving/11.2_continuous_batching.md)).

#### Section 9.1.4: Hugging Face's padding_side and Right-Padding Warning

Set `padding_side="left"` on the Hugging Face tokenizer. `generate()` warns when it detects right-padded inputs for a decoder-only model. When single-example inference works but batched inference produces nonsense, the padding direction is usually at fault. The model and weights are generally fine.

#### Section 9.1.5: The Two Offsets in vLLM's detokenize_incrementally

**Procedure.** Incremental detokenization decodes a window of tokens rather than individual tokens. vLLM's [`detokenize_incrementally`](https://github.com/vllm-project/vllm/blob/main/vllm/tokenizers/detokenizer_utils.py) maintains two offsets, `prefix_offset` and `read_offset`:

1. Decode the tokens from `prefix_offset` to `read_offset` into the prefix text.
2. Decode the tokens from `prefix_offset` to the end into the new text.
3. If the new text ends in U+FFFD, the final byte sequence is incomplete. Emit nothing in this iteration and leave both offsets unchanged.
4. Otherwise, emit the portion of the new text beyond the prefix text and advance both offsets.

The window includes a few previously emitted tokens so that spacing and merge rules apply in the correct context.

#### Section 9.2.2: Cache Reordering and early_stopping in Hugging Face Beam Search

**Reorder the KV cache with the sequences.** If the first sequence in the new iteration comes from the second sequence in the previous iteration, it must read the old second sequence's cache. A straightforward implementation gathers each layer's K and V again according to `beam_idx` at every iteration. In Hugging Face, the corresponding operation is `_reorder_cache` or the cache object's `reorder_cache(beam_idx)`. If two new sequences share the same parent, the implementation must also duplicate the parent's cache. A paged KV cache handles this by updating pointers in the block table and copying a shared block only when writing to it (see copy-on-write in [Section 11.4](../11_serving/11.4_kv_memory_management.md)).

**When to stop.** Collecting W completed sequences does not always justify stopping. Sequences still being extended may overtake them after normalization. Hugging Face controls this behavior through `early_stopping`. With `True`, search stops once it has `num_beams` completed sequences. With `False`, a heuristic estimates whether further search could improve the result. With `"never"`, search stops only when improvement is provably impossible. At the end, it returns the top `num_return_sequences` sequences by normalized score.

#### Section 9.2.3: The Direction of Hugging Face's length_penalty

**The parameter name is easy to misinterpret.** Hugging Face's `length_penalty` is the exponent in the length normalization formula that divides the score by $$|y|^{\alpha}$$ ([Section 9.2.3](../09_decoding/9.2_greedy_beam.md)). The score is divided by `length ** length_penalty`, with a default exponent of 1.0. Since scores are negative, positive values favor longer sequences and negative values favor shorter ones. Increasing this “penalty” produces longer outputs.

#### Section 9.3.1: How vLLM and HF Handle Temperatures Approaching Zero

**Two limits.** As $$\tau \to 0$$, the exponential of the largest term dominates all others. The distribution concentrates on the argmax, equivalent to greedy decoding. Implementations avoid dividing by zero. vLLM sends requests with temperatures below `1e-5` directly to the greedy branch. Hugging Face requires a strictly positive temperature and selects greedy decoding through `do_sample=False`. As $$\tau \to \infty$$, all terms approach equality and the distribution approaches uniformity. With Llama 3's vocabulary, each token has a probability of about `1 ÷ 128,256 ≈ 7.8 × 10⁻⁶`.

#### Section 9.3.3: Top-p Sorting Cost and vLLM's Native PyTorch Path

**Cost.** Finding the nucleus requires sorting by probability. Llama 3's logits have 128,256 columns, comprising 128,000 base tokens and 256 reserved special tokens (see Section 9.1.3). Comparison sorting this many entries takes roughly `n log₂ n ≈ 2.2 × 10⁶` comparisons per row per iteration, making it the most expensive step in sampling. The docstring for vLLM's native PyTorch path, `apply_top_k_top_p_pytorch`, explicitly warns that sorting can be slow for large batches. Section 9.3.8 presents an alternative that avoids sorting.

#### Section 9.3.6: Which Tokens HF and vLLM Count for Penalties

**The counting scopes differ.** Hugging Face's repetition penalty counts prompt tokens as previously seen by default. Pass `prompt_ignore_length` to exclude them. vLLM's repetition penalty also counts both prompt and output tokens, while its frequency and presence penalties count only output tokens. Check the scope before transferring parameter settings.

#### Section 9.3.8: Four Engine Implementation Details (multinomial, FP32/FP64, FlashInfer, and Vocabulary Parallelism)

**Advanced implementation details.** The following four points concern engine internals. You can skip them on a first reading.

- PyTorch itself uses the exponential race from [Section 9.3.8](../09_decoding/9.3_sampling.md), which samples $$q_i \sim \text{Exp}(1)$$ for each token and takes the argmax of $$p_i/q_i$$. When drawing only 1 sample or sampling without replacement, `torch.multinomial` takes this fast path: `q = empty_like(p).exponential_(1)`, division, and argmax. A source comment traces the method to Gumbel-Softmax. vLLM implements it separately because, according to its docstring, `torch.multinomial` introduces CPU-GPU synchronization. A separate implementation also makes it easier to assign independent random number generators to individual requests.
- Softmax always runs in FP32. The smallest positive value representable in FP16 is about `6 × 10⁻⁸`. Smaller probabilities become 0. BF16 has only 7 fraction bits, giving a relative precision of about 0.8%. Half precision can distort entire stretches of the long tail across 128,000 entries. vLLM converts logits to FP32 at the start of the processing chain. The `use_fp64_gumbel` option also allows FP64 noise.
- When Top-k or Top-p is specified, the default path differs from the exponential race implementation in Section 9.3.8. On CUDA, if FlashInfer is available, `TopKTopPSampler` uses `forward_cuda`. FlashInfer's rejection sampling kernel performs truncation and sampling in one step, avoiding the full vocabulary sort in Section 9.3.3. Rejection sampling draws a candidate, discards it if it fails the condition, and repeats until a candidate qualifies. A source comment notes that this path is only statistically equivalent to `random_sample`. Identical seeds do not guarantee identical outputs across the two paths. The exponential race handles requests without Top-k or Top-p and the `forward_native` fallback. Requests with a `seed` also use this path because FlashInfer does not support per-request random number generators. Enabling `use_fp64_gumbel` selects it as well.
- When tensor parallelism shards the vocabulary, unrestricted full-vocabulary sampling can use a local maximum on each GPU followed by one global max reduction that preserves the index. Top-p, banned-token lists, or constraint masks require a global candidate set or probability mass. Actual communication savings depend on the framework implementation.

#### Section 9.3.9: Per-Request Seeds in vLLM

**Seeds.** Sampling randomness comes from the noise $$q$$ in the exponential race ([Section 9.3.8](../09_decoding/9.3_sampling.md)). vLLM's `seed` parameter creates a separate random number generator for the request and overwrites only its row of $$q$$. A TODO in the source notes that this path processes requests individually and is slower. A given seed yields reproducible results only within the same engine and code path. Changing either removes that guarantee.

#### Section 9.4.7: vLLM structured_outputs Fields and Backends

> [!NOTE]
> **Advanced vLLM fields and backends.** vLLM stores constraints in `SamplingParams.structured_outputs`, whose type is `StructuredOutputsParams`. Each field specifies a type of constraint: `json`, `regex`, `choice`, `grammar`, `json_object`, or `structural_tag`. `StructuredOutputsConfig.backend` selects the backend from `auto`, `xgrammar`, `guidance`, `outlines`, and `lm-format-enforcer`. The default is `auto`. Earlier versions called this feature guided decoding and used parameter names such as `guided_json` and `guided_regex`. Version v0.12.0 removed those fields. Both naming schemes refer to the same feature in older documentation and code.

#### Section 9.6.3: Sampler Settings in the DiffusionGemma Model Card

**Sampler.** The model card turns the instruction to “keep the most confident predictions” in Section 9.6.1 into concrete criteria. The maximum number of denoising steps is 48. The temperature applied to the logits falls linearly from 0.8 to 0.4. Each step selects a set of positions with the lowest entropy and remasks every unselected position. Sampling stops early when the average entropy across the canvas falls below the threshold and the highest-probability token at every position remains unchanged for two consecutive steps.

Both criteria address the conditional independence approximation in Section 9.6.1. The number of positions selected per step varies. The sampler selects positions in ascending order of entropy while keeping an upper bound on the mutual information among the selected positions below 0.1. Mutual information measures precisely the dependencies between positions that independent sampling ignores. A position's mutual information with other positions cannot exceed its own entropy, so the sampler selects low-entropy positions first. Early stopping requires both conditions. Average entropy below 0.005 indicates that the distributions at individual positions have concentrated. Unchanged highest-probability tokens for two consecutive steps indicate that the canvas is no longer being rewritten. If only the first condition holds, a position may have just changed, leaving the conditioning information for other positions in flux.

#### Sections 10.2.4 and 10.2.7: GQA and MLA Configuration Keys

- In Hugging Face model configurations, `num_attention_heads` and `num_key_value_heads` specify the numbers of Q and KV heads, respectively. During computation, each group's K and V are replicated or broadcast along the head dimension to the query heads in that group.
- DeepSeek-V3's MLA configuration specifies `hidden_size = 7168`, `num_attention_heads = 128`, `kv_lora_rank = 512` (the width of the cached latent vector), `qk_nope_head_dim = 128`, `qk_rope_head_dim = 64` (the width of the separate RoPE path), and `v_head_dim = 128`. The query side also has a low-dimensional latent vector $$c^{Q}_t$$ with `q_lora_rank = 1536`, where $$q^{R}_t = \operatorname{RoPE}(c^{Q}_t W^{QR})$$.
- Source comments in vLLM's MLA backend call the two computation modes compute friendly (used for prefill, expanding K and V to their full shapes) and data-movement friendly (used for decode, reading the 576-dimensional cache directly after absorbing the projections).

#### Sections 10.2.6 and 10.3.7: Tensor Shapes for Paged KV Caches

- **Physical block pool.** Each layer has one large tensor for K and another for V, each shaped `[num_blocks, block_size, n_kv, d_h]`. Blocks are allocated on demand and need not be physically contiguous.
- **Block table.** Each request has an integer array of shape `[max_num_blocks_per_seq]`. Entry k gives the physical block number corresponding to logical block k. The K/V pair at position i occupies slot `i % block_size` in physical block `block_table[i // block_size]`.
- The `flash_attn` package's `flash_attn_with_kvcache` accepts a `block_table` of shape `[batch_size, max_num_blocks_per_seq]`. In this case, `k_cache` has shape `[num_blocks, page_block_size, nheads_k, headdim]`. The same call writes the new tokens' K and V into the corresponding slots.

#### Sections 10.3.3–10.3.6: Hardware Mapping in FlashAttention 2 Through 4

GPU thread and memory hierarchies, based on the FlashAttention-3 paper's description of the H100:

| Level | Unit of parallelism | Corresponding storage | Capacity and bandwidth (H100) |
| --- | --- | --- | --- |
| Chip | grid | GMEM, or HBM | 80 GiB, 3.35 TB/s |
| GPC | threadblock cluster | L2 cache | 50 MiB, 12 TB/s |
| SM | threadblock, or CTA | SMEM, on-chip shared memory | 228 KiB per SM, 31 TB/s across the GPU |
| Thread | thread | RMEM, registers | Up to 256 registers per thread |

GPU thread and memory hierarchies. A warp consists of 32 threads. Four adjacent warps form a warpgroup. Threads within the same CTA can address SMEM directly.

- **FA3 (Hopper).** The Tensor Memory Accelerator (TMA) transfers data asynchronously between GMEM and SMEM. Warpgroup-level `WGMMA` instructions invoke Tensor Cores asynchronously and can read inputs directly from shared memory. Warp specialization divides the warps in a CTA into producers, which use TMA only to load the next K and V tiles into a circular buffer in SMEM, and consumers, which perform only matrix multiplications. It uses `setmaxnreg` to allocate more registers to the warpgroups performing matrix multiplications. The FP8 path uses blockwise quantization, with independent scales for each small Q, K, and V tile, and incoherent processing, which multiplies the inputs by the product of a random ±1 diagonal matrix and a Hadamard matrix before quantization.
- **FA4 (Blackwell).** Each SM adds 256 KB of Tensor Memory (TMEM) for intermediate Tensor Core results. Matrix multiplication tiles increase from 64 × 128 to 128 × 128. Tensor Core operations are fully asynchronous and can write directly to TMEM. Backpropagation uses 2-CTA MMA mode to reduce shared memory traffic and atomic additions. The hardware instruction for exponentiation is `MUFU.EX2`. Software emulation computes $$2^{\lfloor x \rfloor}$$ by having the integer ALU rewrite the exponent bits and approximates the fractional part with a polynomial using FMA. Only 10–25% of the elements in each row use this method. The proportion is tuned empirically based on the throughput ratio of matrix multiplication to exponentiation. When the FA3 design runs on Blackwell, shared memory traffic and exponentiation take 25–60% longer than matrix multiplication.
- **Instructions and architecture identifiers.** `cp.async` requires sm_80 or later. `tcgen05.mma` targets sm_100a and sm_110a (PTX ISA 9.0 renamed sm_101a to sm_110a).

#### Section 10.3.8: Framework Entry Points for Attention Kernels

- PyTorch's `torch.nn.functional.scaled_dot_product_attention` automatically selects among FlashAttention-2, Memory-Efficient Attention, and the C++ mathematical implementation. The `torch.nn.attention.sdpa_kernel` context manager restricts backend selection. When inputs do not meet a fused backend's requirements, PyTorch issues a warning and falls back to the mathematical implementation.
- Hugging Face Transformers selects the implementation through the `attn_implementation` argument to `from_pretrained`, such as `"sdpa"` or `"flash_attention_2"`.
- The `flash_attn` package provides `flash_attn_func`, `flash_attn_varlen_func`, and `flash_attn_with_kvcache`. The variable-length interface concatenates a batch of sequences into `[total_tokens, n_h, d_h]` and accepts cumulative length arrays `cu_seqlens_q` and `cu_seqlens_k`, each shaped `[batch_size + 1]`. Three sequences of lengths 3, 5, and 2 correspond to `[0, 3, 8, 10]`.

#### Section 10.4.7: Quantized Weight Storage and Framework Entry Points

- Four-bit weights are packed two per byte or, as in AutoGPTQ's `qweight`, eight per 32-bit integer. Scales and zero points are stored separately in small tensors. For Llama 3 8B's `down_proj[14336 → 4096]` with `g = 128`, each output channel's 14,336 input weights form 112 groups. The scale tensor has shape `[4096, 112]` and occupies 0.92 MB in FP16. The packed weights occupy 29.4 MB, compared with 117.4 MB in the original BF16 format.
- Hugging Face Transformers loads or creates quantized models through the `quantization_config` argument to `from_pretrained`, such as `GPTQConfig(bits=4, ...)`.
- vLLM uses `--quantization` to specify the weight quantization method and `--kv-cache-dtype` to specify the KV cache storage type. `auto` follows the model's data type, and `fp8` is equivalent to `fp8_e4m3`.
- The GPTQ implementation updates 128 columns at a time and uses Cholesky decomposition for numerical stability.

#### Section 10.6.3: Framework Entry Points for Speculative Decoding

vLLM, TensorRT-LLM, and SGLang all support speculative decoding. In vLLM, pass a JSON object through `--speculative-config`. `method` selects the draft source. Common values listed in the documentation include `draft_model`, `ngram`, `suffix`, `mtp`, `eagle3`, and `dflash`. `model` specifies the draft model, and `num_speculative_tokens` corresponds to $$\gamma$$. The `ngram` method also uses `prompt_lookup_min` and `prompt_lookup_max` to control the matching window.

#### Section 11.1.3: TensorRT-LLM Deployment Reference

The PyTorch backend in current TensorRT-LLM releases loads checkpoints directly without precompiling an engine. The TensorRT engine backend has been [removed](https://nvidia.github.io/TensorRT-LLM/latest/legacy/tensorrt-backend-removal.html). The [historical build workflow](https://nvidia.github.io/TensorRT-LLM/latest/legacy/architecture/workflow.html) in older materials, “original weights → TensorRT-LLM checkpoint → build engine → run,” applies only to older versions. An engine is an inference execution artifact and cannot serve as a checkpoint for resuming training. When maintaining a legacy service, use examples and runtime libraries from the same version. Avoid combining old conversion scripts with new entry points.

- **Inputs.** Supply complete weights, model configuration, and a tokenizer for a supported model. Quantized models also require a matching quantization configuration and scales. In the [quickstart](https://nvidia.github.io/TensorRT-LLM/latest/quick-start-guide.html), `LLM` can load a local Hugging Face model directory or a supported quantized checkpoint. The online serving entry point is `trtllm-serve`. The training framework should first export inference weights (A.7.3).
- **Startup and request path.** At startup, load the weights, determine precision and the parallel layout, and configure KV capacity, maximum batch size, and token budgets. See the [serving entry point](https://nvidia.github.io/TensorRT-LLM/latest/commands/trtllm-serve/trtllm-serve.html) for the arguments. At runtime, each rank has a `PyExecutor` worker process. `Scheduler` selects work for the current iteration, `KVCacheManager` prepares cache blocks, `ModelEngine` performs the forward pass, and `Sampler` selects tokens from the logits ([architecture overview](https://nvidia.github.io/TensorRT-LLM/latest/developer-guide/overview.html)). This loop has the same structure as Figure 11-1 in Section 11.1.
- **Optimization and acceptance checks.** First, use a supported high-precision configuration to verify tokenization, the chat template, stopping conditions, and held-out quality. Then add quantization, multiple GPUs, or prefix reuse individually. Quantized weight formats, scaling methods, and available kernels must match ([quantization documentation](https://nvidia.github.io/TensorRT-LLM/latest/features/quantization.html)). Consult the [feature combination matrix](https://nvidia.github.io/TensorRT-LLM/latest/features/feature-combination-matrix.html) to determine which optimizations can run together. If the weights fit on one GPU, measure a single-GPU baseline first, then compare two-GPU TP with two single-GPU replicas.
- **Troubleshooting.** For loading failures, check the architecture, weight format, and software and hardware support first. For an OOM error at startup, inspect the budgets for weights, workspaces, and CUDA Graphs. If capacity problems appear only with long requests or high concurrency, inspect KV blocks, admission, and preemption. For abnormal outputs, first align input tokens, templates, and sampling parameters, then check quantization error. For performance acceptance, replay the same workload as described in Section 11.13 and report quality, error rate, and TTFT/TPOT.

#### Section 11.1.3: Engine Implementation Details

- vLLM compiles PyTorch models with `torch.compile` by default and uses both piecewise and full CUDA/HIP Graphs. `--enforce-eager` switches back to eager execution (11.10.5).
- The llama.cpp server enables `cache_prompt` by default. It compares each new request with the previous prompt in the slot and recomputes only the differing suffix.
- The DeepSpeed-FastGen [paper](https://arxiv.org/abs/2401.08671) reports up to 2.3× effective throughput, half the average latency, and token-level tail latency as low as 1/3.7 of the baseline. The baseline was an early version of vLLM without chunked prefill.

#### Section 11.3.8: vLLM Scheduler Mechanisms, States, and Metric Names

The names come from `vllm/config/scheduler.py`, `vllm/v1/core/sched/scheduler.py`, and `vllm/v1/metrics/loggers.py` in v0.29.0 and may change across versions. See Section 11.10 for launch arguments controlling the token budget, concurrency cap, chunking, per-request chunk limit, and dequeue policy.

| Mechanism in Section 11.3 | Name in vLLM | Description |
| --- | --- | --- |
| Watermark | `watermark` | Fraction of KV blocks kept free during admission |
| Admit a request only if the entire prompt fits | `scheduler_reserve_full_isl` | Prevents overadmission with chunked prefill |
| In-flight limits | `max_num_queued_reqs`, `max_num_queued_tokens` | The former caps the total number of waiting and running requests. The latter caps the total number of prompt tokens in prefill. New requests exceeding either limit receive HTTP 503 |
| State machine | `RequestStatus.WAITING`, `RUNNING`, `PREEMPTED`, `FINISHED_*` | Preemption resets `num_computed_tokens` to 0 and returns the request to the waiting queue, at the front under FCFS |
| Scheduling accounting | `num_computed_tokens`, `num_tokens_with_spec` | A source comment explains that the scheduler has no separate prefill and decode phases. The former counter simply catches up with the latter |
| Observability | `vllm:num_preemptions`, `vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc` | Correspond to the preemption count in Section 11.3.5 and the queuing region and capacity limit in Section 11.3.6 |

Reference for vLLM scheduler mechanisms, states, and metric names.

#### Sections 11.4.1 and 11.4.3: KV Pool Parameters and Tensor Layout

- In vLLM, `gpu_memory_utilization` is the fraction `u` of GPU memory the engine may use. At startup, vLLM measures peak activation memory by running a forward pass with dummy inputs at maximum batch size, then allocates the remaining GPU memory to the KV pool.
- Before each forward pass, the engine computes a slot for every token in that step and passes the slots to the kernel as a one-dimensional array, called `slot_mapping` in vLLM.
- Tensor dimension order varies by backend. In vLLM's FlashAttention backend, each layer's cache tensor has shape `[num_blocks, n_kv, block_size, 2 × d_h]`, with K and V side by side along the last dimension. For Llama 3 8B with a 53.94 GB pool, the shape is `[25720, 8, 16, 256]`. Each layer occupies 1.69 GB, for 53.94 GB across 32 layers.

#### Sections 11.5.2, 11.5.6, and 11.5.7: Prefix Cache Implementation Details

- vLLM's [automatic prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching/) uses SHA-256 by default. The documentation warns that switching to a faster noncryptographic hash increases collision risk. The maximum cacheable prefix length is `T − 1`, rounded down to a block boundary. A request can carry `cache_salt`, which enters the key for block 0. Requests for prompt log probabilities skip cache lookup. Adapter names and multimodal content hashes enter the block's additional keys. The cascade attention kernel designed specifically for shared prefixes is disabled by default.
- SGLang's prefix tree uses namespace keys to isolate branches for different adapters. The `--schedule-policy` option defaults to `fcfs`. `lpm` prioritizes the longest matching prefix (11.11.4).
- The SGLang gateway's `cache_aware` policy has four steps. It maintains an approximate prefix tree of raw characters for each instance, updating it only from requests the gateway itself has forwarded. For a new request, it computes the match ratio against each tree. If the ratio exceeds the threshold, it routes the request to that instance. Otherwise, it selects the instance with the smallest tree. It switches to shortest-queue routing when the difference between the maximum and minimum pending request counts exceeds an absolute threshold and the maximum exceeds a specified multiple of the minimum. In the background, it evicts leaves from the approximate trees using LRU. Default thresholds vary by version.
- vLLM Router, released in December 2025, provides a `consistent_hash` policy that applies consistent hashing to routing keys such as session or user IDs. It also supports Power of Two, round-robin, and random routing ([release announcement](https://vllm.ai/blog/vllm-router-release)).

#### Section 11.6: Multi-LoRA Implementation and Configuration in vLLM

The names below come from vLLM v0.29.0.

- Segment indices. [`LoRAKernelMeta`](https://github.com/vllm-project/vllm/blob/v0.29.0/vllm/lora/ops/triton_ops/lora_kernel_metadata.py) stores the indices shown at the bottom of Figure 11-13 in Section 11.6. `token_lora_mapping` gives the adapter ID for each token. `num_tokens_per_lora` gives the token count in each segment. `lora_token_start_loc` is its prefix sum with a leading 0, marking segment boundaries. vLLM leaves tokens in place and records the sorted row indices in `token_indices_sorted_by_lora_ids`. The kernel uses these indices to gather rows indirectly. The down- and up-projection kernels are in `lora_shrink_op.py` and `lora_expand_op.py` in the same directory. `vllm/lora/punica_wrapper/` wraps them for use by the linear layers.
- Static slots. [`create_lora_weights`](https://github.com/vllm-project/vllm/blob/v0.29.0/vllm/lora/layers/base_linear.py) allocates two sets of zero-filled tensors per layer, with one pair per slice for packed layers (`qkv_proj`, `gate_up_proj`). `lora_a_stacked` has shape `[max_loras, 1, max_lora_rank, d_in]`, and `lora_b_stacked` has shape `[max_loras, 1, d_out, max_lora_rank]`. `set_lora` copies the adapter's `A` and `B` into the upper-left corner of a slot. vLLM stores weights in output-by-input order, reversing the row and column convention in this book. The down-projection kernel reads the rank from the stacked tensor's shape, so every adapter uses `max_lora_rank` in computation.
- Scheduling constraint. When admitting waiting requests, the [scheduler](https://github.com/vllm-project/vllm/blob/v0.29.0/vllm/v1/core/sched/scheduler.py) skips a request if the batch already contains `max_loras` distinct adapters and the new request needs another one.
- S-LoRA's two kernels. Prefill uses MBGMM (Multi-size Batched Gather Matrix-Matrix Multiplication), and decode uses MBGMV (matrix-vector multiplication). Multi-size means that ranks can differ within a batch. Gather means that the kernel retrieves data page by page using the page table.

| Mechanism | Determining factor | vLLM v0.29.0 configuration option |
| --- | --- | --- |
| Maximum number of distinct adapters in one batch | Number of GPU memory slots | `max_loras`, default 1 |
| Rank reserved per slot | Padding overhead (11.6.6) | `max_lora_rank`, default 16. The [documentation](https://github.com/vllm-project/vllm/blob/v0.29.0/docs/features/lora.md) recommends setting it to the largest rank actually used |
| Number of adapters retained in host memory | Hit rate when swapping adapters in | `max_cpu_loras`, defaults to `max_loras` and cannot be smaller |
| Linear layers that receive the update branch | Kernel launch count and GPU memory for slots | `target_modules` (command-line option `--lora-target-modules`, for example, to keep only `o_proj` and `qkv_proj`) |
| Adapter sharding under tensor parallelism | Communication volume on the update branch | `fully_sharded_loras`, disabled by default. With it disabled, only half the computation on the update branch is sharded |

Mapping between vLLM's [`LoRAConfig`](https://github.com/vllm-project/vllm/blob/v0.29.0/vllm/config/lora.py) options and the mechanisms in Section 11.6. The master switch for multi-LoRA is `--enable-lora`.

#### Section 11.7: Constrained Decoding Library Interfaces and Engine Integration

- XGrammar's Python API uses `GrammarCompiler` for compilation and built-in caching (`compile_json_schema`, `compile_regex`, `compile_grammar`). Each request has a `GrammarMatcher`. `fill_next_token_bitmask` fills the bitmask (11.7.1), `accept_token` advances the state after sampling, `find_jump_forward_string` implements jump-forward decoding (11.7.5), and `rollback` supports backtracking during speculative decoding (11.7.6). Since v0.1.21 adopted an Earley parser, rollback depth has been unlimited. `BatchGrammarMatcher` fills bitmasks in batches. `apply_token_bitmask_inplace` uses `indices` to process only selected rows. Tree-structured drafts use `traverse_draft_tree`. The implementation described in the paper uses a persistent stack for constant-time rollback. For each node, it adaptively stores an allowlist, a denylist, or a full bitmask, reducing the JSON grammar cache from 160 MB to 0.46 MB. XGrammar [v0.1.21](https://github.com/mlc-ai/xgrammar/releases/tag/v0.1.21) (July 2025) replaced the pushdown automaton with an Earley parser.
- outlines-core converts JSON Schema to a regular expression through `build_regex_from_schema`. It expands self-references according to `max_recursion_depth` (default 3). The precomputed `Index` stores destination states only for valid tokens.
- vLLM stores constraints in `SamplingParams.structured_outputs`. The backend defaults to `auto`. It first checks whether XGrammar can handle the schema and falls back to `guidance` (llguidance) if the schema uses features unsupported by XGrammar. The logic is in `vllm/sampling_params.py`.
- SGLang accepts `xgrammar`, `outlines`, `llguidance`, or `none` for `--grammar-backend`. It uses `xgrammar` when the option is omitted ([documentation](https://docs.sglang.io/advanced_features/structured_outputs.html)).
- The llama.cpp [grammar documentation](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md) states that unsupported JSON Schema features are silently skipped. The schema constrains output only and is not inserted into the prompt.

#### Section 11.8.2: Names of Tensor-Parallel Linear Layers in Code

Megatron-LM implements the two sharding schemes as `ColumnParallelLinear` and `RowParallelLinear`. vLLM's Llama implementation follows the same approach:

- Column sharding. `qkv_proj` is a `QKVParallelLinear`, and `gate_up_proj` is a `MergedColumnParallelLinear`.
- Row sharding. `o_proj` and `down_proj` are `RowParallelLinear` modules, with an all-reduce at the end.
- Vocabulary sharding. The embedding is `VocabParallelEmbedding`, and the output is `ParallelLMHead`.

These class names reveal whether a matrix is column- or row-sharded and where all-reduce occurs.

#### Section 11.8.8: vLLM Parallelism Arguments

| Argument | Meaning |
| --- | --- |
| `--tensor-parallel-size` | Degree of tensor parallelism |
| `--pipeline-parallel-size` | Degree of pipeline parallelism |
| `--data-parallel-size` | Degree of data parallelism, equal to the replica count for dense models |
| `--enable-expert-parallel` | When enabled, expert layers use expert parallelism with degree `TP × DP`. When disabled, expert layers use tensor sharding within the same `DP × TP` group |

Mapping between vLLM's parallelism arguments and the four multi-GPU approaches in Section 11.8 (v0.29.0). The number of worker processes is `TP × PP`.

#### Section 11.9.7: Three Implementations of Disaggregated Deployment

- **vLLM** uses two vLLM instances and a connector. In the `--kv-transfer-config` launch argument, `kv_connector` selects the connector, and `kv_role` takes `kv_producer` (prefill instance) or `kv_consumer` (decode instance). The connector has two parts. The part running in the scheduler process decides which blocks to transfer. The part in each worker process performs the transfers and coordinates with the attention layers to store and retrieve data layer by layer. Request-level handoff information goes in `kv_transfer_params`, including fields such as `do_remote_decode` and `do_remote_prefill`. For the NIXL connector, `kv_load_failure_policy` controls transfer failures. The default, `fail`, reports an error. Only `recompute` triggers local recomputation on the decode side. The documentation marks this feature as experimental. The connector compatibility documentation calls configurations with different tensor parallelism degrees on the two sides Hetero TP.
- **NVIDIA Dynamo** coordinates routing through `PrefillRouter`. NIXL transfers KV data directly between GPU memories on the two sides. Handoff metadata varies by backend. vLLM passes block IDs and remote connection information. SGLang passes `bootstrap_info` for the RDMA handshake.
- **Mooncake** uses a global scheduler called Conductor, one Messenger process per node for transfers, and a KVCache pool built from CPU memory and SSDs.

Connector lists, parameter names, and default thresholds change frequently. Consult each project's current documentation.

#### Section 11.10: vLLM v0.29.0 Modules and Arguments

The following details come from the V1 engine in vLLM v0.29.0 (commit `98dff2a`), under `vllm/v1/`. V1 is the engine architecture's designation. The model runner that executes forward passes inside workers has two successive implementations whose numbering is independent of the engine's V1 designation.

**Eight steps in a request's lifecycle and the corresponding classes.**

1. Input processing. `Renderer` (`vllm/renderers/`, method `render_chat`) applies the template and tokenizes the input. `InputProcessor` validates sampling parameters, LoRA, and length, then produces an `EngineCoreRequest`.
2. Cross-process submission. `AsyncLLM` creates an output queue for the request. `EngineCoreClient` serializes it with msgpack and sends it to the engine core over a ZMQ socket. The transmitted data contains token IDs, sampling parameters, optional LoRA information, and a cache salt. It excludes the text itself.
3. Scheduling. The engine core's input thread places the request in `input_queue`. The main thread's busy loop, `run_busy_loop`, passes it to `Scheduler.add_request`. The loop body consists of `schedule()`, `execute_model()`, and `update_from_output()`. It uses `step_with_batch_queue()` when asynchronous scheduling is enabled and `step()` otherwise. During batching, the scheduler requests blocks from `KVCacheManager` and produces a `SchedulerOutput`.
4. Dispatch. With multiple GPUs, `MultiprocExecutor` broadcasts the batch to all workers in one operation through a shared-memory message queue. With one GPU, `UniProcExecutor` creates the worker inside the engine core process.
5. Forward pass and sampling. `GPUModelRunner`.
6. Return. Only TP rank 0 of the last pipeline stage sends back the `ModelRunnerOutput`.
7. Update. `update_from_output()` records new tokens, checks stopping conditions, and releases blocks for completed requests. New token IDs return to the API server process through the output thread and ZMQ.
8. Detokenization and streaming output. `OutputProcessor`.

**Process count.** The [architecture documentation](https://github.com/vllm-project/vllm/blob/v0.29.0/docs/design/arch_overview.md) gives the process count as “number of API servers + number of engine cores + number of GPUs.” A single-node deployment with `-tp 4` has 6 processes. With data parallelism, each DP rank has an engine core, plus one additional coordinator process. A deployment with `-tp 2 -dp 4` has 17 processes. Throughput and latency deteriorate significantly when there are fewer physical CPU cores than processes. See the [CPU resources section of the optimization guide](https://github.com/vllm-project/vllm/blob/v0.29.0/docs/configuration/optimization.md#cpu-resources-for-gpu-deployments).

**GPU memory profiling at startup.** The engine first loads the weights. `profile_run` performs a forward pass with `max_num_batched_tokens` dummy tokens and records peak memory use. `determine_available_memory` in `gpu_worker.py` computes the KV budget in bytes using `M_KV = u × M_total − M_weights − M_peak − M_graph`, where `u` is `gpu_memory_utilization`, default 0.92. `kv_cache_utils.py` rounds the result down to a whole number of blocks. The engine allocates the memory in one operation and captures CUDA Graphs. Startup logs print `GPU KV cache size: N tokens` and `Maximum concurrency for <max_model_len> tokens per request: Kx`. The latter equals the block count divided by the number of blocks required for one maximum-length request. `--kv-cache-memory-bytes` bypasses profiling and specifies the KV budget directly in bytes.

**Default tiers for the per-step token budget and request limit** (online serving entry point):

| GPU memory | `max_num_batched_tokens` | `max_num_seqs` |
| --- | ---: | ---: |
| At least 160 GiB | 16,384 | 1,024 |
| At least 70 GiB, excluding A100 | 8,192 | 1,024 |
| All others | 2,048 | 256 |

`scheduler_reserve_full_isl` is enabled by default. Admission requires enough space for the entire input of a new request. `long_prefill_token_threshold` limits how much of the per-step budget a single request can consume.

**Request states in `RequestStatus`.** There are four waiting states: `WAITING` (ordinary queuing), `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` (waiting for grammar compilation), `WAITING_FOR_REMOTE_KVS` (waiting for remote KV data in a disaggregated deployment), and `WAITING_FOR_STREAMING_REQ` (waiting for the next segment of streaming input). The scheduler temporarily skips the last three so they do not block ordinary requests behind them. Requests in the batch are `RUNNING`. Preempted requests are `PREEMPTED`. Subsequent enum values indicate completion and record the reason.

**Scheduler internals.** The running and waiting queues are `running` and `waiting`. The scheduler requests blocks through `KVCacheManager.allocate_slots`. A return value of `None` triggers preemption and a retry. Admission also checks `max_loras`. In the batch description sent to workers, new requests carry complete `NewRequestData`, while existing requests carry only incremental `CachedRequestData`. Asynchronous scheduling (`async_scheduling`) tracks an output placeholder, `num_output_placeholders`, for each decode request. `get_grammar_bitmask` computes constrained decoding masks on the CPU and sends them to workers with `sample_tokens`.

**Block management data structures** (`vllm/v1/core/block_pool.py` and `kv_cache_utils.py`):

- `KVCacheBlock` stores the block number `block_id`, reference count `ref_cnt`, block hash, and two pointers to the preceding and following entries in the free list.
- `FreeKVCacheBlockQueue` is a doubly linked list of free blocks. The block objects themselves hold the pointers, so removing an entry from the middle takes O(1) time.
- `cached_block_hash_to_block` maps block hashes to blocks.
- `null_block` is block 0, reserved at startup solely as a placeholder. The number of allocatable blocks is `N_blocks − 1`.

`hash_block_tokens` computes the hash key from the parent block hash, the current block's tokens, and additional keys. This version includes a hash of the prompt embeddings in the additional keys. It also offers `xxhash`, which is faster but lacks collision resistance. Requests for prompt log probabilities skip cache reads.

**Worker side.** `BlockTables` (`vllm/v1/worker/gpu/block_table.py`) holds `block_tables[max_num_reqs, max_blocks_per_request]` (int32, one table per KV group) and `slot_mappings[num_kv_groups, max_num_batched_tokens]` (int64). The Triton kernel `_compute_slot_mappings_kernel` computes the slots. During batching, `prepare_inputs` produces `input_ids`, `positions`, `slot_mapping`, and `query_start_loc`. The LM head selects only the rows specified by `logits_indices`. The default model runner is the second implementation (`vllm/v1/worker/gpu/model_runner.py`, design document `docs/design/model_runner_v2.md`). The first implementation, `gpu_model_runner.py`, remains in the source tree as a fallback for features the second implementation does not yet support.

**CUDA Graphs.** The default size list starts with `[1, 2, 4]`, adds every eighth value from 8 through 248, and then adds every sixteenth value starting at 256. The upper limit is `min(2 × max_num_seqs, 512)` (1,024 on data center Blackwell GPUs). With `max_num_seqs = 1,024`, the list contains 51 sizes. `cudagraph_mode` defaults to `FULL_AND_PIECEWISE`. Pure decode batches replay the full graph. Mixed batches replay piecewise graphs with attention outside the graph (see the [CUDA Graphs design document](https://github.com/vllm-project/vllm/blob/v0.29.0/docs/design/cuda_graphs.md)). `--enforce-eager` disables all graphs.

**Key launch arguments.**

| Argument | v0.29.0 default | What it controls |
| --- | --- | --- |
| `--gpu-memory-utilization` | 0.92 | Fraction of total GPU memory available to this instance, including weights |
| `--kv-cache-dtype` | `auto` (follows model precision) | Bytes per KV value. `fp8` doubles the block count |
| `--block-size` | 16 | Tokens per block |
| `--max-num-batched-tokens` | Based on GPU memory tier | Per-step token budget |
| `--max-num-seqs` | Based on GPU memory tier | Per-step request limit. Also determines the maximum CUDA Graph size |
| `--enable-chunked-prefill` | Enabled when the model supports it | When disabled, an entire prompt waits for the next step if it cannot fit in the remaining budget |
| `--long-prefill-token-threshold` | 0 (unlimited) | Maximum budget a single request can consume per step |
| `--scheduling-policy` | `fcfs` | Queue order and preemption targets. `priority` uses request priority |
| `--enable-prefix-caching` | Enabled when the model supports it | Whether to enable the block hash table |
| `--prefix-caching-hash-algo` | `sha256` | Hashing speed and collision resistance |
| `--async-scheduling` | Enabled when compatible | Overlap between scheduling and the forward pass |
| `cudagraph_mode` in `--compilation-config` | `FULL_AND_PIECEWISE` | Which batches replay full or piecewise graphs |
| `--enforce-eager` | Off | Disables all CUDA Graphs |
| `--tensor-parallel-size`, `--pipeline-parallel-size`, `--enable-expert-parallel` | 1, 1, off | Three forms of parallelism. Worker count is `TP × PP` |
| `--enable-lora`, `--max-loras`, `--max-lora-rank` | Off, 1, 16 | Adapter count and rank limits within a batch |
| `--structured-outputs-config` | Backend `auto` | Which backend computes grammar masks |
| `--kv-transfer-config` | None | KV connector, the shared path for disaggregated deployment and KV offloading |
| `--kv-offloading-size` | None | Adds a host-memory tier to the prefix cache through the KV connector |
| `--speculative-config` | None | Draft source and number of draft tokens per step |

Key launch arguments and defaults for vLLM v0.29.0, from the configuration classes under `vllm/config/` and `vllm/engine/arg_utils.py`.

#### Section 11.11: SGLang v0.5.20 Modules and Arguments

The following details come from the source code and documentation for [SGLang v0.5.20](https://github.com/sgl-project/sglang/tree/v0.5.20). The backend runtime is under `python/sglang/srt`.

**Frontend prompt call chain.** When the number of branches exceeds 1, `StreamExecutor.fork` first submits an `SglCommitLazy`. `RuntimeEndpoint` translates it into a `/generate` request with `max_new_tokens = 0`.

**The three backend components** (which communicate through ZMQ, as shown in `entrypoints/engine.py`):

| Component | Process | Responsibilities |
| --- | --- | --- |
| `TokenizerManager` | Main process, shared with the HTTP server | Tokenizes inputs and sends token IDs to the scheduler. Returns received text to the client |
| `Scheduler` | Child process | Receives requests, forms batches, executes forward passes, and processes results. Owns the prefix tree, GPU memory pool, and grammar manager |
| `DetokenizerManager` | Child process | Incrementally converts output token IDs back to text |

The three SGLang backend components. The four steps in the `Scheduler` main loop are `ingest_requests`, `get_next_batch_to_run`, `run_batch`, and `process_batch_result`, in that order. The default main loop is `event_loop_overlap`. `FutureMap` keeps the next batch's input tokens on the GPU.

**Three tables.** The `RadixAttention` class in the source (`layers/radix_attention.py`) is simply the model's attention layer. It delegates computation to backends such as FlashInfer, FlashAttention, and Triton. Prefix reuse logic resides in `mem_cache/`. The KV pool, `MHATokenToKVPool`, has a `k_buffer[N + page_size, n_kv, d_h]` and a matching `v_buffer` for each layer. The extra page is a placeholder. `req_to_token` (owned by `ReqToTokenPool`, int32, `[num_requests + 1, max_context_length]`) is a block table with a block size of 1. Each `TreeNode` stores `key` (a token segment), `value` (int64 slot indices), `children`, `lock_ref`, and `last_access_time`. A copy backed up to host memory is recorded in `host_value`. Tree operations correspond to `match_prefix`, `_split_node`, `insert`, `inc_lock_ref`/`dec_lock_ref`, `cache_unfinished_req`, `cache_finished_req`, and `evict`. The counters for evictable and protected entries are `evictable_size_` and `protected_size_`.

The default factory in v0.5.20 returns `UnifiedRadixCache`, which puts three cache types on the same tree: full attention, sliding windows, and Mamba state. `RadixCache` in `radix_cache.py` handles only full attention. At under a thousand lines, it is a good starting point for reading the implementation.

**Page size.** Enabling FlashMLA forces `page_size` to 64. TensorRT-LLM's MLA backend accepts only 32 or 64. When the page size exceeds 1, `RadixKey.page_aligned` truncates the key to a whole number of pages.

**Eviction policies and keys.** `--radix-eviction-policy` accepts `lru` (default), `lfu`, `slru`, and `priority`. They differ only in the heap's sort key. `lru` uses `last_access_time`, and `lfu` uses `(hit_count, last_access_time)`. `slru` puts nodes whose hit count reaches the threshold (default 2) into the protected segment. `RadixKey.extra_key` isolates keys. Requests using LoRA append the adapter ID to it. Multitenant deployments also have `cache_salt`. `--enable-hierarchical-cache` enables hierarchical caching (HiCache). External storage additionally requires `--hicache-storage-backend`.

**Ordering policies.** `--schedule-policy` defaults to `fcfs`. Cache-aware policies include `lpm`, `dfs-weight`, and `hrrn`. Cache-unaware policies include `fcfs`, `lof`, `random`, and `routing-key`. With `lpm`, the scheduler falls back to `fcfs` for the current iteration if the waiting queue exceeds 128 requests. The within-batch prefix check has a threshold of 32 tokens and runs only under `lpm` and `hrrn`.

**Admission and retraction constants.** `PrefillAdder` tracks admission accounting (`--max-prefill-tokens` defaults to 16,384, with `--chunked-prefill-size` as a separate setting). The reservation factor `ρ`, or `new_token_ratio`, starts at `0.7 × schedule_conservativeness`, capped at 1. It decreases linearly on each decode step without retractions, reaching 0.14 times its initial value after 600 steps. The balance calculation caps `max_new_tokens` at 4,096 and adds one extra page for a new request. When `check_decode_mem` detects insufficient slots, `retract_decode` retracts requests. The default `--retraction-policy length` retracts requests with the fewest generated tokens first. After a retraction, the scheduler reestimates `ρ` as `(total_generated_tokens + 20 × num_requests) ÷ (total_max_new_tokens + 1)` and replaces the old value directly.

**Structured outputs.** `--grammar-backend` accepts `xgrammar` (default), `outlines`, `llguidance`, and `none`. `GrammarManager` looks up the compilation cache using `(type, grammar_string)` as the key. On a miss, it delegates compilation to a thread pool and places the request in `grammar_queue`. `SamplingBatchInfo.update_regex_vocab_mask` allocates the mask. After sampling, `grammar.accept_token` advances the state. With overlapping scheduling, sampling is deferred until `launch_batch_sample_if_needed`. Grammar objects still define `try_jump_forward` and `jump_and_retokenize`, but there are no call sites outside the `constrained/` directory.

**Key launch arguments.**

| Launch argument | Default | Corresponding mechanism |
| --- | --- | --- |
| `--disable-radix-cache` | Off | Disables the prefix tree and releases all slots when a request finishes |
| `--page-size` | 1 | Granularity of the KV pool and tree |
| `--radix-eviction-policy` | `lru` | Sort key for the eviction heap |
| `--enable-hierarchical-cache` | Off | Keeps a K/V backup in host memory |
| `--hicache-storage-backend` | None | Third-tier external storage shared across instances |
| `--schedule-policy` | `fcfs` | Waiting queue order |
| `--schedule-conservativeness` | 1.0 | Coefficient for the initial value of `ρ` |
| `--chunked-prefill-size` | Automatically determined by hardware | Chunk length for chunked prefill. −1 disables it |
| `--enable-mixed-chunk` | Off | Batches chunked prefill and decode together |
| `--mem-fraction-static` | Automatically determined by GPU memory | Fraction of GPU memory occupied by weights and the KV pool |
| `--disable-overlap-schedule` | Off | Disables overlapping scheduling |
| `--grammar-backend` | `xgrammar` | Constrained decoding backend |

Key launch arguments for SGLang v0.5.20. In multi-instance deployments, the gateway's `cache_aware` policy maintains approximate character-level prefix trees to select an instance.

#### Section 11.13: vLLM Benchmark Arguments and Metric Names

**Benchmarking.** `vllm bench serve` uses `--request-rate` to specify the arrival rate. Arrivals follow a Poisson process by default, and `--burstiness` controls burstiness. With the default `--request-rate` of `inf`, all requests arrive simultaneously, measuring maximum throughput. `--max-concurrency` sets the closed-loop concurrency cap.

**Metrics worth retaining over time from the `/metrics` endpoint.**

- Gauges: `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc`.
- Counters: `vllm:num_preemptions`, `vllm:prefix_cache_queries` and `vllm:prefix_cache_hits` (hits divided by queries gives the hit rate), `vllm:prompt_tokens`, `vllm:generation_tokens`.
- Histograms: `vllm:time_to_first_token_seconds`, `vllm:inter_token_latency_seconds`, `vllm:request_time_per_output_token_seconds`, `vllm:request_queue_time_seconds`, `vllm:e2e_request_latency_seconds`.
- Multimodal metrics: `vllm:mm_cache_queries` and `vllm:mm_cache_hits` track the frontend processor cache. The scheduler's `EncoderCacheManager` manages the encoder output cache.

**Guardrail products.** Rule-based tools include NeMo Guardrails, which uses Colang to describe conversation constraints. Classifier-based tools include Llama Guard (3-8B for text and 4-12B for multimodal inputs). Gateway products include LiteLLM and Kong.

#### Sections 12.1.3 and 12.1.7: BERT Configuration Keys and Module Tree

The following table lists the Hugging Face `BertConfig` keys that determine tensor shapes. Values come from `config.json` for `google-bert/bert-base-uncased` and the corresponding large model weights.

| Item | Configuration key | BERT-Base | BERT-Large |
| --- | --- | ---: | ---: |
| Number of layers L | `num_hidden_layers` | 12 | 24 |
| Hidden width H | `hidden_size` | 768 | 1,024 |
| Number of attention heads A | `num_attention_heads` | 12 | 16 |
| Feedforward intermediate width | `intermediate_size` | 3,072 | 4,096 |
| Vocabulary size | `vocab_size` | 30,522 | 30,522 |
| Position table rows | `max_position_embeddings` | 512 | 512 |
| Segment embedding rows | `type_vocab_size` | 2 | 2 |

Configuration keys for the two BERT sizes. The paper describes a vocabulary of 30,000 WordPiece tokens. The released weights have a `vocab_size` of 30,522.

The `BertModel` module tree:

- Embeddings: `embeddings.{word,position,token_type}_embeddings` and `embeddings.LayerNorm`.
- Each layer: `encoder.layer[i].attention.self.{query,key,value}`, `encoder.layer[i].attention.output.dense`, `encoder.layer[i].intermediate.dense`, `encoder.layer[i].output.dense`.
- Sentence-level output: `pooler.dense`.
- Pretraining heads: The MLM head consists of `cls.predictions.transform.dense`, `cls.predictions.transform.LayerNorm`, and `cls.predictions.decoder` (weights shared with the token embedding, plus a `[30522]` bias). The NSP head is `cls.seq_relationship`.

#### Section 12.2.1: Configuration Differences Between RoBERTa and BERT

`RobertaModel` and `BertModel` have the same module tree structure. Their configurations differ in only three places: `vocab_size=50265`, `type_vocab_size=1`, and `max_position_embeddings=514`. The value 514 is intentional. Position numbering starts at `padding_idx + 1`, so the first two IDs are already taken. The BERT paper calls its tokenization method WordPiece. The RoBERTa paper describes it as “character-level BPE with a 30K vocabulary.” Both refer to the same 30,522-row table.

#### Section 12.2.2: ALBERT Configuration Keys

The configuration keys for `AlbertModel` are `embedding_size=128` (E), `num_hidden_groups=1` (number of sharing groups), and `inner_group_num=1`. The `E → H` projection is named `embeddings.embedding_hidden_mapping_in`. The `vocab_size` is 30,000, compared with BERT's 30,522.

#### Section 12.2.3: ELECTRA Class Names and Released Configurations

The discriminator is `ElectraForPreTraining` (its binary classification head is `discriminator_predictions`), and the generator is `ElectraForMaskedLM`. The discriminator has no vocabulary output head. Using it for MLM requires attaching the latter's head separately. `google/electra-base-discriminator` has a `hidden_size` of 768. The corresponding `google/electra-base-generator` has a width of 256, or 1/3, within the paper's recommended range of 1/4 to 1/2. Both have an `embedding_size` of 768, consistent with sharing token embeddings between the generator and discriminator. `google/electra-small-discriminator` sets `embedding_size` to 128 and `hidden_size` to 256, using ALBERT's embedding factorization.

#### Sections 12.3.2–12.3.4: Longformer and BigBird Configuration Keys, Position Tables, and Fallback Thresholds

- **Longformer.** `LongformerConfig.attention_window` is a list with one value per layer. All 12 layers in the released weights use 512. The forward pass also accepts `global_attention_mask` to specify which positions use global attention. Global attention has a separate set of projections, `Q_g / K_g / V_g`, learned independently of the window attention projections `Q_s / K_s / V_s`. The released configuration sets `max_position_embeddings` to 4,098, two rows beyond 4,096, following RoBERTa's position offset convention. The 4,096 rows come from copying the original 512 rows 8 times. Within each copy, adjacent position embeddings match the original table. Only the 7 boundaries between copies are discontinuous.
- **Three Longformer implementations.** The pure PyTorch loop implementation saves GPU memory but is very slow and serves only for testing. The chunked implementation supports attention without dilation and is used for pretraining and fine-tuning. A custom CUDA kernel generated with TVM was used in language modeling experiments. The paper's autoregressive language modeling experiments also used windows that grew with layer depth and dilation on a few heads. Neither feature was used in the pretrained encoder. The receptive field `L × w` reported in the paper approximates the combined width on both sides, rather than the propagation distance in one direction.
- **BigBird.** `BigBirdConfig.attention_type` accepts `"block_sparse"` or `"original_full"`, together with `block_size` and `num_random_blocks`. `google/bigbird-roberta-base` uses `block_size = 64`, `num_random_blocks = 3`, `max_position_embeddings = 4096`, and `vocab_size = 50358`. The paper's BigBird-itc variant, which designates some existing sequence tokens as global tokens, uses `g = 2 × b` global tokens and a window of `w = 3 × b`, where `b` is the block size.
- **Fallback threshold.** The `transformers` implementation requires a sequence length of at least `(5 + 2 × num_random_blocks) × block_size`, or 704 with the defaults. Below that threshold, it prints a warning and switches `attention_type` back to `original_full`.

#### Section 12.3.5: ModernBERT Configuration Keys

| Component | ModernBERT-base value | Configuration key |
| --- | --- | --- |
| Positional encoding | RoPE, θ = 160,000 for global layers and θ = 10,000 for local layers | `global_rope_theta`, `local_rope_theta` |
| Feedforward network | GeGLU, intermediate width 1,152, GLU up-projection width 2,304 | `intermediate_size` |
| Bias terms | Disabled everywhere except the final decoder linear layer | `attention_bias`, `mlp_bias`, `norm_bias` |
| Attention | One global layer every 3 layers. The others use a local sliding window of 128 tokens | `global_attn_every_n_layers`, `local_attention` |
| Number of layers | 22 | `num_hidden_layers` |
| Vocabulary size | 50,368 (a multiple of 64, including 83 reserved slots) | `vocab_size` |
| Sequence length | 8,192 | `max_position_embeddings` |
| Pooling | Mean by default | `classifier_pooling` |

ModernBERT-base configuration keys, with values from `config.json` for `answerdotai/ModernBERT-base`. Global layers use FlashAttention 3, and local layers use FlashAttention 2 because FlashAttention 3 did not yet support sliding windows when the model was developed.

#### Section 12.3.6: Pooling Configuration in sentence-transformers

`sentence-transformers` implements pooling as a separate module configured through `1_Pooling/config.json`. In the released `sentence-transformers/all-MiniLM-L6-v2` model, `pooling_mode_mean_tokens` is true and `pooling_mode_cls_token` is false. An L2 normalization module follows, making cosine similarity equivalent to the inner product. On classification data, Sentence-BERT concatenates two sentence vectors into `(u, v, |u − v|)` and applies softmax. On regression data, it optimizes cosine similarity directly.

#### Section 13.1.6: Reasoning Token API Fields and Two Failure States

The following details follow the [OpenAI reasoning guide](https://developers.openai.com/api/docs/guides/reasoning). Field names and available levels may change with the API version.

- **Usage field.** The usage object's `output_tokens_details.reasoning_tokens` reports the number of reasoning tokens used by a request. They count toward output tokens.
- **Truncation status.** When generated tokens reach the context limit or `max_output_tokens`, the response status is `incomplete`. The model may have produced no visible tokens, yet input and reasoning tokens are still billed. The guide recommends initially reserving at least 25,000 tokens for reasoning and output.
- **Reasoning budget.** `reasoning.effort` offers several levels from `none` to `max`. It controls the reasoning budget rather than the type of strategy. Supported levels and defaults vary by model.

#### Section 13.2.2: Llama 3 8B Configuration Fields, Modules, and Weight Shapes

The following table maps configuration fields to modules in Hugging Face's `LlamaDecoderLayer`. Weights are stored as `[output_dim, input_dim]`, the transpose of the `[rows, columns]` dataflow convention used in the main text.

| Field | Value | Corresponding module and weight shape |
| --- | ---: | --- |
| `num_hidden_layers` | 32 | `model.layers.0` through `.31` |
| `hidden_size` | 4,096 | Per-position vectors `x[T, 4096]` |
| `num_attention_heads` | 32 | `self_attn.q_proj.weight[4096, 4096]` |
| `num_key_value_heads` | 8 | `self_attn.k_proj.weight[1024, 4096]`, with the same shape for `v_proj` |
| `intermediate_size` | 14,336 | `mlp.gate_proj` and `up_proj` each have shape `[14336, 4096]`, with `down_proj[4096, 14336]` |
| `vocab_size` | 128,256 | `model.embed_tokens.weight[128256, 4096]` |
| `tie_word_embeddings` | `false` | Separate `lm_head.weight[128256, 4096]` |
| `rms_norm_eps` | 1e-05 | `input_layernorm` and `post_attention_layernorm` each have shape `[4096]` |
| `rope_theta` | 500,000 | Requires no parameters. Applied to q and k in every layer |
| `max_position_embeddings` | 8,192 | 131,072 starting with Llama 3.1 |

Mapping between Llama 3 8B configuration fields and module names. The 7B versions of Llama 1 and Llama 2 have an `intermediate_size` of 11,008, obtained by rounding $$\frac{8}{3} \times 4{,}096 = 10{,}922.67$$ up to a multiple of 256.

#### Sections 13.4.1 and 13.4.3: BART's Mask Token and T5's Two Caches

- The BART paper writes the mask as `[MASK]`. The fairseq and Hugging Face implementations use the token `<mask>`.
- During generation, Hugging Face's `T5ForConditionalGeneration` stores encoder results in `encoder_outputs` for reuse across steps. It stores both decoder self-attention and cross-attention K/V in `past_key_values`. `generate` computes `encoder_outputs` only at the first step.
- The `google-t5/t5-base` checkpoint contains three relative position bias tables, each with $$32 \times 12 = 384$$ values (32 relative distance buckets times 12 heads). The encoder has 1 table, and the decoder has 2. The decoder's second table belongs to cross-attention and is ignored as an extra key during loading.

#### Section 14.2.1: Mapping the Six MoE Forward Steps to Frameworks

- Hugging Face Transformers implements DeepSeek-V3's MoE layer as `DeepseekV3MoE`. Its `gate` submodule handles steps 2 and 3 (scoring, sigmoid, top-k, and normalization), and `experts` handles step 5.
- In vLLM, `FusedMoE` implements steps 4–6 as three kernel stages: sort by expert → group → grouped GEMM.
- Dropless implementations such as Megablocks use variable-length grouped GEMM. The kernel handles both permutation and variable lengths, without a capacity limit.

Relevant DeepSeek-V3 configuration keys (`config.json`): `hidden_size = 7168`, `intermediate_size = 18432` (dense FFNs in the first 3 layers), `moe_intermediate_size = 2048`, `n_routed_experts = 256`, `n_shared_experts = 1`, `num_experts_per_tok = 8`, `num_hidden_layers = 61`, and `first_k_dense_replace = 3`.

#### Section 14.2.5: Execution-Side Load Balancing (SGLang's Waterfill and LPLB)

Source: [Improving DeepEP MoE Load Balance in SGLang with Waterfill and LPLB](https://lmsys.org/blog/2026-06-26-waterfill-lplb).

- **Waterfill** handles shared experts. A shared expert processes every token, so assigning it permanently to one GPU places an extra burden on that GPU. Waterfill turns the shared expert into a schedulable slot. Once the routed experts have been selected, it estimates the current load on each expert-parallel GPU and distributes shared expert work according to available capacity.
- **LPLB** (Linear-Programming-Based Load Balancer) handles redundant expert replicas. It solves a linear program for each layer and batch, splitting a logical expert's tokens among its physical replicas to minimize the peak load across GPUs. A conservation constraint ensures that it redistributes only existing traffic, creating or dropping no tokens.

Both methods preserve the router's top-k decisions. Waterfill changes only which GPU executes the shared expert. LPLB changes only which replica of the same logical expert receives each token. Outputs remain unchanged, so both methods can be enabled directly during inference. In the article's benchmark configuration (16 GPUs across two Hopper nodes, TP16-DP16-EP16), throughput improved by a single-digit percentage. LPLB requires redundant experts to be configured. Otherwise, it adds only overhead.

#### Section 14.3.3: Constructor Arguments and Kernels in the Official Mamba Implementation

- In the `mamba_ssm` library, the four constructor arguments in `Mamba(d_model, d_state, d_conv, expand)` specify the block architecture's hyperparameters. Defaults are `d_state = 16`, `d_conv = 4`, and `expand = 2`. The scan kernel is `selective_scan_fn`.
- In the paper, $$f_\Delta$$ first projects to 1 dimension and then broadcasts to all channels. The official implementation generalizes this single dimension to a low-rank projection of width `dt_rank`.
- `mamba_simple.py` expresses causal convolution and SiLU on one line: `x = self.act(self.conv1d(x)[..., :seqlen])`.

#### Section 14.3.7: State Shapes in Qwen3.5 Linear Layers

In Transformers, the recurrent state of `Qwen3_5MoeGatedDeltaNet` has shape `[batch, linear_num_value_heads, linear_key_head_dim, linear_value_head_dim]`. Each value head has one `[128, 128]` matrix. With 64 value heads per layer, each layer holds `64 × 128 × 128 = 1,048,576` values. Across 45 layers, the total is 47,185,920 values (about 90 MiB in BF16), independent of sequence length. Since `linear_num_key_heads = 16` is smaller than `linear_num_value_heads = 64`, the implementation broadcasts Query and Key using a fourfold `repeat_interleave`. This applies GQA-style sharing to linear layers, saving projection parameters while leaving state size unchanged.

#### Section 14.4.4: Where Placeholder Replacement Occurs

In the LLaVA family, after the embedding lookup produces `inputs_embeds`, the host code replaces the rows corresponding to `<image>` placeholders with visual features from the projector. Qwen2-VL encloses the visual segment between `<|vision_start|>` and `<|vision_end|>`.

#### Section 14.5.2: Source of the Qwen3 Chat Template

The six steps in Section 14.5.2 correspond to Jinja branches in `chat_template` in Qwen3's `tokenizer_config.json`. `<tool_call>` and `</tool_call>` are two added tokens in `added_tokens_decoder`, each with `special` set to `false`. Only control tokens such as `<|im_start|>` and `<|im_end|>` are marked `true` in that file.

#### Section 14.5.6: MCP Message Fields and Transports

- Tool discovery uses `tools/list`. Each returned tool includes `name`, `description`, and `inputSchema`. Invocation uses `tools/call` with `name` and `arguments`. In the response, `content` contains the result, and `isError` indicates whether the tool itself encountered an error. Messages use JSON-RPC 2.0.
- The two standard transports are standard input/output (stdio) and Streamable HTTP. Streamable HTTP replaced the earlier HTTP+SSE transport, which is now deprecated. The specification retains a section on backward compatibility. Revision numbers and field sets evolve with the specification. Consult the current revision of the [specification](https://modelcontextprotocol.io/specification/latest).

#### Section 14.7.3: Configuration Fields for Long Contexts

- In Hugging Face model configurations, `rope_scaling` describes the context extension scheme. See the entry for Section 4.3.5 in A.7.8 for the individual fields.
- `num_attention_heads` and `num_key_value_heads` determine the maximum degree of Ulysses sequence parallelism (no more than the number of KV heads without KV replication) and the KV bytes per token ([Section 10.2](../10_inference_optimization/10.2_kv_cache.md)).
- vLLM's `max_model_len` is the maximum permitted length of a single request. At startup, the engine checks that the KV pool can accommodate at least one request of that length and uses it to report maximum concurrency in the logs. KV memory is allocated in pages according to actual length ([Section 11.4](../11_serving/11.4_kv_memory_management.md)). The reported concurrency assumes every request reaches maximum length. Field names and defaults vary by version. Consult the official documentation for the version in use.

#### Section 14.8.6: TransformerLens Hook Names and Shapes

`HookedTransformer.run_with_cache` caches all intermediate activations in a single forward pass. Retrieve them by hook name:

- `blocks.{l}.hook_resid_pre`, `hook_resid_mid`, `hook_resid_post`: Three positions in the residual stream, with shape `[batch, pos, d_model]`.
- `blocks.{l}.attn.hook_pattern`: Attention weights after softmax, with shape `[batch, head_index, query_pos, key_pos]`. This hook alone is sufficient to detect induction heads.
- `blocks.{l}.attn.hook_z`: The context read out by each head, with shape `[batch, pos, head_index, d_head]`.

Related resources include SAELens for training and analyzing SAEs, nnsight for intervention experiments, and Gemma Scope for publicly available SAE weights. Interface names and defaults change across versions. Consult the official documentation for the version in use.
