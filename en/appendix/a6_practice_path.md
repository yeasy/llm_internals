## A.6 From Principles to Experiments: A Hands-On Guide to Training and Inference

A single correct result tells you little about how a model computed it, how its state changed, or why a different implementation gives the same answer. The five sets of CPU experiments in this section use five PyTorch scripts and four scripts that depend only on the standard library to examine these questions. The section concludes with criteria for moving on to production training and serving. For instructions on running open-source frameworks, see [A.7](a7_framework_recipes.md).

### A.6.1 Establish a Reproducible Baseline

```text
Work through an output layer by hand: forward pass, loss, gradients, and update
                 ↓
Train a two-layer, two-head GPT: observe the full forward and backward passes
                 ↓
Save and resume training: verify model and training state
                 ↓
Add a KV cache: verify equivalence during prefill and decoding
                 ↓
Break down post-training objectives: SFT, LoRA, DPO, and within-group advantages
                 ↓
Verify inference optimizations without dependencies: tiled online softmax, speculative sampling, and continuous batching
                 ↓
Move to a framework: measure performance and cost under quality constraints
```

This sequence is flexible. If you have completed the [full training experiment in A.2](a2_pytorch_examples.md), you can start with resuming training. If you are unsure what gradients represent, start with the output layer experiment. To verify only the inference optimization and scheduling principles in Chapters 10 and 11, run the four standard library scripts in [Section A.6.6](#a6-inference-toys). They do not require PyTorch.

Run the following commands from the book’s source directory. Experiments 1 through 4 use Python 3.11 and PyTorch 2.8.0. These are the versions used to verify the teaching scripts, not recommended versions for production deployment. All nine scripts run on the CPU without downloading pretrained weights or external data.

```bash
python3.11 -m venv /tmp/llm-practice-env
/tmp/llm-practice-env/bin/python -m pip install torch==2.8.0 numpy
```

In the rest of this appendix, `python` refers to the interpreter in this environment. Activate the environment before running the experiments:

```bash
source /tmp/llm-practice-env/bin/activate
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

You can proceed with the CPU experiments even if the second line reads `False`. Do not use execution times for these teaching models to estimate speedups for GPU kernels or production systems. A fixed random seed helps reproduce results but does not guarantee bitwise agreement across devices or versions. See the [PyTorch reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html) for details.

### A.6.2 Experiment 1: Compute Gradients by Hand and Check Them with Automatic Differentiation

Start with just the output layer of a language model. The input matrix $$X\in\mathbb{R}^{N\times d}$$ contains the hidden vectors for $$N$$ positions where the model makes predictions, with $$d$$ values per row. The output layer parameters are $$W\in\mathbb{R}^{d\times V}$$ and $$b\in\mathbb{R}^{V}$$, where $$V$$ is the vocabulary size. Here, $$N$$ counts only the positions in this experiment, not the model parameters.

```text
X [N,d] × W [d,V] + b [V]
                 ↓
logits Z [N,V] → Row-wise softmax → Probabilities P [N,V]
                 ↓                          ↑
       Compare with target IDs y [N]   Each row sums to 1
                 ↓
         Mean cross-entropy L: scalar
                 ↓
dZ [N,V] → dW [d,V], db [V], dX [N,d]
                 ↓
       Update W and b, then recompute loss on the same batch
```

Let $$Y$$ be the one-hot matrix for the target IDs, $$P=\operatorname{softmax}(XW+b)$$, and $$G$$ the gradient of the loss with respect to the logits. Then:

$$
\mathcal L=-\frac{1}{N}\sum_{i=1}^{N}\log P_{i,y_i},\qquad
G=\frac{P-Y}{N}.
$$

$$
\frac{\partial\mathcal L}{\partial W}=X^T G,\qquad
\frac{\partial\mathcal L}{\partial b}=\sum_i G_{i,:},\qquad
\frac{\partial\mathcal L}{\partial X}=GW^T.
$$

The denominator $$N$$ comes from averaging the loss and must appear in the gradient. The gradient $$dX$$ carries the error signal back to earlier Transformer layers. It is not another target token. One SGD update with learning rate $$\eta$$ gives $$W\leftarrow W-\eta dW$$ and $$b\leftarrow b-\eta db$$.

The script uses two positions, two-dimensional hidden vectors, and three candidate tokens:

$$
X=\begin{bmatrix}1&2\\-1&0.5\end{bmatrix}_{2\times2},\qquad
W=\begin{bmatrix}0.1&-0.2&0.3\\0.4&0&-0.1\end{bmatrix}_{2\times3}.
$$

$$
b=\begin{bmatrix}0&0.1&-0.1\end{bmatrix}.
$$

The target IDs are $$y=[2,0]$$, indexed from zero. The target is the third token in the first row and the first token in the second row. Matrix multiplication gives:

$$
Z=\begin{bmatrix}0.9&-0.1&0\\0.1&0.3&-0.45\end{bmatrix}_{2\times3}.
$$

$$
P\approx\begin{bmatrix}0.563555&0.207320&0.229124\\0.357353&0.436472&0.206175\end{bmatrix}_{2\times3}.
$$

The mean loss is $$-(\log0.229124+\log0.357353)/2\approx1.251260$$. The first row of the gradient is $$[0.563555,0.207320,0.229124-1]/2$$. Next, compute the weight gradient using $$X^TG$$. For example, the entry in the first row and first column is $$1\times0.281778+(-1)\times(-0.321323)=0.603101$$. With $$\eta=0.1$$, this weight changes from $$0.1$$ to $$0.039690$$. After all weights and biases are updated, the loss is approximately $$1.099419$$. The values shown here are rounded. The script uses unrounded values.

Run the output layer gradient experiment in `examples/training_step.py`:

```bash
python examples/training_step.py
python -m unittest tests.test_training_step -v
```

Check three things. Each printed matrix should have the shape given by the equations. The gradients computed by hand should agree with automatic differentiation. The central difference obtained by applying small positive and negative perturbations to a single parameter should be close to its gradient. The central difference is:

$$
\frac{\partial\mathcal L}{\partial w}
\approx\frac{\mathcal L(w+\delta)-\mathcal L(w-\delta)}{2\delta}.
$$

Here, $$w$$ is one entry in the parameter matrix, and $$\delta$$ is a small perturbation. A perturbation that is too large introduces truncation error. One that is too small introduces floating-point cancellation error. The experiment uses double precision for this check. For the principles behind automated gradient checking, see [PyTorch gradcheck](https://docs.pytorch.org/docs/stable/notes/gradcheck.html).

**Acceptance criteria and limitations.** Explain $$P-Y$$, the denominator used to compute the mean, and the dimensions of all three gradients. Then repeat the calculation independently with a different set of matrices. This example derives gradients by hand only for the output layer. The next experiment uses automatic differentiation for the backward pass through the entire Transformer. A drop in loss after one update on a small, fixed sample does not guarantee that the loss will decrease for every learning rate or batch.

### A.6.3 Experiment 2: Run a Full Training Loop and Resume the Same Training Trajectory

First, run `examples/tiny_gpt.py`. The model has two layers, two heads per layer, and a hidden dimension of 32. The full computation includes embeddings, two Transformer blocks, final normalization, projection onto the vocabulary, cross-entropy, and backpropagation.

```bash
python examples/tiny_gpt.py --checkpoint /tmp/tiny-gpt-practice.pt
python -m unittest tests.test_tiny_gpt -v
```

If the checkpoint path already exists, choose a new one. The script will not overwrite an existing model. Training on four arithmetic expressions illustrates memorization. It does not test whether the model generalizes to new arithmetic problems. [A.2](a2_pytorch_examples.md) gives the exact batch and dimensions of each layer.

Next, run the training resumption experiment in `examples/training_resume.py`:

```bash
python examples/training_resume.py --checkpoint /tmp/tiny-gpt-resume-practice.pt
python -m unittest tests.test_training_resume -v
```

By default, the experiment compares 40 uninterrupted steps with a run that saves a checkpoint after 17 steps and resumes for another 23. The file contains the state at step 17, not the final state at step 40. The checkpoint path must not already exist. All `exact resume checks` in the output should be `True`. To continue training from that file in a separate run and save a new checkpoint:

```bash
python examples/training_resume.py --resume /tmp/tiny-gpt-resume-practice.pt --steps 23 --checkpoint /tmp/tiny-gpt-continued-practice.pt
```

Compare the two trajectories. Checking that the file loads is insufficient:

```text
Same initialization and training data order
      ├─ Uninterrupted updates ──────────────────────────→ Final state A
      └─ Some updates → Save → Load → Continue updates → Final state B

Compare A and B: parameters, optimizer, scheduler, data progress, and subsequent losses
```

| State to save | Typical discrepancy if missing |
| --- | --- |
| Model parameters and configuration | The wrong architecture, vocabulary, or parameters load |
| Optimizer state | Adam loses its first and second moments and step count |
| Learning rate scheduler and update count | Training resumes at the wrong point in the learning rate schedule |
| Random number generator state | Subsequent sample order or random operations differ |
| Data loading progress, including order and cursor | Training data is reread or skipped |

Saving only `model.state_dict()` suffices for some inference scenarios but cannot fully restore training. See the [PyTorch checkpoint tutorial](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html). This experiment uses a CPU, a fixed software environment, and a limited set of data loader states. Multiprocess data loading, random number generator states across GPUs, mixed-precision gradient scalers, and distributed sharded checkpoints require separate saving and verification. See [Section 7.7](../07_distributed_training/7.7_checkpoint.md).

**Validation does not update the model.** Training batches exclude held-out text. Evaluation disables gradients and performs no optimizer updates. The held-out set in this example is very small and consists of arithmetic expressions, just like the training data. It can verify only the evaluation path and provides no evidence of general language ability. Real tasks also require safeguards against near-duplicate documents, overlap in sources across splits, temporal leakage, and use of the test set for tuning. See [Section 5.5](../05_pretraining/5.5_data_pipeline.md).

**Failure exercise.** In a copy of the experiment, omit restoration of the optimizer in one run and the data cursor in another. Compare subsequent losses and parameters. If everything still matches, check whether the test actually continues updating the model, compares the correct models, or checks only output shapes.

### A.6.4 Experiment 3: Caching Must Preserve the Model’s Computation for a Given Prefix

The caching experiment in `examples/kv_cache.py` uses the same TinyGPT parameters to compare full-prefix computation with cached computation. The model needs no training because the equivalence test compares implementations, not answer quality.

```bash
python examples/kv_cache.py
python -m unittest tests.test_kv_cache -v
```

Let $$p$$ be the number of tokens already cached, $$n$$ the number of new tokens in the current call, and $$m=p+n$$. The batch size is $$B$$, the number of heads is $$H$$, and the dimension of each head is $$d_h$$. In this example, $$H=2$$ and $$d_h=16$$. Each layer maintains its own K/V cache.

| Computation in the current call | Input | Output |
| --- | --- | --- |
| Token and position embeddings | Token IDs `[B,n]`, positions `p…p+n−1` | `[B,n,32]` |
| Q/K/V projections in each layer | Normalized `[B,n,32]` | New Q, K, and V, each `[B,2,n,16]` |
| Append to the layer’s cache | Previous K and V, each `[B,2,p,16]` | Full K and V, each `[B,2,m,16]` |
| Attention weights | Q, full K, and causal mask | `[B,2,n,m]` |
| Read V, concatenate heads, and project | Weights and full V | `[B,n,32]` |
| Residual connections, MLP, and next layer | `[B,n,32]` | `[B,n,32]` |
| Final normalization and output layer | `[B,n,32]` | logits `[B,n,9]` |

During prefill, $$p=0$$, and the model processes the entire prompt at once. During token-by-token decoding, $$n=1$$, and positions must not restart at zero. When processing chunks with $$n>1$$, the model must still mask future positions within each chunk. For row $$i$$ in the current call, the visible positions in the full K/V cache satisfy $$j\le p+i$$, where both $$i$$ and $$j$$ are zero-indexed.

For example, if the existing cache has length 4 and the new input has length 2, the visibility matrix for the two new queries is:

$$
\begin{bmatrix}
1&1&1&1&1&0\\
1&1&1&1&1&1
\end{bmatrix}_{2\times6}.
$$

Here, 1 means visible. The matrix defines a Boolean selection rule. Multiplying a score by 0 does not mask it. Set masked scores to negative infinity before softmax. Do not apply `tril()` indiscriminately to nonsquare matrices. Check the specific framework API for its mask alignment rules. See [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).

**Acceptance criteria.** Check every row of logits for both token-by-token and chunked decoding. Comparing only the final token selected by greedy decoding is insufficient because two different distributions can select the same token. After each call, the cache length in every layer should increase by $$n$$, and the previous cache contents should remain intact. Allow floating-point errors consistent with the numerical precision. Different computation shapes need not produce bitwise-identical results.

In one CPU FP32 run, the maximum errors in the logits were `1.192e-07` for token-by-token decoding and `5.960e-08` for chunked decoding. The final K and V tensors in both layers had shape `[1,2,6,16]`. These values are observations from this example, not universal tolerances for other models.

The experiment also reports the number of positions processed by each layer. This count shows how many past positions the projections and MLP avoid recomputing. It does not measure speedup. Attention still reads a growing cache, and memory allocation and kernel launches also incur costs. For general cache structures, see the [Transformers cache documentation](https://huggingface.co/docs/transformers/cache_explanation). Paging, GQA, quantized caches, and scheduling across requests are further engineering extensions.

### A.6.5 Experiment 4: What Exactly Does Post-Training Change?

Run the core post-training experiment in `examples/post_training.py`:

```bash
python examples/post_training.py
python -m unittest tests.test_post_training -v
```

It tests four commonly confused issues separately.

In this run, the mean SFT loss over five valid targets fell from `2.999133` to `2.761865`. The DPO preference probability rose from `0.5` to `0.622459`. In the first LoRA step, the base weights and A remained unchanged, while B was updated. The within-group advantages had a mean of zero, yet the gradient norm was `0.235679` when the initial surrogate loss was zero. A loss of zero does not imply a gradient of zero.

| Method | What the experiment checks | What the results do not establish |
| --- | --- | --- |
| SFT | Only selected assistant targets contribute to the loss. Inputs and next-token targets are shifted correctly. The denominator is the number of valid targets. | A lower loss proves better instruction following and safety |
| LoRA | The initial weight increment is zero. The base weights are frozen. Only adapter parameters are updated after backpropagation. | Low-rank updates are equivalent to full fine-tuning on every task |
| DPO | The difference between the policy and reference model’s response log probabilities. Identical initial policies yield `log(2)`. The preference gradient points in the correct direction. | A few preference pairs suffice to align a real model |
| Within-group advantages | Subtract the group mean from the rewards for multiple samples of the same question. If the group minimum and maximum agree, set the advantages to zero explicitly to avoid rounding error in the mean. | The experiment implements all of GRPO or the full RLHF pipeline |

In SFT, `labels` has shape `[B,T]`. Ignored positions do not contribute to the loss. Align the mask with **the positions of the prediction targets**. When masking user input, take care to retain supervision for the first response token. For role boundaries and end-of-sequence rules in real chat templates, see [Section 8.1](../08_alignment/8.1_sft.md).

For a linear layer with input dimension $$d_{in}$$ and output dimension $$d_{out}$$, LoRA uses $$A\in\mathbb{R}^{r\times d_{in}}$$ and $$B\in\mathbb{R}^{d_{out}\times r}$$, where $$r$$ is the rank. The weight increment is $$(\alpha/r)BA$$, the transpose of the convention in [Section 8.4](../08_alignment/8.4_peft.md). When $$B=0$$, the initial output remains unchanged. The gradient of $$A$$ is also zero at the first step, so an acceptance test should not require every adapter tensor to change on that step. For initialization and scaling conventions, see [PEFT LoRA](https://huggingface.co/docs/peft/package_reference/lora).

For the full DPO loss and the role of the reference model, see [Section 8.3](../08_alignment/8.3_dpo.md). The experiment takes precomputed response log probabilities as input. Actual training also requires selecting target probabilities from token logits, masking the prompt and padding, and summing log probabilities for each response. Do not sum indiscriminately over the entire conversation.

The within-group advantage experiment covers reward normalization and one update with a clipped single-token objective. Full online policy optimization also involves the sampling policy, old policy probabilities, truncation, the KL term, reward reliability, and weight synchronization between training and inference. Variants differ in how they compute standard deviations, normalize for length, and apply clipping. Follow the definition of the chosen algorithm. No single within-group normalization formula constitutes a universal GRPO implementation. For framework entry points and limitations, see [A.7](a7_framework_recipes.md).

<a id="a6-inference-toys"></a>

### A.6.6 Experiment 5: Verify Inference Optimizations, Scheduling, and an RLVR Verifier Without Dependencies

The earlier experiments cover training, resumption, basic KV caching, and post-training objectives. Four more mechanisms from Chapters 8, 10, and 11 are central to training and inference: tiled online softmax (FlashAttention), lossless rejection sampling in speculative decoding, continuous batching with KV preemption, and a deterministic RLVR verifier that resists reward hacking. The following four scripts use only the Python standard library. They need neither PyTorch nor any model weights. Run them from the root of the source repository:

```bash
python3 examples/flash_attention_toy.py
python3 examples/speculative_decoding_toy.py
python3 examples/continuous_batching_toy.py
python3 examples/rlvr_countdown_verifier.py
```

The table below lists what each script verifies, the results of a local run, and what those results cannot establish:

| Script | What it verifies | Results of a local run | What it cannot establish |
| --- | --- | --- | --- |
| `examples/flash_attention_toy.py` | Compares standard attention, which materializes the full score matrix, with tiled online softmax (an outer loop over Q and an inner loop over K and V), with and without a causal mask. Counts elements read from and written to HBM in the forward pass | With `N=37, d=16, B_q=8, B_kv=6`, the maximum absolute error on Python 3.15 is `1.110e-16` without a causal mask and `1.388e-16` with one, both below `1e-12`. Python 3.12 made floating-point `sum()` more accurate, so earlier versions give `1.388e-16` and `1.665e-16`. With `N=4096, d=64, B_q=B_kv=64`, causal HBM traffic falls from `68,157,440` to `17,563,648` elements, about `3.88x` less | Pure Python loops cannot measure the wall-clock speedup from SRAM and HBM on a GPU. The script also omits recomputation in the backward pass, warp specialization, and asynchronous TMA pipelines |
| `examples/speculative_decoding_toy.py` | Verifies analytically that accepting with probability $$\min(1, p/q)$$ and resampling rejected tokens from the normalized residual $$\max(0, p-q)/Z$$ yields exactly the target distribution $$p$$. Cross-checks this with fixed-seed Monte Carlo sampling and calculates the acceptance rate $$\alpha$$ and theoretical speedup | The analytical error is at most `5.551e-17` (`< 1e-14`) for all four cases (well aligned, mismatched, zero draft support, and identical). Over 100,000 draws, the empirical $$\alpha=0.8498$$ matches the exact value of `0.8500`. At a draft cost ratio of `c=0.20`, raising $$\gamma$$ from 6 to 8 lowers the theoretical speedup from `2.06x` to `1.97x` | The theoretical speedup assumes that verifying $$\gamma+1$$ tokens takes about as long as one decode step of the target model. High concurrency that makes the workload compute-bound, draft distribution drift, and tree-based verification all change the actual gain |
| `examples/continuous_batching_toy.py` | A small discrete-event simulator. Under a heterogeneous load with Poisson arrivals, it compares static batching with decode-only continuous batching, then adds prefill cost and a finite KV budget with LIFO preemption and recomputation | Under the heterogeneous load (64 requests, `B_max=8`), decode-only throughput rises from `161.9` to `530.3 tok/s` (`3.28x`), and P95 latency falls by `80.4%`. With finite KV capacity, each prefill or recomputation samples a token immediately. Only subsequent tokens incur a separate decode step. `KV=8192` gives `420.4 tok/s`, `79.5%` slot utilization, and no preemptions. `KV=2048` triggers `7` preemptions, throughput falls to `216.2 tok/s`, and P95 TTFT rises from `2247.3 ms` to `8352.7 ms`, about 3.7 times as long | The simple linear timing model for prefill and decode omits chunked prefill, prefix cache hits, page fragmentation, and CUDA Graph padding overhead |
| `examples/rlvr_countdown_verifier.py` | Verifies safe evaluation of Countdown arithmetic with an AST allowlist, exact rational arithmetic with `Fraction` to avoid false negatives from floating-point error, rejection of five kinds of cheating or malformed input, and the difference between GRPO and Dr. GRPO advantages within a group of 8 samples | For `[3, 3, 8, 8] -> 24`, `8 / (3 - 8 / 3)` scores as correct with no rounding error. Writing `24` directly, reusing numbers, injecting code, supplying multiple tags, and dividing by zero all receive 0. GRPO advantages are `+1.732 / -0.577`, and Dr. GRPO advantages are `+0.75 / -0.25` | Covers only a single-step, text-only verifier and the arithmetic of within-group advantages. It omits asynchronous rollouts, policy updates, and code sandboxing |

**Acceptance checks.** After running the scripts, make one change to each. Set the tile sizes in `flash_attention_toy.py` to values that do not divide `N`. The error should remain on the order of double-precision rounding. Change the draft distribution $$q$$ in `speculative_decoding_toy.py` so that it matches the target less closely. The acceptance rate $$\alpha$$ should fall while the marginal output distribution still matches $$p$$ exactly. Tighten `max_kv_tokens` in `continuous_batching_toy.py` and watch tail latency rise and preemptions appear. Pass a new exploit to `rlvr_countdown_verifier.py` and check that the AST allowlist and multiset check reject it.

### A.6.7 From Running Experiments to Evaluating Results: Three Integrated Projects

Passing all nine scripts verifies only the basic mechanisms. The following three projects require engineering conclusions that others can verify under real-world data and constraints. There is no single score threshold independent of the task.

**Project 1: Resumable training for a small model.** Use local text you have permission to use. Split it into training, validation, and test sets by document source or time. Record the deduplication rules, tokenizer version, and a summary of the data. Establish a single-device baseline. Report the effective token count, validation cross-entropy, gradient norm, ratio of the update norm to the parameter norm, throughput, and peak GPU memory usage. Then change just one factor: mixed precision, the number of gradient accumulation steps, or activation recomputation. Compare quality and resource use, then interrupt and resume training as a drill. Reserve the test set for final acceptance. Do not use it to select hyperparameters.

**Project 2: Domain fine-tuning and regression evaluation.** Compare three versions of the same base model: the original model, an SFT model, and a LoRA model. Add DPO once you have enough preference data. Hold the test tasks, chat template, decoding settings, and response length budget constant. Report domain-specific gains, regressions in general capabilities, refusal rates, and formatting failure rates separately. Cross-check model-based judgments against human spot checks. Retain failure cases and report more than average score improvements. If you change the training data or configuration, select among alternatives on the validation set first, then run a single evaluation on the frozen test set.

**Project 3: Inference optimization with service-level objectives.** Fix the model and the real-world distribution of request lengths. Measure baseline accuracy first, then vary quantization, prefix caching, speculative decoding, and parallelism strategies one at a time. Record time to first token, inter-token latency, end-to-end latency, tail latency, success rate, and throughput that meets the service-level objectives. Report cold-cache and warm-cache results separately, and break them down by load. A single fast offline generation run cannot substitute for measurements with online queuing. For measurement conventions, see [Section 11.13](../11_serving/11.13_best_practices.md) and the [vLLM benchmarking guide](https://docs.vllm.ai/en/latest/benchmarking/cli/).

Each project has five deliverables: a reproducible environment and configuration, fixed data splits, baseline and comparison results, failure cases with diagnostic evidence, and conclusions that state their limitations. Experiments that show no improvement are still valuable if you can explain which hypothesis the results ruled out.

### A.6.8 Developing Expert Judgment: Diagnose Before Optimizing

| Observation | What to check first | What to avoid doing immediately |
| --- | --- | --- |
| Training loss is unusually low | Target alignment, supervision mask, duplicate data, and whether evaluation covers only the training set | Claiming the training recipe outperforms the baseline |
| Validation loss rises | Data distribution, valid token count used as the denominator, model mode, overfitting, and the evaluation pipeline | Simply increasing the number of training steps |
| Cached output differs from the baseline | First position where results diverge, K/V at the layer in question, position offset, mask, and dtype | Relaxing only the equality check for the final text |
| GPU memory runs out | Memory used separately by weights, gradients, optimizer state, activations, and cache | Automatically shrinking the model or adding GPUs without diagnosis |
| Adding GPUs yields no speedup | Single-GPU baseline, communication waits, data loading, load imbalance, and synchronization | Treating the number of devices as a measure of improvement |
| Throughput rises but users wait longer | Queue time, time to first token, tail latency, error rate, and output length | Deploying based solely on average tokens/s |
| Rewards rise but responses get worse | Reward loopholes, length bias, distribution shifts, and independent quality evaluations | Further increasing the reward weight |

This is the diagnostic order the book recommends. The table does not exhaust the possible causes of each problem. First, preserve an input that reproduces the problem. Then find the earliest stage where results diverge. Change only one variable related to the hypothesis under investigation. Once you verify the fix, add a regression check.

Apply the same method when studying emerging techniques. When reading papers on FlashAttention, FP8, MoE, long contexts, or inference-time scaling, first ask: What computation or state changes? Which resource does the technique save, and what cost does it add? Does the comparison hold quality and budget constant? Will the reported gains carry over to your hardware and request distribution? Record the paper’s findings, the framework implementation, and your local measurements separately. This lets you decide whether to adopt the technique, continue experimenting, or defer adoption.
