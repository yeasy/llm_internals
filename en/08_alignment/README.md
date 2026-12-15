# Chapter 8: Post-Training: From Instruction Tuning to Reinforcement Learning for Reasoning

A pretrained model given “What is the capital of France?” might answer “Paris” or continue with “What is the capital of Germany?” Both are plausible continuations under the next-token objective. Post-training on question–answer pairs makes the model more likely to respond with an answer.

For a conversational model, first state the requirement in the prompt. For example, try “Give only the city name in Chinese” and test several countries. If the model reliably follows the instruction, no additional training is needed. Recurring errors may justify fine-tuning.

On a first reading, start with [how supervised fine-tuning teaches a model to answer](8.1_sft.md) and [how reinforcement learning uses scores to update a model](8.2_rlhf.md), then read [which parameters LoRA changes](8.4_peft.md). If you already have a model and data, you can go straight to [the steps for your first fine-tuning run](#post-training-start).

## What Post-Training, Fine-Tuning, and LoRA Mean

**Post-training** is training after pretraining that helps a model follow instructions, use tools, or reason more effectively. Instruction demonstrations can also appear earlier, during base model training. The Allen Institute for AI (Ai2), for example, introduced instruction demonstrations and reasoning traces late in base training for its [Olmo 3](https://allenai.org/blog/olmo3) language model. A separate post-training stage makes it easier to collect feedback once the model can answer questions and to train models for different tasks from the same set of weights.

**Fine-tuning** means continuing training from an existing model. Training on demonstrations is called **supervised fine-tuning** (SFT). During SFT, you can update all model parameters or add [low-rank adapters (LoRA)](8.4_peft.md), freeze the original weights, and train only the small number of added parameters. SFT determines which signal teaches the model. LoRA determines which parameters change during training.

## Demonstrations, Preferences, and Rewards

### Start with Demonstrations to Teach the Model to Answer

Pairing “What is the capital of France?” with “Paris” gives you one SFT example. During training, the model reads the question, and the training algorithm increases the probability that it will generate the demonstrated answer. This approach works for question answering, summarization, information extraction, and similar tasks. [Section 8.1](8.1_sft.md) shows sample data and walks through the loss calculation token by token.

### When You Can Verify the Result, Give the Model Several Tries

Math problems often have several correct solutions. First, show the model how to answer through demonstrations, then let it solve problems on its own. After each attempt, a program checks the answer, and the training algorithm updates the model based on the score. This way, the model also gets feedback on correct solutions it finds on its own. This is called **reinforcement learning with verifiable rewards** (RLVR). You can train tool use the same way, provided you can run the task repeatedly and verify the result. See [Section 14.5.7](../14_future_trends/14.5_agent_tool_use.md#agent-tool-training).

[Group Relative Policy Optimization (GRPO)](8.2_rlhf.md#rl-verifiable-rewards) is a common update method. The model answers the same question several times, and the group's mean score serves as the baseline. Responses that score above the mean receive positive update weights. Those below it receive negative weights. If all responses are equally good or equally bad, the scores provide no way to distinguish them. [The capital cities experiment in A.7](../appendix/a7_framework_recipes.md#grpo-capital-recipe) walks through the data, scoring, and update process.

### How to Teach the Model to Choose Between Two Correct Answers

“Paris” and “The capital of France is Paris” are both correct. If you want the model to use complete sentences, you can choose the second response. Save the original question, both responses, and your choice to create one preference example. If you already have a set of response pairs labeled by preference, you can train with [Direct Preference Optimization (DPO)](8.3_dpo.md). DPO learns to favor the wording people chose by comparing the probabilities of the two responses under the current model and a reference model.

To score new responses generated during training, you can first train a reward model on human comparisons. OpenAI's [InstructGPT](https://arxiv.org/abs/2203.02155) used this classic approach to **reinforcement learning from human feedback** (RLHF). Generating a batch of responses is expensive, so you can reuse the batch for several updates. Each update can change the probability that the model would generate those earlier responses. [Proximal Policy Optimization (PPO)](8.2_rlhf.md#ppo-update-intro) uses the probabilities at sampling time as a reference and limits the benefit of further changes in the same direction. [Section 8.2](8.2_rlhf.md) works through one update using questions about capital cities.

| What you have | How to train | What to evaluate |
| --- | --- | --- |
| Inputs and correct demonstrations | [Supervised fine-tuning (SFT)](8.1_sft.md) | Check answer correctness and formatting separately on unseen inputs |
| Repeatable tasks and reliable automated scoring | [Reinforcement learning with verifiable rewards (RLVR)](8.2_rlhf.md#rl-verifiable-rewards) | Test the scoring rules with counterexamples, then compare performance before and after reinforcement learning |
| Response pairs for the same input, already labeled by preference | [Direct Preference Optimization (DPO)](8.3_dpo.md) | Check preferences on unseen response pairs, then inspect the responses the model actually generates |
| A teacher model that can supply next-token probabilities given what the student has written so far | [On-policy distillation (OPD)](#on-policy-distillation) | Use unseen tasks to check whether the student has learned the target skill |

## Getting Started with Your Own Model <a href="#post-training-start" id="post-training-start"></a>

Suppose you want Qwen to write an abstract from the body of a research paper. First, specify what the abstract must cover and which errors are unacceptable. You can start with a local directory of model weights or a model that a platform supports for fine-tuning.

1. **Evaluate the original model first.** Fix the prompt and generation settings. Use a validation set of papers to identify which main findings the model often omits, whether it gets numbers or units wrong, and whether it presents correlations as causal relationships. If the model already meets your requirements, use it as is.
2. **Run SFT on reviewed abstracts.** Each training example contains the task instructions, the body of the paper, and the abstract. Keep all versions of the same paper in the same group. Use the validation set to choose an approach and reserve a separate final test set. For your first run, you can use LoRA to train only the adapters. [The Qwen paper summarization recipe in A.7](../appendix/a7_framework_recipes.md#qwen-paper-summary) shows sample data, how to train, and how to compare results before and after training.
3. **Try GRPO once you can score responses reliably.** For example, list the findings each abstract must cover and where they appear in the paper. Test the scoring rules on both good and poor abstracts. Once the rules can distinguish good candidates from poor ones, continue training from the SFT model. If you already have pairs of abstracts that people have labeled as preferred and dispreferred, you can try DPO.
4. **Run the final test only after settling on an approach.** Compare versions using the same papers, prompts, generation settings, and scoring rules. If only the formatting improves and factual errors remain common, address those errors first. For data splits and how to check for regressions in existing capabilities, see [Section 8.5](8.5_practice.md). For scoring abstracts, see [Section 8.6](8.6_evaluation.md).

| Training task | Available tools |
| --- | --- |
| Supervised fine-tuning | [MLX LM](../appendix/a7_framework_recipes.md#own-model-sft) on a Mac with Apple silicon, [TRL and PEFT](../appendix/a7_framework_recipes.md#cuda-sft-recipe) on NVIDIA GPUs |
| GRPO | [TRL's GRPOTrainer](../appendix/a7_framework_recipes.md#grpo-capital-recipe) |
| DPO | [TRL's DPOTrainer](../appendix/a7_framework_recipes.md#dpo-recipe) |

If you prefer to let a platform handle the compute, see the [managed training example](../appendix/a7_framework_recipes.md#gemini-sft-job). If the platform supports supervised fine-tuning for your chosen model, submit your examples and configuration to start a job. To write your own scoring or sampling procedure, see [Tinker's supported models and training recipes](../appendix/a7_framework_recipes.md#tinker-training). To check your local environment with short texts first, run [the repair request classification example in A.7](../appendix/a7_framework_recipes.md#ticket-json-lab).

## How Publicly Available Models Combine These Methods

[DeepSeek-R1](https://arxiv.org/abs/2501.12948) and the Qwen team's [flagship Qwen3 models](https://arxiv.org/abs/2505.09388) first used SFT on worked solutions, then GRPO to train reasoning. The DeepSeek-R1 team then selected correct answers from model-generated responses for another round of SFT. In its subsequent SFT stage, Qwen3 learned to switch between detailed reasoning and direct answers. Finally, both teams extended reinforcement learning to a wider range of tasks, combining rule-based and model-based scoring.

### On-Policy Distillation (OPD) <a href="#on-policy-distillation" id="on-policy-distillation"></a>

To transfer a learned skill to another model, you can use a teacher model's outputs to guide a student. This is called **distillation**. If the student chooses different wording from the teacher's demonstration right at the start, comparing the two complete answers alone gives the student little guidance on what to write next. In **on-policy distillation** (OPD), the student generates text on its own first. The teacher reads what the student has written so far and supplies next-token probabilities to guide training at that step. For the calculation, see [Section 10.5.2](../10_inference_optimization/10.5_pruning_distillation.md).

DeepSeek's multimodal model [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) first learned from demonstrations through SFT, then practiced completing tasks through reinforcement learning, and finally underwent on-policy distillation. According to the model card, this release focused on improving the process for generating reinforcement learning tasks and environments.

The [Kimi K3](https://arxiv.org/html/2607.24653v2#S4.SS1.SSS3) report explains why the team used multiple teachers. The team first built foundational skills through SFT, then used reinforcement learning to train models with different specialties. Finally, a single student learned from different teachers depending on the task, bringing those skills together in one model.

DPO remains an option when you have a fixed preference dataset. Ai2 trained [Tülu 3](https://arxiv.org/abs/2411.15124) starting from Meta's Llama 3.1. It first used about 940,000 demonstrations for SFT, then ran DPO on response pairs labeled by preference, followed by reinforcement learning with verifiable rewards. Ai2's instruction model [Olmo 3.1 32B Instruct](https://huggingface.co/allenai/Olmo-3.1-32B-Instruct) also has a separate DPO stage.

Some reinforcement learning recipes still use PPO. For example, [CAMG-RL](https://arxiv.org/abs/2609.34422) uses asynchronous PPO to train models to retain and retrieve information during long tasks. To check label masks, LoRA, DPO, and within-group advantages using small tensors, try [the exercises in A.6](../appendix/a6_practice_path.md).
