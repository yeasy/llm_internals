# Appendix

The appendix supports Chapters 1 through 14 in four ways: quick reference, hands-on experiments, concept self-checks, and implementation reference. It covers mathematical notation, code verification, model specifications, and engineering details.

| Appendix | Contents | When to use it |
| --- | --- | --- |
| [A.1 Notation and Core Mathematical Reference](a1_math_basics.md) | Notation, conventions for row vectors and weight shapes, and units used throughout the book, plus derivations for matrices, rotations, and information theory | When a symbol or derivation step in the main text is unclear |
| [A.2 PyTorch Implementation Examples](a2_pytorch_examples.md) | Reference implementations of scaled dot-product attention, RoPE, RMSNorm, SwiGLU, and a minimal Transformer block, plus a full training run of a small model | When checking tensor shapes and mask semantics against the formulas in Chapters 2–4 |
| [A.3 Major Model Parameters: Quick Reference](a3_model_reference.md) | Specifications of major models and the itemized parameter calculations moved from the main text | When calculating parameter counts, GPU memory for weights, and KV cache per token |
| [A.4 Recommended Reading and References](a4_references.md) | The foundational papers, textbooks, and technical reports cited in the book | For further reading or to check a primary source |
| [A.5 Checklist for Verifying Rapidly Changing Facts](a5_volatile_facts.md) | A ledger, verified every 30 days, of closed-source model catalogs, open-weight releases, hardware availability, and recent papers | Before any decision that depends on current API models, deprecation status, or pricing |
| [A.6 From Principles to Experiments: A Hands-On Guide to Training and Inference](a6_practice_path.md) | Five sets of experiments, built from 5 PyTorch CPU scripts and 4 scripts that use only the standard library, plus three integrated projects | When verifying gradients, checkpoint resumption, KV caching, post-training, and inference scheduling locally, without downloading a model |
| [A.7 Engineering Practices for Open-Source Frameworks](a7_framework_recipes.md) | Workflow recipes for Transformers, PEFT, TRL, MLX LM, FSDP2, DeepSpeed, Megatron-Core, vLLM, and SGLang | When applying the same checks to real GPU training and serving load tests |
| [A.8 Core Concept Self-Check and Common Misconceptions](a8_interview_map.md) | Self-check questions and frequent misconceptions, each mapped to a section of the book | After reading, to test your understanding and catch plausible but incorrect conclusions |
| [A.9 Framework Implementation and Configuration Reference](a9_impl_reference.md) | Class names, configuration keys, launch arguments, and version-specific implementation details moved from the main text | When reading open-source code or tracking down configuration differences |

A.6 and A.7 specify what each experiment requires, how to judge the results, and what the experiment cannot establish.
