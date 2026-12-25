# Chapter 6: Principles of Training Techniques

Even with the objective and architecture fixed, training can fail. Numbers can run out of control until the loss suddenly goes wrong, or a poorly chosen batch size can waste compute. **A large-scale pretraining recipe mainly controls the size of each update and the amount of noise in the gradient.** With Adam, for example, a single gradient 20 times the usual size affects updates for dozens of steps.

GPU memory is another limit. For GPT-3 6.7B, full-parameter training needs about 107 GB for model states, and activations for an 8K sequence take about 380 GB without optimization. The optimizer, learning rate, stabilization methods, and batch size all have to be chosen within these limits.

The chapter addresses four questions. Passages marked “Advanced” discuss implementation details or draw on material from [Chapter 7](../07_distributed_training/README.md) onward. They are optional on a first reading.

- [Section 6.1](6.1_loss_optimizer.md) — How does the loss translate into a parameter update? Why has Adam been the default optimizer, and which alternatives are challenging it?
- [Section 6.2](6.2_lr_schedule.md) — If Adam adapts the step size for each parameter, why does the global learning rate still need warmup and decay?
- [Section 6.3](6.3_regularization.md) — Even with a well-tuned learning rate, anomalous batches can corrupt Adam’s state and logits can drift as weight norms change. How can training remain numerically stable?
- [Section 6.4](6.4_batch_sequence.md) — What determines the upper bound on effective batch size? How should we choose a batch size, and how does sequence length affect compute and memory requirements?
