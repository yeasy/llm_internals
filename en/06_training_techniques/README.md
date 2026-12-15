# Chapter 6: Principles of Training Techniques

Once the pretraining objective and architecture are set, the next challenge is efficient convergence. Adam moves each parameter by an amount on the order of the learning rate $$\eta$$ per step. The upper bound on the relative step size depends only on $$\beta$$. A learning rate schedule varies the step size over time. Gradient clipping and constraints on logits protect the optimizer state and keep numerical values within range.

The timescale of weight decay, $$1/(\eta\lambda)$$, and the way μP scales the learning rate with model width also affect update size. Batch size and sequence length determine how much data each step processes and how much GPU memory it requires.

The chapter addresses four questions. Passages marked “Advanced” discuss implementation details or draw on material from [Chapter 7](../07_distributed_training/README.md) onward. They are optional on a first reading.

- [Section 6.1](6.1_loss_optimizer.md) — How does the loss translate into a parameter update? Why has Adam been the default optimizer, and which alternatives are challenging it?
- [Section 6.2](6.2_lr_schedule.md) — If Adam adapts the step size for each parameter, why does the global learning rate still need warmup and decay?
- [Section 6.3](6.3_regularization.md) — Even with a well-tuned learning rate, anomalous batches can corrupt Adam’s state and logits can drift as weight norms change. How can training remain numerically stable?
- [Section 6.4](6.4_batch_sequence.md) — What determines the upper bound on effective batch size? How should we choose a batch size, and how does sequence length affect compute and memory requirements?
