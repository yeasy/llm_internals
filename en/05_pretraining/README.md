# Chapter 5: Pretraining: Why Predicting the Next Word Helps Models Acquire Knowledge

How does predicting the next token during pretraining teach a language model grammar, facts, and reasoning?

Pretraining minimizes cross-entropy on a corpus within a compute budget. Autoregressive models, masked language models, and encoder–decoders differ in which positions contribute to the loss and what context each position can use. Scaling laws guide the allocation of compute between model size and data volume. The data pipeline shapes corpus quality. Reducing loss across many contexts requires learning the processes that produce text. A model acquires knowledge in the process, but the objective rewards agreement with the corpus and cannot guarantee truth. A common approach trains a decoder-only model autoregressively on filtered, scored, and deduplicated text. Expected serving volume helps determine training duration.

This chapter covers only objectives and data. [Chapter 6](../06_training_techniques/README.md) explains how gradient updates reduce the loss.

- [Section 5.1](5.1_autoregressive.md): How do we turn next-word prediction into an objective we can optimize? How do we calculate the loss for a sequence one position at a time? How does multi-token prediction extend supervision further ahead and provide a native draft head?
- [Section 5.2](5.2_masked_lm.md): What does filling in the blanks cost in exchange for bidirectional context? How are encoders pretrained today?
- [Section 5.3](5.3_encoder_decoder.md): The encoder reads bidirectionally, and the decoder writes autoregressively. With both paradigms in one architecture, why did decoder-only models still prevail?
- [Section 5.4](5.4_data_scaling.md): Given a compute budget, how should we allocate it between parameters and data? How flat is the loss curve near the optimum? How does accounting for inference costs change the answer?
- [Section 5.5](5.5_data_pipeline.md): How do raw web pages become a collection of tokens suitable for training? Which step has the greatest impact? Why can aggressive deduplication go too far? How do mid-training, multistage annealing, and synthetic data fit in?
