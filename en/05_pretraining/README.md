# Chapter 5: Pretraining: Why Predicting the Next Word Helps Models Acquire Knowledge

How does predicting the next token during pretraining teach a language model grammar, facts, and reasoning?

Pretraining minimizes cross-entropy on a corpus within a compute budget. The objective determines what is minimized, scaling laws guide the allocation of compute between parameters and data, and the data pipeline determines corpus quality. Reducing loss across all contexts requires modeling the processes that produce text; grammar, facts, and reasoning are by-products of this compression. The objective rewards agreement with the corpus rather than truth, which also sets its limits.

Data and allocation choices matter a great deal. DCLM used model scoring to select a high-quality subset of Common Crawl. A 7B model trained on 2.6 trillion of its tokens reached 64% on MMLU, close to the 66% of Llama 3 8B, with 1/6.6 of the training compute. At a similar compute budget, Chinchilla (70B parameters, 1.4 trillion tokens) outperformed Gopher (280B parameters, 300 billion tokens) across downstream tasks.

This chapter covers only objectives and data. [Chapter 6](../06_training_techniques/README.md) explains how gradient updates reduce the loss.

- [Section 5.1](5.1_autoregressive.md): How do we turn next-word prediction into an objective we can optimize? How do we calculate the loss for a sequence one position at a time? How does multi-token prediction let each position supervise several future tokens?
- [Section 5.2](5.2_masked_lm.md): What does filling in the blanks cost in exchange for bidirectional context? How are encoders pretrained today?
- [Section 5.3](5.3_encoder_decoder.md): The encoder reads bidirectionally, and the decoder writes autoregressively. With both paradigms in one architecture, why did decoder-only models still prevail?
- [Section 5.4](5.4_data_scaling.md): Given a compute budget, how should we allocate it between parameters and data? How do inference costs and mixture-of-experts models change the answer? How should repeated data be counted?
- [Section 5.5](5.5_data_pipeline.md): How do raw web pages become a training corpus through extraction, filtering, deduplication, model scoring, and mixing? How do mid-training, annealing, and synthetic data fit in?
