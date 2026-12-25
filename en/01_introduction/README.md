# Chapter 1: From Sequence Modeling to the Transformer

Three questions help us judge an architecture for sequences. Can it accept input of any length? Can it relate positions that are far apart? Is the computation affordable? The cost of computation has two parts: the total amount of work and the number of steps that must wait for the previous one.

The Transformer wins on the last of these. On WMT 2014 English-to-German translation, Transformer base scored 2.7 BLEU points higher than GNMT at about one-seventh of the training cost, estimated from GPU time. Its layers do no less computation than recurrent layers of the same width. They are faster because training can process all positions together, and the GPU no longer waits on each position in turn.

The chapter begins with a map of the technology, then applies the three questions to each generation of models in chronological order.

- [Section 1.0](1.0_technology_map.md): From GPUs to agents, which layer does each technology belong to? Skim it on a first reading and return to it as needed.
- [Section 1.1](1.1_seq_challenge.md): What does a language model predict, and how do we measure how well it predicts?
- [Section 1.2](1.2_rnn_cnn_limits.md): Why do RNNs struggle with distant words, and why are they slow? What do LSTMs and CNNs each solve?
- [Section 1.3](1.3_attention_birth.md): What goes wrong when a whole sentence is compressed into one vector, and how does attention avoid it?
- [Section 1.4](1.4_transformer_idea.md): Without recurrence, where do the parameters and computation go? Why can training run in parallel while generation proceeds one token at a time?
- [Section 1.5](1.5_milestones.md): What were the key steps from a translation model to today's large language models?

[Chapter 2](../02_attention/README.md) covers the computation of self-attention and multi-head attention.
