# Chapter 1: From Sequence Modeling to the Transformer

How well does a model handle variable-length sequences and capture dependencies between distant positions? At what cost? To compare RNNs, CNNs, attention, and the Transformer, this chapter tracks both the total number of operations and the number of steps that must run in sequence. Each design choice in the Transformer addresses a limitation of an earlier model.

[Section 1.0](1.0_technology_map.md) shows how GPUs, clusters, training frameworks, inference engines, and agents fit together. It serves as a reference throughout the book. The remaining sections trace the development of sequence models.

- [Section 1.1](1.1_seq_challenge.md): A language model repeatedly predicts the next token. Computational efficiency has two dimensions, total computation and sequential steps, which can move in opposite directions.
- [Section 1.2](1.2_rnn_cnn_limits.md): RNNs suffer from signal decay through repeated multiplication and from strictly sequential execution. The additive path in an LSTM mitigates only the first problem. Convolutions can run in parallel, but information from two distant positions must pass through many layers before it can interact.
- [Section 1.3](1.3_attention_birth.md): The Seq2Seq bottleneck is a matter of timing, not capacity. Attention defers the decision about where to read until decoding, reducing the path length to 1 at the cost of retaining every state the decoder can read.
- [Section 1.4](1.4_transformer_idea.md): Removing recurrence allows parallel training, but generation remains sequential. A layer requires $$24nd^2 + 2n^2d$$ operations. At typical sequence lengths, this is no less computation than a recurrent network requires. The speedup comes from a constant number of sequential steps.
- [Section 1.5](1.5_milestones.md): Subsequent progress came from pretraining, scaling laws, and six shifts in how models are used and how systems are built. Only a few components of the architecture itself changed.

[Chapter 2](../02_attention/README.md) develops the mathematics of self-attention.
