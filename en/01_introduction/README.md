# Chapter 1: From Sequence Modeling to the Transformer

Three questions measure a sequence architecture. Can it accept input of any length? Can it relate positions at any distance? Is the computation affordable? Cost itself has two parts, total operations and the number of steps that must run in sequence. On WMT 2014 English-to-German translation, Transformer base scored 2.7 BLEU points higher than GNMT at about one-seventh of the training cost, estimated from GPU time. Its layers use no fewer operations than recurrent layers of the same width. The gain in speed comes from reducing sequential steps during training from $$O(n)$$ to $$O(1)$$, so the GPU no longer waits on each position in turn.

The chapter begins with a map of the technology, then applies these three criteria to each generation of sequence models in chronological order.

- [Section 1.0](1.0_technology_map.md) places the topics in this book on a layered map from GPUs to agents. Skim it on a first reading and return to it as needed.
- [Section 1.1](1.1_seq_challenge.md) defines the autoregressive objective and perplexity and separates computational efficiency into total operations and sequential steps.
- [Section 1.2](1.2_rnn_cnn_limits.md) examines repeated gradient multiplication and sequential execution in RNNs, the condition under which an LSTM's additive path helps, and the trade-off CNNs make between parallelism and a limited receptive field.
- [Section 1.3](1.3_attention_birth.md) shows that Seq2Seq compresses its input too early. Attention defers reading until decoding and shortens the path to $$O(1)$$.
- [Section 1.4](1.4_transformer_idea.md) breaks down the parameters of an attention-only architecture, derives the $$24nd^2 + 2n^2d$$ operations of a decoder-only layer, and explains why training is parallel while generation is sequential.
- [Section 1.5](1.5_milestones.md) covers pretraining, scaling laws, and six shifts in engineering since 2022, and explains why the Transformer prevailed.

[Chapter 2](../02_attention/README.md) covers the computation of self-attention and multi-head attention.
