# Chapter 4: Design Principles of Positional Encoding

[Chapter 3](../03_components/3.3_position_encoding.md) showed that unmasked self-attention is permutation equivariant. Where can a model introduce information about order? Sinusoidal and learned encodings add it to embeddings. RoPE rotates each layer’s queries and keys. ALiBi and T5 add a bias to attention scores. NoPE omits explicit positional encoding altogether.

How well does each method work beyond the training length? The answer depends on what training covered. Low-frequency sinusoidal dimensions, rarely used rows of a position table, and low-frequency RoPE pairs that never complete a full rotation all illustrate this limit. Many models use RoPE and extend the context by combining a large base with further training on longer sequences.

- [Section 4.1](4.1_sinusoidal.md): Why use sinusoids? How do we prove that a linear transformation can represent relative distance, and how much of this property survives in actual attention?
- [Section 4.2](4.2_learnable.md): Learning position vectors adds almost no parameters. Where does the cost lie?
- [Section 4.3](4.3_rope.md): RoPE rotates each vector based solely on its absolute position. Why does the score depend only on relative distance? Why does extrapolation still fail, and how can we extend the context length?
- [Section 4.4](4.4_alibi_others.md): What do we gain and lose by incorporating position directly into the scores or by omitting it altogether?
