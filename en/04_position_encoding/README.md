# Chapter 4: Design Principles of Positional Encoding

One idea runs through this chapter: **how far a position scheme can extrapolate is limited mainly by what training covered**. [Chapter 3](../03_components/3.3_position_encoding.md) showed that self-attention without a mask cannot tell the order of words, so position information has to be added separately. The methods behave very differently on overlong inputs. Sinusoidal encoding starts to degrade a few dozen tokens past the training length. A learned position table raises an error when the index is out of range. RoPE scores depend only on relative distance, yet direct extrapolation can still push perplexity above $$10^3$$. In each case, the part that fails is a set of frequencies or position rows that training never covered.

The chapter is organized by where position information enters the model: first an addition to the embeddings, then a rotation of each layer’s queries and keys, and finally a bias on the attention scores or no explicit position at all.

- [Section 4.1](4.1_sinusoidal.md): Why can sinusoidal encoding represent a relative shift as a linear transformation? How much of this property survives in real attention scores once the encoding enters the residual stream?
- [Section 4.2](4.2_learnable.md): A learned position table adds few parameters. Where does its cost lie?
- [Section 4.3](4.3_rope.md): RoPE rotates each vector based solely on its absolute position. Why does the inner product depend only on relative distance? Why does extrapolation still fail, and how can we extend the context length?
- [Section 4.4](4.4_alibi_others.md): What do we gain and lose by writing distance directly into the attention scores (ALiBi, T5 bias) or by omitting it (NoPE and hybrids across layers)?
