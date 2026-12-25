# Chapter 2: Why Attention Is Central to the Transformer

**Attention lets each position read directly from any position it needs, at the cost of scoring every pair of positions.** A pronoun such as “she” must be matched with a name that came earlier, and a verb with its subject. An RNN can only pass information along one step at a time. Attention instead scores the positions, turns the scores into weights, and adds up the content according to those weights.

The number of scores grows with the square of the sequence length. When a naive implementation trains a 6.7B model, a single sequence of length 4K needs 32 GiB of GPU memory just to store them.

This chapter starts with how a single scoring operation works, moves on to multiple heads and masks, and ends with the costs.

- [Section 2.1](2.1_qkv_intuition.md): Why can the inputs not be scored directly, and what does each of the query, key, and value projections do?
- [Section 2.2](2.2_scaled_dot_product.md): Why are scores divided by $$\sqrt{d_k}$$, and why do longer sequences dilute the weights?
- [Section 2.3](2.3_multi_head.md): Why use multiple heads, how many should there be, and how can heads share keys and values to shrink the inference cache?
- [Section 2.4](2.4_self_cross_causal.md): Which sequence supplies the keys and values, how does a mask determine what each position can read, and why does a causal mask make caching possible?
- [Section 2.5](2.5_complexity_limits.md): Where do the costs arise in training and in inference, and which limitations can better hardware not remove?

On a first reading, you can skip the boxes marked “Advanced.”

Starting in this chapter, we use row-vector notation throughout (see [Section 2.1.2](2.1_qkv_intuition.md)) and count operations according to the convention in [Section 1.4.5](../01_introduction/1.4_transformer_idea.md).
