# Chapter 3: Core Components of the Transformer

A large language model does one thing at a time. It reads the text so far and assigns a probability to each candidate for the next token. A token is the smallest unit of text the model processes, and for now you can think of it as a word. Every component of the Transformer contributes to this task, and all of them share one main path. Each position holds a vector of fixed width. Each layer reads the vector, computes a correction, and adds it back. This main path is called the **residual stream**.

Take “2 + 3 =” as an example. The tokenizer splits it into tokens, and the embedding layer turns each token into a list of numbers, or a vector. Attention lets the position of “=” read the 2, +, and 3 before it. The feedforward network then processes what that position has gathered. After several layers, the model uses the vector at the last position to score every candidate in the vocabulary and selects “5.” Residual connections and normalization leave this division of labor unchanged. They make it possible to train dozens of stacked layers. This chapter explains what each component receives, what it computes, and why the model needs it.

The sections follow the flow of information. The last two assemble the components into a full model and run it from start to finish.

- [Section 3.1](3.1_tokenization.md): How is text split into tokens, and why does the split affect cost, arithmetic, and performance across languages?
- [Section 3.2](3.2_embedding.md): How does a token become a vector, and how does the final vector become scores for candidate tokens?
- [Section 3.3](3.3_position_encoding.md): Why must the model be told the order of words, and where does position information enter?
- [Section 3.4](3.4_feedforward.md): How does the feedforward network process each position, and why does it hold most of a layer’s parameters?
- [Section 3.5](3.5_residual.md): Why does each layer write only a correction, and how do we control the size of the values as depth increases?
- [Section 3.6](3.6_layer_norm.md): How does normalization give each layer inputs on a stable scale, and why does its placement matter?
- [Section 3.7](3.7_full_architecture.md): Connect the components into a complete model, then calculate its parameter count, computational cost, and memory requirements from a configuration file.
- [Section 3.8](3.8_gpt_inference_flow.md): Work through “What is 2 + 3?” from input to answer with a model small enough to calculate by hand.

This chapter assumes that you can multiply matrices and have read about attention in [Chapter 2](../02_attention/README.md). On a first reading, you can start with Section 3.8 for an overview and then return to Section 3.1. Leave the derivations and memory calculations for a second pass.
