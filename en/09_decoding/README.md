# Chapter 9: Decoding Strategies: How Models Generate Text

A forward pass produces a row of scores, or logits. Decoding converts them into a token in six stages. It applies constraints and biases, imposes penalties, adjusts the temperature, truncates the distribution, selects a token, and checks whether to stop. The next step conditions on the selected token.

The same scores can lead to very different text. In one machine translation experiment, exact search found that the most probable output was an empty string for more than half the sentences. The same sampling parameters give different distributions in engines with different default orders. Even at temperature 0, numerical differences caused by changing batch sizes can split one prompt into dozens of distinct outputs.

Greedy decoding, beam search, sampling, and constrained decoding each affect a specific stage. Test-time scaling repeats or extends the process. Diffusion language models relax the requirement to generate one token at a time from left to right. Comparing the two approaches helps distinguish the costs inherent in generation from those specific to autoregressive decoding.

This chapter addresses six questions:

- As the model generates text one token at a time, what does it recompute at each step, and what does it reuse? ([Section 9.1](9.1_autoregressive_decode.md))
- Why doesn’t choosing the most probable token at each step guarantee the best sentence overall? ([Section 9.2](9.2_greedy_beam.md))
- Once we reintroduce randomness, how should we set thresholds to balance diversity and quality? ([Section 9.3](9.3_sampling.md))
- If sampling relies solely on probabilities, how can we guarantee valid JSON output? ([Section 9.4](9.4_constrained.md))
- Can spending more compute on decoding improve reasoning? ([Section 9.5](9.5_test_time_scaling.md))
- Must generation proceed from left to right, one token at a time? ([Section 9.6](9.6_diffusion_lm.md))

The cost analyses in Sections 9.5 and 9.6 use two concepts: memory-bound execution and the ridge point. [Section 3.8.8](../03_components/3.8_gpt_inference_flow.md) introduced the intuition. For a single request, each decode step reads the weights once to compute just one row. GPU memory bandwidth determines how long the step takes, leaving much of the compute capacity idle. [Chapter 10](../10_inference_optimization/README.md) gives formal definitions and derivations. You can read these two sections without reading Chapter 10 first.
