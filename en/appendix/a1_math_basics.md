## A.1 Notation and Core Mathematical Reference

This appendix defines the symbols, tensor shapes, and units used throughout the book. It also collects the derivations the chapters return to, covering matrix computation, two-dimensional rotation, information theory, and numerical stability. Where a chapter needs one of these results, it states the conclusion directly, and you can check the full derivation here.

### A.1.1 Symbols and Units

**Row vectors and weight shapes.** By default, the hidden representation of a single token is a row vector $$x \in \mathbb{R}^{1 \times d}$$, and a sequence of length $$T$$ is a matrix $$X \in \mathbb{R}^{T \times d}$$. A linear projection without bias is written $$y = xW$$, or $$Y = XW$$ in batched form, and the weight matrix has shape `[in, out]`. PyTorch’s `nn.Linear(in_features, out_features)` stores the transpose, with shape `[out, in]`, and computes $$xW^\top$$ in the forward pass. The chapters use `[in, out]` when tracing data flow. Where they compare against tensor shapes in framework source code, the relevant entry and [A.9](a9_impl_reference.md) say so explicitly.

**Units for storage and compute.** The book distinguishes decimal from binary prefixes and an amount of computation from a computation rate:

- **Decimal prefixes** (`KB`, `MB`, `GB`, `TB`, in steps of $$10^3$$) apply to hardware specifications, such as the H100 memory bandwidth of `3.35 TB/s`, to rough estimates of parameter bytes, and to PCIe and NVLink transfer rates.
- **Binary prefixes** (`KiB`, `MiB`, `GiB`, `TiB`, in steps of $$2^{10} = 1{,}024$$) apply to exact tensor memory, KV cache budgets per token, and memory fragmentation. For example, `1 GiB = 1.07374 GB`.
- **Amount and rate of computation**. `FLOPs` (plural) is the **total number of floating-point operations** in one forward pass or training run, such as the $$2MNK$$ operations in one matrix multiplication. `FLOP/s`, along with `TFLOP/s` and `PFLOP/s`, is the **rate** at which hardware performs them. The chapters also write it as FLOPS or FLOPs/s.

The following table lists the core symbols shared across chapters, with typical values from Llama 3 8B:

| Symbol | Meaning | Typical value in Llama 3 8B | Main chapters |
| --- | --- | ---: | --- |
| $$d$$ or $$d_{\text{model}}$$ | Hidden width of the residual stream | 4,096 | Chapters 1–4, 7, 13, 14 |
| $$d_h$$ (or $$d_k, d_v$$) | Dimension of a single attention head | 128 | Chapters 2–4, 6, 10, 14 |
| $$d_{ff}$$ | Intermediate width of the FFN, or of a single MoE expert | 14,336 | Chapters 1, 3, 13 |
| $$n_h$$ | Number of query heads | 32 | Chapters 2, 3, 13 |
| $$n_{kv}$$ | Number of key/value heads | 8 | Chapters 2, 7, 10 |
| $$L$$ | Number of Transformer layers (decoder blocks) | 32 | Chapters 1, 3, 5–7, 10, 13 |
| $$n$$, $$T$$, or $$s$$ | Sequence length in tokens, following the notation of the papers each chapter cites | 8,192 (131,072 in Llama 3.1) | Chapters 1–5, 7, 8, 10, 14 |
| $$V$$ or $$n_{\text{vocab}}$$ | Vocabulary size | 128,256 | Chapters 1, 3, 5, 6, 9, 13 |
| $$N$$ | Parameter count (for MoE, distinguish total $$N_{\text{total}}$$ from active $$N_{\text{active}}$$) | 8.03B | Chapters 5, 7, 13 |
| $$P$$ | Degree of parallelism (GPU count for data, tensor, pipeline, or sequence parallelism) | Depends on the cluster | Chapters 7, 14 |
| $$D$$ | Total tokens in the training corpus | 15T | Chapters 5, 13 |
| $$B$$ | Batch size (sequences per batch) | Depends on the workload | Chapters 6, 7, 10, 11 |
| $$b_{\text{elem}}$$ | Bytes per tensor element (4 for FP32, 2 for BF16/FP16, 1 for FP8) | 2 (BF16) | Chapter 10 |

Table A.1-1: Core symbols and typical values. A few sections redefine a symbol to follow the original paper, such as $$N$$ for the number of positions in A.6.2. In those cases, the definition in that section applies.

### A.1.2 Linear Algebra, Matrix Calculus, and Low-Rank Decomposition

**Exact FLOPs of matrix multiplication.** Let $$A \in \mathbb{R}^{M \times K}$$ and $$B \in \mathbb{R}^{K \times N}$$. Each element $$C_{ij} = \sum_{k=1}^{K} A_{ik} B_{kj}$$ of the product $$C = AB \in \mathbb{R}^{M \times N}$$ takes $$K$$ multiplications and $$K - 1$$ additions. Counting this as about $$2K$$ floating-point operations, the full multiplication costs

$$
\mathrm{FLOPs}(A_{M \times K} B_{K \times N}) = 2MNK.
$$

Consider a single linear projection $$Y = XW$$, with $$X \in \mathbb{R}^{T \times d_{\text{in}}}$$, $$W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$$, and $$P_W = d_{\text{in}} d_{\text{out}}$$ parameters. The forward pass takes $$2 T P_W$$ FLOPs. The backward pass computes the input gradient $$\frac{\partial \mathcal{L}}{\partial X} = \frac{\partial \mathcal{L}}{\partial Y} W^\top$$ and the weight gradient $$\frac{\partial \mathcal{L}}{\partial W} = X^\top \frac{\partial \mathcal{L}}{\partial Y}$$. Each takes $$2 T P_W$$ FLOPs, for a total of $$4 T P_W$$. Ignoring the quadratic attention-score term and normalization, one forward and backward pass costs about $$6 N_{\text{active}} T$$. Over a training set of $$D$$ tokens, this becomes the $$6ND$$ estimate used in Chapters 5, 7, and 13.

**Vector and matrix norms.** For a vector $$x \in \mathbb{R}^d$$, the Euclidean ($$\ell_2$$) norm is $$\|x\|_2 = \sqrt{\sum_i x_i^2}$$. For a matrix $$W \in \mathbb{R}^{m \times n}$$, the book uses two norms:

- **Frobenius norm**: $$\|W\|_F = \sqrt{\sum_{i,j} W_{ij}^2} = \sqrt{\operatorname{tr}(W^\top W)} = \sqrt{\sum_k \sigma_k^2}$$. It equals the $$\ell_2$$ norm of the flattened matrix and appears in the analysis of gradient clipping and AdamW weight decay.
- **Spectral norm** (operator 2-norm): $$\|W\|_2 = \max_{\|x\|_2 = 1} \|Wx\|_2 = \sigma_{\max}(W)$$. It equals the largest singular value of $$W$$ and measures how much the linear layer can stretch a vector in the worst direction. The Muon optimizer in Chapter 6 uses Newton–Schulz iterations to approximately orthogonalize the momentum matrix. The singular values of the update all end up close to 1, which bounds its spectral norm.

**Singular value decomposition and LoRA’s low-rank updates.** Any real matrix $$W \in \mathbb{R}^{m \times n}$$ can be decomposed as $$W = U \Sigma V^\top$$, where $$U \in \mathbb{R}^{m \times m}$$ and $$V \in \mathbb{R}^{n \times n}$$ are orthogonal and the diagonal of $$\Sigma$$ holds the nonnegative singular values in descending order, $$\sigma_1 \ge \sigma_2 \ge \cdots \ge \sigma_{\min(m,n)} \ge 0$$. By the Eckart–Young theorem, keeping the first $$r$$ singular values gives $$W_r = \sum_{k=1}^r \sigma_k u_k v_k^\top$$, the best rank-$$r$$ approximation in both the Frobenius and spectral norms.

LoRA in Chapter 8 does not apply SVD to the frozen base weights. It parameterizes the update directly as the product of two low-rank factors. Under the book’s row-vector convention, $$y = x(W_0 + \Delta W)$$ with $$W_0 \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$$. Let $$A \in \mathbb{R}^{d_{\text{in}} \times r}$$ and $$B \in \mathbb{R}^{r \times d_{\text{out}}}$$, where $$r \ll \min(d_{\text{in}}, d_{\text{out}})$$. Then

$$
\Delta W = \frac{\alpha}{r} A B, \qquad \operatorname{rank}(\Delta W) \le r.
$$

Under the column-vector, transposed-weight convention of PyTorch’s `nn.Linear`, where $$W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$$, the factors are $$A_{\text{pt}} \in \mathbb{R}^{r \times d_{\text{in}}}$$ and $$B_{\text{pt}} \in \mathbb{R}^{d_{\text{out}} \times r}$$. The update is $$\frac{\alpha}{r} B_{\text{pt}} A_{\text{pt}}$$, the transpose of the expression above. Initialization sets $$B = 0$$ so that $$\Delta W = 0$$ at the start. In the first backward pass, the gradient with respect to $$A$$ is therefore $$\frac{\partial \mathcal{L}}{\partial A} = \frac{\alpha}{r} X^\top \frac{\partial \mathcal{L}}{\partial Y} B^\top = 0$$, and only $$B$$ changes in the first step.

**Jacobians of softmax, LayerNorm, and RMSNorm.**

1. **Softmax and cross-entropy**. Let $$p_i = \operatorname{softmax}(z)_i = \frac{e^{z_i}}{\sum_k e^{z_k}}$$. For any scalar $$c$$, $$\operatorname{softmax}(z + c\mathbf{1}) = \operatorname{softmax}(z)$$, so softmax is invariant to translation. Taking partial derivatives gives the elements of the Jacobian:

$$
\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j), \qquad \delta_{ij} = \begin{cases} 1, & i = j, \\ 0, & i \ne j. \end{cases}
$$

When the loss is the cross-entropy $$\mathcal{L} = -\sum_i y_i \ln p_i$$ against a one-hot target $$y$$, the chain rule gives

$$
\frac{\partial \mathcal{L}}{\partial z_j} = -\sum_i \frac{y_i}{p_i} p_i(\delta_{ij} - p_j) = p_j \sum_i y_i - y_j = p_j - y_j.
$$

2. **RMSNorm and LayerNorm**. For a single token vector $$x \in \mathbb{R}^d$$, let $$\mu = \frac{1}{d}\sum_i x_i$$, $$\sigma^2 = \frac{1}{d}\sum_i (x_i - \mu)^2$$, and let the root mean square be $$\operatorname{RMS}(x) = \sqrt{\frac{1}{d}\sum_i x_i^2 + \epsilon}$$:

$$
\operatorname{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta, \qquad
\operatorname{RMSNorm}(x) = \gamma \odot \frac{x}{\operatorname{RMS}(x)}.
$$

Take RMSNorm as the example, with $$\gamma = \mathbf{1}$$, $$\hat{x} = x / r$$, and $$r = \operatorname{RMS}(x)$$. Given the upstream gradient $$g = \frac{\partial \mathcal{L}}{\partial \hat{x}}$$, the gradient passed back to $$x$$ is

$$
\frac{\partial \mathcal{L}}{\partial x} = \frac{1}{r}\left(g - \frac{g \cdot \hat{x}}{d}\,\hat{x}\right).
$$

When $$\epsilon$$ is negligible, $$\|\hat{x}\|_2^2 = d$$, and the expression says two things. The parentheses subtract the component of $$g$$ along $$\hat{x}$$, so the gradient passed back is orthogonal to $$x$$. The outer factor $$1/r$$ shows that when $$x$$ is multiplied by $$c$$, the output does not change and the gradient shrinks to $$1/c$$. The LayerNorm gradient also subtracts the mean of $$g$$, $$\frac{1}{d}\sum_i g_i$$, because adding a constant to every element of $$x$$ leaves the output unchanged.

### A.1.3 Two-Dimensional Rotation and Complex Numbers

Rotary position embeddings (RoPE) in Chapter 4 rest on the orthogonality and angle-addition rule of the two-dimensional rotation group $$\mathrm{SO}(2)$$. For an angle $$\theta \in \mathbb{R}$$, define the rotation matrix

$$
R(\theta) = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}.
$$

Expanding the trigonometric identities verifies three properties:

1. **Orthogonality (length preservation)**: $$R(\theta)^\top R(\theta) = I_2$$. For any two-dimensional vector $$u$$, $$\|R(\theta)u\|_2 = \|u\|_2$$, so adding position information does not change the length of a query or key.
2. **The transpose is the inverse rotation**: $$R(\theta)^\top = R(-\theta)$$.
3. **Angle addition**: $$R(\alpha) R(\beta) = R(\alpha + \beta)$$.

Rotate the query $$q \in \mathbb{R}^2$$ at position $$m$$ by $$m\theta$$ and the key $$k \in \mathbb{R}^2$$ at position $$n$$ by $$n\theta$$. In their inner product, the absolute positions cancel and only the relative position remains:

$$
\big(R(m\theta) q\big)^\top \big(R(n\theta) k\big) = q^\top R(m\theta)^\top R(n\theta) k = q^\top R\big((n - m)\theta\big) k.
$$

The same relationship is more compact in the complex plane. Write the two-dimensional vector $$(u_1, u_2)$$ as the complex number $$u_1 + i u_2$$. Left-multiplying by $$R(\theta)$$ is then the same as multiplying by the unit complex number $$e^{i\theta} = \cos\theta + i\sin\theta$$. The real inner product of two complex numbers is $$\operatorname{Re}(z_1 z_2^*)$$, so

$$
\operatorname{Re}\!\left[\big(q e^{im\theta}\big)\big(k e^{in\theta}\big)^*\right] = \operatorname{Re}\!\left[q k^* e^{i(m - n)\theta}\right].
$$

For head vectors $$q, k \in \mathbb{R}^{d_h}$$ with an even number of dimensions, split the $$d_h$$ dimensions into $$d_h/2$$ two-dimensional subspaces. Pair $$j$$, for $$j = 0, 1, \dots, d_h/2 - 1$$, gets the geometrically decreasing angular frequency $$\theta_j = b^{-2j / d_h}$$. The original paper uses the base $$b = 10{,}000$$, and Llama 3 raises it to $$500{,}000$$. The corresponding wavelength is $$\lambda_j = 2\pi / \theta_j$$. The full rotation matrix is a block-diagonal orthogonal matrix built from the blocks $$R(m\theta_j)$$, and the relative-position identity above holds in each of the $$d_h/2$$ subspaces.

### A.1.4 Information Theory, Probability, and Preference Modeling

**Entropy, cross-entropy, KL divergence, and perplexity.** Training of large language models uses the natural logarithm $$\ln$$, so the unit is the **nat**. To convert to **bits**, the usual unit in information theory, divide by $$\ln 2 \approx 0.6931$$, since $$\log_2 x = \ln x / \ln 2$$. Let $$p$$ be the true discrete distribution and $$q$$ the distribution predicted by the model:

$$
H(p) = -\sum_x p(x)\ln p(x), \qquad
H(p, q) = -\sum_x p(x)\ln q(x),
$$

$$
D_{\mathrm{KL}}(p \| q) = \sum_x p(x)\ln\frac{p(x)}{q(x)} = H(p, q) - H(p).
$$

This decomposition shows that when the data distribution $$p$$ is fixed, minimizing the cross-entropy $$H(p, q)$$ is equivalent to minimizing the forward KL divergence $$D_{\mathrm{KL}}(p \| q)$$. The loss can never fall below $$H(p)$$. For a sequence of length $$T$$, the average cross-entropy per token is $$\bar{\mathcal{L}} = -\frac{1}{T}\sum_{t=1}^T \ln q(x_t \mid x_{<t})$$. Its exponential is the **perplexity** (PPL):

$$
\mathrm{PPL} = \exp(\bar{\mathcal{L}}) = \left(\prod_{t=1}^T \frac{1}{q(x_t \mid x_{<t})}\right)^{1/T}.
$$

You can read PPL as the number of equally likely options the model effectively faces at each step. PPL = 10 means that the model’s average uncertainty per step equals that of a random guess among 10 equally likely tokens.

**Gibbs’ inequality and the asymmetry of forward and reverse KL.** From $$\ln u \le u - 1$$, with equality if and only if $$u = 1$$, we obtain **Gibbs’ inequality**:

$$
D_{\mathrm{KL}}(p \| q) = -\sum_x p(x)\ln\frac{q(x)}{p(x)} \ge -\sum_x p(x)\left(\frac{q(x)}{p(x)} - 1\right) = 0,
$$

with equality if and only if $$p(x) = q(x)$$ for every $$x$$. KL divergence is not symmetric. In general, $$D_{\mathrm{KL}}(p \| q) \ne D_{\mathrm{KL}}(q \| p)$$, and optimizing the two directions gives different distributions:

- **Forward KL**, $$D_{\mathrm{KL}}(p \| q)$$, is also called mode-covering or mean-seeking. The true distribution $$p(x)$$ sets the weights. Wherever $$p(x) > 0$$ but $$q(x) \to 0$$, the penalty $$p(x)\ln\frac{p(x)}{q(x)}$$ goes to $$+\infty$$. The model must therefore cover every mode of $$p$$. If it is not expressive enough, some probability also lands in the low-density regions between modes. Pretraining with cross-entropy and offline white-box distillation optimize forward KL by default.
- **Reverse KL**, $$D_{\mathrm{KL}}(q \| p)$$, is also called mode-seeking. The model distribution $$q(x)$$ sets the weights. Wherever $$p(x) \approx 0$$, the model must drive $$q(x) \to 0$$, or the cost diverges. Where $$p(x) > 0$$, the model can concentrate on one or two high-probability peaks and give up the other modes. The policy regularizer in RLHF, $$D_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$$ in Chapter 8, and on-policy distillation methods such as MiniLLM in Chapter 10 all use reverse KL to keep the model away from regions where the reference distribution has very low probability.

**The Bradley–Terry preference model and its link to DPO.** Given a prompt $$x$$ and two candidate responses $$(y_w, y_l)$$, where $$y_w$$ is preferred to $$y_l$$, the **Bradley–Terry model** assumes a latent scalar reward $$r(x, y)$$. A logistic function of the reward difference gives the probability of winning:

$$
P(y_w \succ y_l \mid x) = \sigma\!\big(r(x, y_w) - r(x, y_l)\big) = \frac{1}{1 + \exp\big(-(r(x, y_w) - r(x, y_l))\big)}.
$$

The policy objective of RLHF in Chapter 8 trades reward maximization against a reverse KL penalty relative to the reference policy $$\pi_{\text{ref}}$$:

$$
\max_{\pi} \; \mathbb{E}_{y \sim \pi(\cdot \mid x)}\big[r(x, y)\big] - \beta\, D_{\mathrm{KL}}\!\big(\pi(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big).
$$

Equivalently, minimize $$D_{\mathrm{KL}}\!\left(\pi(\cdot \mid x) \,\Big\|\, \frac{1}{Z(x)}\pi_{\text{ref}}(\cdot \mid x)\exp\!\big(\frac{1}{\beta}r(x, y)\big)\right) - \ln Z(x)$$, where the partition function $$Z(x) = \sum_y \pi_{\text{ref}}(y \mid x)\exp\!\big(\frac{1}{\beta}r(x, y)\big)$$ does not depend on $$\pi$$. By Gibbs’ inequality, the unique optimal policy is

$$
\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x)\exp\!\left(\frac{1}{\beta} r(x, y)\right).
$$

Take the logarithm of both sides and solve for the implicit reward:

$$
r(x, y) = \beta \ln\frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \ln Z(x).
$$

Substitute this into the Bradley–Terry preference probability. For the same prompt $$x$$, the two $$\beta \ln Z(x)$$ terms cancel. The result is the negative log-likelihood objective of DPO in [Section 8.3](../08_alignment/8.3_dpo.md), obtained without explicitly fitting a reward model or computing the partition function:

$$
\mathcal{L}_{\mathrm{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\ln \sigma\!\left(\beta \ln\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \ln\frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right].
$$

### A.1.5 Numerical Stability, Roofline, and Quantization Basics

**The log-sum-exp trick and the online softmax recurrence.** Computing $$\ln\sum_{j=1}^K e^{z_j}$$ directly overflows to `inf` when some $$z_j$$ is large. The largest finite FP16 value is only $$65{,}504$$, and $$\ln 65{,}504 \approx 11.09$$. When every $$z_j$$ is very negative, all terms underflow to 0, giving $$\ln 0 = -\infty$$. Factor out the maximum $$m = \max_j z_j$$:

$$
\operatorname{LSE}(z) = \ln\sum_{j=1}^K e^{z_j} = m + \ln\sum_{j=1}^K e^{z_j - m}.
$$

Every exponent now satisfies $$z_j - m \le 0$$. The exponentials lie in $$(0, 1]$$, and at least one equals 1, so the sum can neither overflow nor underflow entirely.

A standard numerically safe softmax scans the data twice, first for $$m$$ and then for $$\ell = \sum_j e^{z_j - m}$$. Conventional attention implementations therefore write the full $$[T, T]$$ score matrix back to HBM. **Online softmax** (Milakov & Gimelshein, 2018) takes the local statistics $$(m_1, \ell_1)$$ and $$(m_2, \ell_2)$$ of two disjoint blocks $$S^{(1)}, S^{(2)}$$, where $$\ell_k = \sum_{j \in S^{(k)}} e^{z_j - m_k}$$, and merges them without loss into statistics for the whole:

$$
m_{\text{new}} = \max(m_1, m_2), \qquad
\ell_{\text{new}} = e^{m_1 - m_{\text{new}}} \ell_1 + e^{m_2 - m_{\text{new}}} \ell_2.
$$

Suppose the locally normalized outputs of the two blocks over the value matrix $$V$$ are $$o_1 = \ell_1^{-1} \sum_{j \in S^{(1)}} e^{z_j - m_1} v_j$$ and, likewise, $$o_2$$. The exact merged attention output is then

$$
o_{\text{new}} = \frac{e^{m_1 - m_{\text{new}}}\ell_1\, o_1 + e^{m_2 - m_{\text{new}}}\ell_2\, o_2}{\ell_{\text{new}}}.
$$

FlashAttention in [Section 10.3](../10_inference_optimization/10.3_flash_attention.md) is built on this identity. For each query, it reads $$K$$ and $$V$$ block by block and maintains the scalars $$(m, \ell)$$ and the row vector $$o$$, without writing the intermediate score matrix to HBM. In real arithmetic, the result equals standard softmax exactly. For a numerical check with no dependencies, see `examples/flash_attention_toy.py`.

**Arithmetic intensity and the Roofline ridge point.** The **arithmetic intensity** of a compute kernel is the ratio of its total floating-point operations to the total bytes it reads from and writes to off-chip memory (HBM):

$$
I = \frac{\text{FLOPs}}{\text{Bytes}} \quad (\text{unit: FLOP/byte}).
$$

Let the peak compute rate of the hardware be $$F_{\text{peak}}$$ (`FLOP/s`) and the peak HBM bandwidth be $$B_{\text{peak}}$$ (`byte/s`). The Roofline model gives the upper bound on performance:

$$
P_{\text{attain}} = \min\!\big(F_{\text{peak}},\; I \cdot B_{\text{peak}}\big), \qquad I^* = \frac{F_{\text{peak}}}{B_{\text{peak}}}.
$$

$$I^*$$ is the hardware’s **ridge point**. For the H100 SXM, the peak dense BF16 rate of the Tensor Cores, $$989\text{ TFLOP/s}$$, divided by $$3.35\text{ TB/s}$$ gives about $$295\text{ FLOP/byte}$$. When $$I < I^*$$, the kernel is **memory-bound** and its compute utilization is at most $$I / I^*$$. When $$I \ge I^*$$, it is **compute-bound**.

Consider a linear layer $$X_{M \times K} W_{K \times N}$$ with batch size (or token count) $$M$$ and $$b_{\text{elem}}$$ bytes per element. When $$M \ll K, N$$, as in a typical decode step, the reads of the input and the writes of the output are negligible next to the weights:

$$
I = \frac{2MNK}{b_{\text{elem}}(MK + KN + MN)} \approx \frac{2M}{b_{\text{elem}}}.
$$

With $$b_{\text{elem}} = 2$$ (BF16/FP16), $$I \approx M$$. The critical token count, or critical batch size, at which computation takes as long as reading the weights is therefore about equal to the ridge point $$I^*$$. W4A16 weight quantization reduces the weights to about $$0.5\text{ byte}$$ each. At the same batch size, arithmetic intensity rises to about $$4M$$, and the critical batch size falls to about $$I^*/4$$.

**Affine quantization and the signal-to-quantization-noise ratio.** Uniform integer quantization in [Section 10.4](../10_inference_optimization/10.4_quantization.md) maps a real number $$x$$ to a $$b$$-bit integer grid $$[q_{\min}, q_{\max}]$$. **Asymmetric affine quantization** introduces a scale $$s > 0$$ and an integer zero point $$z$$:

$$
q = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{x}{s}\right) + z,\; q_{\min},\; q_{\max}\right), \qquad \hat{x} = s(q - z)
$$

The integer ranges here include zero. For an all-zero group, set $$s = 1$$, $$z = 0$$, and $$q = 0$$ directly. For other groups, extend the calibration range to include zero by setting $$l = \min(0,x_{\min})$$ and $$u = \max(0,x_{\max})$$. Even for a constant nonzero group, $$u > l$$.

$$
s = \frac{u-l}{q_{\max}-q_{\min}},\qquad
z = \operatorname{clip}\!\left(\operatorname{round}\!\left(q_{\min}-\frac{l}{s}\right), q_{\min}, q_{\max}\right)
$$

**Symmetric quantization** uses signed integers with $$b \geq 2$$ bits and the same convention for all-zero groups. For other groups, it fixes $$z = 0$$ and sets $$s = \frac{\max|x|}{2^{b-1} - 1}$$, so dequantization simplifies to $$\hat{x} = s q$$. This avoids the zero-point cross terms that appear when a matrix product is expanded, at the cost of wasting grid points on one side when the distribution is asymmetric.

If no input is clipped, the rounding error $$e = \hat{x} - x$$ is approximately uniform on $$[-s/2, s/2]$$. Its mean squared error, the quantization noise power, is

$$
\mathbb{E}[e^2] = \frac{1}{s}\int_{-s/2}^{s/2} u^2\,du = \frac{s^2}{12}.
$$

If the dynamic range of the signal fills all $$2^b$$ quantization intervals, the full-scale amplitude is $$A = 2^{b-1} s$$. The **signal-to-quantization-noise ratio** (SQNR) is

$$
\mathrm{SQNR}_{\mathrm{dB}} = 10\log_{10}\frac{\mathbb{E}[x^2]}{\mathbb{E}[e^2]} = 10\log_{10}\!\left(\frac{12\,\mathbb{E}[x^2]}{s^2}\right) \approx 6.02\, b + c,
$$

where the constant $$c$$ depends on the signal’s peak-to-average ratio. A full-scale uniform signal has $$c = 0$$, and a full-scale sine wave has $$c \approx 1.76\text{ dB}$$. Each additional bit raises SQNR by about $$6.02\text{ dB}$$, cutting the noise power to $$1/4$$. This also explains why the activation outliers in Section 10.4 are harmful. If one channel’s extreme outlier enlarges $$s$$ by a factor of 16, the noise power grows by $$16^2 = 256$$, as if the entire tensor had lost 4 bits of effective precision. Group-wise scaling and the scale migration in SmoothQuant both work by reducing $$s$$ to preserve the SQNR.
