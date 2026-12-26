## A.1 全书符号表与核心数学参考

本附录统一全书的符号、张量形状与计量单位，并集中给出正文多次用到的推导，包括矩阵计算、二维旋转、信息论与数值稳定性。正文只给结论的地方，可在这里查完整算式。

### A.1.1 全书统一符号与单位约定

**行向量与权重形状约定。** 全书默认单个词元的隐藏表示为行向量 $$x \in \mathbb{R}^{1 \times d}$$，长度为 $$T$$ 的序列表示为矩阵 $$X \in \mathbb{R}^{T \times d}$$。不带偏置的线性投影统一写作 $$y = xW$$（批量形式 $$Y = XW$$），权重矩阵形状记为 `[in, out]`。PyTorch 的 `nn.Linear(in_features, out_features)` 内部将权重转置存放为 `[out, in]`、前向计算 $$xW^\top$$；正文分析数据流时用 `[in, out]`，对照框架源码张量形状时会在对应条目与 [A.9](a9_impl_reference.md) 中显式标明。

**存储容量与算力单位。** 全书区分十进制与二进制前缀，不混用“计算量”与“算力速率”：

- **十进制前缀**（`KB`、`MB`、`GB`、`TB`，进率 $$10^3$$）：用于硬件规格标称（如 H100 显存带宽 `3.35 TB/s`）、参数字节数粗算与 PCIe/NVLink 传输速率。
- **二进制前缀**（`KiB`、`MiB`、`GiB`、`TiB`，进率 $$2^{10} = 1{,}024$$）：用于精确张量显存、单词元 KV 缓存预算与显存碎片核算。例如 `1 GiB = 1.07374 GB`。
- **计算量与算力速率**：`FLOPs`（复数）表示一次前向或训练消耗的**总浮点运算次数**（如单次矩阵乘的 $$2MNK$$）；`FLOP/s`（及 `TFLOP/s`、`PFLOP/s`）表示硬件每秒能执行的**运算速率**，正文也写作 FLOPS 或 FLOPs/s。

下表汇总正文各章通用的核心符号及其在 Llama 3 8B 中的典型取值：

| 符号 | 含义 | Llama 3 8B 典型取值 | 主要出现章节 |
| --- | --- | ---: | --- |
| $$d$$ 或 $$d_{\text{model}}$$ | 残差流隐藏宽度 | 4,096 | 第 1–4、7、13、14 章 |
| $$d_h$$（或 $$d_k, d_v$$） | 单个注意力头的维度 | 128 | 第 2–4、6、10、14 章 |
| $$d_{ff}$$ | FFN（或单个 MoE 专家）中间层宽度 | 14,336 | 第 1、3、13 章 |
| $$n_h$$ | 查询（Query）注意力头数 | 32 | 第 2、3、13 章 |
| $$n_{kv}$$ | 键/值（Key/Value）注意力头数 | 8 | 第 2、7、10 章 |
| $$L$$ | Transformer 层数（解码器块数量） | 32 | 第 1、3、5–7、10、13 章 |
| $$n$$、$$T$$ 或 $$s$$ | 序列长度（词元数），各章沿用所引论文的写法 | 8,192（3.1 为 131,072） | 第 1–5、7、8、10、14 章 |
| $$V$$ 或 $$n_{\text{vocab}}$$ | 词表大小 | 128,256 | 第 1、3、5、6、9、13 章 |
| $$N$$ | 模型参数量（MoE 需区分总参 $$N_{\text{total}}$$ 与激活参 $$N_{\text{active}}$$） | 8.03B | 第 5、7、13 章 |
| $$P$$ | 并行度（数据、张量、流水线或序列并行卡数） | 视集群而定 | 第 7、14 章 |
| $$D$$ | 训练语料总词元数 | 15T | 第 5、13 章 |
| $$B$$ | 批大小（批内序列数） | 视负载而定 | 第 6、7、10、11 章 |
| $$b_{\text{elem}}$$ | 单个张量元素的存储字节数（FP32 为 4，BF16/FP16 为 2，FP8 为 1） | 2（BF16） | 第 10 章 |

表 A.1-1：全书核心符号约定与典型取值。个别小节沿用原论文记号、重新定义了符号（如 A.6.2 用 $$N$$ 表示位置数），以当节说明为准。

### A.1.2 线性代数、矩阵微积分与低秩分解

**矩阵乘法的精确 FLOPs。** 设 $$A \in \mathbb{R}^{M \times K}$$、$$B \in \mathbb{R}^{K \times N}$$，乘积 $$C = AB \in \mathbb{R}^{M \times N}$$ 的每个元素 $$C_{ij} = \sum_{k=1}^{K} A_{ik} B_{kj}$$ 需要 $$K$$ 次乘法与 $$K - 1$$ 次加法；按 $$2K$$ 次浮点运算近似，整次矩阵乘法的计算量为：

$$
\mathrm{FLOPs}(A_{M \times K} B_{K \times N}) = 2MNK.
$$

对单层线性投影 $$Y = XW$$（$$X \in \mathbb{R}^{T \times d_{\text{in}}}$$、$$W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$$，参数量 $$P_W = d_{\text{in}} d_{\text{out}}$$）：前向计算需 $$2 T P_W$$ 次 FLOPs；反向传播需分别计算对输入梯度 $$\frac{\partial \mathcal{L}}{\partial X} = \frac{\partial \mathcal{L}}{\partial Y} W^\top$$ 与对权重梯度 $$\frac{\partial \mathcal{L}}{\partial W} = X^\top \frac{\partial \mathcal{L}}{\partial Y}$$，各需 $$2 T P_W$$ 次 FLOPs，反向合计 $$4 T P_W$$。忽略注意力打分二次项与归一化开销，一次前向加反向的总计算量约为 $$6 N_{\text{active}} T$$（对整个训练集 $$D$$ 词元即为第 5、7、13 章常用的 $$6ND$$ 估算）。

**向量与矩阵范数。** 对向量 $$x \in \mathbb{R}^d$$，欧氏（$$\ell_2$$）范数为 $$\|x\|_2 = \sqrt{\sum_i x_i^2}$$。对矩阵 $$W \in \mathbb{R}^{m \times n}$$，全书用到两种矩阵范数：

- **Frobenius 范数**：$$\|W\|_F = \sqrt{\sum_{i,j} W_{ij}^2} = \sqrt{\operatorname{tr}(W^\top W)} = \sqrt{\sum_k \sigma_k^2}$$，等价于把矩阵展平后的 $$\ell_2$$ 范数，用于梯度裁剪与 AdamW 的权重衰减分析。
- **谱范数**（算子 2-范数）：$$\|W\|_2 = \max_{\|x\|_2 = 1} \|Wx\|_2 = \sigma_{\max}(W)$$，等于 $$W$$ 的最大奇异值。它刻画线性层在最坏方向上对向量模长的放大倍数；第 6 章的 Muon 优化器用 Newton–Schulz 迭代把动量矩阵近似正交化，使更新矩阵的奇异值都接近 1，从而约束每步更新的谱范数。

**奇异值分解与 LoRA 低秩更新。** 任意实矩阵 $$W \in \mathbb{R}^{m \times n}$$ 可分解为 $$W = U \Sigma V^\top$$，其中 $$U \in \mathbb{R}^{m \times m}$$、$$V \in \mathbb{R}^{n \times n}$$ 为正交矩阵，$$\Sigma$$ 对角线存放非负降序奇异值 $$\sigma_1 \ge \sigma_2 \ge \cdots \ge \sigma_{\min(m,n)} \ge 0$$。由 Eckart–Young 定理，保留前 $$r$$ 个奇异值得到的 $$W_r = \sum_{k=1}^r \sigma_k u_k v_k^\top$$ 是 Frobenius 范数与谱范数意义下最优的秩-$$r$$ 近似。

第 8 章的 LoRA 不对冻结基座权重做 SVD，而是将增量直接参数化为两个低秩因子之积。在全书行向量约定（$$y = x(W_0 + \Delta W)$$，$$W_0 \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$$）下，令 $$A \in \mathbb{R}^{d_{\text{in}} \times r}$$、$$B \in \mathbb{R}^{r \times d_{\text{out}}}$$（其中 $$r \ll \min(d_{\text{in}}, d_{\text{out}})$$），则：

$$
\Delta W = \frac{\alpha}{r} A B, \qquad \operatorname{rank}(\Delta W) \le r.
$$

若改用 PyTorch `nn.Linear` 的列向量/转置权重约定（$$W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$$），两因子记作 $$A_{\text{pt}} \in \mathbb{R}^{r \times d_{\text{in}}}$$、$$B_{\text{pt}} \in \mathbb{R}^{d_{\text{out}} \times r}$$，增量为 $$\frac{\alpha}{r} B_{\text{pt}} A_{\text{pt}}$$，与上式互为转置。初始化取 $$B = 0$$（使起点 $$\Delta W = 0$$），因此首步反向时对 $$A$$ 的梯度 $$\frac{\partial \mathcal{L}}{\partial A} = \frac{\alpha}{r} X^\top \frac{\partial \mathcal{L}}{\partial Y} B^\top = 0$$，第一步只有 $$B$$ 更新。

**Softmax、LayerNorm 与 RMSNorm 的雅可比。**

1. **Softmax 与交叉熵**：令 $$p_i = \operatorname{softmax}(z)_i = \frac{e^{z_i}}{\sum_k e^{z_k}}$$。对任意标量 $$c$$，$$\operatorname{softmax}(z + c\mathbf{1}) = \operatorname{softmax}(z)$$（平移不变性）。求偏导得雅可比矩阵元素：

$$
\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j), \qquad \delta_{ij} = \begin{cases} 1, & i = j, \\ 0, & i \ne j. \end{cases}
$$

当损失为独热目标 $$y$$ 的交叉熵 $$\mathcal{L} = -\sum_i y_i \ln p_i$$ 时，由链式法则：

$$
\frac{\partial \mathcal{L}}{\partial z_j} = -\sum_i \frac{y_i}{p_i} p_i(\delta_{ij} - p_j) = p_j \sum_i y_i - y_j = p_j - y_j.
$$

2. **RMSNorm 与 LayerNorm**：对单个词元向量 $$x \in \mathbb{R}^d$$，记 $$\mu = \frac{1}{d}\sum_i x_i$$、$$\sigma^2 = \frac{1}{d}\sum_i (x_i - \mu)^2$$，以及均方根 $$\operatorname{RMS}(x) = \sqrt{\frac{1}{d}\sum_i x_i^2 + \epsilon}$$：

$$
\operatorname{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta, \qquad
\operatorname{RMSNorm}(x) = \gamma \odot \frac{x}{\operatorname{RMS}(x)}.
$$

以 RMSNorm（暂令 $$\gamma = \mathbf{1}$$、$$\hat{x} = x / r$$、$$r = \operatorname{RMS}(x)$$）为例，给定上游梯度 $$g = \frac{\partial \mathcal{L}}{\partial \hat{x}}$$，回传到 $$x$$ 的梯度为：

$$
\frac{\partial \mathcal{L}}{\partial x} = \frac{1}{r}\left(g - \frac{g \cdot \hat{x}}{d}\,\hat{x}\right).
$$

$$\epsilon$$ 可以忽略时，$$\|\hat{x}\|_2^2 = d$$，这个式子有两层含义。括号内减去了 $$g$$ 沿 $$\hat{x}$$ 方向的分量，回传的梯度与 $$x$$ 正交；外侧因子 $$1/r$$ 说明，$$x$$ 放大 $$c$$ 倍时输出不变，梯度则缩小为 $$1/c$$。LayerNorm 的梯度还要减去 $$g$$ 的均值 $$\frac{1}{d}\sum_i g_i$$，对应输出在 $$x$$ 整体平移时不变。

### A.1.3 二维旋转与复数表示

第 4 章的旋转位置编码（RoPE）建立在二维欧氏旋转群 $$\mathrm{SO}(2)$$ 的正交性与加角律之上。对角度 $$\theta \in \mathbb{R}$$，定义二维旋转矩阵：

$$
R(\theta) = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}.
$$

用三角恒等式展开可验证三条性质：

1. **正交性（保长）**：$$R(\theta)^\top R(\theta) = I_2$$，因此对任意二维向量 $$u$$，$$\|R(\theta)u\|_2 = \|u\|_2$$，位置注入不改变查询或键的模长。
2. **转置即逆旋**：$$R(\theta)^\top = R(-\theta)$$。
3. **加角律**：$$R(\alpha) R(\beta) = R(\alpha + \beta)$$。

由此，将位置 $$m$$ 的查询 $$q \in \mathbb{R}^2$$ 与位置 $$n$$ 的键 $$k \in \mathbb{R}^2$$ 分别旋转 $$m\theta$$ 与 $$n\theta$$ 后求内积，绝对位置相消，只剩相对位置：

$$
\big(R(m\theta) q\big)^\top \big(R(n\theta) k\big) = q^\top R(m\theta)^\top R(n\theta) k = q^\top R\big((n - m)\theta\big) k.
$$

同一关系在复平面上更为紧凑。把二维向量 $$(u_1, u_2)$$ 写成复数 $$u_1 + i u_2$$，左乘 $$R(\theta)$$ 等价于乘以单位模复数 $$e^{i\theta} = \cos\theta + i\sin\theta$$。两个复数的实内积为 $$\operatorname{Re}(z_1 z_2^*)$$，于是：

$$
\operatorname{Re}\!\left[\big(q e^{im\theta}\big)\big(k e^{in\theta}\big)^*\right] = \operatorname{Re}\!\left[q k^* e^{i(m - n)\theta}\right].
$$

推广到偶数维头向量 $$q, k \in \mathbb{R}^{d_h}$$ 时，将 $$d_h$$ 维拆成 $$d_h/2$$ 个二维子空间，第 $$j$$ 对（$$j = 0, 1, \dots, d_h/2 - 1$$）赋予几何递减角频率 $$\theta_j = b^{-2j / d_h}$$（原始论文底数 $$b = 10{,}000$$，Llama 3 扩至 $$500{,}000$$），对应的波长为 $$\lambda_j = 2\pi / \theta_j$$。整体旋转矩阵是以各 $$R(m\theta_j)$$ 拼成的分块对角正交阵，全部 $$d_h/2$$ 对子空间各自满足上述相对位置恒等式。

### A.1.4 信息论、概率统计与偏好建模

**熵、交叉熵、KL 散度与困惑度。** 大语言模型训练统一采用自然对数 $$\ln$$（单位为 **nat**；若需换算为信息论常用的 **bit**，将结果除以 $$\ln 2 \approx 0.6931$$，即 $$\log_2 x = \ln x / \ln 2$$）。设真实离散分布为 $$p$$、模型预测分布为 $$q$$：

$$
H(p) = -\sum_x p(x)\ln p(x), \qquad
H(p, q) = -\sum_x p(x)\ln q(x),
$$

$$
D_{\mathrm{KL}}(p \| q) = \sum_x p(x)\ln\frac{p(x)}{q(x)} = H(p, q) - H(p).
$$

交叉熵分解表明：在数据分布 $$p$$ 固定时，最小化交叉熵 $$H(p, q)$$ 等价于最小化前向 KL 散度 $$D_{\mathrm{KL}}(p \| q)$$，且 $$H(p)$$ 是损失的下界。序列长度为 $$T$$ 时，平均每词元交叉熵 $$\bar{\mathcal{L}} = -\frac{1}{T}\sum_{t=1}^T \ln q(x_t \mid x_{<t})$$ 的指数即为**困惑度**（perplexity，PPL）：

$$
\mathrm{PPL} = \exp(\bar{\mathcal{L}}) = \left(\prod_{t=1}^T \frac{1}{q(x_t \mid x_{<t})}\right)^{1/T}.
$$

PPL 可以理解为每一步的等效候选数：PPL = 10 表示平均每步的不确定度相当于在 10 个等概率词元中随机猜测。

**Gibbs 不等式与前向/反向 KL 的不对称性。** 由 $$\ln u \le u - 1$$（当且仅当 $$u = 1$$ 取等），可得 **Gibbs 不等式**：

$$
D_{\mathrm{KL}}(p \| q) = -\sum_x p(x)\ln\frac{q(x)}{p(x)} \ge -\sum_x p(x)\left(\frac{q(x)}{p(x)} - 1\right) = 0,
$$

当且仅当对所有 $$x$$ 有 $$p(x) = q(x)$$ 时取零。KL 散度不满足对称性，$$D_{\mathrm{KL}}(p \| q) \ne D_{\mathrm{KL}}(q \| p)$$，两个方向优化出的分布也不同：

- **前向 KL**（$$D_{\mathrm{KL}}(p \| q)$$，又称覆盖型 / mean-seeking）：权重由真实分布 $$p(x)$$ 决定。只要某处 $$p(x) > 0$$ 而 $$q(x) \to 0$$，惩罚项 $$p(x)\ln\frac{p(x)}{q(x)} \to +\infty$$。模型因此要让概率质量覆盖 $$p$$ 的所有模态，表达能力不足时，模态之间的低密度区也会分到概率。预训练交叉熵与离线白盒蒸馏默认优化前向 KL。
- **反向 KL**（$$D_{\mathrm{KL}}(q \| p)$$，又称寻峰型 / mode-seeking）：权重由模型分布 $$q(x)$$ 决定。只要 $$p(x) \approx 0$$，模型就必须让 $$q(x) \to 0$$，否则代价发散；而在 $$p(x) > 0$$ 的区域，模型可以只集中在一两个高概率的峰上，放弃其余模态。第 8 章 RLHF 的策略正则项 $$D_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$$ 与第 10 章的在线策略蒸馏（MiniLLM 等）都用反向 KL，使模型避开参考分布概率很低的区域。

**Bradley–Terry 偏好模型与 DPO。** 给定提示 $$x$$ 与两条候选回答 $$(y_w, y_l)$$（$$y_w$$ 优于 $$y_l$$），**Bradley–Terry 模型**假设存在潜在标量奖励 $$r(x, y)$$，胜出概率由奖励差的 Logistic 函数给出：

$$
P(y_w \succ y_l \mid x) = \sigma\!\big(r(x, y_w) - r(x, y_l)\big) = \frac{1}{1 + \exp\big(-(r(x, y_w) - r(x, y_l))\big)}.
$$

第 8 章 RLHF 的策略优化目标是在奖励最大化与参考策略 $$\pi_{\text{ref}}$$ 的反向 KL 惩罚之间折中：

$$
\max_{\pi} \; \mathbb{E}_{y \sim \pi(\cdot \mid x)}\big[r(x, y)\big] - \beta\, D_{\mathrm{KL}}\!\big(\pi(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big).
$$

将目标改写为最小化 $$D_{\mathrm{KL}}\!\left(\pi(\cdot \mid x) \,\Big\|\, \frac{1}{Z(x)}\pi_{\text{ref}}(\cdot \mid x)\exp\!\big(\frac{1}{\beta}r(x, y)\big)\right) - \ln Z(x)$$，其中配分函数 $$Z(x) = \sum_y \pi_{\text{ref}}(y \mid x)\exp\!\big(\frac{1}{\beta}r(x, y)\big)$$ 与 $$\pi$$ 无关。由 Gibbs 不等式，唯一最优策略为：

$$
\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x)\exp\!\left(\frac{1}{\beta} r(x, y)\right).
$$

两端取对数反解出隐式奖励：

$$
r(x, y) = \beta \ln\frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \ln Z(x).
$$

将其代入 Bradley–Terry 偏好概率，同一提示 $$x$$ 下的两项 $$\beta \ln Z(x)$$ 相消，不必显式拟合奖励模型或计算配分函数，就得到 [8.3 节](../08_alignment/8.3_dpo.md)的 DPO 负对数似然目标：

$$
\mathcal{L}_{\mathrm{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\ln \sigma\!\left(\beta \ln\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \ln\frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right].
$$

### A.1.5 数值稳定性、Roofline 与量化基础

**Log-Sum-Exp 技巧与在线 Softmax 递推。** 直接计算 $$\ln\sum_{j=1}^K e^{z_j}$$ 在 $$z_j$$ 较大时上溢为 `inf`（FP16 最大有限数仅 $$65{,}504$$，$$\ln 65{,}504 \approx 11.09$$），在 $$z_j$$ 很负时全部下溢为 0 导致 $$\ln 0 = -\infty$$。提取最大值 $$m = \max_j z_j$$ 后写为：

$$
\operatorname{LSE}(z) = \ln\sum_{j=1}^K e^{z_j} = m + \ln\sum_{j=1}^K e^{z_j - m}.
$$

此时 $$z_j - m \le 0$$，各指数项落在 $$(0, 1]$$ 且至少有一项等于 1，既不会上溢，也不会全部下溢。

数值安全的标准 Softmax 要扫描两遍（先求 $$m$$，再求 $$\ell = \sum_j e^{z_j - m}$$），注意力的常规实现因此要把完整的 $$[T, T]$$ 分数矩阵写回 HBM。**在线 Softmax**（online softmax，Milakov & Gimelshein, 2018）将两段不交分块 $$S^{(1)}, S^{(2)}$$ 的局部统计量 $$(m_1, \ell_1)$$ 与 $$(m_2, \ell_2)$$（其中 $$\ell_k = \sum_{j \in S^{(k)}} e^{z_j - m_k}$$）无损合并为整段统计量：

$$
m_{\text{new}} = \max(m_1, m_2), \qquad
\ell_{\text{new}} = e^{m_1 - m_{\text{new}}} \ell_1 + e^{m_2 - m_{\text{new}}} \ell_2.
$$

进一步，若两块对值矩阵 $$V$$ 的局部归一化输出分别为 $$o_1 = \ell_1^{-1} \sum_{j \in S^{(1)}} e^{z_j - m_1} v_j$$ 与 $$o_2$$，则合并后的精确注意力输出满足：

$$
o_{\text{new}} = \frac{e^{m_1 - m_{\text{new}}}\ell_1\, o_1 + e^{m_2 - m_{\text{new}}}\ell_2\, o_2}{\ell_{\text{new}}}.
$$

[10.3 节](../10_inference_optimization/10.3_flash_attention.md)的 FlashAttention 就建立在这个恒等式上：每个查询只需按块读入 $$K, V$$，维护标量 $$(m, \ell)$$ 与行向量 $$o$$，不必把中间分数矩阵写回 HBM；在实数运算下，结果与标准 Softmax 严格相等。零依赖的数值验证脚本见 `examples/flash_attention_toy.py`。

**算术强度与 Roofline 拐点。** 一个计算核的**算术强度**（arithmetic intensity）定义为总浮点运算量与芯片外存（HBM）总读写字节数之比：

$$
I = \frac{\text{FLOPs}}{\text{Bytes}} \quad (\text{单位：FLOP/byte}).
$$

设硬件峰值算力为 $$F_{\text{peak}}$$（`FLOP/s`），HBM 峰值带宽为 $$B_{\text{peak}}$$（`byte/s`），则该核可达到的理论性能上界由 Roofline 模型给出：

$$
P_{\text{attain}} = \min\!\big(F_{\text{peak}},\; I \cdot B_{\text{peak}}\big), \qquad I^* = \frac{F_{\text{peak}}}{B_{\text{peak}}}.
$$

$$I^*$$ 称为硬件的**屋脊拐点**（ridge point，例如 H100 SXM BF16 稠密 Tensor Core 峰值 $$989\text{ TFLOP/s}$$ 除以 $$3.35\text{ TB/s}$$ 约得 $$295\text{ FLOP/byte}$$）。当 $$I < I^*$$ 时，算子处于**访存受限区**（memory-bound），算力利用率最高为 $$I / I^*$$；当 $$I \ge I^*$$ 时进入**计算受限区**（compute-bound）。

以批大小（或词元数）为 $$M$$ 的线性层 $$X_{M \times K} W_{K \times N}$$ 为例，设元素字节数为 $$b_{\text{elem}}$$。当 $$M \ll K, N$$ 时（典型的 Decode 阶段），输入与输出的读写相对于权重可以忽略：

$$
I = \frac{2MNK}{b_{\text{elem}}(MK + KN + MN)} \approx \frac{2M}{b_{\text{elem}}}.
$$

当 $$b_{\text{elem}} = 2$$（BF16/FP16）时，$$I \approx M$$，因此计算时间与权重读取时间相等的临界词元数（临界批大小）约等于硬件拐点 $$I^*$$。W4A16 把每个权重压到约 $$0.5\text{ byte}$$，相同批大小下的算术强度变为约 $$4M$$，临界批大小相应降至约 $$I^*/4$$。

**仿射量化与量化信噪比。** [10.4 节](../10_inference_optimization/10.4_quantization.md)的均匀整数量化将实数 $$x$$ 映射到 $$b$$ 位整数格点 $$[q_{\min}, q_{\max}]$$。**非对称仿射量化**引入缩放因子 $$s > 0$$ 与整数零点 $$z$$：

$$
q = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{x}{s}\right) + z,\; q_{\min},\; q_{\max}\right), \qquad \hat{x} = s(q - z)
$$

以下整数范围都包含 0。全零组直接取 $$s = 1$$、$$z = 0$$、$$q = 0$$。其余组先把定标范围扩到包含 0，取 $$l = \min(0,x_{\min})$$、$$u = \max(0,x_{\max})$$。即使组内所有数都等于同一个非零常量，也有 $$u > l$$。

$$
s = \frac{u-l}{q_{\max}-q_{\min}},\qquad
z = \operatorname{clip}\!\left(\operatorname{round}\!\left(q_{\min}-\frac{l}{s}\right), q_{\min}, q_{\max}\right)
$$

**对称量化**采用 $$b \geq 2$$ 位有符号整数，全零组沿用上面的约定。其余组固定 $$z = 0$$，令 $$s = \frac{\max|x|}{2^{b-1} - 1}$$，反量化简化为 $$\hat{x} = s q$$，避免了矩阵乘展开后的零点交叉项，代价是分布不对称时会浪费一侧的格点。

若输入未发生截断，舍入误差 $$e = \hat{x} - x$$ 可近似为区间 $$[-s/2, s/2]$$ 上的均匀随机变量，其均方误差（量化噪声功率）为：

$$
\mathbb{E}[e^2] = \frac{1}{s}\int_{-s/2}^{s/2} u^2\,du = \frac{s^2}{12}.
$$

设信号动态范围铺满 $$2^b$$ 个量化区间（满量程幅值 $$A = 2^{b-1} s$$），则**量化信噪比**（signal-to-quantization-noise ratio，SQNR）为：

$$
\mathrm{SQNR}_{\mathrm{dB}} = 10\log_{10}\frac{\mathbb{E}[x^2]}{\mathbb{E}[e^2]} = 10\log_{10}\!\left(\frac{12\,\mathbb{E}[x^2]}{s^2}\right) \approx 6.02\, b + c,
$$

其中常数 $$c$$ 取决于信号峰均比（满幅均匀信号 $$c = 0$$，满幅正弦波 $$c \approx 1.76\text{ dB}$$）。每增加 1 位宽，SQNR 提升约 $$6.02\text{ dB}$$（噪声功率降至 $$1/4$$）。这也说明了 10.4 节的激活离群值为什么有害：若单个通道的离群值把 $$s$$ 拉大 16 倍，噪声功率就放大 $$16^2 = 256$$ 倍，相当于整个张量损失 4 bit 有效精度。按组（group-wise）定标与 SmoothQuant 的尺度迁移都是通过减小 $$s$$ 来保持信噪比。
