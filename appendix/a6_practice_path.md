## A.6 从原理到实验：训练与推理实践路径

只得到一次正确输出并不够，还要能说明输出如何产生、哪些状态发生了变化，以及换一种实现后为什么仍然正确。本附录用五个 PyTorch CPU 脚本和四个零依赖标准库脚本组织五组实验，再给出迁移到真实训练和服务的验收标准。开源框架的运行配方见 [A.7](a7_framework_recipes.md)。

### A.6.1 先建立可复现的基线

```text
手算一个输出层：前向、损失、梯度和更新
                 ↓
训练两层双头 GPT：观察完整前向与反向
                 ↓
保存并恢复训练：验证模型与训练状态
                 ↓
加入 KV Cache：验证 Prefill 与 Decode 等价
                 ↓
拆解后训练目标：SFT、LoRA、DPO 与组内优势
                 ↓
零依赖验证推理优化：分块在线 Softmax、投机采样与连续批处理
                 ↓
迁移到框架：在质量约束下测量性能和成本
```

这不是所有人的唯一学习顺序。已经完成 [A.2 的完整训练实验](a2_pytorch_examples.md)时，可直接从恢复训练开始；若对梯度含义不确定，应先做输出层实验；只想验证第 10、11 章的推理优化与调度原理时，可直接运行 [A.6.6](#a6-inference-toys) 中的四个纯标准库脚本，无需安装 PyTorch。

以下命令从本书源码目录执行。实验一至四使用 Python 3.11 和 PyTorch 2.8.0；它是这些教学脚本的验证环境，不代表生产部署的推荐版本。九个脚本均不下载预训练权重或外部数据，全部运行在 CPU 上。

```bash
python3.11 -m venv /tmp/llm-practice-env
/tmp/llm-practice-env/bin/python -m pip install torch==2.8.0 numpy
```

后文用 `python` 表示上述环境中的解释器。先激活环境，再运行实验：

```bash
source /tmp/llm-practice-env/bin/activate
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

CPU 实验中第二行是 `False` 也可以继续。不要用教学模型的执行时间推断 GPU 内核或生产系统的加速比。固定随机种子有助于复现，但不保证跨设备、跨版本逐位一致，边界见 [PyTorch 可复现性说明](https://docs.pytorch.org/docs/stable/notes/randomness.html)。

### A.6.2 实验一：手算梯度，再让自动微分核对

先只取语言模型的输出层。输入矩阵 $$X\in\mathbb{R}^{N\times d}$$ 表示 $$N$$ 个待预测位置的隐藏向量，每行 $$d$$ 个数；$$W\in\mathbb{R}^{d\times V}$$ 和 $$b\in\mathbb{R}^{V}$$ 是输出层参数，$$V$$ 为词表大小。这里的 $$N$$ 只是本实验的位置数，不是模型参数量。

```text
X [N,d] × W [d,V] + b [V]
                 ↓
logits Z [N,V] → 逐行 Softmax → 概率 P [N,V]
                 ↓                         ↑
        与目标编号 y [N] 比较          每行概率和为 1
                 ↓
            平均交叉熵 L：标量
                 ↓
dZ [N,V] → dW [d,V]、db [V]、dX [N,d]
                 ↓
       更新 W、b，重新计算同一批次损失
```

令 $$Y$$ 为目标编号对应的独热矩阵，$$P=\operatorname{softmax}(XW+b)$$，$$G$$ 为损失对 logits 的梯度，则：

$$
\mathcal L=-\frac{1}{N}\sum_{i=1}^{N}\log P_{i,y_i},\qquad
G=\frac{P-Y}{N}.
$$

$$
\frac{\partial\mathcal L}{\partial W}=X^T G,\qquad
\frac{\partial\mathcal L}{\partial b}=\sum_i G_{i,:},\qquad
\frac{\partial\mathcal L}{\partial X}=GW^T.
$$

分母 $$N$$ 来自平均损失，不能在梯度中遗漏。$$dX$$ 的作用是把误差信号传回前面的 Transformer 层；它不是另一个目标词元。以学习率 $$\eta$$ 做一次 SGD 更新，就是 $$W\leftarrow W-\eta dW$$、$$b\leftarrow b-\eta db$$。

脚本取两个位置、二维隐藏向量、三个候选词元：

$$
X=\begin{bmatrix}1&2\\-1&0.5\end{bmatrix}_{2\times2},\qquad
W=\begin{bmatrix}0.1&-0.2&0.3\\0.4&0&-0.1\end{bmatrix}_{2\times3}.
$$

$$
b=\begin{bmatrix}0&0.1&-0.1\end{bmatrix}.
$$

目标编号为 $$y=[2,0]$$，编号从零开始。第一行希望选第三个词元，第二行希望选第一个词元。矩阵乘法得到：

$$
Z=\begin{bmatrix}0.9&-0.1&0\\0.1&0.3&-0.45\end{bmatrix}_{2\times3}.
$$

$$
P\approx\begin{bmatrix}0.563555&0.207320&0.229124\\0.357353&0.436472&0.206175\end{bmatrix}_{2\times3}.
$$

平均损失为 $$-(\log0.229124+\log0.357353)/2\approx1.251260$$。第一行梯度是 $$[0.563555,0.207320,0.229124-1]/2$$。再用 $$X^TG$$ 算权重梯度，例如第一行第一列为 $$1\times0.281778+(-1)\times(-0.321323)=0.603101$$。取 $$\eta=0.1$$，该权重从 $$0.1$$ 更新为 $$0.039690$$；全部权重和偏置更新后，损失约为 $$1.099419$$。展示数字经过舍入，脚本用未舍入值计算。

运行源码中的输出层梯度实验 `examples/training_step.py`：

```bash
python examples/training_step.py
python -m unittest tests.test_training_step -v
```

核对三件事：打印的每个矩阵形状与公式一致；手算梯度与自动微分一致；对单个参数施加正负微小扰动所得的中心差分与梯度相近。中心差分为：

$$
\frac{\partial\mathcal L}{\partial w}
\approx\frac{\mathcal L(w+\delta)-\mathcal L(w-\delta)}{2\delta}.
$$

这里 $$w$$ 是参数矩阵中的一个数，$$\delta$$ 是小扰动。扰动过大有截断误差，过小有浮点消减误差；实验使用双精度核对。自动梯度检查的原理见 [PyTorch gradcheck](https://docs.pytorch.org/docs/stable/notes/gradcheck.html)。

**验收与边界。** 能解释 $$P-Y$$、均值分母和三个梯度的维度，再独立换一组矩阵重算。本例只手推输出层，整个 Transformer 的反向计算在下一实验中由自动微分完成。一次固定小样本更新使损失下降，也不意味着任意学习率、任意批次都必然下降。

### A.6.3 实验二：完整训练，再恢复同一条训练轨迹

先运行 `examples/tiny_gpt.py`。它包含两层、每层两个头、宽度 32，完整链路为嵌入、两次 Transformer block、最终归一化、词表投影、交叉熵和反向传播。

```bash
python examples/tiny_gpt.py --checkpoint /tmp/tiny-gpt-practice.pt
python -m unittest tests.test_tiny_gpt -v
```

保存路径已存在时换一个新路径；脚本不会覆盖已有模型。四条算式训练用于观察记忆过程，不是算术泛化实验。[A.2](a2_pytorch_examples.md)给出了具体批次和各层维度。

接着运行训练恢复实验 `examples/training_resume.py`：

```bash
python examples/training_resume.py --checkpoint /tmp/tiny-gpt-resume-practice.pt
python -m unittest tests.test_training_resume -v
```

默认比较连续 40 步与“17 步后保存、再恢复运行 23 步”。文件保存的是第 17 步状态，不是最终第 40 步状态；保存路径必须不存在。输出中的各项 `exact resume checks` 都应为 `True`。若要独立接着训练该文件，再保存一个新文件：

```bash
python examples/training_resume.py --resume /tmp/tiny-gpt-resume-practice.pt --steps 23 --checkpoint /tmp/tiny-gpt-continued-practice.pt
```

比较两条轨迹，而不只比较能否加载文件：

```text
同一初始化、同一训练数据顺序
      ├─ 连续更新 ───────────────────→ 最终状态 A
      └─ 更新一部分 → 保存 → 加载 → 继续更新 → 最终状态 B

核对 A 与 B：参数、优化器、调度器、数据进度及后续损失
```

| 要保存的状态 | 缺失后的典型偏差 |
| --- | --- |
| 模型参数和配置 | 加载错误的结构、词表或参数 |
| 优化器状态 | Adam 的一阶矩、二阶矩和计数丢失 |
| 学习率调度器与更新步数 | 从错误的学习率位置继续 |
| 随机数状态 | 后续样本顺序或随机运算不同 |
| 数据顺序、游标等读取进度 | 重读或跳过训练数据 |

只保存 `model.state_dict()` 足以覆盖某些推理加载场景，不足以恢复训练；参见 [PyTorch 检查点教程](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)。本实验使用 CPU、固定软件环境和有限的数据读取状态；多进程数据加载、多卡 RNG、混合精度缩放器和分布式分片检查点需要另行保存与验证，见 [7.7 节](../07_distributed_training/7.7_checkpoint.md)。

**验证不参与更新。** 留出文本不进入训练批次；评估阶段关闭梯度，不执行优化器更新。本例留出集合很小且与训练数据同为算式，只能检查评估路径，不能证明一般语言能力。真实任务还要防范文档近重复、相同来源跨集合、时间穿越和测试集参与调参，见 [5.5 节](../05_pretraining/5.5_data_pipeline.md)。

**故障练习。** 在实验副本中分别不恢复优化器或数据游标，再比较后续损失和参数。若仍然全部一致，检查测试是否真的继续更新、是否比较了正确的模型，以及是否只检查了输出形状。

### A.6.4 实验三：缓存不能改变模型在同一前缀上的计算含义

缓存实验 `examples/kv_cache.py` 复用同一个 TinyGPT 的参数，比较完整前缀计算和带缓存计算。模型无需训练：等价性检验比较的是实现，不是回答质量。

```bash
python examples/kv_cache.py
python -m unittest tests.test_kv_cache -v
```

设 $$p$$ 为已经缓存的词元数，$$n$$ 为本轮新增词元数，$$m=p+n$$。批大小为 $$B$$，头数为 $$H$$，每头宽度为 $$d_h$$。本例 $$H=2$$、$$d_h=16$$，每层独立保存 K/V。

| 本轮计算 | 输入 | 输出 |
| --- | --- | --- |
| 嵌入与位置 | 词元编号 `[B,n]`，位置 `p…p+n−1` | `[B,n,32]` |
| 每层 Q/K/V 投影 | 归一化后的 `[B,n,32]` | 新 Q/K/V 各 `[B,2,n,16]` |
| 追加该层缓存 | 旧 K/V 各 `[B,2,p,16]` | 完整 K/V 各 `[B,2,m,16]` |
| 注意力权重 | Q 与完整 K、因果掩码 | `[B,2,n,m]` |
| 读取 V、合头、投影 | 权重与完整 V | `[B,n,32]` |
| 残差、MLP、下一层 | `[B,n,32]` | `[B,n,32]` |
| 最终归一化与输出层 | `[B,n,32]` | logits `[B,n,9]` |

Prefill 时 $$p=0$$，一次处理整个 Prompt；逐词元 Decode 时 $$n=1$$，位置不能重新从零开始。分块处理时 $$n>1$$，块内仍要屏蔽未来位置。对本轮第 $$i$$ 行，能读取的完整 K/V 位置满足 $$j\le p+i$$，其中 $$i,j$$ 从零编号。

例如旧缓存长 4，新输入长 2，则两个新查询的可见性为：

$$
\begin{bmatrix}
1&1&1&1&1&0\\
1&1&1&1&1&1
\end{bmatrix}_{2\times6}.
$$

此处 1 表示可见；它是布尔选择规则，不是把分数乘以 0 来屏蔽。被屏蔽分数应在 Softmax 前置为负无穷。非方阵下不能不加区分地照搬 `tril()`；框架的掩码对齐规则需查具体 API，见 [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)。

**验收。** 分别检查逐词元与分块 Decode 的每一行 logits，而不是只比较最终贪心词元；两个不同的分布也可能选中同一个词元。每次调用后，各层缓存长度都应增加 $$n$$，旧缓存不被意外修改。允许符合精度的浮点误差，不要求不同计算形状下逐位相同。

一次 CPU FP32 运行中，逐词元与分块路径的最大 logits 误差分别为 `1.192e-07` 和 `5.960e-08`；两层最终 K/V 都为 `[1,2,6,16]`。这些数值是本例观测结果，不是通用于任意模型的容差阈值。

实验还输出每层处理的位置数。它说明投影和 MLP 少算了多少历史位置，不是加速倍数：注意力仍读取不断增长的缓存，内存分配和内核启动也有成本。通用缓存结构可对照 [Transformers 缓存文档](https://huggingface.co/docs/transformers/cache_explanation)；分页、GQA、量化缓存和跨请求调度属于后续工程扩展。

### A.6.5 实验四：后训练到底改了什么

运行后训练核心实验 `examples/post_training.py`：

```bash
python examples/post_training.py
python -m unittest tests.test_post_training -v
```

它把四个易混淆的问题分开验证。

本例运行中，SFT 五个有效目标的平均损失从 `2.999133` 降到 `2.761865`；DPO 的偏好概率从 `0.5` 升到 `0.622459`。LoRA 首步基座与 A 都未改变，B 发生更新。组内优势的均值为零，但初始 surrogate loss 为零时梯度范数仍为 `0.235679`：损失的数值为零不等于梯度为零。

| 方法 | 实验检查 | 不能据此宣称 |
| --- | --- | --- |
| SFT | 只对选定助手目标计损失；输入和下一词元目标正确错位；分母是有效目标数 | 损失下降就证明指令遵循和安全性提高 |
| LoRA | 初始增量为零；基础权重冻结；反向后只有适配器参数更新 | 低秩更新在任意任务上等价于全量微调 |
| DPO | 策略与参考模型的回答对数概率差；初始相同策略得到 `log(2)`；偏好梯度方向正确 | 几组偏好对足以对齐真实模型 |
| 组内优势 | 同一问题多次采样的奖励减去组均值；全相同奖励安全地产生零优势 | 已完成 GRPO 或整套 RLHF |

SFT 的 `labels` 形状是 `[B,T]`，被忽略位置不计入损失。必须把掩码与**预测目标所在位置**对齐，不能把用户输入掩掉后误删应被监督的第一个回答词元。真实聊天模板的角色边界和结束符规则见 [8.1 节](../08_alignment/8.1_sft.md)。

LoRA 对输入宽度 $$d_{in}$$、输出宽度 $$d_{out}$$ 的线性层采用 $$A\in\mathbb{R}^{r\times d_{in}}$$、$$B\in\mathbb{R}^{d_{out}\times r}$$，其中 $$r$$ 为秩，增量权重为 $$(\alpha/r)BA$$，与 [8.4 节](../08_alignment/8.4_peft.md)的写法互为转置。当 $$B=0$$ 时初始输出不变；首步 $$A$$ 的梯度也为零，因此不能用“每个适配器张量首步都必须改变”验收。初始化与缩放约定见 [PEFT LoRA](https://huggingface.co/docs/peft/package_reference/lora)。

DPO 的完整损失和参考模型含义见 [8.3 节](../08_alignment/8.3_dpo.md)。实验输入的是已经计算好的回答对数概率；实际训练还需要从词元 logits 中选择目标概率、屏蔽 Prompt 与填充、按回答求和，不能把整段对话无差别求和。

组内优势实验覆盖奖励标准化与单词元裁剪目标的一次更新。完整在线策略优化还涉及采样策略、旧策略概率、截断、KL 项、奖励可靠性及训练与推理权重同步。不同变体采用不同的标准差、长度归一化和裁剪规则，应以所选算法定义为准，不能把一个组内标准化公式当作统一的 GRPO 实现。框架入口与边界见 [A.7](a7_framework_recipes.md)。

<a id="a6-inference-toys"></a>

### A.6.6 实验五：零依赖验证推理优化、调度与 RLVR 验证器

前四组实验核对了训练、恢复、基础 KV 缓存与后训练目标。第 8、10、11 章还有四项核心机制：分块在线 Softmax（FlashAttention）、投机解码的无损拒绝采样、连续批处理与 KV 抢占调度，以及防作弊的 RLVR 确定性验证器。下面四个脚本仅使用 Python 标准库，不下载权重，可直接在源码仓库根目录运行：

```bash
python3 examples/flash_attention_toy.py
python3 examples/speculative_decoding_toy.py
python3 examples/continuous_batching_toy.py
python3 examples/rlvr_countdown_verifier.py
```

每个脚本的验证目标、本机观测值与不可外推边界汇总如下：

| 脚本 | 核心验证目标 | 本机实跑观测 | 不可外推的边界 |
| --- | --- | --- | --- |
| `examples/flash_attention_toy.py` | 对比标准物化注意力与 Q 外循环、KV 内循环的分块在线 Softmax 在因果与非因果下的输出一致性，并核算前向 HBM 元素读写量 | `N=37, d=16, B_q=8, B_kv=6` 下最大绝对误差在 Python 3.15 为 `1.110e-16`（非因果）与 `1.388e-16`（因果），均低于 `1e-12`（Python 3.12 改进了浮点 `sum()` 的精度，更早版本分别为 `1.388e-16` 与 `1.665e-16`）；`N=4096, d=64, B_q=B_kv=64` 时因果 HBM 读写元素量从 `68,157,440` 降至 `17,563,648`（约 `3.88x` 降幅） | 纯 Python 循环不能度量 GPU 上 SRAM/HBM 的墙钟加速比，也不包含反向重算、warp 特化与 TMA 异步流水线开销 |
| `examples/speculative_decoding_toy.py` | 解析验证“按 $$\min(1, p/q)$$ 接受、被拒时从归一化残差 $$\max(0, p-q)/Z$$ 重采样”的边缘分布与目标分布 $$p$$ 严格相等，并用固定种子 Monte Carlo 抽样交叉复核，计算接受率 $$\alpha$$ 与理论加速比 | 四组分布（对齐、失配、草稿零支撑、完全相同）解析误差均不超过 `5.551e-17`（`< 1e-14`）；10 万次抽样中经验 $$\alpha=0.8498$$ 吻合精确值 `0.8500`；当草稿成本比 `c=0.20` 时，$$\gamma$$ 从 6 增至 8 反而使理论加速比从 `2.06x` 降至 `1.97x` | 理论加速比假设验证 $$\gamma+1$$ 个词元近似耗时 1 个目标模型 Decode 步；高并发进入计算受限区、草稿分布漂移或树状验证调度都会改变实际收益 |
| `examples/continuous_batching_toy.py` | 微型离散事件仿真器，在泊松到达的异构负载下对比静态批处理、纯 Decode 连续批处理，以及计入 Prefill 开销与有限 KV 预算下的 LIFO 抢占重算 | 异构负载（64 请求，`B_max=8`）下，纯 Decode 吞吐由 `161.9` 升至 `530.3 tok/s`（`3.28x`），P95 延迟降低 `80.4%`；计入 Prefill 与 KV 上限后，`KV=8192` 下吞吐 `418.8 tok/s`、槽位利用率 `79.5%`、0 抢占，`KV=2048` 下触发 `8` 次抢占、吞吐跌至 `215.4 tok/s` 且 P95 TTFT 由 `2289.2 ms` 升至 `8436.8 ms`（约 3.7 倍） | 简化的线性 Prefill/Decode 时长模型不包含分块预填充、前缀缓存命中、分页碎片与 CUDA Graph 填充开销 |
| `examples/rlvr_countdown_verifier.py` | 验证 Countdown 目标数算术的 AST 白名单安全求值、精确有理数 `Fraction` 防浮点假阴性、五类作弊或异常输入的拦截，以及 8 样本组内 GRPO 与 Dr.GRPO 优势差异 | 对 `[3, 3, 8, 8] -> 24`，`8 / (3 - 8 / 3)` 精确判对，不受浮点舍入影响；直接写 `24`、重复用数、代码注入、多标签与除零五类输入全部判 0；GRPO 优势为 `+1.732 / -0.577`，Dr.GRPO 为 `+0.75 / -0.25` | 仅演示单步纯文本验证器与组内优势算术，不包含异步 rollout 采样、策略更新与代码沙箱隔离 |

**验收与对照。** 运行后逐项核对：将 `flash_attention_toy.py` 的分块尺寸改为不能整除 `N` 的值，误差仍应保持在双精度舍入量级；修改 `speculative_decoding_toy.py` 的草稿分布 $$q$$，观察接受率 $$\alpha$$ 下降而输出边缘分布仍与 $$p$$ 严格一致；收紧 `continuous_batching_toy.py` 的 `max_kv_tokens`，观察尾延迟上升、抢占从无到有；向 `rlvr_countdown_verifier.py` 传入新构造的作弊表达式，核对 AST 白名单与多重集校验能否拦截。

### A.6.7 从会运行到会判断：三个综合项目

九个脚本通过，只说明基础机制得到验证。下面三个项目要求在真实数据与约束下形成可复查的工程结论，不设脱离任务的统一分数门槛。

**项目一：可恢复的小模型训练。** 使用经过许可的本地文本，按文档来源或时间拆分训练、验证、测试集，记录去重规则、分词器版本和数据摘要。建立单设备基线，报告有效词元数、验证交叉熵、梯度范数、更新量与参数范数之比、吞吐及峰值显存。随后只改变一项：混合精度、累积步数或激活重计算。比较质量与资源，再执行中断恢复演练。测试集只用于最终验收，不用来选超参数。

**项目二：领域微调与退化评估。** 对同一基础模型建立未微调、SFT、LoRA 三个对照；有足够偏好数据后再加入 DPO。固定测试任务、聊天模板、解码设置和回答长度预算，分别报告领域收益、通用能力退化、拒答与格式失败率。模型裁判与人工抽查交叉核验，保留坏案例，不能只报告平均分提高。若修改训练数据或配置，先在验证集选择，再完成一次冻结测试。

**项目三：有服务目标的推理优化。** 固定模型与真实请求长度分布，先测基础精度，再逐项切换量化、前缀缓存、投机解码和并行策略。记录首词元延迟、后续词元延迟、端到端延迟、尾延迟、成功率和满足服务目标的吞吐。冷缓存、热缓存、不同负载单独报告；一次高速离线生成不能替代在线排队下的结果。测量口径见 [11.13 节](../11_serving/11.13_best_practices.md)和 [vLLM 基准说明](https://docs.vllm.ai/en/latest/benchmarking/cli/)。

每个项目交付五件材料：可重建的环境与配置、固定的数据划分、基线和对照结果、失败案例与诊断证据、包含限制条件的结论。没有改善的实验也有价值，只要能解释哪个假设被否定。

### A.6.8 专家判断的起点：先定位，再优化

| 观察到的现象 | 先验证什么 | 不应立即做什么 |
| --- | --- | --- |
| 训练 loss 异常低 | 目标错位、监督掩码、数据重复、是否只测训练集 | 直接宣称配方优于基线 |
| 验证 loss 升高 | 数据分布、有效词元分母、模型模式、过拟合与评估管线 | 只增加训练步数 |
| 缓存输出与基线不同 | 第一个不同位置、该层 K/V、位置偏移、掩码、dtype | 只放宽最终文本相等条件 |
| 显存不足 | 权重、梯度、优化器、激活、缓存分别占多少 | 一律减小模型或盲目加卡 |
| 加卡后不加速 | 单卡基线、通信等待、数据读取、负载不均与同步 | 把设备数当作收益 |
| 吞吐升高但用户更慢 | 排队时间、首词元与尾延迟、错误率、输出长度 | 只按平均 tokens/s 上线 |
| 奖励上涨但回答变差 | 奖励漏洞、长度偏置、分布变化、独立质量评测 | 继续提高奖励权重 |

这是本书建议的排查顺序，不是各类故障的唯一成因。处理一次问题时，应先保留可复现输入，再定位最早出现偏差的阶段；只改变一个假设相关变量，确认修复后加入回归检查。

学习前沿技术也采用同一方法。读 FlashAttention、FP8、MoE、长上下文或推理时扩展的论文，应先明确：改了什么计算或状态；省下哪一项资源、增加哪一项成本；比较是否固定质量和预算；论文收益能否迁移到自己的硬件与请求分布。把论文结论、框架实现和本机测量分开记录，才能判断应当采用、继续实验，还是暂不采用。
