# INTELLECT-2：通过全球去中心化强化学习训练的推理模型

**arXiv**: 2505.07291 · **作者**: Prime Intellect Team（Sami Jaghouar, Justus Mattern 等）· **2025-05-12**

---

## 摘要

我们介绍 **INTELLECT-2**，首个对 320 亿参数语言模型进行全球分布式强化学习（RL）训练的实验。与传统集中式训练不同，INTELLECT-2 在一个动态、异构、无许可计算贡献者集群上，通过**全异步 RL** 训练推理模型。

为支持这一独特的训练基础设施，我们从零构建了若干核心组件：
- **PRIME-RL**：专为分布式异步 RL 设计的训练框架
- **TOPLOC**：验证来自不可信推理工作节点 rollout 合法性的推理证明机制
- **SHARDCAST**：将策略权重从训练节点高效广播到推理工作节点的分发库

在基础设施之外，我们还提出了对标准 GRPO 训练配方的修改和数据过滤技术，这些修改**对训练稳定性至关重要**，确保模型成功学到训练目标，最终在 320 亿参数范围内超越了当时最先进的推理模型 QwQ-32B。

我们开源 INTELLECT-2 的全部代码和数据。

> 🔍 **深入理解：为什么这篇论文重要**
>
> **历史意义**：这是第一次在真正去中心化的异构节点网络上成功完成 32B 推理模型的完整 RL 训练。此前所有大模型 RL 工作（DeepSeek-R1、QwQ、OpenAI o1）都依赖私有、集中、高速互联的 GPU 集群。INTELLECT-2 证明了这不是必要条件。
>
> **对单机 verl 用户的直接价值**：论文中的 GRPO 修改（双侧裁剪）和数据过滤策略完全独立于分布式基础设施，可以直接移植到任何单机 GRPO 实现中。作者明确表示这些修改"对稳定性至关重要"，且在并行工作中也得到验证。

---

## 1. 引言

基于测试时计算扩展的强化学习已成为大型语言模型（LLM）的新一扩展轴，使模型能够通过更多推理时间来提升性能。DeepSeek-R1、QwQ 和 OpenAI o1 等模型的成功充分展示了测试时计算扩展的威力。

然而，RL 训练通常是集中式的，需要大规模协同部署的 GPU 集群和高速互联。**INTELLECT-2 展示了一个范式转变**：强化学习天然更适合异步处理，非常适合全球分布式计算。

本文展示了首个在无许可、全球分布式网络上协作训练 320 亿参数语言模型的大规模实验。

**开源地址**：
- 模型：`huggingface.co/PrimeIntellect/INTELLECT-2`
- 框架：`github.com/PrimeIntellect-ai/prime-rl`

> 🔍 **深入理解：去中心化 RL 为何比去中心化预训练更可行**
>
> 预训练要求所有节点高度同步（AllReduce 梯度聚合），任何一个慢节点都会拖慢整体。RL 则不同：rollout 生成（推理）天然是独立任务，各节点生成 trajectory 后上传即可，训练节点异步消费。这种解耦让 RL 天然容忍节点异质性和不稳定性。
>
> **对 verl 用户的类比**：verl 框架本身也在朝异步方向发展。PRIME-RL 的设计思想（训练与推理完全分离、通过 Parquet 文件交换数据）和 verl 的 actor-rollout 分离设计有相似之处，理解 PRIME-RL 有助于理解 verl 未来演进方向。

---

## 2. 训练基础设施

INTELLECT-2 基础设施围绕三类角色构建：
- **推理 rollout 工作节点**：用当前策略生成推理轨迹
- **TOPLOC 验证节点**：验证推理轨迹的合法性
- **GRPO 训练节点**：聚合验证后的数据，用 GRPO 更新策略，并通过 SHARDCAST 分发新权重

### 2.1 PRIME-RL：分布式异步强化学习框架

PRIME-RL 是一个全新框架，专为 RL 的训练和推理工作负载设计。与 verl、TRL 等在同一进程内顺序执行训练和推理的现有框架不同，**PRIME-RL 原生支持训练与推理的异步并行执行**。

这种解耦使得模型更新可以在可信的集中式节点上计算，而 rollout 独立地在不可信的去中心化节点上生成。

PRIME-RL 的架构将训练和推理完全分离为独立的可执行文件，**只在交换数据和检查点时通信**。这种清晰分离消除了对 Ray 等集中式编排器的需求，而两步异步设计有效隐藏了数据传输延迟。

> 🔍 **深入理解：PRIME-RL vs. verl 的架构对比**
>
> | 维度 | PRIME-RL | verl |
> |------|----------|------|
> | 训练/推理耦合 | 完全分离，独立进程 | 同一 Ray 集群内协调 |
> | 数据交换格式 | Parquet 文件 | 共享内存/Ray object store |
> | 异步支持 | 原生，多步异步 | 支持，但以同步为主 |
> | 权重分发 | SHARDCAST（HTTP tree） | Ray 广播 |
> | 适用场景 | 去中心化、跨网络 | 单机/同构集群 |
>
> **关键洞察**：PRIME-RL 选择用文件系统（Parquet）而非内存传递数据，代价是延迟略高，但收益是真正的进程解耦——任何一侧崩溃不影响另一侧。对于你的 verl + Qwen3-4B 设置，这个架构不必直接迁移，但"先过滤再训练"的数据流思想值得借鉴。

#### 2.1.1 训练

为降低 GPU 显存需求，使用 **PyTorch FSDP2** 在多 GPU 上分片模型权重、梯度和优化器状态，采用类似 ZeRO-3 的策略。训练数据从远程存储加载，推理工作节点和训练器之间通过 Parquet 文件交换 rollout 数据。

异步 rollout 生成对训练器是透明的：**在优化步骤开始时，使用当前策略重新计算 log-probability**，而非使用生成 trajectory 时的策略。这与 verl 的实现一致，也是其参考来源。

当前 PRIME-RL 实现了带辅助 KL 损失和熵损失的 GRPO 训练。

#### 2.1.2 推理

Rollout 生成使用 **vLLM**，以 bfloat16 精度加载模型。每个 batch 中，输入问题基于确定性种子随机采样，防止推理工作节点选择简单样本（防作弊）。

为支持 TOPLOC 证明构建，在 logits 处理器中用钩子捕获最终隐藏状态。不是存储整个序列的激活，而是每 32 个 token 增量存储并哈希，将证明构建的内存开销降至最低。证明构建在 CPU 上与 GPU 前向传播并行异步执行，整体开销约为 **吞吐量降低 1%**，几乎可以忽略。

#### 2.1.3 验证器

PRIME-RL 使用 SYNTHETIC-1 引入的 **GENESYS 模式**，便于实现新的奖励环境。在初始实验中，支持数学符号验证器和 Python 竞赛编程题的单元测试执行，分别采用现有开源实现。

LLM 生成的代码在推理节点上执行，并应用沙箱和代码清洁措施。

### 2.2 SHARDCAST：高效策略权重广播

去中心化异步 RL 的核心挑战之一是：**确保最新策略权重能快速分发给推理工作节点**。

为此，使用一个中继服务器网络（类似 CDN）将检查点从主训练服务器分发给客户端推理工作节点。为最小化延迟，检查点文件被**分片（sharded）并以流水线方式传输**，允许推理工作节点在完整检查点在中继服务器上可用之前就开始下载分片。

中继服务器只保留最近五个检查点版本，避免磁盘耗尽。

> 📐 **公式解释：SHARDCAST 的负载均衡策略**
>
> 客户端根据期望吞吐量按比例采样中继服务器：
>
> $$\text{期望吞吐量} \propto \text{成功率} \times \text{带宽}$$
>
> - **成功率**：历史上从该服务器成功下载的比例
> - **带宽**：实际测量的下载速率
>
> 这两个指标通过指数移动平均（EMA）持续更新，并引入"修复因子"定期探索使用率较低的服务器，确保系统适应网络条件变化。这是经典的 multi-armed bandit 思想在实际系统中的应用。

**完整性验证**：每个推理工作节点下载完检查点分片、重构后，计算 SHA-256 校验和，与训练节点广播的参考校验和比对。不匹配时丢弃该检查点，尝试下载下一个可用检查点。

### 2.3 TOPLOC：实现可信推理

由于推理节点是不可信的，无法保证它们忠实地执行推理。**TOPLOC** 使用局部敏感哈希（LSH）方案实现高效可验证推理，可检测模型推理中的篡改或精度变化，并且对非确定性 GPU 硬件具有鲁棒性。

验证器审计推理提供者提交的 TOPLOC 证明，速度**比生成响应快 100 倍**。基于验证结果，对有效 batch 发放奖励，对无效 batch 施加惩罚。由于验证器并不检查每个 batch 而是随机抽样，推理提供者被激励在所有生成中保持诚实。

#### 2.3.1 计算检查（Computation Checks）

**正确模型计算的证明**：每个推理工作节点为每条生成序列生成一个 TOPLOC 证明。这些证明作为解码过程中产生的最终隐藏状态的密码学承诺。可信验证节点随后使用 prefill 重构这些激活，并与提交的承诺比对，确认一致性。

TOPLOC 证明对 GPU 非确定性、不同张量并行配置具有鲁棒性，能可靠检测量化模型或恶意模型的使用。

> 🔍 **深入理解：TOPLOC 的核心思想**
>
> 传统上，验证 LLM 推理的正确性需要完整重跑，成本极高。TOPLOC 的洞察是：
>
> 1. **生成阶段**：推理提供者在每 32 个 token 处记录隐藏层激活的 LSH 哈希值，形成"证明链"
> 2. **验证阶段**：验证器只需运行 prefill（一次并行前向传播，而非逐 token 自回归），重建中间激活并核对哈希
>
> 这使验证速度达到生成速度的 100 倍，因为 prefill 可以高效并行处理整个序列，而生成是逐 token 串行的。
>
> **对单机设置的启示**：在可信单机 verl 环境中不需要 TOPLOC，但其数据验证思想（上传数据前的格式/范围/采样检查）完全可以应用于防止 reward hacking。

#### 2.3.2 采样检查（Sampling Checks）

**终止检查**：生成序列有两种合法终止条件：达到最大上下文长度，或生成 EOS token。由于更长的序列计算成本更高，推理提供者可能有动机提前终止序列。为防止这一点，验证器确保序列要么达到最大长度，要么以 EOS token 结尾。如果以 EOS 结尾，还验证 **EOS token 的概率超过 0.1**，防止通过不可能的 EOS 生成进行操控。

**Token 采样检查**：从 logits 正确采样应产生接近指数分布（众数为 1）的分布。如果用小模型生成 token 而用大模型 prefill（以通过 TOPLOC 检查），结果分布变为双峰分布（众数接近 1 和 0）。验证器检查 logit 分布以发现此类不一致。

#### 2.3.3 合理性检查（Sanity Checks）

**固定数据采样**：允许推理工作节点自由选择样本可能导致"挑简单题"的作弊行为。为防止这一点，每个节点基于如下种子**确定性地**采样输入：

$$\text{seed} = \text{节点地址} \cdot \text{步骤编号} + \text{该步骤的提交次数}$$

验证器通过从该种子重现采样过程来验证使用了正确的样本。

**值域范围检查**：所有上报的标量值（如奖励和优势值）必须在预定义范围内，确保合理且符合预期结果。

**Parquet 格式检查**：验证 Parquet 文件具有正确的 schema，且格式可被训练数据加载器读取，防止任何会在训练器中触发异常的文件进入系统。

### 2.4 Prime Intellect 协议

Prime Intellect 协议通过模块化、去中心化的编排层协调无许可节点，类似于去中心化的 SLURM。整个代码库开源。

系统由以下组件构成：
- **去中心化账本**：存储当前训练运行信息、训练所有权和工作者贡献
- **工作者软件**：与中心编排器通信心跳和指标，管理本地 Docker 环境
- **发现服务**：允许节点上传工作者元数据的简单 API
- **编排器**：分发任务，观察去中心化工作节点的生命周期

---

## 3. 训练配方

INTELLECT-2 的目标是训练具备数学和编程推理能力的模型，同时允许用户通过任务提示中指定的思考 token 数量来**控制模型的思考预算**。基础模型使用 **QwQ-32B**，大体遵循 DeepSeek-R1 的 GRPO 训练方法，并加以重要修改。

### 3.1 训练数据与奖励

#### 3.1.1 任务奖励

参照现有最先进开源推理模型，整理了一个由可验证的数学和编程任务组成的训练集：
- **285k 任务总量**：26k Python 算法竞赛编程题 + 259k 数学题
- 数学题来自 NuminaMath-1.5 和 Deepscaler
- 编程题来自 SYNTHETIC-1 的精选集（也被 DeepCoder 使用）

数据集地址：`huggingface.co/datasets/PrimeIntellect/Intellect-2-RL-Dataset`

**奖励函数**：数学和代码均使用**二元奖励**（正确=1，错误=0）。对于编程任务，**不给部分通过测试用例的部分奖励**，以防止通过记忆公开测试用例进行 reward hacking。

> 🔍 **深入理解：为什么不给部分奖励**
>
> 编程竞赛题通常有公开样例测试和隐藏测试。如果对"通过了几个测试用例"给部分奖励，模型很快学会记住样例测试的答案，而不是学习真正的算法逻辑。这是 reward hacking 的经典路径。
>
> **对你的 Shopify Horizon 实验的直接参考**：你当前使用 binary compile reward + GiGPO。INTELLECT-2 的经验支持了这个设计选择——binary reward 比 partial reward 更难 hack。但要注意：binary reward 信号稀疏，必须配合好的数据过滤（见 3.3 节）来保证非零 advantage。

#### 3.1.2 长度奖励

除任务奖励外，还引入**长度奖励**，让用户能在任务提示中指定 INTELLECT-2 的思考预算。遵循 L1 方法：

在提示中包含模板 "Think for $l_\text{target}$ tokens before giving a response."，然后将实际响应长度与目标长度之差（乘以权重系数 $\alpha$）作为惩罚叠加到任务奖励上：

$$r_\text{total}(y, l_\text{target}) = r_\text{task}(y) - \alpha \cdot | l_\text{target} - l_y |$$

> 📐 **公式解释：长度奖励**
>
> - $r_\text{task}(y)$：任务奖励（0 或 1）
> - $l_\text{target}$：提示中指定的目标思考 token 数
> - $l_y$：模型实际生成的 token 数
> - $\alpha$：平衡任务奖励和长度惩罚的权重系数
> - 绝对值 $|l_\text{target} - l_y|$：生成过长或过短都受到惩罚
>
> **与 L1 的区别**：L1 从连续范围均匀采样 $l_\text{target}$，而 INTELLECT-2 从 $\{1000, 2000, 4000, 6000\}$（TARGET-SHORT）或 $\{2000, 4000, 6000, 8000, 10000\}$（TARGET-LONG）的小离散集合采样，简化学习目标。

### 3.2 异步强化学习

如第 2 节所述，使用异步 RL 以充分利用专用推理节点和训练节点，最小化 GPU 空闲时间。

**三种训练范式对比**（见图 6）：
- **集中式同步 RL**：训练和推理共用相同资源，顺序切换，完全 on-policy
- **集中式单步异步 RL**：训练和推理各有专用资源并行运行，rollout 来自上一步策略，off-policy 一步
- **去中心化两步异步 RL**（INTELLECT-2）：推理工作节点无法立即获得最新权重（权重广播需要时间），rollout 来自两步甚至更多步之前的策略权重

在正式训练前，通过复现 Deepscaler 对 DeepSeek-R1-Distill-Qwen-1.5B 的同步 RL 训练结果，验证异步 RL 不会损害性能。**即使异步步数达到 4 步，模型的奖励轨迹依然与同步基线一致**，表明在轻微 off-policy 数据上训练不会影响 RL 效果。

> 🔍 **深入理解：异步 RL 的 off-policy 容忍度**
>
> 这个实验结果非常重要：4 步异步（即用 4 步之前的策略生成的数据训练当前策略）仍然性能相当，这超出了很多人的预期。
>
> 原因在于：GRPO 在优化步骤开始时用当前策略重新计算 log-probabilities，本质上做了一步 importance weighting 修正。只要策略变化不太剧烈，重计算的 log-prob 与生成时的 log-prob 差距在可接受范围内。
>
> **对 verl 用户的意义**：verl 默认支持一步异步（rollout 用旧权重，训练用新权重）。这个实验暗示你可以更激进地分离推理和训练节点、甚至引入更多异步，只要配合双侧裁剪（见 3.4 节）控制步幅。

### 3.3 离线和在线数据过滤

在消融实验中，发现**按难度过滤数据集对训练性能有显著影响**。同时采用离线过滤（训练前）和在线过滤（训练中选择性筛选 rollout）。

#### 3.3.1 离线数据过滤

在尝试用 Deepscaler 数学数据集训练 DeepSeek-R1-Distill-Qwen-7B 时，发现**过滤掉过于简单或过于困难的题目非常重要**。

使用未过滤数据集时，奖励几乎没有改善（见图 8a）。过滤掉基础模型 pass@8 高于 50% 或低于 12.5% 的问题后，奖励显著改善（见图 8b）。

**关键过滤条件**：
- **去除过简单题**：pass@8 > 50%（基础模型几乎总能做对）
- **去除过难题**：pass@8 < 12.5%（基础模型几乎从不做对，缺乏有效学习信号）

基于此，还使用 DeepSeek-R1-Distill-Qwen-7B 对 INTELLECT-2 训练数据集进行了预过滤。

> 📐 **公式解释：pass@k 的含义**
>
> pass@k 是编程/数学评测中的标准指标：模型独立生成 k 条响应，只要其中至少一条正确，则视为"通过"。
>
> $$\text{pass@k} = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}$$
>
> 其中 $n$ 是总采样数，$c$ 是其中正确的数量。对于 pass@8 ≈ 0.5，意味着 8 次尝试中大约有一半正确，题目处于"有挑战性但可解"的 Goldilocks 区域——正是 RL 最有效的难度范围。

> 🔍 **深入理解：为什么难度过滤如此关键**
>
> GRPO（及 RLOO）依赖**组内相对奖励**计算 advantage。如果一个问题对应的所有 rollout 都得到相同奖励（全对或全错），该组的 advantage 全为零，**没有任何训练信号**（除了 KL 和熵等辅助损失）。
>
> - **过简单题（pass@8 > 50%）**：大多数 rollout 得 1，advantage ≈ 0
> - **过难题（pass@8 < 12.5%）**：大多数 rollout 得 0，advantage ≈ 0
> - **适中题（12.5% < pass@8 < 50%）**：同一组内既有成功也有失败的 rollout，产生有意义的正负 advantage
>
> **对你的 Shopify 实验直接建议**：你的 423 个 prompt 中，建议先用当前 Qwen3-4B checkpoint 跑一遍 pass@8（或 pass@4），过滤掉两个极端。具体阈值可参考 INTELLECT-2 的 [12.5%, 50%]，也可以根据你的数据分布调整。

#### 3.3.2 在线数据过滤

GRPO 和 RLOO 等算法依赖组内相对奖励计算 advantage。如果某个问题的所有完成响应都得到相同奖励（binary 0/1 的情况下），则所有样本的 advantage 均为零，不会产生任何训练信号。

为缓解这一问题，**采用在线过滤，持续从推理工作节点收集响应，直到获得足够多的非零 advantage 样本，才执行一次训练步骤**。这同时增加了每个训练步骤需要的推理量，使系统能够接纳更多去中心化推理节点。

> 🔍 **深入理解：在线过滤的实现思路**
>
> 实践中，"非零 advantage"等价于"同一组 rollout 中至少有一个正确、一个错误"。在线过滤的逻辑：
>
> 1. 持续从推理节点接收 rollout batch（Parquet 文件）
> 2. 按 prompt 分组，检查每组的 reward 方差是否 > 0
> 3. 只有方差 > 0 的组才加入训练 batch
> 4. 累积足够多有效样本后，才触发一次训练步骤
>
> **verl 移植方案**：在 verl 的数据加载器中，可以在 `make_minibatch` 或等价的 rollout 聚合步骤中加入过滤逻辑：
> ```python
> # 伪代码：过滤零 advantage 的组
> valid_groups = [g for g in rollout_groups if g.rewards.std() > 0]
> ```
> 对于你的 binary compile reward，这等价于过滤掉"全编译成功"或"全编译失败"的 prompt 组。

### 3.4 双侧 GRPO 裁剪以提高训练稳定性

训练中遭遇了损失和梯度范数尖峰，导致模型坍塌（model collapse），**尤其在模型规模增大时更为明显**。检查后发现，主要原因是 GRPO 和类 PPO 训练目标中的**单侧 token 概率比值裁剪**。

**原始 GRPO 目标**（无 KL 惩罚）：

$$\mathcal{J}_\text{GRPO}(\theta) = \mathbb{E}_{q \sim P(Q),\ \{o_i\}_{i=1}^G \sim \pi_{\theta_\text{old}}(O|q)}$$

$$\frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left[ \min\left( \frac{\pi_\theta(o_{i,t}|q, o_{i,<t})}{\pi_{\theta_\text{old}}(o_{i,t}|q, o_{i,<t})} \hat{A}_{i,t},\ \text{clip}\left( \frac{\pi_\theta(o_{i,t}|q, o_{i,<t})}{\pi_{\theta_\text{old}}(o_{i,t}|q, o_{i,<t})},\ 1-\varepsilon,\ 1+\varepsilon \right) \hat{A}_{i,t} \right) \right]$$

> 📐 **公式解释：原始 GRPO 的单侧裁剪问题**
>
> - $\frac{\pi_\theta(o_{i,t}|q, o_{i,<t})}{\pi_{\theta_\text{old}}(o_{i,t}|q, o_{i,<t})}$：当前策略与旧策略在 token $t$ 处的概率比（importance ratio）
> - $\hat{A}_{i,t}$：token $t$ 处的优势值估计（来自组内归一化的奖励）
> - $\varepsilon$：裁剪超参数（通常为 0.2），控制策略更新幅度
> - $\text{clip}(\cdot, 1-\varepsilon, 1+\varepsilon)$：将比值限制在 $[0.8, 1.2]$ 范围内
>
> **问题所在**：当 $\hat{A}_{i,t} < 0$（即该 token 对应负 advantage，应该减少其概率）时，$\min$ 操作不会应用裁剪——因为增大概率比会使损失变大，$\min$ 会选择未裁剪的更小值。这意味着**对于负 advantage 的 token，概率比可以无限增大**，导致极端的梯度更新。

其中 $\hat{A}_{i,t}$ 是每个采样组内的优势估计，$\varepsilon$ 是用于裁剪 token 概率比的参数，防止过大的损失和梯度更新。

**问题在于**：对于负 advantage 值，由于 $\min$ 操作，裁剪不会生效——增大概率比（远离坏的 rollout）的更新是被鼓励的。但当 $\frac{\pi_\theta}{\pi_{\theta_\text{old}}}$ 取极大值时，这会导致巨大的损失和梯度更新。

**INTELLECT-2 的修复——双侧裁剪**：引入额外超参数 $\delta$，对负 advantage 情况下的 token 概率比增加上界：

$$\mathcal{J}_\text{GRPO}(\theta) = \mathbb{E}_{q \sim P(Q),\ \{o_i\}_{i=1}^G \sim \pi_{\theta_\text{old}}(O|q)}$$

$$\frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left[ \min\left( \min\left( \frac{\pi_\theta(o_{i,t}|q, o_{i,<t})}{\pi_{\theta_\text{old}}(o_{i,t}|q, o_{i,<t})},\ \delta \right) \hat{A}_{i,t},\ \text{clip}\left( \frac{\pi_\theta(o_{i,t}|q, o_{i,<t})}{\pi_{\theta_\text{old}}(o_{i,t}|q, o_{i,<t})},\ 1-\varepsilon,\ 1+\varepsilon \right) \hat{A}_{i,t} \right) \right]$$

> 📐 **公式解释：双侧裁剪的作用**
>
> 新引入的 $\delta$ 超参数（在 INTELLECT-2 实验中设置为 4）为概率比设置了绝对上界：
>
> - 当 $\hat{A}_{i,t} > 0$（好的 token）：外层 $\min$ 的行为与原始 GRPO 相同
> - 当 $\hat{A}_{i,t} < 0$（坏的 token）：原始 GRPO 允许比值无限增大（鼓励远离坏 rollout），新版本通过 $\min(\text{ratio}, \delta)$ 将比值上界限制在 $\delta$
>
> $\delta$ 的设定原则：**必须大于 $1+\varepsilon$**（否则会阻止合法的、移离坏 rollout 的更新），但不能过大（否则失去防止梯度爆炸的作用）。INTELLECT-2 使用 $\varepsilon=0.2, \delta=4$。
>
> **本质**：这是一个对 PPO clip 的非对称设计缺陷的修复。正 advantage 一侧（鼓励好行为）的更新本来就有 clip 限制；负 advantage 一侧（惩罚坏行为）之前没有上界，现在用 $\delta$ 补上了。
>
> **并行工作验证**：论文提到"concurrent work [25]"也报告了同样的发现，与 DAPO 中对 clip-higher 的讨论相呼应。

**实验结果**：加入这个修改后，训练稳定性显著提升。

> 🔍 **深入理解：verl/GRPO 用户如何迁移双侧裁剪**
>
> 在 verl 的 GRPO 实现中，找到 loss 计算的 clip 部分，通常形如：
>
> ```python
> # 原始单侧裁剪（verl 默认）
> ratio = torch.exp(log_probs - old_log_probs)
> pg_loss1 = -advantages * ratio
> pg_loss2 = -advantages * torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps)
> pg_loss = torch.max(pg_loss1, pg_loss2).mean()
> ```
>
> 修改为双侧裁剪：
> ```python
> # 双侧裁剪（INTELLECT-2 方案）
> ratio = torch.exp(log_probs - old_log_probs)
> # 对负 advantage，额外限制 ratio 上界
> ratio_clipped_upper = torch.where(advantages < 0, torch.clamp(ratio, max=delta), ratio)
> pg_loss1 = -advantages * ratio_clipped_upper
> pg_loss2 = -advantages * torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps)
> pg_loss = torch.max(pg_loss1, pg_loss2).mean()
> ```
>
> 推荐参数：$\varepsilon=0.2$，$\delta=4$（INTELLECT-2）或 $\delta=3$（DAPO 设置）。

### 3.5 大规模训练不稳定性的缓解

双侧 GRPO 裁剪显著减少了损失和梯度尖峰，但在使用更大模型时，仍观察到额外类型的训练不稳定性，这与大规模预训练中遇到的不稳定性类似。

#### 梯度范数持续增大

随着训练进行，即使没有即时尖峰，梯度范数也**持续缓慢增大**，且该现象与模型规模正相关——32B 模型比 7B 模型更明显。与预训练研究的发现类似，梯度范数增大往往先于更严重的不稳定事件，是潜在训练坍塌的早期预警。

**解决方案**：采用激进的梯度裁剪（阈值低至 0.05-0.1），有效缓解稳定性问题，且不显著阻碍收敛，提供了稳定性和训练效率之间良好的权衡。虽然不能完全消除不稳定问题，但能显著延迟梯度增长阶段，推迟潜在的训练坍塌。

#### Token 概率裁剪比值持续增大

训练中观察到 token 概率 clip ratio 稳定上升，与梯度范数的上升直接相关。Clip ratio 有效地追踪了相邻优化步骤之间 logit 的差异。

#### 熵损失模式

训练中识别出熵损失的特征模式（见图 10）：熵初期下降，在约 150 步时开始反弹。熵反弹通常先于灾难性的模型完全坍塌。增大 KL 惩罚系数能延迟坍塌，但也减缓了学习速度，因此不是有效的缓解策略。

#### QwQ 比 DeepSeek-R1-Distill-Qwen-32B 更难训练

尽管两者都基于相同的预训练模型（Qwen 2.5），在 QwQ 基础上的训练表现出比 DeepSeek-R1-Distill-Qwen-32B 更差的稳定性。假设差异来源于 **QwQ 已经历过一轮 RL 训练**——先前的 RL 训练似乎使模型在后续优化时更容易不稳定，暗示**经历多轮奖励优化的模型可能越来越难以稳定微调**。

#### torch.compile 导致的不稳定性

观察到使用 `torch.compile` 会在训练后期导致灾难性坍塌，与模型规模无关（见图 11）。问题很可能源于 `torch.compile` 生成的单个错误内核。最终决定在整个代码库中禁用 `torch.compile`，代价是内存使用略微增加。

---

## 4. 实验

### 4.1 实验设置

以 QwQ-32B 为基础模型，使用带修改的 GRPO 训练，关键超参数：
- 裁剪阈值：$\varepsilon = 0.2$，$\delta = 4$
- 熵损失系数：1e-4
- KL 散度损失系数：0.001
- $\alpha$（任务奖励与长度奖励平衡）：0.0003
- 梯度范数裁剪：0.1
- 学习率：3e-7，25 步 warmup
- 每个 rollout 步骤：生成 4096 个样本（16 个响应 × 256 个提示）
- 每次优化步骤：8 个 optimizer step，batch size 512
- 两步异步以提升吞吐量
- 使用 **token 级别** policy loss（而非 sample 级别），参照 DAPO 和 Dr. GRPO
- 最大序列长度：32K
- **FSDP2 + 激活重计算**（activation recomputation）
- Flash Attention 2
- log-probabilities 在训练集群上用策略权重单独计算（vLLM 的数值稳定性不足）

**序列打包（Sequence Packing）**：为最大化 32K 序列长度下的计算效率，实现了序列打包，通过调整 attention mask 并将样本拼接到序列维度，避免对填充 token 浪费计算。此优化对扩展到 20K+ 序列长度**至关重要**，显著减少了训练时间。

> 🔍 **深入理解：token 级 vs. sample 级 loss**
>
> **Sample 级 loss（原始 GRPO）**：对每条响应的所有 token loss 求平均，再对组内所有响应求平均。长响应和短响应权重相同。
>
> **Token 级 loss**：直接在所有 token 上求平均，等效于对长响应加权更多。
>
> DAPO 的消融实验表明 token 级 loss 更稳定：因为 sample 级 loss 会给长但错误的响应（贡献大量负 advantage token）分配不当的大梯度。Token 级 loss 通过自然的权重均摊缓解了这一问题。
>
> **verl 配置**：在 verl 的 actor 配置中，对应 `loss_agg_mode: "token"` vs. `"sample"`。

### 4.2 结果

进行了两个主要实验：
- **TARGET-SHORT**：目标长度 $\{1000, 2000, 3000, 4000\}$ token
- **TARGET-LONG**：目标长度 $\{2000, 4000, 6000, 8000, 10000\}$ token

**计算利用率**：SHARDCAST 广播到所有节点平均需要 14 分钟（约 590 Mb/s 带宽，传输 62 GB 权重）。TARGET-SHORT 中，广播完成约 10 分钟后第一批数据文件提交，TOPLOC 验证通常在 1 分钟内完成。

**训练计算比**：两个实验中，训练与推理 FLOPs 比均约为 **4.5×**（推理占总计算量的约 82%）。

**Benchmark 性能**（最终评测用最长目标长度 10,000）：

| 模型 | AIME24 | AIME25 | LiveCodeBench (v5) | GPQA-Diamond | IFEval |
|------|--------|--------|-------------------|--------------|--------|
| **INTELLECT-2** | **78.8** | **64.9** | **67.8** | 66.8 | 81.5 |
| QwQ-32B | 76.6 | 64.8 | 66.1 | 66.3 | **83.4** |
| Qwen-R1-Distill-32B | 69.9 | 58.4 | 55.1 | 65.2 | 72.0 |
| Deepseek-R1 | 78.6 | **65.1** | 64.1 | **71.6** | 82.7 |

INTELLECT-2 在数学和编程 benchmark 上超越了 QwQ-32B，IFEval 略有下降（可能因为纯数学/编程训练而非通用指令遵循训练）。

---

## 5. 讨论：测试时计算范式中的去中心化训练

随着 LLM 的计算需求增长，跨数据中心的分布式训练变得越来越重要。与预训练扩展不同，**测试时计算扩展天然适合去中心化训练**：它减少了协调需求，并将计算压力从训练转向推理，使更多异构设备能够参与。

**异步 RL 隐藏了大部分通信开销**：在 INTELLECT-2 中，异步 RL 通过 4-5 步延迟有效隐藏了 RL 流水线中的各种阻塞阶段——包括权重广播、环境验证、无许可验证和相对 KL log-probability 计算。

**推理将消耗大部分计算**：在 INTELLECT-2 中，训练与推理计算比约为 1:4（推理占 80%）。预计随着测试时推理链变长，这个比例会进一步向推理倾斜。这种计算需求的不对称性重塑了去中心化 RL 的扩展动态——通过将大部分工作负载转移到推理端（显存需求显著低于训练），去中心化训练在更广泛的硬件上变得可行。

---

## 6. 结论与未来工作

INTELLECT-2 是对 32B 语言模型进行首次全球分布式 RL 训练的重要里程碑，证明了去中心化推理模型训练的可行性。

**未来工作方向**：
1. **提高推理与训练计算比**：推理天然无限可并行化，无需工作节点间通信，因此更高推理占比的 RL 配方非常适合去中心化。VinePPO 等方法通过 Monte Carlo 估计价值而非依赖 value network，值得探索
2. **工具调用推理模型**：最新的专有推理模型拥有网页浏览、代码解释器等工具调用能力，初步研究结果有望进一步扩展
3. **众包 RL 任务和环境**：构建多样化 RL 环境是一个高度可并行化的软件工程问题，天然适合社区驱动
4. **模型融合与 DiLoCo**：在不同推理领域训练的模型的融合，可能使去中心化训练再扩展一个数量级

---

## 译者关键洞察

### 对你的 verl + Qwen3-4B + GiGPO 实验的直接建议

**1. 立即可用：双侧 GRPO 裁剪（优先级：高）**

这是 INTELLECT-2 最重要的算法贡献，且完全可移植到单机 verl。在 verl 的 actor loss 计算中加入 $\delta$ 上界（推荐 $\delta=4$，$\varepsilon=0.2$）。如果你观察到训练中的梯度尖峰或奖励骤降，这是第一个应该尝试的修复。

**2. 立即可用：离线数据过滤（优先级：高）**

用当前 checkpoint 对你的 423 个 prompt 做 pass@8 评估（8 次独立采样，统计编译成功率）：
- 去除成功率 > 50% 的 prompt（太简单，advantage ≈ 0）
- 去除成功率 < 12.5% 的 prompt（太难，advantage ≈ 0）
- 剩余 prompt 是 RL 的有效训练数据

注意：423 个 prompt 数量偏少，过滤后可能进一步减少。建议**扩充数据集**是优先于调参的前置任务。

**3. 立即可用：在线数据过滤（优先级：中）**

在 verl 的 rollout 聚合阶段，过滤掉同一 prompt 的 rollout 组中 reward 方差为 0 的组。对 binary reward，等价于：只保留"至少一个编译成功、至少一个编译失败"的 prompt 组。这直接解决了 GiGPO + binary reward 在 all-correct/all-wrong 问题上的零梯度问题。

**4. 参考：梯度裁剪阈值（优先级：中）**

INTELLECT-2 使用 0.05-0.1 的激进梯度裁剪（比常见的 1.0 小一个数量级）。如果你的训练不稳定，尝试降低梯度裁剪阈值到 0.1 甚至 0.05。

**5. 参考：Token 级 loss（优先级：低）**

确认 verl 配置使用 `token` 级别 loss 而非 `sample` 级别，这在长 response 场景下更稳定。

**6. 关于 GiGPO vs. GRPO 的思考**

INTELLECT-2 使用标准 GRPO（组内归一化），与你的 GiGPO 思路类似。GiGPO 的实例级归一化理论上对 prompt 难度更鲁棒，与 INTELLECT-2 的难度过滤方法是互补的——数据过滤解决了系统层面的问题，GiGPO 解决了单次 rollout 的计算层面问题。两者结合应该有协同效应。

**7. TOPLOC 对单机设置的启示**

不需要 TOPLOC 的密码学验证，但其**数据质量检查清单**值得借鉴：格式检查、值域范围检查、采样确定性检查。在 verl 的数据流中加入这些轻量级检查，可以及早发现 reward hacking 或数据异常，避免浪费训练计算。

### 核心公式速查

| 公式 | 含义 | INTELLECT-2 参数 |
|------|------|-----------------|
| $r_\text{total} = r_\text{task} - \alpha \|l_\text{target} - l_y\|$ | 带长度惩罚的总奖励 | $\alpha=0.0003$ |
| $\text{seed} = \text{addr} \cdot \text{step} + \text{submissions}$ | 防作弊的确定性采样种子 | — |
| 双侧裁剪：$\min(\text{ratio}, \delta) \cdot \hat{A}$（当 $\hat{A} < 0$） | 负 advantage 时的比值上界 | $\delta=4, \varepsilon=0.2$ |
| pass@8 过滤：$[12.5\%, 50\%]$ | 有效训练难度区间 | — |

---

*翻译整理自 arXiv:2505.07291，INTELLECT-2，Prime Intellect Team，2025-05-12。*
*译者针对 verl + Qwen3-4B + GiGPO + binary reward 单机实验场景做了专项注释。*
