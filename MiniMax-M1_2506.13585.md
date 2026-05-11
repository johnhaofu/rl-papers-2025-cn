# MiniMax-M1：用 Lightning Attention 高效扩展测试时计算

**arXiv**: 2506.13585 · **作者**: MiniMax · **2025-06-16**

---

## 摘要

我们介绍 **MiniMax-M1**——世界上首个开源、大规模**混合注意力推理模型**。MiniMax-M1 基于混合专家（MoE）架构，结合 **Lightning Attention** 线性注意力机制，在此前 MiniMax-Text-01 模型基础上构建，总参数量 **456B**，每个 token 激活 **45.9B** 参数，共 32 个专家。

模型原生支持 **1M tokens** 上下文长度——是 DeepSeek R1 的 8 倍。Lightning Attention 使测试时计算的扩展效率极高：在生成长度 100K tokens 时，M1 仅消耗 DeepSeek R1 约 25% 的 FLOPs。

M1 使用大规模 RL 训练，覆盖传统数学推理到**基于沙盒的真实软件工程环境**。我们提出 **CISPO**（Clipped IS-weight Policy Optimization），通过裁剪重要性采样权重而非 token 更新本身来稳定训练，在效率上优于 GRPO 和 DAPO——在 Qwen2.5-32B 的受控实验中，CISPO 达到 DAPO 相同性能所需训练步数仅为后者的 **50%**。

我们发布两个版本：**MiniMax-M1-40k**（中间版本）和 **MiniMax-M1-80k**（最终版本），分别对应 40K 和 80K tokens 的最大生成长度。在 SWE-bench Verified（软件工程）、TAU-bench（工具使用）、OpenAI-MRCR（长上下文）等 benchmark 上，M1 达到或超过 DeepSeek-R1 和 Qwen3-235B，特别在复杂软件工程、工具使用和长上下文任务上优势突出。完整 RL 训练在 512 块 H800 GPU 上耗时 **3 周**，租用成本约 **53.4 万美元**。

> 🔍 **深入理解：这篇论文为何重要**
>
> **三个突破同时发生**：(1) 首个用线性注意力做大规模 RL 推理训练的开源模型——之前所有竞争级 LRM（o1、R1、Qwen3）全部用标准 softmax attention；(2) 提出 CISPO 算法，解决长序列 RL 训练中 token 被裁剪掉的根本问题；(3) 把 SWE-bench 级别的真实软件工程沙盒环境整合进 RL 训练循环，不再只是 eval benchmark。
>
> **对 Agentic RL 工程师的意义**：你在 Shopify Horizon 上用 GiGPO + binary reward 做的恰好是 M1 SWE 方向的简化版本。M1 论文给出了他们的完整 pipeline——从数据构建、沙盒设计到 reward 设计——是少数公开披露 agentic SWE RL 训练细节的工作之一。

---

## 1. 引言

大规模推理模型（LRM），如 OpenAI o1 和 DeepSeek-R1，通过大规模 RL 扩展推理链长度，在复杂任务上取得了显著成功。然而，在传统 Transformer 架构下持续扩展推理过程面临根本瓶颈：**softmax attention 的计算复杂度是序列长度的平方**，这使得生成数十万 tokens 的推理链在计算上极为昂贵。

已有多种方案尝试解决这一问题——稀疏注意力、线性注意力、状态空间模型（SSM）、线性 RNN——但这些方法在大规模推理模型中均未得到充分验证，当前所有具有竞争力的 LRM 都依然采用传统注意力设计。唯一的例外是腾讯的 Hunyuan-T1，它采用 Mamba 架构，但未开源且披露细节有限。

MiniMax-M1 旨在构建并开源一个能**高效扩展测试时计算**的大规模推理模型，证明混合 attention 架构可以在工业级 RL 训练中与 softmax-only 模型竞争甚至超越。

**核心贡献**：
1. **架构**：456B MoE + Lightning Attention 混合架构，原生 1M 上下文，推理 FLOPs 效率大幅优于标准 Transformer
2. **RL 算法**：提出 CISPO，解决长序列 RL 训练中关键 token 被裁剪的问题
3. **训练数据与环境**：涵盖数学、逻辑推理、竞赛编程、**真实软件工程沙盒环境**，以及通用任务（由生成式奖励模型评判）
4. **双版本**：40K 和 80K thinking budget 两个检查点，展示思考预算 scaling 的收益

> 🔍 **深入理解：Lightning Attention 的本质优势**
>
> 标准 softmax attention 的 KV cache 随序列长度线性增长，而计算本身是 O(n²)——生成 128K token 时计算量是生成 64K token 的 4 倍。Lightning Attention（基于线性注意力的 I/O-aware 实现）理论上是 O(n)，意味着生成 128K token 的计算量只是 64K 的 2 倍。
>
> M1 的混合设计：每 7 个 softmax attention 块后跟 1 个 Lightning Attention 块。这不是激进的"全部替换"，而是在保留 softmax attention 强大表达能力的同时，用 Lightning Attention 处理超长序列的局部信息汇聚，达到效率和能力的平衡。
>
> **对 RL 训练的影响**：rollout 是 RL 最大的瓶颈之一。当推理链长达 40K-80K tokens 时，Lightning Attention 的线性计算复杂度让 rollout 速度显著提升，这是 M1 能在 3 周内跑完完整 RL 训练的关键原因之一。

---

## 2. 可扩展 RL 的准备：持续预训练与 SFT

### 2.1 持续预训练：RL 扩展的基础

为了在保证多样性的同时增强基础模型的推理和长上下文能力，作者在 MiniMax-Text-01 基础上继续训练了 **7.5T tokens**。

**训练数据**：
- 完善 Web 和 PDF 解析机制，提升数学和代码相关数据的召回率
- 优先提取来自网页、论坛和教材的 QA 对，**严格避免使用合成数据**
- 对 QA 数据进行语义去重，保持多样性和唯一性
- STEM（科学、技术、工程、数学）、代码、书籍和推理相关数据的比例提升至 **70%**

**训练配置**：
- 降低 MoE 辅助损失系数，以缓解辅助损失对整体模型性能的负面影响
- 以 8e-5 的恒定学习率训练 2.5T tokens，随后在 5T tokens 上衰减至 8e-6

**长上下文扩展**：
混合闪电架构模型在上下文长度扩展上具有更高的复杂性。过于激进的扩展会导致训练过程中的梯度爆炸——这源于早期层和后期层的参数优化速度不匹配（Lightning Attention 的早期层和后期层具有不同的衰减率，使早期层更关注局部信息）。

解决方案是**分四阶段平滑扩展上下文长度**：从 32K 窗口开始，最终将训练上下文扩展至 1M tokens。

> 🔍 **深入理解：为什么不用合成数据**
>
> 持续预训练阶段"严格避免合成数据"是一个有意思的选择，与许多开源项目的做法相反。原因在于：合成数据的分布偏差会在预训练阶段固化进模型，影响后续 RL 的探索空间。M1 的设计哲学是：预训练给模型真实世界知识的密实先验，SFT 注入推理模式，RL 再做真正的能力解锁——每个阶段职责分明，不让合成数据污染最底层的知识基础。
>
> **对比你的场景**：如果你在 Horizon RL 之前有预训练/SFT 阶段，这个设计原则值得借鉴：SFT 数据用真实的 Shopify 场景（真实的 issue + 真实的 fix），而不是生成的伪任务。

### 2.2 监督微调（SFT）：高效 RL 的精准对齐

持续预训练后，进行冷启动 SFT 以注入链式思维（CoT）推理模式。SFT 数据覆盖数学、编程、STEM、写作、QA 和多轮对话等多个领域，其中**数学和编程样本约占 60%**。这一阶段为后续 RL 提供更强的起点，使 RL 训练更高效稳定。

---

## 3. 高效 RL 扩展：算法与 Lightning Attention

### 3.1 CISPO：高效 RL 扩展算法

#### 背景：PPO 与 GRPO

**PPO 目标函数**：

$$\mathcal{J}_{\text{PPO}}(\theta) = \mathbb{E}_{q \sim \mathcal{D}, o_i \sim \pi_{\theta_{\text{old}}}(\cdot|q)} \left[ \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \min\left( r_{i,t}(\theta)\hat{A}_{i,t},\ \text{clip}(r_{i,t}(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_{i,t} \right) - \beta D_{\text{KL}}(\pi_\theta || \pi_{\text{ref}}) \right] \tag{1}$$

> 📐 **公式解释：PPO 目标函数**
>
> - $r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} | q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} | q, o_{i,<t})}$ 是**重要性采样（IS）权重**：当前策略与旧策略生成同一 token 的概率之比
> - $\hat{A}_{i,t}$ 是第 $i$ 条响应第 $t$ 个 token 的**优势估计**：这个 token 比平均水平好多少
> - $\min(\cdot, \text{clip}(\cdot))$ 是 PPO 的**信任域约束**：当 $r_{i,t}$ 超出 $[1-\epsilon, 1+\epsilon]$ 时，梯度被裁剪为零，阻止更新幅度过大
> - $\beta D_{\text{KL}}$ 是 KL 正则项，防止策略偏离参考模型太远
> - **多步 minibatch 更新**：PPO 允许用同一批 rollout 数据做 $K$ 次梯度更新，IS 权重用于纠正分布偏移
>
> **直觉**：PPO 的核心思想是"保守更新"——如果某个 token 的新旧概率比变化太大，就停止更新这个 token，防止策略崩溃。

其中 GRPO（DeepSeek-R1 使用的算法）去掉了 value model，直接用 group relative advantage 定义优势：

$$\hat{A}_{i,t} = \frac{R_i - \text{mean}(\{R_j\}_{j=1}^G)}{\text{std}(\{R_j\}_{j=1}^G)} \tag{2}$$

> 📐 **公式解释：GRPO 的组内相对优势**
>
> - 对每个问题 $q$，采样 $G$ 条响应 $\{o_i\}_{i=1}^G$
> - $R_i$ 是第 $i$ 条响应的奖励（数学题用 rule-based verifier；SWE 用沙盒执行结果）
> - 同一条响应内所有 token 共享同一个优势值（token-level loss 的实现中，整条响应内每个 token 的 $\hat{A}_{i,t}$ 相同）
> - 标准化使优势均值为 0、方差为 1，稳定训练数值
>
> **GRPO 省去了 critic 网络**，大幅降低内存占用——这对 456B 参数的 M1 尤为重要。M1 最终也采用 group relative advantage，只是将 PPO 的 token clipping 替换为 IS-weight clipping。

#### Token Clipping 的问题

在混合架构的 zero-RL 训练中，作者发现 GRPO 算法**阻碍了长 CoT 推理行为的涌现**。通过大量消融实验，他们将根本原因锁定在 PPO/GRPO 的 **token 裁剪操作**上。

具体问题：反事实推理（reflective reasoning）中的关键词——如 `However`、`Recheck`、`Wait`、`Aha`——在 base model 中概率极低。在第一次 on-policy 更新后，这些 token 的 $r_{i,t}$ 值会变得很高（新旧策略概率比很大）。

**PPO/GRPO 的裁剪机制会把这些 token 的梯度直接清零**，阻止它们在后续 off-policy 更新中得到强化。这些低概率但关键的"分叉"token 是推理路径的分支点，失去对它们的梯度更新意味着模型无法学会在思考过程中进行自我纠错——这正是 long CoT 能力的核心。

> 🔍 **深入理解：为什么 token clipping 对推理特别有害**
>
> 这个问题在短任务上不明显，但在 LRM 上被放大了。原因是：
>
> 1. **推理链越长，稀有 token 越重要**：数学解题中一个 "Wait, let me reconsider" 可能逆转整条错误推理链，拯救一道题的得分。这种 token 在预训练中出现频率低，但在推理中价值极高。
>
> 2. **多步 minibatch 更新放大问题**：PPO 用同一批数据做 16 次更新（M1 论文提到 16 rounds of off-policy updates）。第 1 次更新后 $r_{i,t}$ 已经超出裁剪范围，后续 15 次更新中这个 token 永远得不到梯度——相当于浪费了 15/16 的更新机会。
>
> 3. **Lightning Attention 混合架构加剧了此问题**：Lightning Attention 对某些 token 的概率估计与标准 softmax attention 有差异，使得 $r_{i,t}$ 的分布更不稳定，token clipping 的负面影响更显著。
>
> **对你的启示**：如果你的 Horizon RL 使用 GRPO 并观察到 policy 无法学会更复杂的错误恢复行为，这可能就是原因。CISPO 是一个轻量修复：只需修改重要性采样权重的裁剪方式，不改变 advantage 估计。

#### CISPO 算法：裁剪 IS 权重而非 Token 更新

**基础：带修正分布的 REINFORCE 目标**

$$\mathcal{J}_{\text{REINFORCE}}(\theta) = \mathbb{E}_{(q,a) \sim \mathcal{D},\ o_i \sim \pi_{\theta_{\text{old}}}(\cdot|q)} \left[ \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \text{sg}(r_{i,t}(\theta))\hat{A}_{i,t} \log \pi_\theta(o_{i,t} \mid q, o_{i,<t}) \right] \tag{3}$$

> 📐 **公式解释：带 stop-gradient 的 REINFORCE**
>
> - $\text{sg}(\cdot)$ 是 **stop-gradient 操作**：$r_{i,t}(\theta)$ 作为系数参与计算，但不传播梯度
> - 相比于 PPO 的代理损失（surrogate loss），这里直接优化对数似然 $\log \pi_\theta$
> - IS 权重 $r_{i,t}(\theta)$ 作为**加权系数**而不是被裁剪的目标——这是与 PPO 的关键区别
>
> 这个目标等价于：用旧策略收集数据，然后以 IS 权重纠正分布偏移，优化当前策略的对数概率。没有裁剪，每个 token 都会贡献梯度。

**CISPO 目标函数**：

$$\mathcal{J}_{\text{CISPO}}(\theta) = \mathbb{E}_{(q,a) \sim \mathcal{D},\ \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot|q)} \left[ \frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \text{sg}(\hat{r}_{i,t}(\theta))\hat{A}_{i,t} \log \pi_\theta(o_{i,t} \mid q, o_{i,<t}) \right] \tag{4}$$

其中 $\hat{r}_{i,t}(\theta)$ 是**裁剪后的 IS 权重**：

$$\hat{r}_{i,t}(\theta) = \text{clip}\left(r_{i,t}(\theta),\ 1 - \epsilon_{\text{low}}^{IS},\ 1 + \epsilon_{\text{high}}^{IS}\right) \tag{5}$$

> 📐 **公式解释：CISPO 的核心——IS 权重裁剪**
>
> **PPO 裁的是什么**：裁剪代理目标 $\min(r \cdot \hat{A},\ \text{clip}(r)\cdot\hat{A})$，当 $r > 1+\epsilon$ 且 $\hat{A} > 0$ 时，梯度 = 0（token 被"丢弃"）
>
> **CISPO 裁的是什么**：裁剪 IS 权重本身 $\hat{r} = \text{clip}(r, 1-\epsilon_{\text{low}}^{IS}, 1+\epsilon_{\text{high}}^{IS})$，但梯度目标是 $\hat{r} \cdot \hat{A} \cdot \log\pi_\theta$——即使 $r$ 很大，$\hat{r}$ 被裁剪后仍然是一个正数，**梯度不为零**
>
> **关键差异总结**：
> | 方法 | 大 $r$，$\hat{A}>0$ 时 | 对关键低概率 token 的处理 |
> |------|----------------------|--------------------------|
> | PPO/GRPO | 梯度 = 0（token 被丢弃）| 第一次更新后永久丢失 |
> | CISPO | 梯度 ∝ $\hat{r}_{\text{high}} \cdot \hat{A}$（非零）| 持续获得梯度，幅度被限制 |
>
> **$\epsilon_{\text{low}}^{IS}$ 的设置**：实验中没有设置下界（$\epsilon_{\text{low}}^{IS}$ 设为很大的值，实际上不裁剪下界）——只裁剪上界 $\epsilon_{\text{high}}^{IS}$。这是因为对于"不该继续加强的坏 token"（$r$ 很小），不需要进一步限制其影响。
>
> **梯度偏差问题**：IS 权重裁剪会引入轻微梯度偏差（因为 $\hat{r} \neq r$），但作者认为这是可接受的代价——保留所有 token 的梯度贡献，尤其对长响应中的稀有关键 token 至关重要。

**统一框架**：为了展示 CISPO 与其他算法的关系，作者引入 token-wise mask $M_{i,t}$，给出统一目标：

$$\mathcal{J}_{\text{unify}}(\theta) = \mathbb{E} \left[ \frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \text{sg}(\hat{r}_{i,t}(\theta))\hat{A}_{i,t} \log \pi_\theta(o_{i,t} \mid q, o_{i,<t}) M_{i,t} \right] \tag{6}$$

其中 PPO 信任域隐式定义的 mask 为：

$$M_{i,t} = \begin{cases} 0 & \text{if } \hat{A}_{i,t} > 0 \text{ and } r_{i,t}(\theta) > 1 + \epsilon_{\text{high}} \\ 0 & \text{if } \hat{A}_{i,t} < 0 \text{ and } r_{i,t}(\theta) < 1 - \epsilon_{\text{low}} \\ 1 & \text{otherwise} \end{cases} \tag{7}$$

> 📐 **公式解释：统一框架下各算法的对比**
>
> 这个框架让各算法的本质差异一目了然：
>
> | 算法 | $\hat{r}_{i,t}$ | $M_{i,t}$ | 梯度目标 |
> |------|----------------|-----------|---------|
> | PPO | $r_{i,t}$（不裁剪 IS 权重）| 根据式(7)置 0 | 代理损失 |
> | GRPO | 同 PPO，无 value model | 同 PPO | 代理损失 |
> | DAPO | 同 PPO，增大上界 $\epsilon_{\text{high}}$ | 较宽松的式(7) | 代理损失 |
> | **CISPO** | $\text{clip}(r, 1-\epsilon_{\text{low}}^{IS}, 1+\epsilon_{\text{high}}^{IS})$ | **全为 1（不丢弃任何 token）** | $\log\pi_\theta$ |
>
> **CISPO 的本质**：把 PPO 的"拦路虎式约束"（不满足条件直接梯度清零）改为"软化约束"（IS 权重有上限，但梯度始终存在），同时回归 REINFORCE 风格的对数概率目标（更直接）。

**实验验证**：在 Qwen2.5-32B-base 上，以数学推理数据集训练，报告 AIME 2024 分数。如图 2 所示，CISPO 在相同训练步数下显著优于 GRPO 和 DAPO，且**仅用 50% 的训练步数就达到 DAPO 的最终性能**（即 2x 训练效率提升）。

实验设置：16 轮 off-policy 更新/generation batch，使用动态采样和长度惩罚（来自 DAPO），**无 KL 惩罚项**。

> 🔍 **深入理解：CISPO 与你的 v4 候选**
>
> 你目前用 GiGPO + binary reward 训练 Qwen3-4B。CISPO 是否是你的 v4 候选算法？以下是对比分析：
>
> **CISPO 适合你的场景吗？**
> - ✅ Binary reward：CISPO 完全兼容 binary reward（GRPO advantage 就是基于 binary reward 标准化）
> - ✅ 长序列任务：Shopify Horizon 的 agent rollout 可能产生数千 token，CISPO 保留所有 token 梯度的优势会体现出来
> - ✅ 实现简单：相比 GiGPO 的 group-relative 设计，CISPO 改动更少——只需修改 IS 权重裁剪逻辑
> - ⚠️ 与 GiGPO 的差异：GiGPO 在 group 内做相对 advantage，CISPO 在 token 级别做 IS 权重裁剪，两者正交——理论上可以结合
>
> **实施建议**：将你现有的 GRPO/GiGPO 代码中的代理损失函数替换为式(4)，裁剪 IS 权重而非目标，其余保持不变。超参 $\epsilon_{\text{high}}^{IS}$ 建议从 0.2 开始调试（约等于 PPO 的 $\epsilon=0.2$，但语义不同）。

### 3.2 Lightning Attention RL 扩展的挑战与解决方案

#### 计算精度不一致：训练核与推理核的精度错配

在 RL 训练中，重要性采样权重 $r_{i,t} = \pi_\theta / \pi_{\theta_{\text{old}}}$ 要求两个 forward pass（训练模式和推理模式）产生的 token 概率高度一致。

作者发现 Lightning Attention 的混合架构存在**训练模式和推理模式 token 概率不一致**的问题（图 3）。修复前 Pearson 相关系数约 0.9873，修复后提升至 0.9971。

根本原因：**LM head 输出层存在高幅激活值**，在较低精度下导致数值误差放大。

解决方案：将 LM output head 的精度提升至 **FP32**，使训练和推理概率重新对齐。

> 🔍 **深入理解：这对 RL 训练的实质影响**
>
> IS 权重 $r_{i,t}$ 的精度错误会直接导致错误的 advantage 加权。想象这个场景：模型在推理时生成了正确答案，得到 reward=1；但训练时由于精度不一致，某些 token 的 $r_{i,t}$ 被错误计算为 2.5（实际应为 1.05），触发 PPO 的裁剪阈值，梯度被清零。结果：reward 信号正确，但模型无法从这条成功的 rollout 中学习。这直接导致"reward 不增长"——正是 M1 团队最初遇到的问题。
>
> **Lightning Attention 特有的问题**：标准 softmax attention 的训练和推理内核在数值上几乎完全一致，因为 Flash Attention 的实现高度稳定。Lightning Attention 的线性递归结构对数值精度更敏感，特别是在极长序列的累积误差上。这是混合架构做 RL 的一个额外工程挑战。

#### 优化器超参数敏感性

MiniMax-M1 训练时发现梯度量级跨度极大，从 $10^{-18}$ 到 $10^{-5}$，且相邻迭代间梯度相关性弱。

使用 VeRL 默认的 AdamW 配置（$\beta_1=0.9, \beta_2=0.999, \epsilon=10^{-8}$）无法收敛。

作者将超参调整为：$\beta_1=0.9, \beta_2=0.95, \epsilon=10^{-15}$。

> 🔍 **深入理解：为什么 $\epsilon=10^{-15}$ 而非默认的 $10^{-8}$**
>
> AdamW 的更新公式中 $\epsilon$ 的作用是防止除零：$\Delta\theta \propto \frac{g}{\sqrt{v} + \epsilon}$。当梯度极小（$\sqrt{v} \approx 10^{-9}$）时，默认 $\epsilon=10^{-8}$ 会使分母被 $\epsilon$ 主导，导致对小梯度的更新幅度被人为放大——所有小梯度参数都以相似的步长更新，失去了 Adam 的"自适应"本质。将 $\epsilon$ 降至 $10^{-15}$ 使分母真正由梯度的二阶矩控制，恢复自适应性。
>
> $\beta_2=0.95$ 而非 0.999 则让二阶矩估计对近期梯度更敏感，适应 M1 中梯度相关性弱（相邻步骤差异大）的特性。

#### 早停机制：重复检测

复杂 prompt 会诱发模型生成病理性的长重复响应，产生极大梯度威胁训练稳定性。

解决方案：观察到进入重复循环后，每个 token 的概率急剧升高（接近确定性）。实施规则：**连续 3000 个 token 每个的概率均超过 0.99 时，立即截断生成**。这在不惩罚已有重复文本的前提下，从源头防止重复循环继续扩张。

---

## 4. 多样数据 RL 扩展

### 4.1 基于规则验证的推理密集型任务

**数学推理**：
- 从公开来源和官方竞赛收集数十万高质量、竞赛级别数学问题
- 清洗流程：移除不完整样本 → embedding 去重 → 严格与 SFT 数据集隔离（防止泄露）→ n-gram 和 embedding 方法过滤 benchmark 污染 → 过滤多子问题、证明题和二元判断题
- 用内部强推理模型计算 pass@10，**只保留 pass rate 在 0 到 0.9 之间的样本**（过难或过易均丢弃），最终获得约 **5 万条高质量数学样本**

> 🔍 **深入理解：0 < pass@10 < 0.9 的数据过滤哲学**
>
> 这个过滤条件的背后逻辑与 RL 的学习机理直接相关：
> - **pass@10 = 0**（10 次采样全错）：当前模型无论如何都无法解决，提供的 RL 信号几乎全为 0，是纯噪声
> - **pass@10 > 0.9**（几乎总能做对）：reward 几乎总为 1，advantage 接近 0，policy 无法从中学习任何新东西
> - **0 < pass@10 < 0.9**（"适当挑战区"）：模型有时能做对，有时做不对，advantage 方差大，RL 信号丰富
>
> 这本质上是 Vygotsky"最近发展区"理论在 RL 数据构建中的应用。对比你的 Horizon 场景：如果你所有 Shopify 任务都太难（模型从不成功）或太简单（模型总成功），RL 都会陷入停滞。定期用当前 checkpoint 评估 pass@k 来动态过滤训练数据，是值得考虑的工程实践。

**逻辑推理**：
基于 SynLogic 框架合成 41 种逻辑推理任务（如密码解密、数独），约 **5.3 万条样本**。难度参数经过仔细调整，确保当前强推理模型的 pass@10 > 0（可学习）且不超过 MiniMax-Text-01 的通过率上限（不过于简单）。随着训练中模型能力提升，难度动态增加。

**竞赛编程**：
从在线评测平台和编程网站收集公开题目，用 LLM 工作流为缺乏测试用例的题目生成完整测试套件，约 **3 万条样本**。

**软件工程（SWE）**：

受 SWE-bench 启发，从公开 GitHub 仓库中构建可验证的 RL 环境，主要包含 issue 和 PR（涵盖 bug 定位、代码修复和测试用例合成）。

核心是开发了一个**容器化沙盒环境**，模拟真实软件开发工作流：

- 环境支持**实际执行代码**，对 agent 提议的修改提供直接、可验证的反馈
- 预定义或新生成测试用例的**通过/失败状态**是 RL 的主要 reward 信号
- 通过所有相关测试用例 → 正向奖励；编译错误、运行时故障、测试用例回归 → 零或负奖励
- 每个样本包含：**问题描述**（bug report）+ **初始错误代码** + **关联测试用例集**
- 这一设置使 RL agent 能学会精准定位 bug、提出正确修复，甚至综合新的有效测试用例

> 🔍 **深入理解：M1 的沙盒环境 vs. 你的 compile-only 环境**
>
> 这是对你最有指导意义的部分。让我们做一个系统对比：
>
> | 维度 | M1 沙盒环境 | 你的 compile-only 环境 |
> |------|------------|----------------------|
> | 验证深度 | 运行测试用例 → pass/fail | 编译通过/失败 |
> | Reward 信号 | 测试通过率（连续或二元） | binary（0/1）|
> | 错误类型覆盖 | 编译错误 + 运行时错误 + 逻辑错误 | 仅编译错误 |
> | 环境复杂度 | 容器化，含完整依赖 | 轻量，仅编译器 |
> | Agent 行动空间 | 修改文件、定位 bug、写测试 | 生成代码 |
>
> **M1 的沙盒设计哲学**：环境必须能够区分"语法正确但语义错误"和"语义正确"。仅用编译结果作为 reward 信号（即你目前的方案）等价于只检查语法，无法对逻辑正确性给予奖励。
>
> **你的升级路径**：从 compile-only 到"运行测试用例"的过渡是提升 reward 信号质量的最重要一步。对于 Shopify Horizon 场景，这意味着：不仅检查模型生成的 Liquid/JS 代码能否编译，还需要检查它在模拟的 Shopify 环境中能否正确渲染或执行预期的商务逻辑。
>
> **实施难度**：M1 的容器化沙盒是工程密集型投资——他们专门开发了这一基础设施。对于你的 v4 实验，一个轻量化版本可能是：用 Shopify CLI 的 preview 功能 + 自动化 screenshot diff 作为额外 reward 信号，叠加在 compile reward 上。

### 4.2 通用领域任务：基于模型的反馈

对于无法用规则验证的任务（指令跟随、创意写作等），使用**生成式奖励模型（GenRM）**提供反馈。

**带 ground truth 的任务**：STEM 等事实性问题，答案客观但表达形式多样。用 GenRM 代替 rule-based checker，采用五级评分。

**无 ground truth 的任务**：指令跟随、创意写作等开放式任务。为每个 query 配对参考答案，RL 训练中采用两两比较框架，输出 -1/0/1（差于/相当于/优于参考答案）。

#### 长 CoT 生成式奖励模型的偏差问题（Length Bias）

发现 GenRM 存在严重的**长度偏差（length bias）**：倾向于给更长的输出更高分数，无论实际推理质量如何。这会误导 RL policy 优化，激励产出冗长但无实质的响应（即 reward hacking）。

解决方案：
1. 在 RL 训练期间**持续在线监控**长度偏差——实时检测 policy 是否在不增加任务成功率和推理深度的情况下增加输出长度
2. 检测到长度寻求行为时，立即触发 **GenRM 重新校准**
3. 在 RL 侧同时使用奖励塑形（reward shaping）、值裁剪（value clipping）和归一化，对 superficial 特征（如长度）脱敏

> 🔍 **深入理解：Length Bias 与 Reward Hacking 的关系**
>
> Length bias 是 LLM RL 中最常见的 reward hacking 形式之一。其发生机制：GenRM 在训练时见过更多"长且好"的回答，学到了"长 = 好"的虚假相关性。当 policy 用这个 GenRM 作为奖励时，发现"写更多废话"能轻松提升分数，而不需要实际改善推理质量。
>
> **持续在线监控**是关键创新：离线评估 GenRM 质量不足以防止 RL 中的 reward hacking，因为 policy 会主动探索 GenRM 的漏洞。M1 的方案——实时检测 policy 输出长度与任务成功率的相关性——提供了一个运行中的 reward hacking 检测器。
>
> **对你的 binary reward 场景的启示**：binary compile reward 本身不存在 length bias（编译通过就是通过，不管多长）。但如果你在未来引入生成式奖励模型来评估代码质量，需要特别注意这个问题。

### 4.3 多样数据的课程学习

RL 训练采用精心设计的**课程（curriculum）**和动态权重策略：

1. **第一阶段**：仅用规则可验证的推理密集型任务（数学、逻辑、竞赛编程、SWE），用 CISPO 训练
2. **第二阶段**：逐渐混入通用领域任务

这种混合 RL 鼓励模型学会**上下文相关的推理能力应用**：对可验证问题使用严格的逐步推理，对通用查询使用更灵活的生成方式——在统一的 policy 框架下，防止专业技能的灾难性遗忘，同时促进更广泛的泛化。

---

## 5. 扩展 RL 到更长思考：40K → 80K

第一阶段 RL 训练上限为 40K tokens 输出长度，得到 MiniMax-M1-40k。由于 M1 的混合架构原生支持近线性的长序列扩展，进一步将生成长度扩展至 80K tokens，得到 MiniMax-M1-80k。

**数据调整**：
- 用 40K checkpoint 评估 curated 数据集的 pass rate，移除容易样本（已被 40K 模型轻松解决）
- 调整分布，增加高难度数学和编程问题的比例
- 下采样合成推理数据（观察到这类数据在长上下文训练中会导致不稳定，生成重复且同质化的输出）

**渐进式窗口扩展策略**：
输出长度按阶段递增：40K → 48K → 56K → 64K → 72K → 80K。进入下一阶段的判断指标：
1. 已生成序列的 perplexity 收敛
2. 输出长度的 99th 百分位数接近当前上下文窗口上限

**训练不稳定性的根本原因与解决**：
在每个长度窗口的后期训练阶段，模型出现 pattern collapse——生成序列的后半部分退化为不连贯或乱码文本。

根本原因：在输出长度扩展过程中，负样本的长度比正样本增长更快（负样本更倾向于生成更长的错误推理），导致后期 token 的负梯度不成比例地大——这源于 GRPO advantage 归一化和 token-level loss 的固有不平衡性。

三项解决措施：
1. **重复检测 + 早停**：对连续高概率 token 序列做早期截断，防止重复响应过度消耗上下文窗口
2. **组合 sample-level loss 和 token-level 归一化**：缓解负-正样本不均衡，减轻负面影响
3. **降低梯度裁剪阈值和 $\epsilon_{\text{high}}^{IS}$**：进一步稳定生成

> 🔍 **深入理解：80K 思考预算是否越大越好？**
>
> M1-80k 在大多数 benchmark 上优于 M1-40k，但差距并不在所有任务上都均匀。数学竞赛（AIME 2025：76.9 vs 74.6）和 SWE-bench（56.0 vs 55.6）的提升明显，而通用任务提升有限。
>
> **关键洞察**：更长的思考预算对"需要深入探索才能找到答案"的任务（数学竞赛、复杂软件工程）帮助最大；对"一次思考就能回答"的任务几乎无益，反而可能增加推理延迟。
>
> **双 checkpoint 策略的工程意义**：M1 发布 40K 和 80K 两个版本，允许用户根据延迟/质量需求选择。40K 版本在工具使用（TAU-bench airline：60.0 vs 62.0）上甚至优于 80K——这暗示多轮工具使用场景中，每次思考不需要太长，过度思考反而可能引入幻觉或绕路。

---

## 6. 评估结果

### 6.1 核心 Benchmark 表现（Table 2 摘要）

| 任务 | DeepSeek-R1 | DS-R1-0528 | Qwen3-235B | M1-40k | M1-80k |
|------|-------------|------------|-----------|--------|--------|
| AIME 2024 | 79.8 | 91.4 | 85.7 | 83.3 | **86.0** |
| AIME 2025 | 70.0 | 87.5 | 81.5 | 74.6 | 76.9 |
| MATH-500 | 97.3 | 98.0 | 96.2 | 96.0 | 96.8 |
| LiveCodeBench | 55.9 | 73.1 | 65.9 | 62.3 | 65.0 |
| SWE-bench Verified | 49.2 | **57.6** | 34.4 | 55.6 | 56.0 |
| OpenAI-MRCR (128k) | 35.8 | 51.5 | 27.7 | 76.1 | 73.4 |
| OpenAI-MRCR (1M) | — | — | — | 58.6 | 56.2 |
| TAU-bench (airline) | — | 53.5 | 34.7 | **60.0** | 62.0 |
| TAU-bench (retail) | — | 63.9 | 58.6 | 67.8 | **63.5** |

**关键发现**：
- **数学**：M1-80k 达到 86.0 on AIME 2024，接近 DS-R1-0528 (91.4)，显著优于原始 DeepSeek-R1
- **软件工程**：M1-40k 达到 55.6 on SWE-bench Verified，**超过原始 DeepSeek-R1 (49.2)**，略低于 DS-R1-0528 (57.6)
- **长上下文**：1M 上下文的 MRCR 测试中，M1 以大幅度优势领先（所有其他模型均无法测试 1M 级别）；128k MRCR 上 M1 达 76.1，而 DS-R1-0528 仅 51.5
- **工具使用**：TAU-bench (airline) 上 M1-40k 达 60.0，超过所有开源模型和 Gemini 2.5 Pro (50.0)

> 🔍 **深入理解：SWE-bench 55.6 的含义**
>
> SWE-bench Verified 要求模型解决来自真实 GitHub 仓库的 issue——不是玩具问题，而是真实的 bug fix 任务。55.6% 的解决率意味着 M1 能处理超过一半的实际软件工程问题，这已经接近或超过许多专门为此设计的 agent scaffold（如 Claude Code 类工具）。
>
> 更重要的是，M1 的方法论——在 RL 训练中直接使用真实沙盒环境——给出了一个清晰的结论：**RL 训练中使用的 reward 环境的质量和真实性，直接决定了 agent 在对应任务上的能力上限**。用 compile-only reward 训练的模型无法在 SWE-bench 上取得好成绩，因为它从未学过从测试失败信号中学习。

### 6.2 RL Scaling 效果

图 4 展示了 AIME 2024、AIME 2025 和 LiveCodeBench v5 上准确率和 response 长度随 RL 训练步数的变化。

核心观察：
- 训练过程中**准确率和响应长度双升**
- AIME 2024 从 68% → 80%（约 4000 步），AIME 平均响应长度超过 20,000 tokens
- 准确率提升与响应长度增长高度相关，印证了"更长思考 → 更好推理"的 scaling 规律

---

## 7. 结论

MiniMax-M1 是首个以 Lightning Attention 混合架构进行工业级 RL 训练的开源大规模推理模型。主要结论：

1. **架构创新可行**：Lightning Attention 混合架构可在 RL 训练中实现显著效率提升，同时达到与 softmax-only 模型相当或更优的性能
2. **CISPO 有效**：通过裁剪 IS 权重而非 token 更新，CISPO 保留了所有 token（包括关键的低概率"分叉"token）的梯度，显著提升训练效率
3. **沙盒环境是 SWE RL 的基础**：真实执行环境提供的 reward 信号质量远优于 compile-only 检查，直接反映在 SWE-bench 的强劲表现上
4. **思考预算 scaling 有效**：40K → 80K thinking budget 带来了持续的性能提升，特别是在需要深入探索的任务上

---

## 译者关键洞察

> 这一节专为正在 Shopify Horizon 上做 agentic RL 实验的工程师撰写，聚焦 CISPO、沙盒环境设计和 SWE RL 的直接启示。

### 1. CISPO 作为 v4 候选算法的评估

**核心问题**：CISPO 是否比你当前的 GiGPO 更适合 Horizon RL？

**CISPO 的本质改进**是针对 PPO/GRPO 的 token clipping 问题。在你的场景中，这个问题的严重程度取决于：
- 你的 rollout 是否产生长序列（>1K tokens）？如果是，token clipping 对稀有关键 token 的影响会放大
- 你是否使用多步 minibatch 更新（K>1）？如果是，第一次更新后被裁剪的 token 在后续 K-1 次更新中永远得不到梯度

**实施路径（最小改动）**：
```python
# GRPO/PPO 的代理损失（有问题的版本）
ratio = new_logprobs - old_logprobs  # log ratio
clipped_ratio = torch.clamp(ratio, -epsilon, epsilon)  # token被丢弃
loss = -torch.min(ratio * advantage, clipped_ratio * advantage)

# CISPO（替换方案）
is_weight = torch.exp(new_logprobs - old_logprobs)  # r_{i,t}
clipped_is_weight = torch.clamp(is_weight, 1 - eps_low_IS, 1 + eps_high_IS)
loss = -(clipped_is_weight.detach() * advantage * new_logprobs)  # 梯度目标是 log π
```

**与 GiGPO 的关系**：GiGPO 主要改进的是 **advantage 估计**（group-in-group 的层次相对优势），CISPO 主要改进的是**梯度计算**（IS 权重裁剪方式）。两者改进的是不同组件，理论上可以正交叠加：用 GiGPO 的 advantage 估计 + CISPO 的 IS 权重裁剪方式。

### 2. 沙盒环境设计哲学的启示

M1 的沙盒核心设计原则可总结为**三层 reward 分层**：
- **Layer 1（语法层）**：编译通过 → 基础 reward（你目前的层级）
- **Layer 2（语义层）**：测试用例通过率 → 功能正确性 reward
- **Layer 3（质量层）**：代码结构、性能等 → 可选的生成式 reward

你当前只在 Layer 1，M1 的 SWE 训练主要在 Layer 2。从 Layer 1 到 Layer 2 的迁移是提升 Horizon RL 信号质量的最高优先级。

**具体建议**：
- 为 Shopify Liquid 模板任务创建自动化测试套件（使用 Shopify CLI 的 theme check + 自定义渲染测试）
- 对生成的 Liquid 代码，检查：(a) 语法正确（现有）→ (b) 主题预览能正确加载 → (c) 目标商品/页面逻辑正确渲染
- reward = 0.2 × (编译通过) + 0.8 × (测试用例通过率) 比纯 binary reward 提供更密集的学习信号

### 3. M1 对 "Long CoT + Agentic" 的统一设计哲学

M1 一个容易被忽视的洞察：**长 CoT 推理能力和 agentic 工具使用能力不是独立的**，而是同一种"在不确定性下的深度思考"能力的不同表现。

M1 在 RL 训练中同时使用数学推理（培养深度思维链）和软件工程沙盒（培养工具调用和 bug 修复），形成了一个统一的策略，在 TAU-bench（工具使用）上也取得了最优性能。

**对你的启示**：在 Horizon RL 中，不要把"代码生成"和"推理"看作两个独立技能。如果你的 rollout 包含 `<think>...</think>` 推理阶段 + 工具调用阶段，CISPO 对推理 token 中的低概率"反思词"（`Wait, let me check the Shopify API docs...`）的保护，和对工具调用 token 的梯度保留，都会帮助模型更好地将推理链与工具使用整合。

### 4. 关于成本与规模的现实校准

M1 的完整 RL 训练成本 53.4 万美元（512 H800 × 3 周）。这对大多数研究团队不可行，但论文给出的 CISPO 超参（特别是 $\epsilon_{\text{high}}^{IS}$ 的调整）和数据构建方法（pass rate 过滤、课程学习）在小规模实验中同样适用。

对于 Qwen3-4B 规模的模型，这些方法的实施成本可降低 2-3 个数量级，同时保留核心设计收益。

---

*翻译与注释基于 arXiv:2506.13585（2025-06-16），结合译者在 Shopify Horizon + Qwen3-4B + GiGPO 场景下的实践认知。模型权重与代码开源于 https://github.com/MiniMax-AI/MiniMax-M1*
