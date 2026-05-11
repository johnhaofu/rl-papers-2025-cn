# Skywork Open Reasoner 1 技术报告

**arXiv**: 2505.22312 · **作者**: Jujie He, Jiacai Liu 等（Skywork AI, Kunlun Inc）· **2025-05-29**

**GitHub**: https://github.com/SkyworkAI/Skywork-OR1
**HuggingFace**: https://huggingface.co/Skywork/Skywork-OR1-32B

---

## 摘要

本文提出 **Skywork-OR1**，一套面向长链推理（Long Chain-of-Thought, CoT）模型的高效、可扩展强化学习（RL）实现方案。基于 DeepSeek-R1-Distill 模型系列，我们的 RL 方法在 AIME24、AIME25 和 LiveCodeBench 上取得显著提升：

- **Skywork-OR1-32B**：AIME24 从 57.8% 提升至 **82.2%**（+15.0%），AIME25 达到 **73.3%**，**超越 DeepSeek-R1 和 Qwen3-32B**
- **Skywork-OR1-7B**：AIME24 达到 **70.2%**，AIME25 达到 **54.6%**，7B 规模最优

我们进行了全面的消融实验，验证训练流水线各核心组件的有效性。本文还**系统研究了熵崩溃（entropy collapse）现象**，识别出影响熵动态的关键因素，并证明**缓解过早熵崩溃对于提升测试性能至关重要**。我们完全开源模型权重、训练代码和训练数据集。

> 🔍 **深入理解：为什么这篇报告特别重要？**
>
> 在众多追赶 DeepSeek-R1 的开源工作中，Skywork-OR1 的独特价值在于它是**目前对熵崩溃研究最系统、最深入的开源工作**。不是简单报告"加了熵正则化性能提升"，而是做了10组以上的消融实验，回答了一个精确的问题：**什么因素导致熵崩溃？什么方法能缓解它？两者的因果机制是什么？**
>
> 对于正在做 Qwen3-4B Horizon agentic RL 的读者，这篇报告的价值是：它提供了一套**以熵作为训练健康信号**的完整方法论，而不仅仅是 benchmark 数字。你在 v3-essa 实验中观察到 step 36 的 train_success 跌至 56.2%，这种波动背后的机制，在本文第4节有详尽的实验解释。

---

## 1. 引言

近期，基于 RL 的后训练技术在提升 LLM 推理能力方面取得突破性进展。OpenAI-o1、DeepSeek-R1 和 Kimi-K1.5 均展示了 RL 在数学和编程推理上的卓越能力。

以往方法主要依赖 MCTS 或过程奖励模型（PRM），而 DeepSeek-R1 的成功证明：**在线 RL + 简单规则奖励，就足以大幅提升基础模型的推理能力**。

随着模型能力持续进步，CoT 序列越来越长。DeepSeek-R1-Distill 系列模型在 AIME24 上平均生成超过 10K tokens 的 CoT 序列。如何**高效且可扩展地**对长 CoT 模型做 RL，仍是未解决的问题。

**本文的核心贡献**：

1. **MAGIC 训练流水线**：针对长 CoT 模型的 **M**ulti-stage **A**daptive entropy scheduling for **G**RPO **I**n **C**onvergence
2. **熵崩溃的系统性研究**：10+ 消融实验，识别关键因素，提出缓解方法
3. **训练资源分配研究**：如何在固定算力下最大化训练效率和测试性能
4. **完全开源**：代码、数据、模型权重

**关键发现汇总**：

| 类别 | 关键发现 |
|------|---------|
| 数据 | 严格质量过滤显著加速学习；多来源多样性是必要条件 |
| 训练策略 | 多阶段训练（渐进增加上下文长度）在保持可扩展性的同时显著提升效率 |
| 采样温度 | 高温度（τ=1.0）在初期降低准确率但最终带来更大提升 |
| 熵控制 | 自适应熵控制有效保持探索能力，维持高学习可塑性 |
| KL 损失 | KL loss 阻碍多阶段训练的进一步提升，去掉更好 |
| 熵崩溃 | Off-policy 更新（增加 SGD 步数）加速熵崩溃，导致测试性能下降 |
| On-policy | On-policy 训练缓解熵崩溃，带来更高测试性能 |

---

## 2. 预备知识：RL 算法框架

### 2.1 问题定义

RL 的目标是找到策略 $\pi$，最大化奖励期望：

$$\max_\pi \left\{ \mathcal{J}(\pi) := \mathbb{E}_{x \sim \mathcal{D}} \mathbb{E}_{y \sim \pi(\cdot|x)} \left[ r(x, y) \right] \right\} \tag{2.1}$$

其中 $x$ 是训练 prompt，$\mathcal{D}$ 是 prompt 的采样分布，$y$ 是 policy $\pi$ 对 prompt $x$ 采样的响应，$r$ 是奖励函数。

在实践中，每个训练步骤 $k$，我们从数据分布 $\mathcal{D}$ 采样 $N$ 个 prompt $x_1, \ldots, x_N$，记为 $\mathcal{T}_k$，然后用当前 policy $\pi$ 生成相应响应 $y_1, \ldots, y_N$，上下文长度为 $T$，温度为 $\tau$。

### 2.2 PPO 损失函数

PPO（Proximal Policy Optimization）在每个训练步 $k$ 对策略损失 $\mathcal{L}_k$ 执行多次梯度下降，使用 clip trick 将新 policy 限制在 $\pi_k$ 的信任域内：

$$\mathcal{L}_k^{PPO}(\theta) = -\mathbb{E}_{x_i \sim \mathcal{T}_k} \mathbb{E}_{y_i \sim \pi_k(\cdot|x_i)} \left[ \sum_{t=0}^{|y_i|-1} \min\left(\rho_i^t(\theta) A^{\pi_k}(s_i^t, a_i^t), \text{clip}\left(\rho_i^t(\theta), 1-\varepsilon, 1+\varepsilon\right) \cdot A^{\pi_k}(s_i^t, a_i^t)\right) \right]$$

其中 $\rho_i^t(\theta) := \frac{\pi_\theta(a_i^t|s_i^t)}{\pi_k(a_i^t|s_i^t)}$ 是重要性采样比，$\varepsilon$ 是 clip 超参数。

> 📐 **公式解释：clip trick 的直觉**
>
> clip trick 的核心思想是：**当新 policy 与旧 policy 差异过大时，不允许梯度继续朝那个方向更新**。具体地：
> - 当 $\rho > 1+\varepsilon$（新 policy 对该 token 概率明显升高），且 advantage > 0，clip 会截断——防止过度强化
> - 当 $\rho < 1-\varepsilon$（新 policy 对该 token 概率明显降低），且 advantage < 0，clip 会截断——防止过度惩罚
>
> 这个机制的**负面效应在于熵**：clip 本质上限制了 policy 的变化幅度，但当同一批 rollout 数据被多次使用（off-policy 更新）时，连续多次的"小幅变化"可以叠加成"大幅变化"，导致熵快速崩溃。这正是本文第4节研究的核心问题。

### 2.3 GRPO 损失函数

GRPO（Group Relative Policy Optimization）对每个 prompt $x_i$ 采样 $M$ 个响应 $y_{i1}, \ldots, y_{iM}$，用组内归一化奖励估计 token 级别 advantage：

$$\forall t: A_{ij}^t = \frac{r(x_i, y_{ij}) - \text{mean}(r(x_i, y_{i1}), \ldots, r(x_i, y_{iM}))}{\text{std}(r(x_i, y_{i1}), \ldots, r(x_i, y_{iM}))} \tag{2.5}$$

$$\mathcal{L}_k^{GRPO}(\theta) = -\mathbb{E}_{x_i \sim \mathcal{T}_k} \mathbb{E}_{\{y_{ij}\}_{j=1}^M \sim \pi_k(\cdot|x_i)} \left[ \frac{1}{M} \sum_{j=1}^M \frac{1}{|y_{ij}|} \sum_{t=0}^{|y_{ij}|-1} \min\left(\rho_{ij}^t(\theta) A_{ij}^t, \text{clip}\left(\rho_{ij}^t(\theta), 1-\varepsilon, 1+\varepsilon\right) A_{ij}^t\right) - \beta D_{ij}^t(\theta) \right] \tag{2.4}$$

> 📐 **公式解释：GRPO 的长度归一化与 GiGPO 的关系**
>
> GRPO 对每条响应的 loss 除以 $|y_{ij}|$（响应长度），这是**长度归一化**。其动机是避免长响应因为 token 数量多而获得过大的梯度权重。
>
> 然而，Skywork-OR1 的 MAGIC 配方**去掉了长度归一化**（见第3节），改为对 batch 内所有 token 平均。这与 GiGPO 的设计思路不同——GiGPO 在 group-level 上做了更精细的 advantage 归一化。
>
> 对于使用 GiGPO + binary reward 的 Horizon 实验：GiGPO 的 group-level advantage 估计天然比 GRPO 的 instance-level 估计更稳定，这在稀疏奖励场景（binary compile reward）下尤其重要，因为单个 group 内可能全是 0 奖励或全是 1 奖励，标准差为 0 导致 GRPO 的 advantage 无法计算。

---

## 3. MAGIC：Skywork-OR1 的训练流水线

### 3.1 MAGIC 框架总览

MAGIC = **M**ulti-stage **A**daptive entropy scheduling for **G**RPO **I**n **C**onvergence

核心损失函数：

$$\mathcal{L}^{MAGIC}(\theta) = -\frac{1}{T_k} \sum_{i \in \tilde{\mathcal{T}}_k} \sum_{j=1}^M \left\{ \sum_{t=0}^{|y_{ij}|-1} \min\left\{\rho_{ij}^t(\theta) A_{ij}^t, \text{clip}\left(\rho_{ij}^t(\theta), 1-\varepsilon, 1+\varepsilon\right) A_{ij}^t\right\} + \alpha_k \mathbb{H}_{ij}^t(\theta) \right\} \tag{3.1}$$

其中 $\mathbb{H}_{ij}^t(\theta) := \mathcal{H}(\pi_\theta(\cdot|s_{ij}^t))$ 是在位置 $t$ 生成 token $a_{ij}^t$ 时的 policy 熵，$\alpha_k \geq 0$ 是熵系数，$T_k := \sum_{i \in \tilde{\mathcal{T}}_k} \sum_{j=1}^M |y_{ij}|$ 是 batch 内总 token 数。

> 📐 **公式解释：MAGIC 损失的两个关键设计**
>
> **1. 去掉长度归一化**：标准 GRPO 对每条响应除以 $|y_{ij}|$，MAGIC 改为对整个 batch 的 token 总数 $T_k$ 取平均。这消除了响应长度对梯度的隐式偏置——短响应不会因为 token 少而每个 token 的梯度过大。
>
> **2. 直接在损失中加入熵项** $\alpha_k \mathbb{H}_{ij}^t(\theta)$：这是一个 token 级别的熵奖励，鼓励在每个生成位置保持概率分布的多样性。$\alpha_k$ 是动态调整的（见第3.2.5节的自适应熵控制）。

MAGIC 的三大组成：

**数据收集策略**：
1. **离线+在线过滤**：训练前去掉正确率为 1（全对）或 0（全错）的 prompt；训练中在每个阶段初始丢弃上一阶段被 actor 全部答对的 prompt，确保始终在"挑战性"问题上训练
2. **拒绝采样**（Rejection Sampling）：zero-advantage group（组内所有响应奖励相同）的样本对 policy 损失无贡献，但会影响熵损失，导致训练不稳。因此训练 batch 只包含有非零 advantage 的 group

**训练策略**：
1. **多阶段训练**：渐进增加上下文长度 $T$，初期用短窗口减少计算开销
2. **截断响应 Advantage Mask**：实验表明**不加 mask 反而更好**（详见第3.2.3节）
3. **高温度采样**：τ=1.0，增强探索能力和学习可塑性
4. **On-policy 训练**：一个 rollout batch 只做一次梯度更新（N_SGD=1），缓解熵崩溃

**损失函数**：
1. **自适应熵控制**：动态调整 $\alpha_k$，保证当前熵 lower-bounded by tgt-ent
2. **无 KL Loss**：KL loss 在多阶段训练后期阻碍进一步提升，去掉

### 3.2 各组件消融分析

#### 3.2.1 数据混合：质量过滤的决定性作用

实验对比了两种数据混合方案：
- **DeepScaleR 混合**：来自 AIME历年题、AMC、Omni-MATH、STILL
- **Skywork-OR1 混合**：来自 NuminaMath-1.5，经严格难度过滤和质量控制

结果（基于 32B 变体，仅用数学数据）：DeepScaleR 数据集在 AIME24 上有轻微初期提升，但在 300 步后性能急剧下降，最终回到训练前水平。Skywork-OR1 的精选数据集则持续稳定提升。

> 🔍 **深入理解：数据质量 vs 数据量的权衡**
>
> 这个实验的反直觉结论是：**用更少但质量更高的数据，反而比用更多但质量参差不齐的数据效果好得多**。300步后性能崩溃的模式非常像"奖励 hacking"——模型找到了数据集中的某种pattern而不是学到真正的推理能力。
>
> 对 Horizon 实验的启示：binary compile reward 本身质量很高（编译器是完美的 verifier），但如果训练任务的难度分布不当（太简单导致全对，太难导致全错），效果等同于低质量数据。这也解释了为什么 online filtering 能显著改善训练稳定性。

#### 3.2.2 多阶段训练：同等精度，节省一半算力

**动机**：长 CoT 模型的输出可能超过 10K tokens，初期用长上下文训练极其低效（推理时间主要由最长响应决定）。

**实验设计**：
- From-Scratch：始终用 T=16K 上下文
- Multi-Stage：从 T=8K 开始，step 540 切换到 T=16K

**关键结果**：两种方法最终都收敛到相同精度（AIME24 约 60%），但多阶段方法节省了约 100 个训练小时（跨 1000 步）。Stage II 切换后，响应长度和 AIME24 精度立即开始同步提升。

Skywork-OR1-Math-7B 完整训练：Stage I（8K）→ Stage II（16K）→ Stage III（32K）→ Stage 3.5（32K, 更小 batch）

> 📐 **公式解释：截断响应与目标函数的关系**
>
> 当响应长度超过上下文窗口 $T$ 时，accuracy reward = 0（因为无法得到最终答案）。这些截断样本会获得**负 advantage**（组内其他非截断正确样本的归一化后它们是负的），从而训练模型生成更短的响应——即使内容是对的。
>
> 形式上：$\mathcal{J}(\pi) = \mathbb{E}_{x} \left[ p_{\text{non-trunc}}^\pi(x) \cdot \bar{r}_{\text{non-trunc}}^\pi(x) \right]$
>
> RL 可以通过两条路径优化这个目标：(1) 提高 $p_{\text{non-trunc}}^\pi$（减少截断，即生成更短的响应），或 (2) 提高 $\bar{r}_{\text{non-trunc}}^\pi$（提高非截断响应的质量）。多阶段训练在 Stage I 主要走路径(1)，Stage II 切换到路径(2)，这也解释了 Stage I → II 的"双涨"现象。

#### 3.2.3 截断响应 Advantage Mask：意外发现——不 mask 更好

直觉上应该对截断响应做 mask（将其 advantage 设为 0），避免噪声信号。实验测试了三种方案：
- **No-Adv-Mask**：不做任何 mask（最终选用）
- **Adv-Mask-Before**：截断响应不参与组 advantage 计算，且其 advantage 设为 0
- **Adv-Mask-After**：截断响应参与组 advantage 计算，但其 advantage 设为 0

**结果**：Adv-Mask-Before 虽然优化了非截断样本的准确率，但会导致 clip ratio 持续上升（奖励 hacking 的典型信号）。在 32K 上下文下，Adv-Mask-Before 没有任何改善。**最终结论：不加 mask，保留截断响应的负 advantage 信号，保留其对"缩短响应"的隐式激励。**

#### 3.2.4 高温度采样：短期阵痛，长期收益

实验对比 τ=1.0 vs τ=0.6：

低温度（τ=0.6）的问题：模型初始熵就极低，或在约 100 步内熵迅速崩溃到接近 0。这是因为低温度下 group 多样性不足——即使同时有对有错，policy 更新也会过度聚焦到少数高频 token，造成概率质量集中。

> 🔍 **深入理解：温度与熵的关系机制**
>
> Softmax 温度 τ 通过缩放 logits 控制分布锐度：$\pi_\theta(a|s) \propto \exp(\text{logit}(a) / \tau)$。
>
> - τ < 1：分布更尖锐，高概率 token 的优势被放大，熵降低
> - τ = 1：标准 softmax
> - τ > 1：分布更平坦，增加多样性，熵升高
>
> 低温度（τ=0.6）在训练初期的效果：**即使 group 内有正确答案，低多样性导致所有响应都很相似，GRPO 的 advantage 标准化变得不稳定（std 接近 0），policy 梯度信号质量极差**。
>
> 对 Horizon 实验的直接建议：如果你的采样温度低于 0.8，且观察到 train_success 波动剧烈（如 step 36 跌到 56.2%），可以尝试提高采样温度到 1.0。高温度在初期会降低 train_success（因为 rollout 更随机），但更健康的熵曲线会带来更稳定的长期训练。

高温度（τ=1.0）的效果（图9）：熵从初始的 ~0.6 开始，在自适应熵控制下维持在 ~0.2 的目标水平附近，AIME25 持续提升到约 62%。低温度（τ=0.6）在相同步数下只达到约 58%，且熵在 ~100 步内就崩溃到接近 0.2 然后停滞。

#### 3.2.5 自适应熵控制（Adaptive Entropy Control）

**核心问题**：直接用固定系数 $\alpha_k$ 的熵损失效果不稳定——$\alpha_k$ 对训练数据和系数大小都极度敏感：
- $\alpha_k \in \{5e-4, 1e-3, 5e-3, 1e-2\}$：熵最终急剧上升，导致模型崩溃
- $\alpha_k = 1e-4$：熵虽不上升，但仍会崩溃

**解决方案**：引入 **tgt-ent**（目标熵）超参数，动态调整 $\alpha_k$：

$$\alpha_k = c_k \cdot \mathbb{I}\{e_k \leq \text{tgt-ent}\}, \quad c_{k+1} = \begin{cases} c_k + \Delta, & \text{if } e_k < \text{tgt-ent} \\ c_k - \Delta, & \text{if } e_k > \text{tgt-ent} \end{cases}, \quad c_0 = 0 \tag{3.2}$$

其中 $e_k$ 是当前步的 actor 熵（从 rollout buffer 估计），$\Delta$ 是调整步长。

**关键细节**：
- 只在 $e_k \leq \text{tgt-ent}$ 时激活熵损失（$\alpha_k = c_k \cdot \mathbb{I}\{\ldots\}$）
- 这确保熵始终被 lower-bounded by tgt-ent
- Skywork-OR1 使用 **tgt-ent = 0.2**，**Δ = 0.005**

> 📐 **公式解释：自适应熵控制的 bang-bang 机制**
>
> 这个公式本质上是一个**比例控制器**（P控制器）加**开关逻辑**的组合：
>
> - 当 $e_k < \text{tgt-ent}$（熵低于目标）：$\alpha_k$ 激活（非零），且 $c_k$ 递增，下一步 $\alpha_{k+1}$ 更大——施加更强的熵奖励，把熵往上推
> - 当 $e_k > \text{tgt-ent}$（熵高于目标）：$\alpha_k = 0$（开关关闭），$c_k$ 递减——等熵自然下降
>
> **为什么这比固定系数好**：固定系数需要提前知道"正确的"系数，但最优系数依赖于训练数据和当前策略状态，无法提前确定。自适应控制通过反馈机制自动找到合适的系数。
>
> **实现细节**：Skywork 将 tgt-ent=0.2 作为一个下界保证。对于 Horizon 实验，如果使用 binary compile reward 且模型基础熵较高（如 Qwen3-4B 的初始熵），可以尝试 tgt-ent ∈ [0.1, 0.3]，Δ=0.001~0.005。

效果（图10）：Skywork-OR1-Math-7B 在整个 2500+ 步训练过程中，熵始终维持在 0.2 以上，AIME24 从 ~35% 稳步提升到 ~67%，没有出现熵崩溃。

#### 3.2.6 无 KL Loss：KL 约束是"枷锁"

实验（消融实验5）设计：
- Stage 1 用 β=1e-3（有 KL loss）训练一个阶段
- Stage 2 对比：继续用 β=1e-3 vs 切换到 β=0

**结果（图11）**：Stage 2 中 β=1e-3 的设置使 actor policy 被强力拉回到 reference policy（KL 散度急剧下降到接近 0）。这导致 AIME24 性能不再提升，停滞在约 55%。去掉 KL loss（β=0）的设置则持续提升到约 62%。

> 🔍 **深入理解：KL loss 为什么有害？**
>
> KL loss 的设计初衷是防止 policy 偏离 reference model 太远（避免 reward hacking）。在标准 RLHF 中这是合理的——reference 是一个高质量的 SFT 模型，偏离太远可能损失基础能力。
>
> 但在长 CoT 的 RL 场景下，**reference model 本身就是我们想要改进的 SFT 模型**，KL 约束相当于限制了模型"变得更好"的空间。在多阶段训练的 Stage 2，模型已经在 Stage 1 发展出了不同于 reference 的推理模式，此时强制拉回 reference 会抹去 Stage 1 学到的有价值能力。
>
> 另一个视角：KL loss 与熵控制存在**交互效应**。KL loss 隐式地约束了 policy 的熵（不能偏离 reference 太多），与显式的熵控制目标可能产生冲突。去掉 KL loss 后，熵控制的效果更加纯粹。

---

## 4. 熵崩溃的实证研究（核心章节）

> **译者注：这是全文最重要的章节，对理解 RL 训练动态具有根本性价值。**

### 4.0 熵崩溃的基本概念

**什么是熵崩溃（Entropy Collapse）？**

Policy 熵 $\mathcal{H}(\pi_\theta(\cdot|s)) = -\sum_a \pi_\theta(a|s) \log \pi_\theta(a|s)$ 衡量模型在给定状态下生成动作（token）的不确定性。当熵收敛到接近 0 的值时，模型的生成行为变得确定性极强——对每个位置几乎只输出一个 token。

**熵崩溃的后果**：
- 生成多样性丧失：rollout buffer 中的样本高度相似，gradient 估计方差极大
- 学习可塑性下降：对新训练数据的响应能力减弱
- OOD 泛化能力下降：测试时遇到分布外问题性能急剧恶化
- 训练陷入"僵局"：reward 不再提升

**熵崩溃的两条主要路径**：

```
过度利用（exploitation）
    ↓
policy 过拟合到少数高奖励 token 序列
    ↓
概率质量集中 → 熵下降
    ↓
rollout 多样性丧失 → advantage 估计恶化
    ↓
进一步过拟合 → 恶性循环
```

### 4.1 消融实验设置

基线实验（Table 5）：

| $D_R$ | $D_T$ | $N_{\text{reuse}}$ | gs | $T$ | τ | Learning Rate | Entropy Control | KL loss |
|-------|-------|-----|----|----|---|--------------|----------------|---------|
| 64 | 64 | 1 | 16 | 16K | 1.0 | 1e-6 | No | No |

这是纯 on-policy 设置（$N_{\text{SGD}} = D_R/D_T \times N_{\text{reuse}} = 1$）。基线实验在 2700 步时达到：AIME24 69.2% avg@8，AIME25 53.3% avg@8，LiveCodeBench 50.5% pass@1。

**关键符号定义**：
- $D_R$：rollout batch size（每个训练步用多少 prompt 生成响应）
- $D_T$：mini-batch size（每次 policy 更新用多少 prompt 的响应）
- $N_{\text{reuse}}$：rollout buffer 重用次数
- $N_{\text{SGD}} = (D_R/D_T) \times N_{\text{reuse}}$：每个训练步执行的 SGD 步数
- gs：group size（每个 prompt 生成多少个响应）
- τ：采样温度

### 4.2 熵崩溃普遍导致更差的测试性能（图13）

实验：在相同超参数下，用不同熵损失系数 $\alpha_k$（1e-3 vs 5e-3）对比训练动态。

**发现**：
- $\alpha_k = 5e-3$：熵更慢收敛，最终测试性能更高（约 75.5%）
- $\alpha_k = 1e-3$：熵更快崩溃，最终测试性能停在约 74%

**结论**：**熵崩溃速度与测试性能负相关**。更慢的熵收敛 = 更好的 OOD 泛化。

> 🔍 **深入理解：为什么熵与 OOD 性能正相关？**
>
> 这个关联的机制并不是"更高熵 = 更好"，而是"**适度维持的熵 = 模型还在探索 = 梯度信号更丰富**"。
>
> 数学直觉：GRPO 的 advantage 估计依赖于组内响应的方差。当熵低时，同一个 prompt 的 gs=16 个响应几乎完全相同，reward 的 std 接近 0，advantage 归一化后变成 0/0 的不定式（或数值极大的噪声），梯度信号失效。
>
> **与 Horizon 实验的联系**：在你的 v3-essa 实验中，step 36 的 train_success 从约 70% 跌到 56.2%，然后可能又回弹。这种剧烈波动的一个可能原因就是：**某个 step 附近熵发生了快速变化（可能是局部的熵崩溃或熵反弹），导致 advantage 估计质量突变**。如果你同时监控熵，就能把 train_success 波动与熵变化对应起来，区分"真实的学习波动"和"熵导致的 advantage 估计噪声"。

### 4.3 Rollout 多样性超参的影响

实验对比了不同 rollout batch size（$D_R \in \{16, 32, 64\}$）和 group size（$gs \in \{4, 8, 16\}$）对熵动态的影响。

**关键发现**：在 on-policy 设置下，$D_R$ 和 $gs$ 的变化对熵动态**几乎没有影响**（图14）。所有配置的熵曲线几乎完全重叠。

**结论**：单纯增加 rollout 多样性（更大的 batch 或 group）并**不能有效防止熵崩溃**。熵崩溃的主要驱动力不在 rollout 侧，而在 policy update 侧。

> 🔍 **深入理解：为什么多样性增加不能防止熵崩溃？**
>
> 这是一个重要的负面结果。直觉上，rollout 更多样 → group 内正确和错误答案的比例更均衡 → advantage 估计更准确 → 梯度更稳定 → 熵收敛更慢。但实验否定了这个假设。
>
> 可能的解释：**在 on-policy 设置下，每个训练步的 policy 更新幅度是有限的（clip trick 限制）**，这是维持熵的主要机制，而 rollout 多样性是次要的。真正导致熵崩溃的是**每个训练步执行多少次 policy 更新**（$N_{\text{SGD}}$），而不是 rollout 有多少样本。

采样温度的影响（不同于上述，效果显著）：如 4.2.4 节所示，低温度（τ=0.6）导致初始熵显著更低，且熵在约 100 步内迅速崩溃。这是因为温度直接影响**初始 rollout 的多样性**，决定了熵崩溃的起点。

### 4.4 Off-Policy 更新的影响：$N_{\text{SGD}}$ 是熵崩溃的主要驱动力

这是本文最重要的发现之一。

**Off-policy 更新的定义**（图15）：
- On-policy：$D_R = D_T$，$N_{\text{reuse}} = 1$，即 $N_{\text{SGD}} = 1$。每次用整个 rollout buffer 做一次 SGD
- Off-policy：$N_{\text{SGD}} > 1$，通过 (a) 缩小 mini-batch（$D_T < D_R$），或 (b) 多次重用 rollout buffer（$N_{\text{reuse}} > 1$）

**消融实验6**（图16）：对比 $N_{\text{SGD}} \in \{1, 2, 4\}$

| $(N_{\text{SGD}}, D_R, D_T, N_{\text{reuse}})$ | 熵动态 | 最终测试性能 |
|-----|------|------|
| **(1, 64, 64, 1)**（on-policy 基线） | **缓慢下降，2500步后仍 ~0.5** | **最高（约 0.56）** |
| (2, 64, 32, 1) | 更快崩溃 | 明显更低 |
| (2, 64, 64, 2) | 更快崩溃 | 明显更低 |
| (4, 64, 16, 1) | 极快崩溃，~100步接近 0 | 最低 |
| (4, 64, 64, 4) | 极快崩溃，~100步接近 0 | 最低 |

**消融实验7**（图17）：区分"小 mini-batch"和"off-policy 数据"的独立贡献

对比 on-policy（$N_{\text{SGD}}=1$）vs off-policy（$N_{\text{SGD}}>1$），在相同 $D_T$ 下：
- **On-policy 的 $D_T=32$**（quadruple (1,32,32,1)）：不出现熵崩溃，测试性能稳步提升
- **Off-policy 的 $D_T=32$**（quadruple (2,64,32,1)）：熵崩溃，测试性能下降

**结论**：**熵崩溃的主要原因是 off-policy 数据的引入，而不是 mini-batch 变小**。

**消融实验反证**（图18）：用更大的 $D_R$（256 vs 64）能防止熵崩溃吗？

答案是否定的。即使 $D_R=256$，只要 $N_{\text{SGD}}=4$（off-policy），熵崩溃依然发生，且比 $D_R=64$、$N_{\text{SGD}}=4$ 的崩溃还要更快！

> 📐 **公式解释：为什么 off-policy 数据导致熵崩溃？**
>
> 当同一批 rollout 数据被反复用于多次 SGD 更新时，重要性采样比 $\rho_i^t(\theta) = \pi_\theta(a_i^t|s_i^t) / \pi_k(a_i^t|s_i^t)$ 在第 2、3、... 次更新时**不再接近 1**（因为 $\pi_\theta$ 已经被第 1 次更新改变了，但 $\pi_k$ 还是最初采样时的旧 policy）。
>
> 这意味着：
> 1. clip trick 在高 advantage 的 token 上被触发，实际梯度 = clip bound，不是真实梯度
> 2. 连续多次"朝同一方向的 clip bound 梯度"等效于一次大幅度的 policy 更新
> 3. 大幅度更新使高 advantage token 的概率急剧上升，低 advantage token 的概率急剧下降
> 4. 熵快速崩溃
>
> **直觉类比**：就像一个老师让学生反复做同一套题（rollout 重用）——学生很快就会死记硬背这套题的答案，泛化能力丧失。但如果每道题只做一遍（on-policy），学生必须真正理解每道题才能答对下一道不同的题。

### 4.5 防止过早熵崩溃的方法

基于上述发现，有两类方法：

**方法一：直接熵正则化（Entropy Loss）**

最简单的方法：在损失函数中加入熵奖励项 $\alpha_k \mathcal{H}$。

但问题是：**熵损失对系数 $\alpha_k$ 和训练数据都极度敏感**（图19、图20）：
- $\alpha_k \in \{5e-4, 1e-3, 5e-3, 1e-2\}$：熵先降后急剧上升，最终模型崩溃
- $\alpha_k = 1e-4$：熵虽不上升，但仍缓慢崩溃
- 同样的 $\alpha_k = 1e-3$，换一个数据集：熵反而持续上升（而不是下降）

**为什么熵损失对数据敏感？** 不同问题集的 rollout 分布不同，最优的"探索-利用平衡点"也不同。数学问题和代码问题可能需要完全不同的 $\alpha_k$。

**解决方案**：**自适应熵控制**（见第3.2.5节，公式3.2）。

实验（消融实验9，图21）：在 off-policy 设置（$N_{\text{SGD}}=4$，原本导致极快熵崩溃）下：
- **无熵控制**：熵在 ~100 步崩溃，测试性能最终下降到 0.43
- **自适应熵控制（tgt-ent=0.2）**：熵维持在 0.2 附近，测试性能稳步提升到约 0.49

**方法二：Clip-Higher Trick（图22）**

来自文献 [34]，通过非对称 clip 防止熵崩溃：将 clip 上界从 $1+\varepsilon$ 提高到 $1+\varepsilon_{\text{high}}$（其中 $\varepsilon_{\text{high}} > \varepsilon$）。

实验测试了 $\varepsilon_{\text{high}} \in \{0.20, 0.25, 0.265, 0.28\}$（$\varepsilon_{\text{low}} = 0.20$ 固定）：
- $\varepsilon_{\text{high}} = 0.25, 0.265$：防止熵崩溃，测试性能提升（约 0.50-0.52）
- $\varepsilon_{\text{high}} = 0.28$（文献推荐值）：熵急剧上升，性能下降
- $\varepsilon_{\text{high}} = 0.20$（标准）：快速崩溃，性能最低

**结论**：最优 $\varepsilon_{\text{high}}$ 是任务相关的，不能直接照搬文献值。自适应熵控制更鲁棒。

> 🔍 **深入理解：Clip-Higher Trick 为什么能防止熵崩溃？**
>
> 标准 PPO 的 clip trick 是**对称的**：$\rho \in [1-\varepsilon, 1+\varepsilon]$。这意味着当 advantage > 0 时，token 概率提升被限制到最多 $(1+\varepsilon)$ 倍；当 advantage < 0 时，token 概率降低被限制到最多 $1/(1-\varepsilon)$ 倍。
>
> 熵崩溃的物理机制：对于高 advantage 的 token，$\rho$ 被 clip 到 $1+\varepsilon$，但梯度仍然是正的（推高这些 token 的概率）。对于低 advantage 的 token，$\rho$ 被 clip 到 $1-\varepsilon$，梯度是负的（降低这些 token 的概率）。最终效果：高 advantage token 概率持续升高，低 advantage token 概率持续降低，熵崩溃。
>
> Clip-Higher：将上界扩大到 $1+\varepsilon_{\text{high}}$，意味着高 advantage token 的概率可以**更快速**地提升（clip 更晚触发）。这听起来会加速过拟合，但实际效果是：更快完成对"明显正确"的 token 的强化，之后梯度归零，后续步骤不再继续推高这些 token 的概率，从而**避免了过度累积**。本质上是一种"快速完成然后停止"的机制，比持续小步推更健康。

---

## 5. 训练资源分配的实证研究

### 5.1 固定算力下提升效率

**关键观察（Table 7）**：在 Skywork-OR1-32B 的 1000 步训练中：
- 总时间：309 小时
- Rollout 时间：223 小时（占 72.1%）
- Policy update 时间：27 小时（占 8.7%）

**结论**：**Rollout 是主要时间瓶颈**。增加 $N_{\text{SGD}}$（更多 SGD 步数）对总训练时间几乎没有影响（8.7% → 10.2%），但会显著加速熵崩溃。因此，**不推荐通过增加 $N_{\text{SGD}}$ 来提升训练效率**。

> 🔍 **深入理解：对 Horizon 实验的系统性启示**
>
> 如果你的训练瓶颈也在 rollout（对于 agentic RL，每次 rollout 需要执行代码，时间更长），那么：
>
> 1. **不要用 N_reuse > 1 来"节省推理时间"**——即使能节省时间，熵崩溃带来的性能损失不值得
> 2. **增加 group size 来提升性能时，需要同步增加计算资源**（不能通过缩小 D_T 来"假装"更大的 group）
> 3. **真正能节省时间的是多阶段训练**（早期用短上下文）——对于 Horizon 任务，可以考虑早期用更短的 episode horizon

### 5.2 更多算力下提升性能

给定更多计算资源，应该如何分配？实验表明：

**增加 Rollout Budget 比增加 SGD 步数更有效**：
- 增大 $D_R$（更大 rollout batch）：更准确的梯度估计，更好的测试性能（图25）
- 增大 $gs$（更大 group size）：更准确的 advantage 估计，更好的测试性能（图26）

> **注意**：增大 $D_R$ 和 $gs$ 都需要同步增加计算资源（GPU），不能通过 off-policy 技巧来模拟。

---

## 6. 数据集准备

### 6.1 数据来源选择与预处理

**数学数据**：主要来自 NuminaMath-1.5（含 896K 道数学题）。选择标准：
1. **可验证**：排除无法自动验证的题目（如基于证明的问题）
2. **正确**：过滤掉答案有错的题目
3. **有挑战性**：排除 base model 全对或全错的题目

经过处理，保留约 **105K 道数学题**。

**代码数据**：来自 LeetCode（2.7K）和 TACO（11K），共 **13.7K 道代码题**。经过 AST 语法验证、测试用例验证、embedding 相似度去重。

### 6.2 基于模型的难度估计（Model-Aware Difficulty Estimation）

对每道题，用 DeepSeek-R1-Distill-Qwen-7B（或 32B）做 N=16 次 rollout（数学）或 N=8 次 rollout（代码），温度 τ=1.0，最大 token 数 32K。排除全对（N/N correct）和全错（0/N correct）的题目。

| 模型 | 0/N 正确（数学/代码） | N/N 正确（数学/代码） | 保留（数学/代码） |
|------|------|------|------|
| Qwen-7B | 21.4% / 28% | 32.4% / 24% | 46.2% / 48% |
| Qwen-32B | 20.7% / 17.1% | 42.0% / 45.4% | 37.3% / 37.6% |

### 6.3 Human + LLM 质量评估

对数学题额外进行人工 + LLM 双重质量检验，使用 Llama-3.3-70B-Instruct 和 Qwen2.5-72B-Instruct 作为 LLM 评判，每道题 32 票，保留至少 9 票有效的题目，最终移除约 1K-2K 道低质量题。

---

## 7. 数学和代码验证器

### 7.1 数学验证器

对比评估了多种验证器（verl math、PRIME、Qwen2.5、DeepScaleR、Math-Verify）。

**结论**：
- Qwen2.5 verifier 在解析 `\boxed{a^2}` 等 LaTeX 时会丢失信息（失去 `^2`）
- PRIME verifier 偶尔会卡住（stall）
- 最终选用 **Math-Verify**（version 0.5.2 和 0.6.0，两者结果几乎一致）

验证流程：
1. 从推理过程中提取答案
2. 用 Math-Verify 解析成字符串表示
3. 直接字符串匹配，失败则调用 Math-Verify 的 verify 函数
4. 将 gold answer 包装在 boxed{} 中再验证（关键步骤，直接解析 gold answer 可能改变数学表达式）

### 7.2 代码沙箱

基于 LiveCodeBench 实现，使用 subprocess 处理。关键特性：
- **AST 语法验证**：提交前先做语法检查，有语法错误立即返回 False
- **内存监控**：进程内存超过 50GB 则终止，防止内存泄漏
- **多进程稳定性**：从异步+进程池改为纯多进程，解决了沙箱崩溃问题

---

## 8. 实验结果

### 8.1 训练配置

通用设置：学习率 1e-6，clip ratio 0.2，目标熵 0.2，采样温度 1.0，无 KL loss，拒绝采样。

| 模型 | Stage 1 | Stage 2 | Stage 3 | Stage 3.5 | 发布 checkpoint |
|------|---------|---------|---------|-----------|----------------|
| OR1-Math-7B | 0-740步 (8K, bs=256) | 740-1740步 (16K, bs=256) | 1740-2080步 (32K, bs=256) | 2080-2160步 (32K, bs=128) | step 2160 |
| OR1-7B | 0-660步 (16K, bs=256) | 660-1320步 (32K, bs=160) | — | — | step 1320 |
| OR1-32B | 0-760步 (16K, bs=256) | 760-1130步 (24K, bs=160) | — | — | step 1000 |

### 8.2 评估结果

| 模型 | AIME24 avg@32 | AIME25 avg@32 | LiveCodeBench avg@4 |
|------|------|------|------|
| **32B 规模** | | | |
| DeepSeek-R1-Distill-Qwen-32B（基础） | 72.9 | 59.0 | 57.2 |
| TinyR1-32B-Preview | 78.1 | 65.3 | 61.6 |
| Light-R1-32B | 78.6 | 64.6 | — |
| QwQ-32B | 79.5 | 65.3 | 61.6 |
| Qwen3-32B | 81.4 | 72.9 | 65.7 |
| DeepSeek-R1 | 79.8 | 70.0 | **65.9** |
| **Skywork-OR1-32B** | **82.2** | **73.3** | 63.0 |
| **7B 规模** | | | |
| DeepSeek-R1-Distill-Qwen-7B（基础） | 55.5 | 39.2 | 37.6 |
| AceReason-Nemotron-7B | 69.0 | 53.6 | **51.8** |
| Skywork-OR1-Math-7B | 69.8 | 52.3 | 43.6 |
| **Skywork-OR1-7B** | **70.2** | **54.6** | 47.6 |

Skywork-OR1-32B 在 AIME24（82.2）和 AIME25（73.3）上超越 DeepSeek-R1（79.8 / 70.0）和 Qwen3-32B（81.4 / 72.9），在数学推理上刷新 SOTA。

---

## 译者关键洞察

### 洞察一：熵是 RL 训练的"健康心电图"，不是噪声

本文最重要的方法论贡献是将**熵从"可选的正则化项"升格为"训练健康信号的核心指标"**。

传统视角：熵是 policy 的辅助统计量，监控它是可选的。
Skywork-OR1 视角：**熵曲线比 reward 曲线更早、更准确地预测训练是否健康**。

证据：
- 熵崩溃（entropy → 0）通常发生在测试性能停滞之前数百步
- off-policy 设置下，熵在 ~100-200 步内就崩溃，但测试性能的下降要在 500-1000 步后才明显
- 这意味着：**如果你只看 train_success（对应 reward），你会在问题发展了几百步之后才察觉**

**实用建议**：在 Horizon 实验的 wandb 中，添加 policy entropy 的实时监控，设置早警报阈值。

### 洞察二：针对 Qwen3-4B + GiGPO + Binary Reward 的具体建议

| 维度 | Skywork-OR1 的发现 | 对你的适用性 |
|------|------|------|
| On-policy 训练 | $N_{\text{SGD}}=1$ 是最佳实践 | GiGPO 如果用了 data reuse，考虑去掉 |
| 采样温度 | τ=1.0 防止初始熵过低 | Qwen3 的默认 τ 是多少？建议设置 1.0 |
| 自适应熵控制 | tgt-ent=0.2，Δ=0.005 | 直接可用，但 tgt-ent 需要根据 Qwen3-4B 的初始熵校准 |
| KL loss | 去掉更好，尤其在多阶段训练 | 如果你有 reference model KL，考虑去掉 |
| 数据难度过滤 | 排除全对/全错的 prompt | 用 binary compile reward，有自然的难度过滤机制 |
| 拒绝采样 | 排除 zero-advantage group | 对 binary reward 非常重要：纯失败/纯成功的 group 无梯度信号 |

### 洞察三：熵监控的具体实施方案

**计算 policy 熵的位置**：在每次 rollout 之后、policy 更新之前，从 rollout buffer 中采样计算当前 policy 的 token 级平均熵。

```python
# 伪代码：在 rollout buffer 中计算平均熵
def compute_rollout_entropy(rollout_buffer, policy):
    entropies = []
    for batch in rollout_buffer:
        with torch.no_grad():
            logits = policy(batch.observations)
            probs = torch.softmax(logits, dim=-1)
            entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
            entropies.append(entropy.mean().item())
    return np.mean(entropies)

# 记录到 wandb
wandb.log({"train/policy_entropy": compute_rollout_entropy(buffer, policy)})
```

**早警报阈值建议**（基于 Skywork-OR1 的经验值）：
- 熵 < 0.1：**红色警报**——极可能已发生熵崩溃，测试性能将显著下降
- 熵 < 0.2：**黄色警报**——建议检查 train_success 波动是否与熵下降同步
- 熵 < 0.3：**关注**——正常的 RL 收敛过程，但速度偏快

**熵崩溃的抢救方案**（优先级排序）：
1. **立即**：检查 $N_{\text{SGD}}$，确认是 on-policy 设置（如果不是，改为 on-policy）
2. **短期**：启用自适应熵控制（tgt-ent=0.2，Δ=0.005）
3. **如果已崩溃**：从崩溃前的 checkpoint 恢复，调低学习率，增大 tgt-ent
4. **长期**：检查训练数据难度分布，确认没有大量"全对"或"全错"的样本

### 洞察四：v3-essa step 36 的 train_success 波动分析

你的观察：step 36 的 train_success 从正常水平跌至 56.2%，然后可能回弹。

基于 Skywork-OR1 的框架，可能的诊断：

**假设1：局部熵波动**。在某个 step 附近，采样温度、batch 组成或学习率的随机性导致 rollout 多样性突然变化，熵发生跳变，advantage 估计质量短暂恶化。由于 binary reward 的信噪比本来就低（相比连续奖励），这种波动被放大。

**假设2：数据组成变化**。如果训练数据中某些批次包含大量"当前模型刚好能回答"的问题，advantage 的方差突然增大，梯度噪声增加，导致短暂性能下降。

**假设3：熵崩溃前的"最后一次挣扎"**。在熵快速崩溃的前几步，模型正在从高探索状态快速转向低探索状态，这个转变点可能表现为 train_success 的短暂下降（旧的探索策略已经被破坏，新的利用策略尚未建立）。

**诊断方案**：在 wandb 中同时绘制 train_success 和 policy_entropy 的时序图，观察二者是否在 step 36 附近同步变化。如果熵在 step 36 前后有明显下降（> 0.05），则是假设1/3；如果熵没有明显变化，则更可能是假设2。

### 洞察五：对 limitations/single-seed 讨论的直接输入

在你的论文的 limitations 部分，可以添加如下内容（基于 Skywork-OR1 的框架）：

> "本实验使用单次随机种子训练，所观察到的 train_success 波动（如第 $k$ 步的短暂下降）可能部分源于训练过程中的熵动态变化（Skywork-OR1 等工作已证明熵崩溃与测试性能负相关）。未来工作应同时监控 policy entropy 作为训练健康信号，并通过多种子实验区分'真实的学习波动'和'由熵动态引发的估计噪声'。引入自适应熵控制机制（He et al., 2025）有望提高实验的可复现性。"

---

## 总结：MAGIC 配方的核心要素

| 组件 | 设置 | 关键理由 |
|------|------|------|
| 算法 | GRPO（改版） | 无需 critic，长 CoT 适用 |
| 奖励 | 规则 binary reward + verifier | 简洁，无奖励 hacking |
| 损失 | 无长度归一化，对 batch token 平均 | 消除长度偏置 |
| KL loss | 无（β=0） | 防止多阶段训练后期性能停滞 |
| 上下文长度 | 多阶段渐进增加 | 节省约 30% 训练算力 |
| Advantage Mask | 无 | 保留截断响应的负 advantage 信号 |
| 温度 | τ=1.0 | 维持初始熵，防止早期崩溃 |
| 熵控制 | 自适应（tgt-ent=0.2，Δ=0.005） | 对数据不敏感，鲁棒 |
| SGD 步数 | $N_{\text{SGD}}=1$（on-policy） | 防止 off-policy 导致的熵崩溃 |
| 数据过滤 | 难度估计（排除全对/全错） | 确保有效的梯度信号 |
| 拒绝采样 | 排除 zero-advantage group | 避免熵损失的隐式权重放大 |

---

*本文档为 Skywork-OR1 技术报告（arXiv:2505.22312）的中文翻译与深度解读。译者为中文 RL 工程师，面向在 Qwen3-4B Horizon agentic RL 实验中进行探索的研究者。*
