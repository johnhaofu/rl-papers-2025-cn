# Seed1.5-Thinking：以强化学习推进卓越推理模型

**arXiv**: 2504.13914 · **作者**: ByteDance Seed · **2025-04-29**

---

## 摘要

我们介绍 **Seed1.5-Thinking**——一个在回应前先进行"思考"推理的模型，在广泛 benchmark 上实现了显著性能提升。

Seed1.5-Thinking 在 AIME 2024 上达到 **86.7 分**，Codeforces 上达到 **55.0**，GPQA 上达到 **77.3**，在 STEM 和编程领域展现出卓越的推理能力。除推理任务外，该方法在多样化领域表现出强泛化性——例如在非推理任务上以 8% 胜率超越 DeepSeek R1，显示其更广泛的适用性。

与其他 SOTA 推理模型相比，Seed1.5-Thinking 是一个**规模相对较小的混合专家（MoE）模型，激活参数 20B，总参数 200B**。作为评估泛化推理能力的一部分，我们开发了两个内部 benchmark：**BeyondAIME** 和 **Codeforces**，两者将公开发布以支持未来研究。

> 🔍 **深入理解：摘要的关键信号**
>
> **MoE 架构的竞争优势**：20B 激活 / 200B 总参数这个配置极具战略意味。推理时只激活 20B 参数，计算成本与 20B 稠密模型相当，但模型容量接近 200B。对比 DeepSeek-R1（671B 总参数，37B 激活），Seed1.5-Thinking 的激活参数更少，但 AIME24 成绩相近（86.7 vs 79.8）。这说明 ByteDance 在 RL 训练效率上取得了实质性突破。
>
> **非推理任务 8% 胜率**：这个数字容易被忽略，却是整篇论文最重要的工程成就之一。大多数推理模型为了提升数学/代码性能会牺牲通用能力（alignment tax），而 Seed1.5-Thinking 同时在推理和非推理上超越 R1，说明其 RL 管线成功融合了异质数据域。
>
> **对 Qwen3-4B Horizon RL 的启示**：BeyondAIME 和 Codeforces 评估集的构建方式（防止记忆和猜测）值得参考——小模型评估同样需要避免"刷题"效果，应设计需要真实推理的测试集。

---

## 1. 引言

大规模语言模型的强化学习驱动推理模型取得了显著进展。OpenAI o1 系列、DeepSeek R1、Google Gemini 2.5、Anthropic Claude 3.7 均成为 SOTA 模型，在逻辑推理、数学解题和代码生成上持续突破。这些进展标志着向更结构化、高效、可扩展推理模型的转变，研究重点集中在训练效率、长链式思考（long-CoT）和大规模 RL。

**Seed1.5-Thinking 的核心成就**：

- **数学推理**：AIME 2024 得分 86.7，匹配 o3-mini-high 性能，显著超越 o1 和 DeepSeek R1。由于 AIME 2024 已不能有效区分 SOTA 模型，团队构建了更有挑战性的 **BeyondAIME** 评估集——所有题目由数学专家新创，最小化猜题和记忆的可能性。
- **竞技编程**：采用 Codeforces 最近 12 场比赛作为评估集，报告 pass@1 和 pass@8 指标（pass@8 更贴近实际用户提交习惯）。Seed1.5-Thinking 在两个指标上均超越 DeepSeek R1。
- **科学**：GPQA 得分 77.3，接近 o3 级别。重要的是，这一提升主要来自**数学训练的泛化**，而非增加领域特定科学数据。
- **非推理任务**：通过与 DeepSeek R1 的人工评估对比，Seed1.5-Thinking 在多样化场景中获得 8% 的正向反馈提升。

**高质量推理模型开发的三个关键维度**：训练数据、RL 算法、RL 基础设施。论文对这三个方面进行了深入阐述。

> 🔍 **深入理解：三维框架的工程意义**
>
> ByteDance 明确将推理模型开发拆解为数据、算法、基础设施三个正交维度，这与大多数学术论文只关注算法创新形成对比。这种视角更接近工业实践：算法优化的上限往往被数据质量和基础设施效率所决定。
>
> **数据**方面，论文揭示了一个反直觉发现：过多的非 CoT SFT 数据会显著降低模型探索能力。这与 ORZ 的发现（SFT 先验限制 RL 探索空间）高度一致。
>
> **算法**方面，ByteDance 同时开发了 VAPO（actor-critic 范式 SOTA）和 DAPO（policy-gradient 范式 SOTA），两者均针对 RL 训练不稳定性问题，且在 Seed1.5-Thinking 中实际使用。
>
> **基础设施**方面，SRS（流式 Rollout 系统）实现了 3× 的迭代速度提升，这种工程杠杆效应在小团队中很难复现，但其设计思路可以借鉴用于优化 mlx-agent-rl 的 rollout 效率。

---

## 2. 数据

### 2.1 RL 训练数据

RL 训练数据分为两类：**可验证问题**（有确定答案）和**不可验证问题**（无确定答案）。模型推理能力主要源自前者，并可迁移泛化到后者。

#### 2.1.1 可验证问题

可验证问题主要包括：带答案的 STEM 题目、带单元测试的编程题、可自动验证的逻辑推理题。

**STEM 数据**

数据集包含数十万道高质量竞赛级题目，涵盖数学、物理、化学，数学占比 80% 以上。数据来源混合：开源数据集、国内外公开竞赛、专有数据集。

数据清洗流程：
1. 剔除表述不完整、符号不一致或要求不清晰的题目
2. 用内部模型（Doubao-Pro 1.5）生成多条回答；woN 分数为 1（即无论如何采样都能做对）的题目被视为过于简单而删除
3. 对参考答案可能有误的题目，用 SOTA 推理模型生成多条候选回答；如果模型输出高度一致但与参考答案不符，则认为参考答案有误，由人工专家进行手动核验
4. 数据增强：将选择题转换为填空或简答格式（消除猜测可能性），并将某些数学题的答案改为整数

经过清洗和增强，最终获得 **10 万道 STEM 训练题**。训练中使用基于模型的 **Seed-Verifier** 评估回答正确性（详见第 3 节）。

**代码数据**

代码题优先选取高质量、高难度的算法竞赛题目。每道题要求包含：完整题目描述、一组单元测试（验证功能正确性）、一个检查脚本（验证输出格式和边界条件）。同时进行难度筛选，确保题目具有适当复杂度。

评估时，最准确的方法是直接提交到官方平台，但 RL 训练中实时提交不可行，因此构建了**离线评估集**用于高效本地验证，且与官方评测结果高度相关。所有训练和评估题目集成于内部代码沙箱环境，支持直接执行和评估。

**逻辑谜题数据**

收集了 22 种常见逻辑任务，如 24 点、迷宫、数独等。为每类任务构建数据生成器和答案验证器，可自动生成大量训练和评估数据，且可配置难度。训练过程中根据模型在各任务上的表现**动态调整数据难度**。最终生成约 **1 万道逻辑谜题**用于 RL 训练。

> 🔍 **深入理解：动态难度调整的工程价值**
>
> 逻辑谜题的动态难度调整是一个非常实用的设计。在 RL 中，如果题目太简单（模型总能做对），reward 信号退化，无有效梯度；如果太难（模型几乎不能做对），reward 也稀疏，探索效率极低。**课程学习（curriculum learning）** 通过动态调整难度，让模型始终处于"有效学习区间"（错误率在 20%-80% 之间），最大化有效梯度。
>
> 对 Qwen3-4B Horizon RL 的直接启示：agentic 任务的难度（任务复杂度、工具链长度、干扰项数量）可以动态调整，而不是使用固定难度的任务集合。这可以显著提升 rollout 的有效性。

#### 2.1.2 不可验证问题

不可验证问题主要涵盖需要基于人类偏好评估的非推理任务，如创意写作、翻译、知识问答、角色扮演等。数据来源于 Doubao-1.5 Pro 的 RL 训练数据，覆盖多样化领域。

数据筛选策略：
- 剔除**样本得分方差低**的 prompt（多条采样结果相似，说明改进空间有限）
- 剔除在 Doubao 1.5 Pro RL 训练中**得分改善超过某阈值**的 prompt（这类数据可能过于简单或已被充分利用，过度优化会导致探索空间过早收缩，损害性能）

对不可验证数据，采用**成对奖励方法（pairwise rewarding）**：通过比较两条回答的相对质量来评分，辅助模型更好地理解用户偏好。

> 📐 **公式解释：成对奖励的数学直觉**
>
> 设两条回答为 $o_1, o_2$，Reward Model 输出 $P(\text{"YES"} | q, o_1, o_2)$ 表示 $o_1$ 优于 $o_2$ 的概率。这个概率直接用作 $o_1$ 的奖励信号（相对于 $o_2$）。
>
> **为什么成对比较比绝对评分更稳定？** 绝对评分（"给这条回答打 0-10 分"）受评分者标准漂移影响大——同一评分者在不同时间、不同上下文中对同等质量回答的打分会有较大波动。成对比较（"哪条更好"）消除了这种漂移，因为比较只依赖两条回答的**相对差异**，不受绝对标准影响。
>
> **对混合训练的稳定性贡献**：论文指出，成对生成奖励模型改善了混合可验证/不可验证数据训练的稳定性，原因是减少了两种奖励范式之间的分数分布冲突。可验证问题的 reward 是 0/1 二元值，而传统绝对评分 RM 可能输出连续分数，两者分布差异大，容易导致 gradient 方向冲突。成对方法输出也是概率值（接近 0/1 的二元判断），与可验证 reward 分布更兼容。

### 2.2 BeyondAIME：进阶数学 Benchmark

现有推理模型通常用 AIME 评估数学推理能力，但 AIME 每年仅发布 30 道题，样本量小导致评估方差大，难以有效区分 SOTA 模型。

ByteDance 构建了 **BeyondAIME**：
- 与数学专家合作，基于已有竞赛题型开发**全新原创题目**，通过结构修改和场景重构确保无直接重复
- 保证答案不是题目中直接出现的"平凡值"，降低猜测概率
- 最终编制 **100 道题**，每道难度不低于 AIME 最难题
- 所有答案均为整数（与 AIME 格式一致），简化评估流程

---

## 3. 奖励建模

### 3.1 可验证问题的奖励建模

ByteDance 设计了两个渐进式奖励建模方案：**Seed-Verifier** 和 **Seed-Thinking-Verifier**。

**Seed-Verifier**：基于人工精心编写的原则集，利用 LLM 强大的基础能力，评估（问题, 参考答案, 模型生成答案）三元组。如果参考答案与生成答案在本质上等价，返回 "YES"，否则返回 "NO"。等价性判断不是字面匹配，而是基于数学原则的深层等价性评估（例如 $2^{19}$ 与 $524288$ 等价）。

**Seed-Thinking-Verifier**：受人类判断过程启发，通过细致思考和深入分析给出确定性判断。具体地，将验证视为一个可验证任务，与其他数学推理任务一起训练该 Verifier，使其能提供详细的推理路径。

| Verifier 类型 | 训练集准确率（近似）| 人工标注测试集准确率 |
|---|---|---|
| Seed-Verifier | > 98% | 82.7% |
| Seed-Thinking-Verifier | > 99% | **99.3%** |

Seed-Thinking-Verifier 显著缓解了 Seed-Verifier 的三个主要问题：

1. **Reward Hacking**：非思考模型可能利用漏洞在不真正理解题目的情况下骗取奖励。Seed-Thinking-Verifier 的详细推理过程让这种作弊更加困难。
2. **预测不一致**：对于格式不同但本质等价的答案（如 $2^{19}$ vs $524288$），Seed-Verifier 有时返回 "YES" 有时返回 "NO"。Seed-Thinking-Verifier 通过彻底分析两个答案消除这种不一致性。
3. **边界情况失败**：某些边界情况 Seed-Verifier 无法有效处理，而 Seed-Thinking-Verifier 的详细推理能力让它更好地应对复杂场景。

> 🔍 **深入理解：用 Thinking 模型做 Verifier 的递归价值**
>
> 这是一个非常精妙的设计：用 Seed-Thinking-Verifier（一个 thinking 模型）来验证另一个 thinking 模型的输出，而 Verifier 本身也是通过 RL 训练得到的。这形成了一个自我强化的正循环：更好的 Verifier → 更准确的 reward 信号 → 更好的 policy → 生成更多高质量的 Verifier 训练数据。
>
> **对 Qwen3-4B 的启示**：在 Horizon agentic RL 中，代码执行结果是天然的可验证 reward（binary compile/run success）。但如果任务涉及代码的"逻辑正确性"而非仅仅"能否运行"，那么用一个小的 verifier LLM（甚至可以是同一个模型的另一个实例）来做语义判断，可能比纯规则 reward 更鲁棒。
>
> **Reward Hacking 的防御机制**：Seed-Thinking-Verifier 通过"思考过程"让 hacking 更难，这与在 reward model 中引入 chain-of-thought 的学术研究一致。在 binary reward 场景下，类似的思路是让 Verifier 先推理"为什么这个答案正确/错误"再输出判断，而不是直接输出 0/1。

### 3.2 不可验证问题的奖励建模

对不可验证问题，训练了一个 Reward Model 用于 RL 训练。RM 训练数据与 Doubao-1.5 Pro 使用的人类偏好数据一致，主要覆盖创意写作和摘要等类别。

采用第 2.1.2 节提到的**成对生成奖励模型**：评估两条回答的相对优劣，用 "YES" 或 "NO" 的概率作为最终奖励分数。实验结果表明，该方法通过最小化两种奖励范式之间的冲突，提升了混合训练场景下的 RL 稳定性。

---

## 4. 训练方法

### 4.1 有监督微调（SFT）

训练流程从 SFT 开始，为后续 RL 阶段奠定基础。SFT 模型产生更可读的输出，更少幻觉，更低危害性。

SFT 数据集包含 **40 万条训练样本**：30 万条可验证问题，10 万条不可验证问题。不可验证数据来源于 Doubao-Pro 1.5 的 SFT 数据，覆盖创意写作、知识问答、安全性、函数调用等。

**高质量长 CoT 数据的生成流程**：
1. 人工专家通过提示工程或交互式对话，用内部模型生成具有多样化推理模式的回答
2. 积累足够多的高质量冷启动样本后，训练一个具有长 CoT 能力的推理模型
3. 在该推理模型上用 Seed-Verifier 做拒绝采样，筛选高质量回答
4. 对编程、逻辑谜题、创意写作等其他领域，同样通过冷启动 + 拒绝采样生成详细推理轨迹

训练细节：每条样本截断至 **32,000 tokens**，对基础模型进行 **2 个 epoch** 的微调，使用余弦衰减学习率调度，峰值学习率 $2 \times 10^{-5}$，衰减至 $2 \times 10^{-6}$。

> 🔍 **深入理解：SFT-first 还是 RL-from-scratch？**
>
> Seed1.5-Thinking 选择 SFT → RL 的两阶段路线，这与 DeepSeek-R1-Zero（直接从 base model 做 RL）和 ORZ 的路线不同。
>
> **为什么 ByteDance 选择 SFT 先行？** 论文中给出了实验数据（Table 3）：用拒绝采样微调（RFT）初始化的模型训练收敛更快，但最终性能反而低于无 RFT 初始化的模型（AIME avg@32: 54% vs 58%）。有趣的是，ByteDance 虽然认识到 RFT 有损最终性能，但仍选择 SFT（非 RFT）先行。原因可能是：SFT 提供的是行为规范（格式、安全性），而非特定推理路径，不会过度约束 RL 的探索空间；而 RFT 直接注入了推理答案，限制了探索多样性。
>
> **关键区分**：SFT on general capabilities ≠ RFT on reasoning trajectories。前者是"教模型说话"，后者是"教模型思考"。RL 需要模型自己发现思考方式，所以 RFT 有害，但 SFT 无害甚至有益。

### 4.2 强化学习

ByteDance 开发了一个统一 RL 框架，无缝融合多域数据。该框架整合三类数据：
1. **可验证数据**：从 Verifier 获取反馈，直接验证模型输出
2. **通用数据**：由 Reward Model 评分，衡量回答与人类偏好的契合度
3. **混合数据**：同时使用 Verifier 和 RM 的混合评分

在长 CoT 的 RL 场景中，面临**价值模型偏差（value model bias）** 和 **奖励信号稀疏**两大挑战。ByteDance 引入了来自 VAPO 和 DAPO 的关键技术：

**Value-Pretraining（价值预训练）**

从固定 policy $\pi_\text{sft}$ 采样回答，用蒙特卡洛回报更新价值模型。这确保初始化价值模型与 $\pi_\text{sft}$ 完全对齐，对保持模型 CoT 模式至关重要——使模型能够生成连贯且逻辑性强的 CoT。

> 📐 **公式解释：蒙特卡洛回报**
>
> 价值预训练使用蒙特卡洛（MC）回报估计，即：
>
> $$V^\text{MC}(s_t) = \mathbb{E}\left[\sum_{k=0}^{T-t} \gamma^k r_{t+k} \,\middle|\, s_t\right]$$
>
> 对于稀疏 terminal reward 的情况（仅最后一步有 reward $R \in \{0,1\}$，且 $\gamma=1$），这简化为 $V^\text{MC}(s_t) = R$（对于固定 policy 采样的 trajectory）。
>
> **为什么这很重要？** Critic 网络如果初始化不好（随机初始化），会产生不准确的价值估计，导致 advantage 估计噪声大，policy 更新方向混乱。用 MC 回报预训练 critic，让它在 RL 正式开始之前就已经能准确预测"在当前 SFT policy 下，各位置的期望回报"，从而提供更稳定的 advantage 信号。

**Decoupled-GAE（解耦广义优势估计）**

$$\lambda_\text{value} = 1.0, \quad \lambda_\text{policy} = 0.95$$

价值模型使用 $\lambda_\text{value}=1.0$ 进行无偏更新；策略使用 $\lambda_\text{policy}=0.95$ 独立平衡偏差与方差。这种解耦使价值模型更新更高效、训练更稳定。

> 📐 **公式解释：解耦 GAE 的数学含义**
>
> 标准 GAE 对价值函数更新和策略更新使用相同的 $\lambda$。解耦 GAE 引入两个独立参数：
>
> - 价值函数更新使用 $\lambda_\text{value}=1.0$：对应蒙特卡洛回报，无偏但高方差。价值函数需要准确的长期回报估计，偏差比方差更有害。
> - 策略更新使用 $\lambda_\text{policy}=0.95$：在偏差和方差之间取平衡，适合策略梯度的稳定更新。
>
> **直觉**：价值函数扮演"预言家"角色，需要尽量准确（低偏差），可以接受一些噪声；策略更新则需要稳健（低方差），以避免在错误方向上走得太远。

**Length-adaptive GAE（长度自适应 GAE）**

$$\lambda_\text{policy} = 1 - \frac{1}{\alpha \cdot l}$$

其中 $\alpha$ 是超参数，$l$ 是 response 长度。

这确保了短序列和长序列的时序差分（TD）误差分布更均匀，使模型能更有效地处理变长序列。

> 📐 **公式解释：为什么需要长度自适应？**
>
> 当 response 很短（$l$ 小），$\lambda_\text{policy}$ 减小，GAE 更偏向 1-step TD（减少长程依赖），避免短序列中有限的 token 数放大方差；当 response 很长（$l$ 大），$\lambda_\text{policy} \to 1$，GAE 更偏向 MC 回报（考虑全部长程信息），确保长序列中的远程依赖被充分利用。
>
> **对 Qwen3-4B agentic RL 的直接价值**：agentic 任务的轨迹长度变化极大（短任务几百 token，复杂任务可能数千 token）。固定 $\lambda$ 会导致短任务 advantage 方差过大（可能不稳定）或长任务 advantage 偏差过大（可能学习不充分）。长度自适应 GAE 是一个低成本、高回报的改进，值得在 mlx-agent-rl 中实验。

**Dynamic Sampling（动态采样）**

过滤掉 batch 中准确率分数为 1 或 0 的 prompt，只保留有效梯度的样本。这防止了训练过程中梯度信号被弱化。

> 🔍 **深入理解：Dynamic Sampling 的梯度动力学**
>
> 如果一个 prompt 的所有采样回答都正确（准确率=1），对应 advantage $\approx 0$（所有回答都一样好），policy 梯度接近零，这个 batch 的计算是纯浪费。如果所有回答都错误（准确率=0），advantage 同样无法区分好坏，梯度也接近零。
>
> 只有准确率在 (0, 1) 之间的 prompt 才有"区分性 advantage"——有的采样对，有的错，policy 能从中学到"做对的轨迹"优于"做错的轨迹"。这本质上就是 **GRPO/DAPO 的 group-level filtering** 思想在 PPO 框架中的实现。

**Clip-Higher（非对称裁剪）**

$$\mathcal{L}^{CLIP}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left(r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon_\text{low}, 1+\epsilon_\text{high})\hat{A}_t\right) \right]$$

通过增大 $\epsilon_\text{high}$ 的值，为低概率 token 创造更大的增长空间，鼓励模型探索更广泛的可能回答，增强发现新颖有效解的能力。

> 📐 **公式解释：非对称裁剪 vs 标准 PPO clip**
>
> 标准 PPO 使用对称裁剪：$\epsilon_\text{low} = \epsilon_\text{high} = \epsilon \approx 0.2$，将概率比 $r_t(\theta) = \pi_\theta(a_t|s_t)/\pi_{\theta_\text{old}}(a_t|s_t)$ 限制在 $[0.8, 1.2]$。
>
> Clip-Higher 设置 $\epsilon_\text{high} > \epsilon_\text{low}$（如 $\epsilon_\text{low}=0.2, \epsilon_\text{high}=0.5$），允许概率在上方有更大增幅（上限 1.5），但在下方仍严格约束（下限 0.8）。
>
> **为什么这有助于探索？** 对于低概率 token（模型不常生成的 token），标准 PPO 的 $[0.8, 1.2]$ 上限限制了其概率可以增长多少。如果某个"异常" token 对应了高 advantage（比如它出现在正确推理路径中），Clip-Higher 允许模型更快地提升该 token 的概率，促进探索。

**Token-level Loss（Token 级别损失）**

将 policy loss 定义在所有 token 上，而不是整条 response 上。这解决了 token 级别对最终损失贡献不均衡的问题，确保每个 token 对训练的影响被适当考虑。

**Positive Example LM Loss（正样本语言模型损失）**

$$\mathcal{L}(\theta) = \mathcal{L}_\text{PPO}(\theta) + \mu \cdot \mathcal{L}_\text{NLL}(\theta)$$

为正样本添加语言模型损失（带系数 $\mu$）。这个额外损失项帮助模型更好地从正样本中学习，提升整体性能。

> 🔍 **深入理解：NLL Loss 作为辅助信号的意义**
>
> $\mathcal{L}_\text{NLL}$ 即标准的负对数似然损失（negative log-likelihood），等同于对正样本做 SFT。把它加入 PPO 目标，等于告诉模型："除了通过 advantage 学习哪些行为更好，还要直接模仿那些已经做对的回答"。
>
> 这类似于 **PPO-PTX**（OpenAI RLHF 早期方法），用一个预训练损失项防止模型遗忘基础能力（catastrophic forgetting）。在 Seed1.5-Thinking 中，仅对**正样本**（reward 为正的回答）施加 NLL 损失，避免对错误回答的强化模仿。
>
> **注意区分**：这与 ORZ 的"不需要任何 KL 正则化"不矛盾——NLL loss 是对正样本的直接监督，不是对偏离 reference policy 的惩罚。KL 正则化是软约束（奖励函数中减去 KL 散度），NLL loss 是直接监督信号，两者机制不同。

**Online Data Distribution Adaptation（在线数据分布自适应）**

多域数据融合时，不同数据域之间存在干扰，来源于难度层次差异、reward hacking 风险等。ODDA 将 RL 训练中的固定 prompt 分布转化为自适应分布，更好地迎合模型在训练过程中的实时需求，最小化数据干扰的负面影响，在不同能力上实现更均衡的提升。

---

## 5. 基础设施

### 5.1 训练框架

训练框架基于 **HybridFlow** 编程抽象构建，整个训练工作负载运行在 **Ray** 集群上。数据加载器和 RL 算法在单个 Ray Actor（单控制器）中实现；模型训练和 response 生成（rollout）在 Ray Worker Group 中实现。

Worker Group 暴露一组 API（如 `generate_response`、`train_batch` 等），通过 SPMD（单程序多数据）方式在 Worker Group 内运行重型训练/生成工作负载。HybridFlow 编程抽象支持快速原型化 RL 算法，而无需处理复杂的分布式系统细节。

Seed1.5-Thinking 采用**混合引擎架构**，所有模型共同部署（co-located）。这防止了训练和生成切换时的 GPU 空闲时间。

### 5.2 流式 Rollout 系统（SRS）

在 Long-CoT 生成中，观察到严重的**"掉队者"（straggler）现象**：不同 prompt 的 response 长度差异巨大，导致大量 GPU 在等待最长序列生成完成时处于空闲状态。这造成了显著的 GPU 资源浪费。

SRS（**S**treaming **R**ollout **S**ystem）是一个资源感知调度框架，战略性地部署独立流式计算单元，将系统瓶颈从**内存受限**转变为**计算受限**。

SRS 架构通过引入**流式 rollout** 解耦模型演化与运行时执行，通过参数 $\alpha$ 实现 on-policy/off-policy 采样比例的动态调整：

- 定义完成率（$\alpha \in [0,1]$）为使用最新模型版本生成的样本比例
- 将剩余的 $(1-\alpha)$ 部分分配给来自历史模型快照的 off-policy rollout，通过异步延续的方式在独立资源上无缝集成

此外，SRS 在环境交互阶段实现**动态精度调度**，通过带误差补偿范围缩放的训练后量化部署 FP8 精度网络。为解决 MoE 系统中的 token 不均衡问题，实现了结合 TP（张量并行）+ EP（专家并行）+ SP（序列并行）的三层并行架构，并配备实时负载监控的 CUDA 内核自动调优器。

> 🔍 **深入理解：SRS 对 RL 训练速度的影响**
>
> SRS 实现了 **3× 的迭代速度提升**（相比同步框架）。这个数字背后的原理值得细看：
>
> **传统同步 rollout 的瓶颈**：在一个 batch 中，如果 99% 的 prompt 生成了 500 token 就完成，但 1% 的 prompt 需要生成 4000 token，所有 GPU 都必须等待这 1% 完成。这 1% 的"掉队者"决定了整个 batch 的时钟周期。
>
> **SRS 的解决方案**：允许"快"的 prompt 生成完之后立刻进入下一批训练，不等"慢"的 prompt。"慢"的 prompt 继续在独立计算资源上异步生成，完成后被纳入后续 batch（作为 off-policy 样本，用重要性采样校正）。
>
> **对 mlx-agent-rl 的启示**：agentic 任务的轨迹长度差异可能比数学题更大（简单工具调用 vs 复杂多步推理）。SRS 的核心思想——**异步 rollout + on/off-policy 混合**——在 mlx-agent-rl 的架构设计中非常值得参考，尤其是 $\alpha$ 参数控制 on-policy 比例的设计，可以在保持学习稳定性的同时提高硬件利用率。

### 5.3 训练系统

为在规模上高效训练 Seed1.5-Thinking，设计了集成高级并行策略、动态负载均衡和内存优化的混合分布式训练框架：

- **并行机制**：TP（张量并行）/ EP（专家并行）/ CP（上下文并行）与 FSDP（完全分片数据并行）的组合。具体地，对 attention 层使用 TP/CP，对 MoE 层使用 EP。
- **序列长度均衡**：利用 KARP 算法重新排列 mini-batch 内的输入序列，使不同 micro-batch 之间的有效序列长度均衡，解决 DP rank 间计算负载不均衡问题。
- **内存优化**：采用逐层重计算（layer-wise recomputation）、激活卸载（activation offload）和优化器卸载（optimizer offload），支持更大 micro-batch 的训练，重叠 FSDP 通信开销。
- **自动并行（AutoTuner）**：基于 profile 的内存使用建模，估算各配置的性能和内存使用，自动获取最优配置。
- **检查点（ByteCheckpoint）**：支持从不同分布式配置恢复 checkpoint，最小化开销，支持弹性训练以提升集群效率。

---

## 6. 实验结果

### 6.1 自动评估结果

| Benchmark | Seed1.5-Thinking | DeepSeek R1 | OpenAI o3-mini | Grok 3 Beta | Gemini 2.5 pro |
|---|---|---|---|---|---|
| **数学** | | | | | |
| AIME 2025 | 74.0% | 65.0% | 86.5% | 77.3% | 86.7% |
| AIME 2024 | **86.7%** | 79.8% | 87.3% | 83.9% | 92.0% |
| Beyond AIME | 48.0% | 42.4% | 63.6% | — | 58.8% |
| **科学** | | | | | |
| GPQA diamond | 77.3% | 71.5% | 79.7% | 80.2% | 84.0% |
| MMLU-PRO | 87.0% | 85.6% | 82.4% | 84.6% | 86.3% |
| **代码** | | | | | |
| Codeforces pass@8 | 55.0% | 45.0% | 67.5% | — | 56.3% |
| LiveCodeBench v5 | 64.9% | 64.3% | 74.1% | 70.6% | 70.4% |
| **Agent 编程** | | | | | |
| SWE-bench verified | 47.0% | 49.2% | 49.3% | — | 63.8% |
| **逻辑推理** | | | | | |
| ARC-AGI | **39.9%** | 18.3% | 25.8% | 31.9% | 27.6% |
| **指令遵循** | | | | | |
| IFEval | 87.4% | 86.1% | 93.7% | 83.4% | 91.5% |

**关键发现**：
- AIME 2024 上匹配 o3-mini-high（86.7 vs 87.3），显著超过 DeepSeek R1（79.8）
- **ARC-AGI 上以 39.9% 大幅领先**（o3-mini: 25.8%，Gemini 2.5: 27.6%），说明逻辑推理数据的强泛化效果
- SimpleQA（事实性）得分 12.9%，显著低于其他模型——这是知识密集型 benchmark，与预训练规模更相关，非推理能力

### 6.2 人工评估结果

对主观任务进行了人工评估，采用 0-4 的五点量表，在多轮对话设置下对比 DeepSeek R1：
- Seed1.5-Thinking 整体**胜率 8.0%**
- 从创意写作到人文知识阐述，胜率在多样化场景中保持一致
- 分数分布：Seed1.5-Thinking "优秀"比例 11%（vs DeepSeek R1 的 8%），"很差"比例更低（0% vs 2%）

### 6.3 预训练模型的影响

**拒绝采样微调（RFT）的消融**：

| 初始化方式 | AIME avg@32 |
|---|---|
| 无 RFT（基线） | 58% |
| 有 RFT | 54% |

**结论**：用 RFT 初始化的模型训练收敛更快，但最终性能反而更低。这证实了 RFT 限制了 RL 探索空间的假设——有 RFT 的模型"过于自信"地沿着特定推理路径走，无法发现更优的策略。

**跨模型架构的算法排名一致性**：

| 模型 | DAPO | VAPO |
|---|---|---|
| Qwen-32B-Dense | 50% | 60% |
| Seed-150B-MoE | 73% | 79% |

在不同模型尺寸和架构（MoE vs. 稠密）上，VAPO 始终优于 DAPO。这说明 **Qwen-32B 可以有效作为验证 RL 算法的代理模型**，降低了算法研究的计算成本。

---

## 译者关键洞察

> **洞察 1：ByteDance RL 管线的可迁移组件清单**
>
> 对于正在开发 Qwen3-4B Horizon agentic RL 的工程师，以下技术按迁移难度从低到高排序：
>
> **低难度（直接实现）**：
> - **Dynamic Sampling**：过滤 batch 中准确率为 0 或 1 的 prompt，只训练有效梯度样本。代码改动极小，效果直接。
> - **Clip-Higher**：在 PPO clip 中设置不对称的上下界（如 $\epsilon_\text{low}=0.2, \epsilon_\text{high}=0.5$），鼓励探索。一行代码修改。
> - **Token-level Loss**：确保 policy loss 在 token 级别计算，而非 response 级别平均，避免长短 response 的梯度不均衡。
>
> **中难度（需要额外实验）**：
> - **Length-adaptive GAE**：$\lambda_\text{policy} = 1 - 1/(\alpha l)$，长度自适应的 GAE 参数。需要调参 $\alpha$，但原理清晰。
> - **Decoupled-GAE**：为 critic 和 actor 使用不同的 $\lambda$（$\lambda_\text{value}=1.0, \lambda_\text{policy}=0.95$）。需要修改 GAE 计算逻辑。
> - **Positive Example NLL Loss**：在 PPO 损失中加入正样本的 NLL 辅助损失。需要区分正负样本并分别计算。
>
> **高难度（基础设施层）**：
> - **异步 SRS**：流式 rollout 系统，on/off-policy 混合。需要重构 rollout 调度逻辑。
> - **Value-Pretraining**：在 RL 开始前用 MC 回报预训练 critic。需要独立的预训练阶段。
> - **ODDA**：在线数据分布自适应。需要监控各数据域性能并动态调整采样权重。

> **洞察 2：Seed-Thinking-Verifier 对 Reward Hacking 的防御机制**
>
> ByteDance 最核心的工程贡献之一是用"思考型" Verifier 替代规则型或简单 LLM Verifier。人工标注测试集上 99.3% vs 82.7% 的准确率差距惊人——这意味着在 RL 训练的每 100 步里，简单 Verifier 会给出约 17 次错误 reward 信号，而 Thinking-Verifier 只给出不到 1 次。
>
> 对 Horizon agentic RL：代码执行 reward 天然是"Thinking 型 Verifier"（程序执行过程就是推理过程），但如果任务还包含语义正确性判断（如"代码功能是否符合需求描述"），引入一个轻量 CoT verifier 值得优先考虑。

> **洞察 3：数学训练对 ARC-AGI 的迁移说明了什么？**
>
> Seed1.5-Thinking 在 ARC-AGI 上 39.9% vs 竞品 18-27% 的巨大优势，且论文明确指出"这主要来自数学训练的泛化，而非领域特定数据"。这是一个重要的 scaling insight：**高质量数学/逻辑推理训练具有跨域泛化性**，可以迁移到视觉推理（ARC-AGI 本质是像素模式识别）。
>
> 对 agentic RL 的类比：在 Horizon 环境中，即使训练数据以工具调用任务为主，如果 RL pipeline 质量足够高（有效的 advantage 估计、稳定训练），也可能在规划、推理等更广泛的 agentic 能力上获得泛化提升。这正是 ByteDance "统一 RL 框架融合多域数据"设计的理论依据。

> **洞察 4：MoE 架构在 RL 中的独特优势与挑战**
>
> 20B 激活 / 200B 总参数的 MoE 设计在 RL 中带来特殊的工程挑战：
>
> - **Token 不均衡**：MoE 中不同 expert 接收的 token 数量不均衡（有些 expert 过载，有些空闲），在 RL rollout 时更加严重（因为 RL 生成的 response 分布更多样）。ByteDance 用 EP + TP + SP 三层并行 + 自动内核调优来解决这个问题。
> - **Expert 专业化与探索的平衡**：RL 鼓励探索新 token 序列，但 MoE 的路由机制在分布外 token 上可能激活"错误"的 expert，导致性能下降。这是 MoE RL 训练稳定性的一个隐藏风险。
> - **对 Qwen3-4B 的参考**：Qwen3-4B 是稠密模型，没有 MoE 的这些特殊挑战，但 RL pipeline 中的许多技术（Dynamic Sampling、Clip-Higher、Length-adaptive GAE）对稠密模型同样适用，且实现更简单。

---

**参考资源**：
- 论文原文：[arXiv 2504.13914](https://arxiv.org/abs/2504.13914)
- 模型试用：[VolcEngine ARK](https://www.volcengine.com/experience/ark)
- 相关工作：VAPO (arXiv 2501.03262)，DAPO (arXiv 2503.14476)，HybridFlow (arXiv 2409.19256)
