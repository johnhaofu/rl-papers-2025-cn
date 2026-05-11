# K2-Think：参数高效推理系统

**arXiv**: 2509.07604 · **作者**: Zhoujun Cheng, Richard Fan, Shibo Hao 等（Mohamed bin Zayed University of AI, Institute of Foundation Models）· **2025-09**

---

## 摘要

我们介绍 **K2-Think**，一个仅凭 32B 参数便达到前沿性能的推理系统——在多项基准上超越或持平 GPT-OSS 120B、DeepSeek v3.1 等规模远大于它的模型。K2-Think 基于 Qwen2.5 base model，通过六大技术支柱的协同发力证明：小模型借助先进的训练后技术和测试时计算，完全可以在最高水平竞争。

六大技术支柱：**长思维链监督微调（Long-CoT SFT）**、**带可验证奖励的强化学习（RLVR）**、**推理前的 Agentic Planning（Plan-Before-You-Think）**、**测试时缩放（Test-time Scaling / Best-of-N）**、**推测解码（Speculative Decoding）**、**推理优化硬件（Cerebras Wafer-Scale Engine）**。

K2-Think 在数学推理上尤为突出，在 AIME 2024/2025、HMMT25、Omni-MATH-HARD 四项高难度竞赛数学基准的微平均分上达到 **67.99**，超越 DeepSeek V3.1（64.43）、GPT-OSS 120B（67.20），逼近 o3 High（68.68），同时在代码（LiveCodeBench 63.97）和科学（GPQA-D 71.08）领域保持强劲表现。

> 🔍 **深入理解：摘要中最重要的主张**
>
> **"参数效率"的本质**：K2-Think 图 1 展示的是 Math Composite（四项竞赛数学基准微平均）vs. 参数量的散点图。K2-Think 在 32B 位置远高于同规模对手（QwQ-32B 53.69、Nemotron-32B 65.78），甚至超越 Qwen3-235B-A22B（62.99）和 DeepSeek V3.1（64.43）。这不是说 32B 天生就好，而是说**六个系统级工程选择叠加后**，32B 能等效于 3-4 倍参数量的模型。
>
> **与 ORZ/R1-Zero 的关键区别**：ORZ 验证了"极简 RL 配方足够"，K2-Think 则走了完全相反的路——穷举所有可叠加的技术，逐一消融后全部保留。这两篇论文的对立本身就是一个重要发现：极简和复杂都能有效，关键是内部一致性。
>
> **对 Qwen3-4B 实验的直接意义**：你正在用 4B，K2-Think 用 32B（同族 Qwen2.5）。K2-Think 的完整配方中，哪些可以在 4B 上复现？答案是：SFT → RLVR 的两阶段管道完全可复现；Plan-Before-You-Think 在推理时引入，不影响训练成本；Best-of-3 适合离线评估但对在线 RL 不适用；推测解码和 WSE 是部署层优化，与训练无关。

---

## 1. 引言

前沿推理模型的最新进展印证了长思维链推理的有效性，OpenAI-O3、Gemini 2.5 等系统在竞赛级数学、复杂代码、高级科学推理数据集上刷新了记录。这些进展也激励了开源社区——研究者们用 RL 训练出有竞争力的推理系统，并深入探究 RL 改进推理的机制。

K2-Think 的核心主张是：**一个 32B 参数量的基础模型，通过积极的训练后工程和测试时计算，可以在数学推理性能上匹敌参数量大一个数量级的专有前沿模型**。系统由六个技术支柱构成，分布于训练后阶段和测试时阶段：

- **阶段一（SFT）**：用精选的长思维链数据进行监督微调，建立长 CoT 能力基础
- **阶段二（RLVR）**：用 Guru 数据集（6 个可验证域，92K 样本）做 GRPO 强化学习
- **阶段三（测试时）**：Plan-Before-You-Think（规划代理）+ Best-of-N 采样（N=3）
- **部署层**：Cerebras WSE 推测解码，推理速度达 2000 token/s

> 🔍 **深入理解：为什么是 Qwen2.5-32B？**
>
> 论文给出了明确理由：（1）迭代速度快，同时提供强大基础能力；（2）大小适合研究和消费级计算框架。但更深层的原因是：Qwen2.5-32B **没有专门针对推理任务微调**（不像 Qwen2.5-32B-Instruct），这让他们可以完整验证自己配方的有效性，而不是依赖 base model 自带的 instruct 对齐。这与 ORZ 用 Qwen2.5-32B base 的逻辑完全一致。
>
> **对你的启示**：你的 Qwen3-4B 是否已经是 Instruct 版本？如果是，SFT 阶段可以缩短甚至跳过（base model 已有指令跟随能力），直接进 RLVR 可能更高效——但 K2-Think 的消融实验（§2.2 图 4 上图）表明，从强 SFT checkpoint 出发的 RL 绝对性能更高，尽管 RL 的相对增益更小。

---

## 2. K2-Think 开发流程

### 2.1 第一阶段：监督微调（SFT）

K2-Think 开发的第一步是在 base model 上进行**监督微调**，使用精选的**长思维链（CoT）数据**，建立第一个技术支柱。这遵循 DeepSeek 在 R1 模型开发中引入的范式：token-by-token 的监督信号通过扩展的 CoT 大幅扩展了 base model 的内在计算能力。

**数据集**：使用现成的 `AM-Thinking-v1-Distilled` 数据集，包含 CoT 推理轨迹和指令/响应对，任务跨越数学推理、代码生成、科学推理、指令跟随和通用对话。由此得到的 SFT 模型称为 **K2-Think-SFT**。

**代码**：基于 LLaMA-Factory，见 `github.com/MBZUAI-IFM/K2-Think-SFT`

#### SFT 训练观察

**图 2（Pass@1 性能曲线）**的关键发现：
- 训练前 1/3（~0.5 epoch），数学基准性能快速提升，AIME 2024 稳定在 79.3% pass@1，AIME 2025 约 72.1%
- 之后大多数基准进入平台期——说明 SFT 已到收敛，继续训练收益递减
- GPQA 和 IFEval 保持小幅上升趋势；LiveCodeBench 较慢但稳定，最终达 56.4%

**图 3（Pass@k on AIME2024）**的关键发现：
- K2-Think-SFT 的 pass@k 曲线在 k≈128 时饱和于 93.3%，而 Qwen2.5-32B base 在同一预算下继续提升但仍远低于 SFT
- SFT 曲线更早饱和，说明 SFT 已经把模型"锁定"在了一个高性能但探索空间有限的能力区间
- **这个饱和性证明 RL 阶段仍有改进空间**：pass@k 的持续增长意味着模型能力边界可以继续被 RL 推高

> 📐 **公式解释：Pass@k 的含义**
>
> $$\text{pass}@k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}$$
>
> 其中 $n$ 是总采样数，$c$ 是正确答案数，$k$ 是预算内采样数。直觉上：从 $n$ 条 rollout 中随机选 $k$ 条，至少有 1 条正确的概率。Pass@k 曲线的形状反映模型的"能力密度"——斜率越大，增加采样预算收益越高。SFT 曲线更陡但更早饱和，说明 SFT 的收益来自"提高每次成功的概率"而非"扩展成功的总上限"。

> 🔍 **深入理解：SFT 与 RL 的互补关系**
>
> K2-Think 的 SFT 阶段传递两件事给模型：（1）**结构化响应格式**——模型学会在 `<answer>` 标签前放最终答案，这是 RLVR reward 函数能解析答案的前提；（2）**推理策略先验**——从 CoT 数据中学到"先分析问题结构，再逐步推导"的倾向。
>
> **关键发现：强 SFT checkpoint 有代价**。论文图 4 上图的消融非常重要：从 base model 直接做 RL，AIME 2024 提升约 40%（从 ~0.25 到 ~0.38）；从 K2-Think-SFT 出发做 RL，只提升约 5%。原因是"过度 SFT 的模型在 RL 训练中探索替代推理策略的能力受限"——SFT 把模型推进了一个局部最优区域，RL 的探索空间被大大压缩。这与 ORZ 关于 SFT 先验偏置的分析完全吻合。
>
> **实践建议（对 Qwen3-4B Horizon RL 的映射）**：如果你的 SFT 数据质量高（如蒸馏自更大模型的 CoT 轨迹），SFT 阶段快速收敛后立即转 RL，不要过度训练 SFT。过拟合 SFT 数据 = 牺牲后续 RL 的探索空间。

---

### 2.2 第二阶段：带可验证奖励的强化学习（RLVR）

SFT 之后，K2-Think 进行 **RLVR** 训练，在可验证结果的域上优化模型，构成完整推理系统的第二支柱。RLVR 通过直接优化模型生成的正确性，降低了偏好对齐（RLHF）的复杂度和成本。

**数据集**：使用 **Guru 数据集**（Cheng et al., 2025），包含近 **92,000 个可验证 prompt**，覆盖 6 个域：
- **数学（Math）**
- **代码（Code）**
- **科学（Science）**
- **逻辑（Logic）**
- **仿真（Simulation）**
- **表格（Tabular）**

Guru 数据集的亮点是**跨域覆盖**，不局限于数学——这是 K2-Think 能在代码、科学领域也保持强劲性能的关键。数据集经过去重、奖励设计和过滤处理。

**实现框架**：基于 `verl` 库（Sheng et al., 2025），算法选用 **GRPO**（Shao et al., 2024）。

> 📐 **公式解释：GRPO（Group Relative Policy Optimization）**
>
> GRPO 去掉了 PPO 的 critic 网络，改用**组内相对比较**作为 baseline：
>
> $$\hat{A}_i^{GRPO} = \frac{R_i - \text{mean}(\{R_j\}_{j=1}^{G})}{\text{std}(\{R_j\}_{j=1}^{G})}$$
>
> 其中 $G$ 是每个问题的采样数量（group size），$R_i$ 是第 $i$ 条 response 的 reward。GRPO 的优化目标：
>
> $$\mathcal{J}_{GRPO}(\theta) = \mathbb{E} \left[ \sum_{i=1}^{G} \min\left(\frac{\pi_\theta(o_i|q)}{\pi_{old}(o_i|q)} \hat{A}_i,\ \text{clip}\left(\frac{\pi_\theta(o_i|q)}{\pi_{old}(o_i|q)}, 1-\epsilon, 1+\epsilon\right) \hat{A}_i \right) \right]$$
>
> **与 PPO 的核心区别**：GRPO 的 advantage 是 **response-level** 的（整条 response 共享同一个 $\hat{A}_i$），而 PPO + GAE 的 advantage 是 **token-level** 的（每个 token 有独立的 $\hat{A}_t$）。
>
> **GRPO 的优势**：省去 critic 网络，节省约 50% 的 GPU 显存（不需要单独维护一个等大的 value 模型），实现更简单。
>
> **GRPO 的代价**：没有 token-level 的细粒度信用分配。一条 response 内，"好的 token"和"坏的 token"拿到一样的 advantage。这正是 ORZ 认为 PPO 更优的原因——但 K2-Think 选择 GRPO 并通过强 SFT 先验来弥补这一缺陷。

#### RLVR 训练关键观察

**观察一：强 SFT checkpoint 提升性能但限制 RL 收益**

图 4（上图）显示：
- 从 **base model 直接做 RL**：AIME 2024 在整个训练过程提升约 40%，增益巨大
- 从 **K2-Think-SFT 做 RL**：绝对性能始终远高于 base 出发的 RL，但 RL 带来的额外提升只有约 5%

这验证了：**SFT 增强模型在内部评估和公开基准上的分数，但代价是后续 RL 改进变慢，且更容易早期平台化甚至退化**。RL 训练从 SFT checkpoint 出发时，表现出早期平台期和偶尔退化，原因是过度 SFT 的模型在探索替代推理策略时能力受限，策略探索空间被压缩。

> 🔍 **深入理解：SFT 强/弱与 RL 空间的 tradeoff**
>
> 这里有一个深刻的 tradeoff，在多篇 2025 年 RL 论文中反复出现：
>
> - **强 SFT + 弱 RL**：绝对性能高，但可能错过 RL 能发现的新推理路径。适合产品化交付——快速达到高基线。
> - **弱 SFT + 强 RL**：绝对性能的天花板更高（base model 出发有 40% 提升空间），但训练初期不稳定，收敛慢。适合研究——可能发现"Aha moment"般的突破。
>
> K2-Think 选择了强 SFT + 弱 RL（5% 增益），这是工程上合理的选择：他们的目标是端到端系统性能最大化，不是单独验证 RL 的极限。
>
> **对 Horizon RL 的映射**：如果你的 Qwen3-4B 已经过 SFT（如来自蒸馏数据的指令微调），RLVR 的探索空间可能有限。可以考虑：（a）SFT 阶段做得"刚好够用"（能解析答案格式即可，不要过拟合）；（b）或者直接从 base model 出发做 RL，接受初期的不稳定换取更大的探索空间。

**观察二：多阶段 RL 训练（先短后长 context）显著降低性能**

图 4（下图）测试了业界常用的**渐进式 context length 课程学习**：先用 16K tokens 做初始 RL，再扩展到 32K。结果令人意外：

- **16K → 32K 多阶段训练无法恢复到 K2-Think 直接用 32K 训练的性能**，即使继续训练很长时间也不行
- 在 AIME 和 LiveCodeBench 上都观察到这一退化

原因分析：缩短 max response length 低于 SFT 训练配置会破坏模型已建立的推理模式（SFT 在 32K context 下训练，RL 强迫模型用 16K 就等于人为截断了思维过程）。K2-Think **没有测试扩展超过 SFT context length**（如 32K → 48K，即 Polaris 实现的方案），这个方向可能仍有收益。

> 🔍 **深入理解：为什么课程学习在这里失败了？**
>
> 直觉上，"先简单后难"的课程学习应该有效——先用短 context 让模型学会基础推理，再扩展到长 context 处理难题。但 K2-Think 的实验说明这个直觉在**从 SFT checkpoint 出发**的场景下是错的。
>
> 关键在于：SFT 已经在 32K context 下建立了"分配注意力跨越长 CoT 序列"的模式。RL 阶段强行把 context 压到 16K，等于在 SFT 编码的长程依赖上硬剪——模型会"遗忘"如何处理超过 16K 的推理路径，而这种遗忘在后续扩展到 32K 时无法自然恢复。
>
> **反例**：从 base model 出发做 RL，渐进式 context 扩展通常有效（因为 base model 没有 SFT 建立的长程推理模式）。这再次说明 SFT 和 RL 的**一致性**至关重要——SFT 的 context 长度应该与 RL 一致，或者 RL context 只能比 SFT 更长，不能更短。

---

### 2.3 第三阶段：测试时改进

K2-Think 在测试时开发了一套**推理脚手架**，整合已有方法并引入原创方案。本节详述两个具体机制：**Agentic Planning（Plan-Before-You-Think）** 和 **Best-of-N 采样**，分别是系统的第三、第四个技术支柱。

**图 5（系统流程图）**展示了完整的信息流：

```
用户问题 → [Plan-Before-You-Think] → K2-Think 模型 → [Best-of-3] → 最终响应
```

即：问题先由外部代理生成高层规划，增强后的 prompt 输入 K2-Think 模型生成 3 条响应，再由外部模型两两比较选出最优答案。

#### "先规划后推理"（Plan-Before-You-Think）

K2-Think 测试时计算的第一步是引入**规划代理（planning agent）**。具体流程：

1. 从问题中提取关键概念和相关信息
2. 基于这些概念生成一个高层规划（high-level plan）
3. 将规划附在原始问题旁边，共同输入 K2-Think 模型

规划代理通过提示一个**指令微调语言模型**来实现——没有单独训练，纯 prompting 工程。这个"规划-推理"的解耦有心理学和认知科学基础：Evans（2010）提出规划和推理是人类认知的双过程，规划是一种元思考过程，为思考提供结构性引导。

**重要限制**：Plan-Before-You-Think **不提供直接答案，也不提供任何推理轨迹**。这确保规划仅作为"思维框架"，不会泄漏答案或影响 K2-Think 的推理过程本身。

**令人惊讶的副效应**：引入规划后，K2-Think 的**响应长度反而缩短了，缩短幅度最高达 12%**（表 3）。直觉上，规划扩展了 prompt 应该导致更长响应，但实际上规划帮助模型聚焦于核心步骤，避免了无效的"思维游荡"。

> 📐 **公式解释：规划对响应的影响**
>
> 表 3 的数据：
>
> | 模型/配置 | AIME 2024 avg tokens | AIME 2025 | Omni-HARD |
> |-----------|---------------------|-----------|-----------|
> | SFT+RL Checkpoint | 21,482 | 25,262 | 34,042 |
> | K2-Think (+ Plan + Bo3) | 20,040 (-6.72%) | 24,266 (-3.94%) | 30,050 (-11.73%) |
>
> 在最难的 Omni-MATH-HARD 上，token 消耗减少了 **11.73%**，同时性能从 56.74 提升到 60.73（+4 个点）。规划让模型"想得更少但想得更准"。

> 🔍 **深入理解：Agentic Planning 的工程意义**
>
> Plan-Before-You-Think 是一个非常务实的设计选择：
>
> - **不需要额外训练**：纯推理时 prompting，不修改模型权重
> - **可插拔**：任何指令微调模型都能当规划代理，甚至可以用更小的模型
> - **性能增益实质**：表 2 显示，单独用规划（不加 Bo3）时，AIME 2024 从 86.26 → 85.21（略降！），AIME 2025 从 77.72 → 81.04（+3.32），Omni-HARD 从 56.74 → 58.97（+2.23）。单独规划有时会轻微降低性能，说明规划的价值主要来自**与 Best-of-N 的协同**。
>
> **直觉**：规划缩短了每条响应的 token 数，使 Best-of-3 的总计算成本比不加规划时更低，同时每条响应的质量更高（更聚焦）。两者合力比单独任何一个都更强。
>
> **对 Shopify Horizon RL 的启示**：在你的 Shopify 模板生成场景中，"Plan-Before-You-Think"的类比是：在让模型生成代码前，先用一个轻量代理生成"组件清单 + 数据结构规划"。这与 K2-Think 的思路完全一致——在推理前注入结构性先验，不需要修改 RL 训练本身。

#### Best-of-N（BoN）采样

Best-of-N 采样让 LLM 对同一 prompt 独立生成 N 条输出，然后由奖励模型（或验证器）选出最优。K2-Think 的具体实现：

- 生成 **N=3** 条候选响应
- 用一个独立的 LLM **两两比较**（pairwise comparison），淘汰较差的，保留最优
- 最终选择"在比较中胜出的"响应

选择 N=3 而非更大的 N，是因为"以合理成本提供可观的改进"——Best-of-3 的性能收益与计算开销的比值在经过实验后被认为是最优的。

**实验中被测试但未采纳的方法**：

| 方法 | 结果 |
|------|------|
| 温度调节（0.1 → 1.0） | 无显著改善，最终固定 T=1.0 |
| 少样本学习（few-shot） | 收益可忽略 |
| 角色扮演 prompting | 收益可忽略 |
| ReRead (re2) | 未超越 BoN |
| Self-consistency | 未超越 BoN |
| CoT with reflection | 未超越 BoN |
| Mixture of Agents (MoA) | 略优于 BoN，但计算成本显著更高 |
| RL from self-certainty signals | 没有改善 post-trained 模型性能 |

**组件贡献消融（表 2）**：

| 配置 | AIME 2024 | AIME 2025 | HMMT25 | Omni-HARD |
|------|-----------|-----------|--------|-----------|
| SFT+RL Checkpoint（基线） | 86.26 | 77.72 | 66.46 | 56.74 |
| + Plan only | 85.21 | 81.04 | 71.87 | 58.97 |
| + Bo3 only | 90.77 | 81.22 | 71.16 | 59.47 |
| + Plan + Bo3（完整 K2-Think） | **90.83** | **81.24** | **73.75** | **60.73** |

**结论**：最大增益来自 Best-of-3，规划在结合 BoN 后额外贡献进一步提升，两者协同效应显著（+4-6 个百分点提升跨越所有基准）。

> 🔍 **深入理解：为什么 MoA 被放弃？**
>
> MoA（Mixture of Agents）在多 agent 协作下生成最终答案，理论上应该比单模型 Best-of-3 更好。K2-Think 发现 MoA 确实**略优**，但"显著更高的计算成本"让他们选择 BoN。
>
> 这反映了 K2-Think 的设计哲学：**系统必须可部署**，不是仅追求最高 benchmark 分数。在 Cerebras WSE 上，WSE 的高吞吐量让 Best-of-3 的延迟从"串行等 3 条响应"变成了几乎可以忽略的开销（32K tokens 在 WSE 上只需 16 秒）。
>
> **关键数字**：WSE 速度 2000 token/s，普通云服务器约 200 token/s，10x 速度提升。32,000 token 响应在 WSE 上 16 秒完成，而 Best-of-3 在 WSE 上只需约 48 秒——完全在可交互的实时体验范围内。这是 K2-Think 敢于采用 Best-of-3 的工程前提。

---

### 2.4 部署：推测解码与 Cerebras WSE

K2-Think 的第五、六个技术支柱是部署层的速度优化。

**Cerebras Wafer-Scale Engine（WSE）**是目前世界上最大的芯片，将所有模型权重保存在巨大的片上内存中（利用每秒 25 Petabytes 的片上内存带宽）。自回归模型生成 token 时，内存带宽是主要瓶颈——WSE 通过将更多计算、内存和内存带宽集成在单一设备上，实现了业界领先的生成模型推理速度。

**推测解码（Speculative Decoding）** 使用一个小型草稿模型（draft model）先生成多个候选 token，再由主模型批量验证，同时通过/拒绝多个 token，等效加速自回归生成（Leviathan et al., 2023）。

**速度数据**：
- WSE 上：~2,000 token/s
- 典型云环境：~200 token/s
- **提速 10x**

**实际意义**：32,000 token 的长思维链响应，WSE 上只需 **16 秒**，而普通云环境需要约 2.7 分钟。这将长 CoT 推理从"批处理作业"变成了"交互式体验"，也是 K2-Think 能将 Best-of-3 引入生产环境的关键前提。

> 🔍 **深入理解：推测解码与 RLVR 的交互**
>
> 推测解码在推理阶段有效，但它**不影响 RL 训练**。训练时仍然用普通自回归采样生成 rollout。推测解码是纯部署优化。
>
> 然而，WSE 的高速度**间接影响了整个系统设计**：因为生成速度快，Best-of-N 的实际延迟不再是障碍，这使得 K2-Think 可以放心采用 N=3 的采样策略。推测解码使得原本在学术环境中"计算太贵"的测试时缩放变得在生产环境中切实可行。

---

## 3. 评测结果

### 3.1 基准测试设置

K2-Think 在以下基准上进行评估，评测方法为每个基准结果取 **16 次独立 pass@1 评估的平均值**，最大生成长度 64,000 tokens，温度 1.0，top-p 0.95，停止 token `</answer>`：

**数学**：
- **AIME 2024/2025**（AMC/AIME 竞赛，每年 30 道整数答案题）
- **HMMT25**（Harvard-MIT 数学锦标赛 2025，代数+数论+组合+几何，30 题）
- **Omni-MATH-HARD**（奥林匹克级别最难子集，173 题，难度 9.0-10.0）

**代码**：
- **LiveCodeBench v5**（LCBv5，599 道编程挑战，Jul 2024 - Feb 2025）
- **SciCode**（65 道科学研究代码题，跨物理/数学/材料科学/生物/化学）

**科学**：
- **GPQA-Diamond**（198 道专家级多选题，生物/物理/化学）
- **Humanity's Last Exam（HLE）**（2158 道多选和简答题）

### 3.2 主要结果（表 1）

| 模型 | AIME24 | AIME25 | HMMT25 | Omni-HARD | Math 微平均 | LCBv5 | GPQA-D |
|------|--------|--------|--------|-----------|------------|-------|--------|
| **K2-Think** | **90.83** | **81.24** | **73.75** | **60.73** | **67.99** | 63.97 | 71.08 |
| GPT-OSS 20B | 76.88 | 74.58 | 69.38 | 41.51 | 52.50 | 73.22 | 65.45 |
| Qwen3-30B-A3B | 70.63 | 58.14 | 23.54 | 23.87 | 33.08 | 42.20 | 58.91 |
| Nemotron-32B | 87.09 | 82.71 | 67.29 | 58.88 | 65.78 | 57.79 | 74.98 |
| QwQ-32B | 79.38 | 69.17 | 51.46 | 46.93 | 53.69 | 65.22 | 66.24 |
| GPT-OSS 120B | 89.58 | 84.59 | 81.88 | 57.76 | 67.20 | 74.53 | 77.04 |
| Qwen3-235B-A22B | 86.68 | 75.43 | 61.88 | 56.91 | 62.99 | 56.64 | 65.55 |
| DeepSeek V3.1† | 91.87 | 82.49 | 83.54 | 53.22 | 64.43 | 66.59 | 79.46 |
| o3 High | 92.26 | 86.58 | 80.80 | 59.39 | 68.68 | 73.30 | 81.30 |
| Gemini2.5 Pro | 87.24 | 85.75 | 74.18 | 69.36 | 73.82 | 58.24 | 84.51 |
| GPT-5 High | 94.78 | 92.15 | 91.79 | 73.61 | 80.21 | 82.68 | 85.96 |

**关键结论**：
- K2-Think 32B 的 Math 微平均（67.99）超越 GPT-OSS 120B（67.20），接近 o3 High（68.68）
- 在最难的 Omni-MATH-HARD 上，K2-Think（60.73）超越所有同规模或更大的开源模型
- 代码能力（LCBv5 63.97）显著超过同规模对手 GPT-OSS 20B（73.22 是更大模型）和 Qwen3-30B-A3B（42.20）
- HLE 得分 9.95 偏低，显示广域知识深度仍有提升空间

> 🔍 **深入理解：为什么 32B 能超越 120B？**
>
> 这个问题的答案在 K2-Think 的测试时组件分析中：**SFT+RL Checkpoint（86.26 AIME24） vs 完整 K2-Think（90.83）**，差距来自 Plan + Best-of-3。GPT-OSS 120B 的评估是 pass@1（单次采样），而 K2-Think 是 Best-of-3 + Plan。
>
> 如果强制 K2-Think 也只用 SFT+RL Checkpoint 单次推理（86.26），它仍然超过 Qwen3-30B-A3B（70.63）和 QwQ-32B（79.38），但不超过 GPT-OSS 120B（89.58 AIME24）。测试时计算是关键的放大器。
>
> **这一发现的普遍意义**：在参数量固定的情况下，测试时计算（多次采样 + 验证/选择）是持续可扩展的性能提升手段，其 scaling 行为与训练时 scaling 具有可加性，两者结合是当前最前沿的路线。

---

## 4. 相关工作与定位

### 4.1 K2-Think 在 RLVR 生态中的位置

目前 RLVR 研究可以粗略分为两个方向：

**单域深度优化**：Open-Reasoner-Zero、Skywork-OR1、DeepScaler、SimpleRL 等专注于数学，DeepCoder 专注于代码生成。这类工作 RL 数据单一，泛化性有限。

**多域通用推理**：General-Reasoner（Ma et al., 2025）、Nemotron-CrossThinker（Akter et al., 2025）和 K2-Think 开始探索更广泛的 RL 训练域。K2-Think 的 Guru 数据集（6 域 92K）是目前公开的最大规模跨域可验证 RL 数据集之一。

**关键差异**：K2-Think 独特地将 RLVR 与**测试时计算改进**结合，探索两者的协同效应。此前工作几乎没有同时报告训练后技术和测试时计算对通用推理能力提升的联合贡献。

### 4.2 测试时缩放的相关工作

最接近 K2-Think Plan-Before-You-Think 的工作是 **PlanGEN**（Parmar et al., 2025），一个多模型框架，用约束模型、验证模型和选择模型引导 Best-of-N 推理算法。区别：PlanGEN 用 Best-of-N 验证**规划本身**，K2-Think 用 Best-of-N 验证**生成的响应**。

层次化推理的相关工作还有：
- Wang et al.（2024a）：规划模型提供高层策略，求解模型执行详细推理
- HyperTree Planning（Gui et al., 2025）：超树结构将规划查询分解为结构化子任务
- Wang et al.（2025a）：独立递归模块分别处理高层规划和底层推理

K2-Think 的创新是将 Plan-Before-You-Think（多 LLM 层次推理的一种形式）与 Best-of-N 验证器（Cobbe et al., 2021）结合，返回最优响应。

---

## 5. 核心技术洞察总结

### 5.1 多域对训练后阶段至关重要

基于 Guru 数据集的发现：**域选择对通用推理模型有细微但关键的影响**。数学、代码、科学等预训练中大量出现的域，从各种训练后数据中都能受益（因为 CoT 的精炼建立在模型已有的知识之上）。但**逻辑和仿真这类预训练曝光有限的域，只有在 RL 训练流程中明确包含它们才能提升**。这意味着：使用多样的跨域数据集对训练真正通用的推理模型至关重要。

### 5.2 测试时计算增益可叠加

Plan-Before-You-Think 和 Best-of-3 各自独立地改善了 K2-Think 模型性能，两者结合后的增益**大于任何单一组件**，具有超加性（super-additive）效果。令人惊讶的是，仅提取与输入相关的核心概念的高层规划，结合采样 3 条候选响应，就能实现显著提升。

### 5.3 "先规划后推理"降低 token 消耗

要求模型在推理前生成规划，实现了两个收益：（1）规划本身改善响应质量；（2）响应长度减少近 12%。**通过在推理前进行规划，K2-Think 提供了更简洁的答案**，同时质量更高。

> 译者关键洞察：完整配方 vs. 极简配方
>
> K2-Think 和 ORZ 是 2025 年上半年 RL 推理领域两种方向论的代表作：
>
> **ORZ 的极简主义**：vanilla PPO + binary reward + no KL，最少配置打败 R1-Zero。核心论点：数据质量和规模比算法复杂度更重要。
>
> **K2-Think 的系统主义**：六个技术支柱全部叠加，每一个都经过消融验证有用，总体效果超越参数量 3-4 倍的模型。核心论点：在固定参数量下，系统级工程（SFT + RLVR + 测试时计算 + 硬件）的叠加效应远超单一突破。
>
> **两者并不矛盾**：ORZ 的极简是在"训练后基础能力"这一维度的极值，K2-Think 是在"整体系统性能"这一维度的极值。对于 Qwen3-4B Shopify Horizon RL，建议的优先级是：
>
> 1. **首先用 ORZ 思路建立 RLVR 基线**：binary compile reward，GRPO，32K context，不要过度 shape reward
> 2. **SFT 阶段做到"刚好够用"**：能解析答案格式即可，避免压缩 RL 探索空间
> 3. **测试时引入 Plan-Before-You-Think**：低成本（纯 prompting），可能带来 2-4% 绝对提升
> 4. **如果线上部署**：考虑 Best-of-3 配合快速推理后端，参考 K2-Think 的 WSE 策略在资源允许的范围内复现
>
> **K2-Think 最值得移植的单一发现**：规划先行（Plan-Before-You-Think）不需要训练，纯推理时注入，且能同时提升质量和降低 token 消耗。在 Shopify 场景中，"生成 Liquid 模板前先规划组件结构"是一个零额外训练成本的优化。

---

## 资源链接

- **模型权重**：[huggingface.co/LLM360/K2-Think](https://huggingface.co/LLM360/K2-Think)
- **SFT 代码**：[github.com/MBZUAI-IFM/K2-Think-SFT](https://github.com/MBZUAI-IFM/K2-Think-SFT)
- **推理代码**：[github.com/MBZUAI-IFM/K2-Think-Inference](https://github.com/MBZUAI-IFM/K2-Think-Inference)
- **在线体验**：[k2think.ai](https://k2think.ai)
- **论文**：[arXiv:2509.07604](https://arxiv.org/abs/2509.07604)
