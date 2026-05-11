# LongCat-Flash-Thinking：技术报告导读

**arXiv**: 2509.18883 · **作者**: Meituan LongCat Team · **2025-11-07**

---

## 摘要

本文介绍 **LongCat-Flash-Thinking**，一个高效的 **560B 参数开源混合专家（MoE）推理模型**，平均激活参数约 27B。其先进能力来自精心设计的两阶段训练流程：首先以长链式思维（Long CoT）数据进行冷启动，继而进行大规模强化学习（RL）。

第一阶段，团队采用精心设计的冷启动策略，大幅提升模型的推理潜力，并赋予其在形式推理（formal reasoning）和 Agentic 推理领域的专项技能。核心创新在于**域并行训练方案（Domain-Parallel Training）**：在 STEM、Code、Agentic 三个独立域分别优化，随后将各领域专家模型融合为单一的近帕累托最优模型。整个过程由 **DORA（Dynamic ORchestration for Asynchronous rollout）** 系统驱动——一个大规模 RL 框架，在数万张加速芯片上实现了超过同步方法三倍的训练速度。

最终，LongCat-Flash-Thinking 在一系列复杂推理任务上达到开源 SOTA，并在 Agentic 推理效率方面表现卓越：在保持 AIME-25 精度不变的前提下，**平均 token 消耗降低 64.5%**（从 19,653 降至 6,965）。

> 🔍 **深入理解：摘要中的两个核心主张**
>
> **主张一：MoE + 域并行 = 帕累托最优**。560B 总参数、27B 激活听起来"大但不算太大"——毕竟 DeepSeek-V3.1 有 671B/37B，Qwen3-235B 有 235B/22B。但 LongCat 的独特之处在于它不是用一个模型同时学 STEM+Code+Agentic，而是先三路并发训练出三个专家，再融合。这回避了多域混合 RL 时的 **negative transfer 问题**（见第 3.4 节详析）。
>
> **主张二：64.5% token 减少**。这个数字的背景是 Agentic 模式下调用外部工具。当模型可以把计算密集型步骤（如符号计算、代码执行）卸载给工具时，无需在 CoT 中自己"手算"，思考链大幅缩短。这对需要 SLA 约束的生产 Agentic 系统（如你的 Shopify Horizon）有重要参考价值：**工具调用不只增加能力，还能降低推理成本**。

---

## 1. 引言

近年来，大型语言模型的研究前沿已从参数规模转向推理能力的深化。OpenAI o1/o3、DeepSeek-R1、Gemini 2.5 Pro、Qwen3、GLM-4.5 等模型展示了通过在推理时动态分配更多计算量（扩展 CoT）来突破传统上限的范式。这一进展在很大程度上由**大规模 RL** 驱动——不只是精调，而是让模型在探索中自主发现更优的推理策略。

本文工作建立在 **LongCat-Flash-Base**（美团自研基础模型）之上，通过精心设计的两阶段训练流程打造 LongCat-Flash-Thinking。训练总览如图 2 所示：

- **第一阶段（Long CoT 冷启动）**：中训（Mid-training）→ 面向推理的 SFT（Reasoning-oriented SFT）
- **第二阶段（大规模 RL）**：域并行训练（STEM RL + Code RL + Agentic RL）→ 模型融合（Model Fusion）→ General RL 微调

三大核心贡献：

1. **域并行 RL 训练与融合方法**：解耦 STEM、代码、Agentic 域的优化，消除域间负迁移，再通过参数融合得到近帕累托最优的统一模型。

2. **工业级 RL 基础设施（DORA）**：异步架构在万卡规模上实现超过三倍的吞吐提升。支持弹性共置和高效 KV-cache 复用，RL 计算占总预训练计算量的约 **20%**。

3. **广泛高效的高级推理**：在 Agentic 场景中引入"双路径推理"（Dual-Path Reasoning）选出真正需要工具的 query；针对形式化证明，开发了基于 Lean4 服务器的迭代专家合成流程。

> 🔍 **深入理解：20% 预训练计算的 RL 投入**
>
> 这个数字值得单独分析。假设 LongCat-Flash-Base 用了 X FLOPs 预训练，那么 RL 阶段消耗了约 0.2X。对比 DeepSeek-R1 报告中 RL 阶段相对于 SFT 阶段的计算量，美团愿意把 1/5 的预训练等量计算砸在 RL 上，说明他们观察到了显著的 RL scaling 收益，这与 OpenAI o3 的做法（大规模计算密集型 RL）一致。对于资源有限的 Agentic RL 实践者（如你用 Qwen3-4B + GiGPO 的设置），这意味着：**RL 的边际收益在小模型 + 受限计算下依然是正的，但要注意回报递减的拐点**。

---

## 2. Long CoT 冷启动训练

LongCat-Flash-Thinking 在 LongCat-Flash-Base 上进行冷启动和大规模 RL，得益于其 **零计算专家（Zero-Computation Experts）** 和 **快捷连接 MoE 架构（Shortcut-Connected MoE）**，相比同等性能模型具有显著效率优势。

冷启动阶段的目标：在不损害泛化通用知识的前提下，激活基础模型的潜在推理能力，为后续 RL 打下基础。

### 2.1 中训：推理能力增强

**问题诊断**：预训练语料的两大缺陷：
1. 通用文本比例过高，推理密集域（STEM、代码）数据比例不足
2. 显式的长 CoT 模式在专业领域内也极为稀缺

这"双重数据缺口"严重抑制了模型的内在推理潜力，也成为后续微调阶段的瓶颈。

**解决方案**：将标准中训阶段改造为精心设计的课程式学习，目标是"冷启动"模型的潜在推理能力，同时不损害其通用泛化知识。

**训练配方**：课程数据集围绕 STEM 和代码领域构建，覆盖数学、物理、化学及算法竞赛题目。数据筛选流程采用启发式规则和 LLM-as-a-Judge 的混合方案，精准调节推理密集数据与原始中训数据的混合比例。

**评估**：在自研小型 MoE 模型（与 LongCat-Flash-Base 同架构）上做初步验证。用 $\text{pass}@k$ 指标衡量推理能力：

$$\text{pass}@k := \mathbb{E}_{x \sim \mathcal{D}} \left[ 1 - \frac{\binom{N-C_i}{k}}{\binom{N}{k}} \right]$$

> 📐 **公式解释：pass@k**
>
> **符号含义**：
> - $N$ — 对同一问题 $x$ 独立采样的响应总数
> - $C_i$（$C_i \leq N$）— $N$ 条响应中答对的数量
> - $k$ — 实际使用的采样次数（用 $k$ 条中取最好的）
> - $\binom{N-C_i}{k} / \binom{N}{k}$ — "从 $N$ 条中随机取 $k$ 条全错"的概率
>
> **直觉**：$1 - P(\text{全部} k \text{条均错})$ = "至少有一条对"的概率。这是一个**无偏估计量**——用 $N$ 条大样本来估计用 $k$ 条时的 pass 率，避免了直接用 $k$ 条时的高方差。
>
> **为什么用 pass@k 而不是 accuracy？** 推理模型的能力在于"给多次机会时能否找到正确路径"。pass@1 衡量"单次对话"质量，pass@128 衡量"理论推理上限"。更高的 pass@128 而 pass@1 不变，意味着模型知道答案但不一定能每次都走到正确路径——这正是 RL 要解决的问题：让模型的"推理路径选择"更可靠。
>
> **实验结果**：中训增强后，AIME-24 的 pass@1 提升 27.7%，BeyondAIME 提升 9.3%，LiveCodeBench 提升 6.5%。更重要的是，pass@64 和 pass@128 的提升更大，说明**中训有效拓宽了推理边界（reasoning boundary）**，而不仅仅是让常见解法更稳定。

### 2.2 面向推理的 SFT

中训之后，引入 Reasoning-oriented SFT 阶段，对齐模型的指令跟随行为，同时强化专项推理能力，为大规模 RL 建立强基础。

#### 2.2.1 通用推理

数据来源涵盖 STEM、代码、逻辑、通用 QA 四个域。构建流程：

**Prompt 筛选**（三阶段）：
1. **初始筛选**：LLM-as-a-Judge 过滤低质量或无法作答的 query（如不完整陈述）
2. **Ground-Truth 验证**：多样化响应生成 + 模型投票机制，识别并剔除标准答案不一致的 prompt
3. **难度筛选**：用专家模型估算 pass rate，剔除过于简单（pass rate 过高）的题目；按难度分布采样最终 prompt 集合

**Response 生成**：拒绝采样（Rejection Sampling）策略，以 LongCat-Flash-Chat 为主要生成器，结合规则和模型判分选出最优 response。

#### 2.2.2 形式化推理（Formal Reasoning）

团队开发了一套完整的**自动定理证明（ATP）**数据合成流程，针对 Lean4 形式语言。

**陈述形式化（Statement Formalization）**：收集竞赛级数学题，训练一个 8B 参数的自动形式化模型（Autoformalizer），将自然语言题目转化为 Lean4 形式陈述。双重过滤：
- **语法过滤**：通过 Lean4 服务器语法检查
- **语义过滤**：用模型检查形式陈述是否与原题语义一致

**迭代证明合成（Iterative Proof Synthesis）**：
- **冷启动证明训练**：用已有定理证明工具筛出可解题目，构建（陈述, 证明）对。用模型合成"思考过程"，形成（陈述, 思考过程, 证明）三元组，做初始 SFT。
- **专家迭代**：当前 prover 尝试证明所有未解题目 → 新成功证明加入数据集 → 合成思考过程 → 从头重新训练。循环固定轮数。

> 🔍 **深入理解：形式化推理的工程意义**
>
> 形式证明的验证器（Verifier）是完全确定性的：Lean4 要么接受证明，要么拒绝，没有歧义。这与 Agentic RL 中的 binary reward 设计（编译通过/不通过）有本质相似性——**可验证性是稳定 RL 训练的基础**。
>
> 对于你的 Shopify Horizon 设置（binary reward = 任务成功/失败），这里的重要 insight 是：**可验证奖励的质量直接决定 RL 上限**。LongCat 在 STEM 域用 GenRM（带推理的生成式 reward model）替代规则 reward，正是因为 STEM 答案表达多样（$a^2-b^2$ vs $(a+b)(a-b)$），纯规则无法覆盖。但在 Agentic 和代码域，能用确定性验证就一定用确定性验证，避免 reward hacking。

#### 2.2.3 Agentic 推理

**核心问题**：现有数据集中充斥着"模型不借助工具也能答对"的题目，这类数据对训练真实 Agentic 能力几乎无用。

**解决方案：双路径推理（Dual-Path Reasoning）选题**

对每个候选 query $x$，用两套设置各生成 $N$ 条轨迹：
- $\mathcal{Y}_{w/.\text{tool}} = \{y_i | y_i = \pi_{\theta}(\mathcal{I}_{w/.\text{tool}}(x))\}_{i=1}^N$（有工具）
- $\mathcal{Y}_{w/o.\text{tool}} = \{y_i | y_i = \pi_{\theta}(\mathcal{I}_{w/o.\text{tool}}(x))\}_{i=1}^N$（无工具）

用 LLM-as-a-Judge 分别计算通过率 $s_{w/.\text{tool}}(x)$ 和 $s_{w/o.\text{tool}}(x)$，定义"工具必要性值"：

$$v_x = s_{w/.\text{tool}}(x) - s_{w/o.\text{tool}}(x)$$

> 📐 **公式解释：工具必要性值 $v_x$**
>
> **直觉**：$v_x > 0$ 说明有工具时通过率更高，即工具对这道题有帮助；$v_x$ 越大说明工具越不可缺少。设置三个阈值 $\tau_1, \tau_2, \tau_3$，筛选条件为：
>
> $$\{x | v_x > \tau_1 \wedge s_{w/.\text{tool}}(x) > \tau_2 \wedge s_{w/o.\text{tool}}(x) < \tau_3, x \in \mathcal{D}\}$$
>
> 即：(1) 工具的增益足够大；(2) 有工具时确实能做对；(3) 没工具时大概率做错。三个条件共同保证选出的都是"工具不可或缺"的题目，而不是"工具有帮没帮都能做"的题目。
>
> **对 Shopify Horizon 的迁移价值**：在单域 Agentic RL 设置中，这个框架的思想可以用于**数据课程设计**：先筛出只有在充分探索时才能完成的 "hard agentic" 任务，作为 RL 数据集的主体。纯粹靠随机 rollout 总能成功的任务（类比 $v_x \approx 0$）对 RL 信号贡献极少，应该降权或过滤。

**自动轨迹合成**：筛选出高价值 query 后，构建多样化工具环境（MCP 服务器、单轮/多轮 tool API），生成多条候选轨迹，经模型评审（正确性、逻辑一致性、工具调用完整性）筛选，按复杂度（单次/多轮、依赖结构、推理深度）分层，支持课程学习。

#### 2.2.4 训练配方

SFT 在中训增强后的模型上进行，使用 AdamW 优化器（lr=3e-5），训练 2 个 epoch，上下文长度 **48K tokens**。

---

## 3. 大规模强化学习

RL 是 LongCat-Flash-Thinking 推理能力提升的关键阶段，在效率和泛化方面均优于 SFT。但工业级 RL 面临三大挑战：训练不稳定、超参数敏感、系统开销巨大。LongCat 的解决方案是三层并举：

- **系统层（DORA）**：异步训练 + 弹性加速器利用
- **算法层**：多项改进稳定训练、增强适应性
- **奖励层**：同时支持可验证和不可验证任务的奖励系统

### 3.1 RL 基础设施

#### 3.1.1 DORA：动态异步 rollout 编排

RL 调度效率受两大瓶颈制约：

1. **RL 调度问题**：解耦架构（生成器和训练器分离在不同设备）导致设备闲置，因不同阶段存在依赖；而共置架构（所有角色共享同一设备）虽消除闲置，但对异构工作负载（generation 是 memory-bound，training 是 compute-bound）性能次优。

2. **偏斜生成问题（Skewed Generation Problem）**：同步训练中整个 batch 被最长输出阻塞。在推理/Agentic 场景（长 CoT）中尤为严重。已有的异步方案（如 partial rollout）把长响应分段处理，但需要对被中断样本重新 prefill，引入大量额外计算，且不同片段可能用不同策略版本，理论上损害收敛。

**DORA 的核心设计理念**：**通过流式 rollout（Streaming Rollout）同时维护多个旧版本 Actor 来优化长尾生成，同时保持采样一致性。**

DORA 将加速器集群划分为两类设备组：

- **Standalone Generator Group（独立生成器组）**：专用于生成角色，确保最优化的 rollout 吞吐。Generator 是 Actor 模型的推理专用副本。
- **Elastic Role Group（弹性角色组）**：设备可动态切换角色，同时承担生成器和各种训练相关角色（Reference & Actor、Reward & Critic）。

**三阶段工作流**：

**生成阶段（Generation Phase）**：Standalone 和 Elastic 组共同激活推理引擎，开启 rollout。推理实例维护最多 `staleness` 个策略版本权重。**负载均衡控制器（Load Balancing Controller）** 在不同策略版本间重新分配资源，并在推理引擎内复用 KV-cache（如图 6 所示）。已完成的样本立即流式传入下一阶段，不阻塞后续处理。

**经验制造阶段（Experience-Maker Phase）**：当生成样本满足训练条件时，Elastic Group 缩减 Generator 角色，激活其他 RL 角色。Reference & Actor 和 Reward & Critic 并行执行推理。同时，Standalone Generator 临时切换到训练引擎，重新计算 log probabilities（最小化推理和训练引擎间的系统级不匹配），完成后重新激活推理引擎，继续用旧策略版本生成。

**模型训练阶段（Model Training Phase）**：Actor 和 Critic 模型在收集到的经验上训练。Standalone Group 继续生成不阻塞训练。训练完成后，最新策略权重通过**层级点对点通信（Layer-wise Point-to-Point Communication）** 高效同步回 Generator 角色。

> 🔍 **深入理解：DORA 的三大关键优势**
>
> **优势一：流式架构消除长尾阻塞**。传统同步训练中 batch 内最长的那条 rollout 决定整个 step 的等待时间，这在推理任务（CoT 可达 32K tokens）中极为昂贵。DORA 让先完成的样本立即进入下一阶段，无需等待。
>
> **优势二：多版本设计保证 per-response 策略一致性**。旧方案（如 partial rollout）让同一条响应的不同片段由不同策略版本生成，引入隐式分布偏移。DORA 保证每条响应从头到尾由同一个策略版本生成，消除这一不一致性，KV-cache 也可以安全地在同版本的后续片段间复用，大幅降低 prefill 开销。
>
> **优势三：弹性共置近零设备闲置**。Elastic Group 设备在生成和训练角色间动态切换，通过进程内上下文切换和卸载实现，同时保留解耦架构"灵活分配加速器数量"的优势。
>
> **对你的实验的直接启示（Shopify Horizon, Qwen3-4B + GiGPO）**：
>
> 你的实验规模（单域，小模型）不需要实现完整 DORA，但以下原则可以迁移：
> 1. **异步 rollout**：不要等最长的 rollout 完成再训练。mlx-lm 的流式生成接口支持边生成边收集，可以用 timeout 截断 + 重新采样代替等待。
> 2. **KV-cache 复用**：对同一问题的多条 rollout（GiGPO 需要 group rollout），第一条的 prompt prefix KV-cache 可以跨条复用，降低重复 prefill 开销。
> 3. **Staleness 容忍**：在单卡/少卡设置中，允许最多 1-2 步的策略版本偏差（即 staleness=2），可以让生成和训练时间线有更多重叠，提升 wall-clock 效率。

#### 3.1.2 大规模训练优化

**Massive Streaming RPC**：控制平面基于 PyTorch RPC，增强了 TCPStore 实现（加入 group-key 原语和数据压缩），将通信复杂度从 $O(N^2)$ 降至 $O(N)$。引入双向流式 RPC（不同于 PyTorch 单向 RPC），为推理引擎的异步训练提供高性能流式 rollout。

**高效 MoE 并行**：针对生成阶段采用高度专家并行，将计算负载分散到加速器上，同时增加可用内存（长 CoT 场景的大 KV-cache 需要）。通过**图级别编译**降低 kernel dispatch 频率（参考 PyTorch 2.0 编译框架），有效减少跨分布式加速器的同步开销，实现通信与计算的重叠。该策略带来 **1.5x rollout 加速**（相比标准 eager execution）。

> 🔍 **深入理解：通信复杂度从 $O(N^2)$ 到 $O(N)$**
>
> 原始 TCPStore 中，当 $N$ 个进程需要互相感知 key-value 状态时（如策略版本号、样本完成状态），每次更新需要广播给所有其他进程，总通信量是 $O(N^2)$。LongCat 引入"group-key 原语"后，多个进程的状态更新可以聚合为一次 group-level 广播，复杂度降至 $O(N)$。在万卡规模下，$N$ 可能是 10,000，$O(N^2)$ 对比 $O(N)$ 意味着 10,000 倍的通信量差异——这直接影响调度延迟和整体吞吐。

### 3.2 RL 算法

#### 3.2.1 训练目标

**符号定义**：$\pi_\theta$ 为参数化语言模型，对 query $x$ 生成响应 $y$ 的 likelihood 为：

$$\pi_\theta(y|x) = \prod_{t=1}^{|y|} \pi_\theta(y_t | x, y_{<t})$$

基础 GRPO 目标：

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \min\left( r_{i,t}(\theta) \hat{A}_{i,t}, \text{clip}_\varepsilon(r_{i,t}(\theta)) \hat{A}_{i,t} \right) - \beta \mathbb{D}_{\text{KL}}[\pi_\theta || \pi_{\text{ref}}] \right]$$

> 📐 **公式解释：GRPO 基础目标**
>
> **符号含义**：
> - $G$ — 同一 query 采样的 response 数量（group size）
> - $r_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t}|x,y_{<t})}{\pi_\mu(y_{i,t}|x,y_{<t})}$ — 重要性权重（当前策略 vs 行为策略的概率比）
> - $\text{clip}_\varepsilon$ — 将重要性权重限制在 $[1-\varepsilon, 1+\varepsilon]$ 区间
> - $\hat{A}_{i,t}$ — 第 $i$ 条 response 第 $t$ 个 token 的优势估计
> - $\beta \mathbb{D}_{\text{KL}}[\pi_\theta || \pi_{\text{ref}}]$ — KL 散度正则项，防止策略偏离 SFT 参考模型过远
>
> **异步训练中的两大分布漂移来源**：
>
> 1. **引擎数值差异（Engine Numerical Gap）**：vLLM 等推理引擎为了速度使用了 kernel fusion 等优化，输出的 logit 值与训练引擎（如 Megatron）不完全一致。把推理引擎的采样概率 $\pi_\mu$ 直接用于重要性权重计算会引入系统性数值误差，在长时间训练中累积失稳。
>
> 2. **策略陈旧性（Policy Staleness）**：异步训练中，生成样本时用的策略 $\pi_\mu$ 可能是多步之前的旧版本，而当前被优化的策略是 $\pi_\theta$。在 MoE 模型中，不同策略版本的专家路由可能差异更大，导致陈旧样本的重要性权重 $r_{i,t}$ 方差极大，引发训练不稳定乃至崩溃。

针对上述问题，LongCat 对 GRPO 做出四项修改，得到最终目标：

$$\mathcal{J}(\theta) = \mathbb{E} \left[ \frac{1}{G \cdot T_{\max}} \sum_{i=1}^{G} \sum_{t=1}^{|y_i|} \min\left( r_{i,t}(\mu), C \right) \cdot \max\left( \min\left( r_{i,t}(\theta) \hat{A}_{i,t}, \text{clip}(r_{i,t}(\theta), 1-\varepsilon_{\text{neg}_{\text{low}}}, 1+\varepsilon_{\text{pos}_{\text{high}}}) \hat{A}_{i,t} \right), \varepsilon_{\text{neg}_{\text{low}}} \hat{A}_{i,t} \right) \right]$$

> 📐 **公式解释：改进后的 GRPO 目标（四项修改逐一解析）**
>
> **修改一：去除 KL 散度正则项**
>
> 原始 GRPO 中 $k_3$ 估计量（用于 KL 梯度计算）存在有偏梯度问题：虽然 $k_3$ 估计本身是 KL 散度的无偏估计，但其梯度是有偏的（Zang, 2025）。异步训练中策略更新幅度较大，有偏 KL 梯度反而干扰优化方向。删除 KL 项可以避免这一问题，同时因数据集规模和策略更新节奏的配合，策略不会出现"跑飞"现象。
>
> **修改二：token 级 loss（分母用全局最大生成长度 $T_{\max}$）**
>
> 原始 GRPO 用 $\frac{1}{|y_i|}$ 归一化，即 sample-level loss。这会造成**长度偏差**：较短的 response（分母小）每个 token 的 loss 贡献更大，模型被隐性激励生成更短的输出。改为全局常数 $T_{\max}$ 作为分母（token-level loss），消除这一长度偏差，有助于维持 RL 训练的鲁棒性，也与 Liu 等人 (2025) 的做法一致。
>
> **修改三：三元 clipping 方案**
>
> 标准 PPO 的对称 clipping $[1-\varepsilon, 1+\varepsilon]$ 在 MoE 稀疏模型中尤为脆弱：不同策略版本的 expert routing 可能变化显著，导致某些 token 的重要性权重 $r_{i,t}$ 极大，引发 loss 尖峰。LongCat 引入**非对称三元 clipping**：
> - 负优势（$\hat{A}_{i,t} < 0$）用 $[\varepsilon_{\text{neg}_{\text{low}}}, 1+\varepsilon_{\text{neg}_{\text{high}}}]$ 限制（防止惩罚过于激烈）
> - 正优势（$\hat{A}_{i,t} > 0$）用 $[1-\varepsilon_{\text{pos}_{\text{low}}}, 1+\varepsilon_{\text{pos}_{\text{high}}}]$ 限制（允许更积极的探索）
> 这一设计防止模型崩溃，同时为正向探索保留足够的熵。
>
> **修改四：截断重要性采样（Truncated Importance Sampling）**
>
> 引入 $\min(r_{i,t}(\mu), C)$ 项，其中 $r_{i,t}(\mu) = \frac{\pi_\mu^{\text{train}}}{\pi_\mu^{\text{infer}}}$ 是训练引擎和推理引擎之间的重要性比率，$C$ 是截断常数。这直接缓解了引擎数值差异问题：当推理引擎输出的概率与训练引擎不一致时，通过截断防止权重无界增长，从而缓解分布不匹配导致的训练失稳。

#### 3.2.2 高效训练策略

**带替换的在线过滤（With-replacement Online Filtering）**

过滤准确率为 1（全对）或 0（全错）的 prompt，只保留难度适中（模型有时对有时错）的 prompt，确保有效梯度信号。对于被过滤的 prompt，在同步训练中重新采样，在异步训练中若 staleness 未超阈值则复用，否则重新生成。

**Staleness 控制（Staleness Control）**

流式 pipeline 中用最大 staleness 作为中断策略，控制样本新鲜度。引入**数据复用策略**：在线过滤中过采样的数据存入 replay buffer，后续训练轮次中按预定 reuse-ratio 重新采样，减少重新生成的计算开销。这些陈旧样本被缓存在 buffer 中，与新样本按比例混合，整批数据在 buffer 内 shuffle，稳定 staleness 的跨 batch 分布。

**不完整信号掩码（Incomplete-Signal Masking）**

对沙箱执行错误等评分问题的样本施加 mask，保证奖励信号可靠性（低偏差、低方差梯度）。同时对达到生成长度上限但未被识别为重复的样本也施加 mask，防止截断输出影响 loss 稳定性。

### 3.3 奖励系统

**不可验证任务**：使用判别式 Reward Model（RM），在 LongCat-Flash SFT checkpoint 基础上，用人机联合标注的偏好数据集训练。对于长 CoT 响应，仅将答案部分（不含推理过程）输入 RM 评分。

**可验证任务（STEM 域）**：使用**生成式 Reward Model（GenRM）with reasoning process**（Zhou 等人，2025）。GenRM 能处理等价但形式不同的答案表达（如 $a^2-b^2$ vs $(a+b)(a-b)$），且 reasoning process 使 GenRM 能持续自我改进。

三种 reward model 的对比（人工标注测试集）：

| 方法 | 准确率 |
|------|--------|
| 规则 Reward Model | 80.9% |
| Non-Reasoning GenRM | 94.0% |
| Reasoning GenRM（LongCat 方案） | **98.8%** |

**代码任务**：分布式代码沙箱集群，支持 20+ 编程语言的百万级并发执行，异步接口消除常量轮询，once-compilation for multi-run 减少重复编译开销。

### 3.4 训练配方

#### 3.4.1 面向推理的 RL：域并行方案

**核心问题诊断**：在大规模 RL 中，团队发现**混合域训练（domain-mixed training）在异步训练中频繁产生负迁移（negative transfer）**。根本原因是不同域的响应长度分布差异悬殊（图 7 显示：STEM 响应集中在 0-8K tokens，Agentic 工具调用响应可延伸至 32K-48K tokens），导致 batch 间分布剧烈偏移，异步设置下尤为明显。

顺序训练（一次只优化一个域）虽能部分缓解此问题，但天然低效：后续域的训练会遗忘早期域的知识。

**解决方案：域并行训练（Domain-Parallel Training）框架**

```
SFT 模型
    ├── STEM RL 专家 ←──── 固定 64K 上下文，课程难度递增，动态调整 ε_pos_high
    ├── Code RL 专家 ←──── 多阶段上下文扩展：48K → 56K → 64K，90th 百分位触发扩窗
    └── Agentic RL 专家 ←─ 固定 48K 上下文，结构化对话模板（<longcat_think>/<longcat_tool_call>），工具调用格式奖励
         ↓（三路并行独立训练）
    融合模型（Model Fusion）
         ↓
    General RL 微调
         ↓
    LongCat-Flash-Thinking
```

**STEM RL 特殊设计**：
- 固定 64K 上下文长度
- **课程学习**：逐步降低 pass-rate 阈值（纳入越来越难的题目）
- 动态调整 $\varepsilon_{\text{pos}_{\text{high}}}$（PPO clipping 上界），维持训练稳定性

**Code RL 特殊设计**：
- **多阶段上下文扩展**：从 48K 起步，当生成长度第 90 百分位接近当前上限时扩展到 56K，最终达到 64K
- 这一动态扩窗策略保证上下文窗口"刚好够用"，避免过多 padding 浪费计算

**Agentic RL 特殊设计**：
- 固定 48K 上下文长度
- 结构化对话模板（`<longcat_think>` 和 `<longcat_tool_call>` 标签）规范推理和工具调用格式
- **工具调用格式奖励**：激励语法正确的工具使用，确保多轮轨迹的稳定性和可解释性

> 🔍 **深入理解：域并行训练哲学 vs. 单域 Agentic RL**
>
> **为什么多域需要域并行？**
>
> 图 7 的响应长度分布图是理解这一设计的关键：General（通用）响应集中在 0-8K，STEM 响应分布在 0-16K 之间，而 Agentic 工具调用响应长尾延伸到 32K-48K。在混合 batch 中，这种长度多样性导致严重的 skewed generation 问题——一条 Agentic rollout 的时间相当于数十条 STEM rollout。GRPO 的 group-level advantage 估计在混合 batch 下也会失准：不同域的"难度基线"无法互相比较。
>
> **你的单域场景（Shopify Horizon Agentic RL）不需要域并行**，但可以借鉴其中两个设计原则：
>
> 1. **动态上下文扩展**：你的 agentic rollout 随着策略进步可能变长（模型学会更多工具调用步骤）。固定上下文可能在训练后期成为瓶颈。Code RL 的 90th percentile 触发扩窗策略可以直接移植。
>
> 2. **课程学习（Difficulty Scheduling）**：从 pass-rate 适中的任务开始，逐步纳入更难的任务（类比 STEM RL 的课程难度递增）。在 Shopify Horizon 的设置中，"任务难度"可以用历史 rollout 成功率估计，过滤掉全对（pass_rate=1）和全错（pass_rate=0）的任务，专注于模型当前能力边界附近的任务。

#### 3.4.2 模型融合（Model Fusion）

三路域专家训练完成后，通过参数合并得到统一模型。核心挑战是**减少专家间参数干扰**。

参数向量定义：$\tau_i = \theta_{RL}^i - \theta_{SFT}$（每个专家相对 SFT 基线的"任务向量"）

**三步融合策略**（受近期研究启发）：

1. **归一化（Normalization）**：对各任务向量 $\tau_i$ 的量级进行归一化，平衡不同域的贡献
2. **Dropout**：类似 DARE，随机剪枝冗余的 delta 参数（$\theta_{RL} - \theta_{SFT}$ 中绝对值小的部分）
3. **擦除（Erase）**：受 SCE 启发，擦除方向少数派的参数元素（即三个专家中只有一个有大更新而另外两个更新方向相反的参数）

融合后的模型（Fused Model）在各域专项 benchmark 上的表现：

| Benchmark | STEM RL | Code RL | Agentic RL | Fused Model |
|-----------|---------|---------|------------|-------------|
| AIME-24 | 93.6 | — | — | 94.3 |
| AIME-25 | 90.8 | — | — | 90.8 |
| HMMT-25 | 84.8 | — | — | 85.4 |
| BeyondAIME | 70.8 | — | — | 71.2 |
| LiveCodeBench | — | 78.0 | — | 80.1 |
| $\tau^2$-Bench | — | — | 70.3 | 70.6 |

融合模型在 AIME-24（94.3 vs 93.6）和 LiveCodeBench（80.1 vs 78.0）上**超过各域专家**，验证了"近帕累托最优"的说法——多域知识的交叉促进了推理能力的进一步提升。

#### 3.4.3 General RL 最终对齐

最后一个 RL 阶段用于在广泛场景（创意写作、指令跟随等）中增强能力，并防止核心能力在融合后退化。从开源和合成 query 汇编多样化数据集，聚类去重，过滤出高质量挑战性数据，做最终一轮 PPO 训练。

---

## 4. 评估

### 4.1 基准与配置

评估维度覆盖：通用 QA（MMLU-Pro, MMLU-Redux）、对齐（IFEval, Arena-Hard）、数学推理（MATH-500, HMMT-25, AIME-24/25, BeyondAIME）、通用推理（GPQA-Diamond, ZebraLogic, Sudoku-Bench, ARC-AGI）、代码（LiveCodeBench, OJBench）、Agentic 工具使用（SWE-Bench, BFCL V3, $\tau^2$-Bench, VitaBench）、形式定理证明（MiniF2F-Test）、安全性。

推理参数：temperature=1.0, top-k=-1, top-p=0.95。

### 4.2 主要评估结果

与开源和闭源顶级模型的全面对比（表 2）：

**数学推理**（亮点）：
- MATH-500: **99.2**（全榜第一）
- AIME-24 Mean@32: **93.3**（仅次于 GPT-5-Thinking 的 93.9，但 GPT-5 参数量更大）
- AIME-25 Mean@32: **90.6**（超过 Qwen3-235B-A22B 的 92.5 仅次）

**代码**（亮点）：
- LiveCodeBench 24.08-25.05 Mean@4: **79.4**（开源最优，超过 GPT-5-Thinking 80.6 的差距仅 1.2 分）

**Agentic 工具使用**（亮点）：
- $\tau^2$-Bench-Airline: **67.5**（开源 SOTA）
- $\tau^2$-Bench-Telecom: **83.1**（全榜第一）

**形式定理证明**（最大领先）：
- MiniF2F-Test Pass@1: **67.6**（DeepSeek-V3.1 仅 49.6，领先 18 个百分点）
- MiniF2F-Test Pass@32: **81.6**（第二名 DeepSeek-V3.1 为 79.5）

**安全性**：Harmful: 93.7, Criminal: 97.1, Misinformation: 93.0（全部类别均超过所有对比模型）

**Agentic 效率（图 9）**：在 AIME-25 上，LongCat-Flash-Thinking w/ Tool 以约 **6,965 tokens** 平均消耗达到 90% 精度，而 LongCat-Flash-Thinking（无工具）需要约 **19,653 tokens** 达到相近精度（90.6%）。启用工具后 token 消耗降低 64.5%，精度损失极小。

---

## 5. 结论

LongCat-Flash-Thinking 以 560B 参数（27B 激活）在多项推理任务上达到开源 SOTA，核心创新：

1. **精心设计的 Long CoT 冷启动**：中训增强推理潜力 + 专项 SFT（通用/形式/Agentic），为 RL 建立强基础
2. **域并行 RL + 模型融合**：解耦三域优化，通过参数融合得到近帕累托最优的统一模型，避免多域混合 RL 的负迁移
3. **DORA 异步 RL 框架**：流式 rollout + 多版本策略维护 + 弹性共置，在万卡规模上实现 3x+ 同步方法的训练速度

---

## 译者关键洞察

> **面向 Shopify Horizon Agentic RL（Qwen3-4B + GiGPO + Binary Reward）的工程启示**

**关于域并行训练哲学**：你的实验是单域 Agentic RL，不存在 LongCat 所描述的跨域负迁移问题。但其域并行哲学中有一个对单域同样适用的核心洞见：**不同类型的 Agentic 任务（单步工具调用 vs 多轮规划 vs 混合检索）可能本质上是"子域"**。如果你的 Shopify 任务包含多种交互复杂度，可以考虑先在"简单任务子集"训练至稳定，再扩展到复杂任务（类比 Code RL 的渐进式上下文扩展），而不是从一开始混合所有任务难度。

**关于 DORA 异步框架（wall-clock 优化的直接参考）**：LongCat 的三大 DORA 洞见对你的 MLX 设置有具体操作意义：

1. **流式完成 vs 批次等待**：DORA 最重要的设计是"先完成的样本不等待最慢的"。在你的 mlx-agent-rl rollout 中，不同任务实例的完成时间差异可能很大（Shopify API 调用有网络延迟方差）。可以设置每批次的最大等待时间（soft timeout），超时的 rollout 用 incomplete reward 处理（参考 LongCat 的 Incomplete-Signal Masking），而不是阻塞整批。

2. **KV-cache 复用机会**：GiGPO 需要对同一个 prompt 生成多条 rollout（group rollout）。在 MLX 上，第一条 rollout 的 prompt prefix KV-cache 可以缓存并在后续几条中复用，尤其是当 system prompt 和 task description 较长时，这能显著降低重复 prefill 成本。

3. **Staleness 容忍与 replay buffer**：LongCat 允许最多 `staleness` 步的旧策略样本进入训练，并用 replay buffer 缓存"被过滤但有价值的样本"。对于你的 Qwen3-4B + GiGPO 设置，建议：staleness=1 作为起点（每一步训练用的全是当前策略的样本），如果 wall-clock 成为瓶颈再放松到 staleness=2，同时观察 reward 曲线是否出现异常震荡。

**关于三元 clipping**：标准 GRPO/GiGPO 使用对称 clipping。LongCat 的非对称三元 clipping 的核心动机是：负优势（惩罚）和正优势（奖励）的最优 clipping 范围不对称——过激的惩罚比过激的奖励更容易导致模型崩溃。如果你观察到训练中出现 policy loss 尖峰或 reward 突然下降，可以尝试引入非对称 clipping：放宽正方向（$\varepsilon_{\text{pos}} > \varepsilon_{\text{neg}}$），更严格限制负方向的更新幅度。

**关于 GenRM vs Binary Rule**：你当前的 binary reward（任务成功/失败）是 LongCat Agentic RL 中"确定性验证器"的最简单实现，这是正确的选择。LongCat 仅在 STEM 域（需要处理等价表达多样性）才引入 GenRM，代码和 Agentic 域仍用确定性验证。你的 Shopify 任务成功/失败通常有明确定义，应坚持 binary rule reward，避免引入 reward model 的额外噪声和训练开销。

**关于模型融合的未来可能性**：如果未来你的 Agentic RL 场景扩展到多个不同 Shopify 任务类型（如商品管理、订单处理、客服对话），LongCat 的"先分域训练专家，再三步融合"路线图值得参考。模型融合（归一化 + DARE dropout + SCE 擦除）的计算成本远低于从头多域联合训练，且可以保留每个域的专项能力。

---

*本文基于 arXiv:2509.18883v2（2025-11-07），美团 LongCat 团队，longcat-team@meituan.com*
