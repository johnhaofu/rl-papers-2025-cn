# Nemotron 3 Nano：开放、高效的混合专家 Mamba-Transformer 智能体推理模型

**arXiv**: 2512.20848 · **作者**: NVIDIA · **2025-12-23**

---

## 摘要

我们提出 **Nemotron 3 Nano 30B-A3B**，一个混合专家（MoE）Mamba-Transformer 语言模型，专为智能体推理场景设计。Nemotron 3 Nano 在 **25 万亿 token** 上预训练（相比 Nemotron 2 新增超过 3 万亿独特 token），随后经过监督微调（SFT）和覆盖多种环境的大规模 RL 训练。

关键成就：
- 精度优于上一代 Nemotron 2 Nano，而**每次前向传播激活参数不足一半**（3.2B 激活，含 embedding 为 3.6B）
- 推理吞吐量比同规模开源模型（GPT-OSS-20B、Qwen3-30B-A3B-Thinking-2507）高 **2.2–3.3×**
- 支持最长 **1M token** 上下文
- 增强的智能体推理、工具调用和对话能力

我们在 HuggingFace 上同时发布预训练 base 权重和 post-trained 权重。

> 🔍 **深入理解：为什么这篇论文值得精读**
>
> Nemotron 3 Nano 做了一件同时挑战多个"不可能三角"的事：**30B 总参数 + MoE 稀疏激活 + Mamba 状态空间 + 1M 长上下文 + 完整 RL pipeline**，全部打包在一个开源模型里。
>
> 对于正在做 Qwen3-4B Horizon agentic RL 的工程师，这篇论文最值得关注的不是绝对性能数字，而是其**多环境并行 RLVR（Reinforcement Learning from Verifiable Rewards）设计**——这正是"agentic"区别于纯数学推理的核心：如何在编程、工具调用、长上下文、指令遵从等完全异构的环境里同时做 RL，而不让某一项能力崩掉。

---

## 1. 引言

Nemotron 3 Nano 是 NVIDIA Nemotron 系列的最新成员，架构上结合了：
- **Mamba-2**（结构化状态空间模型，SSM）处理长距离序列依赖
- **GQA（Grouped-Query Attention）** 注意力层处理精确的局部关系
- **MoE（Mixture-of-Experts）** 层替换标准 FFN，实现稀疏激活

模型总参数 31.6B，其中每次前向传播激活 3.2B（含 embedding 3.6B）。在 8K 输入 / 16K 输出场景，推理吞吐量比 Qwen3-30B-A3B-Thinking-2507 高 **3.3×**，比 GPT-OSS-20B 高 **2.2×**（单张 H200 GPU，vLLM 或 TRT-LLM 测量）。

后训练分三阶段：
1. **SFT**：多样化的聊天、智能体、推理轨迹
2. **RLVR**：在所有环境上同时做可验证奖励强化学习
3. **RLHF**：使用大规模生成式奖励模型（GenRM）提升聊天质量

> 🔍 **深入理解：Mamba + Attention + MoE 三合一的意义**
>
> 纯 Transformer 的瓶颈是注意力的 $O(n^2)$ 复杂度，长上下文时 KV cache 爆炸。Mamba（SSM）的复杂度是 $O(n)$，但它在精确位置检索上弱于 Attention。Nemotron 的混合架构用"大量 Mamba + 少量 Attention"的策略：Mamba 承担大部分序列压缩，Attention 层（只有 6/52 层是 Attention）负责精确的 key-query 匹配。
>
> MoE 进一步解耦了"参数量"和"计算量"：128 个专家里只激活 6 个，等效于用 30B 参数的知识容量，但只花 3B 参数的推理代价。这是 1M 长上下文 + 高吞吐量同时成立的工程基础。

---

## 2. 预训练

### 2.1 模型架构

**层模式**（共 52 层）：

```
[Mamba-2 → MoE → Mamba-2 → MoE → Mamba-2 → Attention → MoE] × 5
[Mamba-2 → MoE → Mamba-2 → MoE → Mamba-2 → MoE] × 3
[Mamba-2 → MoE → Mamba-2 → Attention → MoE] × 1
[Mamba-2 → MoE] × 4
```

**关键架构参数（表 1）**：

| 参数 | 值 |
|---|---|
| 总层数 | 52 |
| 模型维度 | 2688 |
| Q-heads | 32 |
| KV-heads | 2（GQA 极度压缩） |
| Mamba 状态维度 | 128 |
| Mamba Groups | 8 |
| Expert 维度 | 1856 |
| 可路由 Expert 总数 | 128 |
| 激活 Expert 数 | 6 |
| 共享 Expert 数 | 2 |

> 📐 **公式解释：MoE 路由机制**
>
> Nemotron 使用**粒度 MoE（granular MoE）**配合 MLP 路由器和 sigmoid 门控。对于输入 token $x$，路由器计算每个 expert 的得分：
>
> $$s_i = \text{sigmoid}(W_r x)_i$$
>
> 选择得分最高的 $k=6$ 个 expert，输出为：
>
> $$\text{FFN}(x) = \sum_{i \in \text{Top-6}} s_i \cdot E_i(x) + \sum_{j \in \text{Shared}} E_j(x)$$
>
> 其中 2 个共享 expert 对所有 token 始终激活（类似 DeepSeekMoE 设计），提供稳定的基础能力；6 个可路由 expert 提供专业化知识。
>
> **为什么不用 softmax？** sigmoid 门控允许 expert 贡献度独立缩放，不同 expert 之间不存在竞争归一化，每个 expert 的输出可以有更自由的幅度范围。

**负载均衡**：使用 DeepSeek 的 **aux-loss-free 负载均衡**（更新率 $10^{-3}$）配合标准负载均衡 loss（系数 $10^{-4}$），同时**冻结 MoE 路由权重**进行 RL 训练以稳定训练。

### 2.2 预训练数据

**25 万亿 token，15 个数据类别，两阶段课程**：

- **第一阶段（23.5T token）**：以多样性为主，促进广泛覆盖
- **第二阶段（1.5T token）**：以高质量数据为主（Wikipedia 等）

新增数据集亮点：
- **Nemotron-CC-v2.1**：新增 3 个 Common Crawl 快照 + 多语言翻译（9 种语言 → 英语），共 2.5T 新 token
- **Nemotron-CC-Code-v1**：427B 代码 token，使用 Lynx + Phi-4 LLM 管道精细处理，方程标准化为 LaTeX
- **InfiniByte 跨领域合成代码**：将数学（OpenMathReasoning）、物理（Physics Big）、化学（IChO）等领域概念注入竞赛编程题，在领域边界生成新颖问题
- **Synthetic STEM Reasoning（RQA 数据集）**：用 Qwen3-235B-A22B-Thinking-2507 两步生成：先从高质量 STEM 文档生成难题，再独立作答，共 430 万样本 317 亿 token

> 🔍 **深入理解：InfiniByte 交叉育种策略**
>
> InfiniByte 本质上是一种**领域知识迁移的数据增强**：取竞赛编程题骨架，强制注入化学/物理/数学概念，让编译器能验证的代码题同时需要跨学科推理。这直接对应了 agentic RL 的核心挑战——agent 的环境往往不是单一领域，而是需要在调用工具、推理、领域知识之间切换。
>
> 对于 Qwen3-4B 实验：如果预训练数据里有大量跨领域复合问题，SFT 数据里就不需要那么多 shaped reward 来教模型"如何思考跨步骤问题"——base model 本来就有这个隐式能力。这暗示**数据质量 > reward 复杂度**的设计原则。

### 2.3 超参数

- 学习率：Warmup-Stable-Decay 调度，最大 LR $10^{-3}$，80% 阶段维持，最后 20% 衰减到 $10^{-5}$
- 优化器：AdamW（$\beta_1=0.9$，$\beta_2=0.95$，weight decay 0.1）
- 序列长度：8192，batch size 3072（约 2500 万 token/批）

### 2.4 长上下文扩展（LC-Phase）

预训练结束后增加长上下文持续预训练（CPT）阶段：
- **121B token** 专用长上下文数据
- 最长序列 256K token（使用 512K 和 4K 混合，避免短上下文性能下滑）
- 8 路 context 并行 + 8 路 tensor 并行 + 8 路 expert 并行 + 4 路 pipeline 并行
- RULER @ 1M 测试中显著超过 Qwen3（86.34 vs 77.50）

> 🔍 **深入理解：混合序列长度的重要性**
>
> 一个容易被忽视的工程细节：只用 512K 序列训练 CPT 时，MMLU-Pro 和代码基准明显下滑。加入 4K 短序列混合后，两者都恢复。这说明 **长上下文能力和短上下文能力共享某些关键的注意力头初始化**，长序列训练会干扰这些结构。对于 Mamba 架构尤其重要——SSM 的遗忘门（forget gate）在极长序列训练中可能过度强化，导致短距离精确检索退化。

---

## 3. 后训练

### 3.1 监督微调（SFT）

SFT 在 **1800 万总样本**上训练，13000 步，batch size 64，序列打包到 256K。

**数据配比（图 5 饼图关键项）**：
- Chat：28.8%（最大单项）
- Code：20.7%
- Science：12.8%
- Math：9.9%
- Math w/ Tools：4.9%
- SWE（软件工程）：3.0%
- Conversational Agent：2.9%
- Terminal Use：1.5%
- Formal Proofs：2.0%

**智能体专项 SFT 数据**：
- **Terminal Use**：基于 Terminal Bench，合成多样可验证的终端任务（数据分析、文件操作），用 Terminus-1/2 agent 生成轨迹
- **Software Engineering**：SWE-Gym + R2E-Gym 数据，从 OpenHands/SWE-Agent/Mini-SWE-Agent 蒸馏轨迹
- **Conversational Tool Use**：多轮合成轨迹，用 LLM 作为 judge 过滤轨迹一致性

**推理控制（Reasoning Control）**：
- **Reasoning on/off**：随机 10% 样本剥离 reasoning trace，让模型学会无 thinking 模式
- **Token budget control**：随机截断 3% 的 reasoning trace 到不同长度，训练模型感知推理预算

> 🔍 **深入理解：Multi-Step 推理 token 的保留策略**
>
> Nemotron 的 chat template 有一个精妙设计（图 4）：在多步对话中，**只有当前轮的 reasoning token 会被物化到 prompt**，前序轮次的 reasoning 被丢弃。这看似是节省 context 的工程技巧，实则有更深含义：
>
> 强迫模型在每一步重新推理，而不是依赖"我之前想到什么"，更接近真实 agentic 场景（每次 tool call 后上下文已经改变）。这种设计**天然防止了 reasoning chain 的 copy-paste 退化**——一种常见的 RL 训练中的 reward hacking 模式。
>
> 对 Horizon agentic RL 的启示：如果你的 agent 需要多轮工具调用，SFT 阶段就应该训练"每轮重新推理"的行为，而不是拼接所有历史 reasoning。

### 3.2 多环境可验证奖励强化学习（RLVR）

#### 3.2.1 环境列表

同时在以下 **8 类环境**做 RL 训练：

| 环境 | 任务数 | 验证方式 |
|---|---|---|
| Competition Math（DAPO + SkyWorks） | 17K + 104K | 精确答案匹配 |
| Competition Coding | 22K（限 50 个 unit test） | 编译 + 测试通过 |
| Question Answering（STEM MCQ） | 135K | 答案匹配 |
| Structured Outputs（JSON schema） | 9K | schema 约束验证 |
| Instruction Following（IFEval 风格） | 46K + 3K | 规则验证 + LLM judge |
| Long Context QA | 12K（≥5 文档，≤32K 输入） | LLM judge |
| Agentic Tool Use（Workplace Assistant） | 690 tasks | 数据库状态对比 |
| Agentic Tool Use（Multi-turn Banking） | ~1K tasks | 数据库状态对比 |

> 🔍 **深入理解：为什么多环境 RL 优于单环境 RL**
>
> 论文明确指出：**单环境训练经常导致其他 benchmark 不可恢复的下降**。这是 RL 的灾难性遗忘问题在 LLM 场景的具体表现。
>
> 直觉解释：数学 RL 会让模型学会更长的思维链，这个偏向可能让指令遵从任务（需要简洁输出）性能崩掉。工具调用 RL 可能让模型对所有问题都倾向于调用工具，干扰纯推理任务。
>
> 多环境并行 RL 的解法：在每个 batch 里维持**固定的跨域样本比例**，让梯度来自所有环境，相互制衡。这类似于 MTL（多任务学习）里的 gradient surgery 思想，但更简单——只需要固定比例采样即可。
>
> **对 Qwen3-4B 实验的直接建议**：如果你的 agentic RL 只在代码编译环境里训练，强烈建议同时加入至少一个语言理解环境（如 QA 或 IF），哪怕权重很小，也能防止模型的语言能力退化。

#### 3.2.2 课程学习（Curriculum）

核心思路：**用高斯分布控制 batch 内的任务难度分布，随训练推进逐渐降低目标通过率**。

具体流程：
1. 用 SFT checkpoint 对所有 RL 任务做 profiling，过滤掉 pass rate = 100% 的任务（太简单）
2. 在 batch 内，目标 pass rate 均值从高（简单任务）向低（难任务）的高斯分布随训练线性移动
3. 训练 plateau 后，用最佳 RL checkpoint 重新 profiling，构建新课程继续训练

图 7 对比显示：课程采样在 GPQA、LiveCodeBench、AIME25、IFBench 上均显著优于随机采样。

> 📐 **公式解释：高斯课程采样**
>
> 设训练步 $t$ 时，目标通过率分布为 $\mathcal{N}(\mu_t, \sigma^2)$，其中 $\mu_t$ 从初始值 $\mu_0$（高通过率，简单）线性衰减到 $\mu_T$（低通过率，难）：
>
> $$\mu_t = \mu_0 - \frac{\mu_0 - \mu_T}{T} \cdot t$$
>
> 对于每个 domain，维持固定比例的样本，从该 domain 的任务集中按通过率最接近 $\mu_t$ 的顺序采样。
>
> **直觉**：给模型"刚好能做对一半"的题最有效——太简单（通过率 >80%）没有学习信号，太难（通过率 <20%）梯度噪声太大。高斯形状保证 batch 内有难有易，覆盖当前能力边界两侧。

#### 3.2.3 RLVR 是否超越重度 SFT

实验对比：
- **SFT1**：约 3 epoch 的初始 SFT checkpoint
- **SFT2**：约 5 epoch 训练到收敛的"重度 SFT" checkpoint
- **RLVR**：从 SFT1 出发的 RL 训练

结论：**RLVR 在相对较短的训练后，在所有评估域上均超过或持平 SFT2**。即使面对重度 fine-tuned baseline，RL 仍然有额外增益。

#### 3.2.4 训练基础设施（NeMo Gym + NeMo RL）

**NeMo Gym**：RL 环境编排框架，抽象为三类 server：
- **Agent server**：实现 rollout kernel（基于 vLLM），保留 token log-prob 等 RL 所需元数据
- **Model server**：推理 API
- **Resource server**：计算 reward 的验证 API

**算法细节（GRPO with masked importance sampling）**：
- 128 prompts/step，每 prompt 16 个生成，batch size 2048
- 最大生成长度 49K token
- **Overlong filtering**（Yu et al., 2025）：过滤超长但错误的 response，避免长度奖励 hacking
- 冻结 MoE router 权重，保持 expert 路由稳定性

> 🔍 **深入理解：Masked Importance Sampling 的作用**
>
> 标准 GRPO 计算策略梯度时，on-policy 的假设要求 rollout 和参数更新使用相同的 policy。但批量更新（batch size 2048）意味着前几个 micro-batch 的梯度更新后，后续 micro-batch 的 rollout 数据已经是"略微 off-policy"的。
>
> Masked IS 的做法：对每个 token 的梯度乘以重要性权重 $\frac{\pi_\theta(a|s)}{\pi_{\theta_\text{old}}(a|s)}$，当这个比值超过 clip 阈值时，将该 token 的梯度 mask 掉（不是 clip，而是完全忽略）。这比 PPO 的 clip 更激进，但对 MoE 模型更安全——某些 expert 的 token 分布可能在少量更新后就偏移较大。

### 3.3 人类反馈强化学习（RLHF）

#### 3.3.1 生成式奖励模型（GenRM）训练

传统 Bradley-Terry reward model 在 RLHF 中容易 reward hacking。Nemotron 用 GRPO 将 **Qwen3-235B-A22B-Thinking-2507** 训练成 GenRM。

GenRM 工作方式：给定对话历史、用户请求和两个候选回复，先对每个回复的优缺点进行推理，然后输出：
- 每个回复的**帮助分数** $P_h \in [1,5]$
- **排名分数** $P_r \in [1,6]$

GenRM 训练的 reward 函数：

$$\mathbf{R} = -C_1 I_\text{format} - |P_{h1} - G_{h1}| - |P_{h2} - G_{h2}| - C_2|P_r - G_r|$$

其中 $G$ 为 ground truth 分数，$C_1=10$（format 违规强惩罚），$C_2=1$。

#### 3.3.2 Group Relative Length Control（长度控制）

RLHF 训练中发现 response 长度会随训练快速增长——不是 reward hacking，而是**模型在 GenRM 只评价最终答案时发现：更多思考 = 更好答案**。但对于聊天任务，冗长是负面体验。

**长度归一化奖励调整**（Group-Relative）：

对每组 $N$ 个 response，先归一化 reasoning 长度：

$$w_i^{(\text{think})} = 1 - \frac{\ell_i^{(\text{think})} - \ell_\text{min}^{(\text{think})}}{\ell_\text{max}^{(\text{think})} - \ell_\text{min}^{(\text{think})}}$$

零均值化后得到 $\tilde{w}_i^{(\text{think})}$，最终 reward 为：

$$R_i = R_i^{(\text{base})} + \lambda^{(\text{think})} \tilde{w}_i^{(\text{think})} + \lambda^{(\text{answer})} \tilde{w}_i^{(\text{answer})}$$

其中 $\lambda^{(\text{think})} = \lambda^{(\text{answer})} = 0.5$。

**Quality-Gated Conciseness Bonus**：对于组内最短且质量达到第 80 百分位的 response，额外给 bonus $\beta^{(\text{think})} = \beta^{(\text{answer})} = 0.5$。

效果：**不牺牲准确率的前提下，verbosity 降低 30%**。

> 📐 **公式解释：为什么要组内相对（Group-Relative）而非绝对长度惩罚**
>
> 直接加绝对长度惩罚（如 $R = R_\text{base} - \alpha \cdot \ell$）的问题：
>
> 1. **对复杂问题不公平**：一道需要 500 token 才能解决的难题，和一道 50 token 就能解决的简单题，不能用同一把尺子惩罚长度
> 2. **reward scale 不稳定**：不同 prompt 的 base reward 和长度差异巨大，混合后梯度方向混乱
>
> Group-relative 的解法：在**同一个 prompt 的 N 个 rollout 内部**比较长度，短的相对加分，长的相对扣分，总和为零（zero-sum）。这保证了每个 prompt 的长度调整是自洽的，不同 prompt 之间不会相互干扰。
>
> **对 Horizon agentic RL 的启示**：如果你的 agent 响应长度差异很大（有时 1 行命令，有时 20 行分析），group-relative 长度控制比任何全局长度惩罚都更稳健。

---

## 4. 量化

使用 PTQ（Post-Training Quantization）将 BF16 模型量化到 FP8：

**选择性量化策略**：
- 52 层中 6 个 self-attention 层：**保持 BF16**（量化敏感）
- 与 attention 层相邻的 6 个 Mamba 层：**保持 BF16**
- 其余层（权重、激活、KV cache）：量化到 **FP8**
- Conv1D（Mamba 内的卷积）：保持 BF16

效果：FP8 模型 benchmark 精度中位数恢复率约 **99%**，推理吞吐量提升 **3.5×**（相对 BF16，FP8 + KV cache 量化实现更大 batch size）。

---

## 5. 综合评估结果

**后训练模型完整对比（表 3，N-3-Nano vs Qwen3-30B-A3B-Thinking-2507 vs GPT-OSS-20B）**：

| 类别 | Benchmark | N-3-Nano | Qwen3 | GPT-OSS |
|---|---|---|---|---|
| 推理 | AIME25（无工具） | 89.06 | 85.00 | **91.70** |
| 推理 | AIME25（有工具） | **99.17** | — | 98.7 |
| 推理 | GPQA（有工具） | **75.00** | — | 74.20 |
| 代码 | LiveCodeBench | **68.25** | 66.00 | 61.00 |
| 智能体 | SWE-Bench | **38.76** | 22.00 | 34.00 |
| 智能体 | TauBench 平均 | **49.04** | 47.70 | 47.50 |
| 智能体 | BFCL v4 | **53.76** | 46.40 | — |
| 长上下文 | RULER @ 1M | **86.34** | 77.50 | — |
| 指令遵从 | IFBench | **71.51** | 51.00 | 65.00 |

**最显著的优势在智能体类别**：SWE-Bench 38.76% vs Qwen3 22%（提升超 75%）；IFBench 71.51% vs Qwen3 51%（提升 40%）。

---

## 6. 附录：工具幻觉与 DPO

RLVR 训练后，RL 本身已经能将工具幻觉率降到较低水平。论文探索了 DPO 作为额外的、低计算代价的补充：
- 仅用 **50 个训练步 + 10k 偏好样本**
- AIME25 准确率 80.88% → 84.58%，幻觉率从 1.25% → **0%**
- GPQA 准确率 65.15% → 69.19%，幻觉率从 8.33% → **0.7%**

DPO 数据构建：三类条件（No-Tools / With-Tools / Hallucination-Penalty）覆盖工具调用的不同失败模式。

---

## 译者关键洞察

### 洞察 1：多环境并行 RL 是 agentic 能力的根本

论文最核心的发现不是某个 trick，而是一个系统性结论：**单环境 RL 会导致其他能力不可恢复地退化，只有多环境并行才能稳定地全面提升**。这对 Horizon agentic RL 实验直接相关——如果你只在编译环境里 RL，模型的自然语言输出质量、指令遵从性很可能悄悄下滑，而你在 benchmark 上看不到。建议至少加入一个 language IF 验证环境作为"守护环境"。

### 洞察 2：MoE Router 冻结是 RL 稳定性的隐性关键

Nemotron 在 RL 阶段**冻结了 MoE router 权重**。这是一个不显眼但重要的细节：RL 的随机性会让 router 收到高方差梯度，导致 expert 路由不稳定，进而引发训练崩溃。对于任何做 MoE 模型 RL 的工作（包括未来可能出现的 Qwen3-MoE RL 训练），这是一个值得默认采用的稳定化技巧。

### 洞察 3：30B 配方向 4B 缩放的可迁移点

Nemotron 30B 的完整 recipe 对 Qwen3-4B 的启示按重要性排序：

1. **多环境并行**（架构无关，直接可用）
2. **Curriculum sampling 的高斯调度**（可用 pass rate profiling 实现）
3. **Group-relative 长度控制**（对 agentic 任务尤其重要，防止 verbose reasoning hacking）
4. **Reasoning on/off 的 SFT 数据混合**（小模型做 reasoning control 成本低，收益高）
5. **Overlong filtering**（简单实现，对推理密集任务效果显著）

### 洞察 4：SFT 数据中的"反政治化过滤"

一个工程细节：论文明确提到，合成数据中发现教师模型偶尔生成**隐性政治倾向或民族主义叙事**内容，用正则表达式过滤了"our nation/party [...], our values"等模式。这对合成数据构建是个警示——**大模型作为教师时会把自己的偏见注入 SFT 数据**，需要主动过滤。

### 洞察 5：RLVR 与重度 SFT 的关系

Nemotron 的实验（图 8）给出了一个清晰的结论：**哪怕从轻量 SFT 出发（3 epoch），RLVR 最终都能超过从重度 SFT（5 epoch）出发的 baseline**。这暗示 SFT 应该做到"够用"即可，过度 SFT 是浪费计算资源——更多算力应该放在 RL 阶段。对于 Qwen3-4B，如果当前 SFT 已经能在 eval set 上通过 ~40-60% 的任务，就可以切换到 RL 阶段了。

---

*arXiv: 2512.20848 | 发布: 2025-12-23 | NVIDIA | 模型权重: HuggingFace NVIDIA 组织*
