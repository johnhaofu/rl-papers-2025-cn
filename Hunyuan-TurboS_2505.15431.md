# Hunyuan-TurboS：通过 Mamba-Transformer 协同与自适应思维链推进大语言模型

**arXiv**: 2505.15431 · **作者**: Tencent Hunyuan Team · **2025-07-04**

---

## 摘要

我们推出 **Hunyuan-TurboS**，一个新颖的大型混合 Transformer-Mamba 专家混合（MoE）模型。它将 Mamba 高效的长序列处理能力与 Transformer 卓越的上下文理解能力协同结合。Hunyuan-TurboS 具备**自适应长短思维链（CoT）机制**，能在面对简单问题时快速响应、面对复杂问题时切换至深度"思考"模式，从而优化计算资源消耗。

架构上，该模型共 128 层（Mamba2、Attention、FFN），**激活参数 56B，总参数 560B**，采用创新的 AMF/MF 块交替模式。Faster Mamba2 实现线性复杂度，GQA 最小化 KV 缓存，FFN 层使用 MoE 结构。基于 16T 高质量 token 预训练，支持 256K 上下文长度，是**业界首个部署落地的大规模 Mamba 模型**。

后训练策略包含四大模块：监督微调（3M 条指令）、新颖的**自适应长短 CoT 融合**方法、**多轮蒸馏式学习（Multi-round Deliberation Learning）**用于迭代改进，以及**两阶段大规模强化学习**（针对 STEM 推理和通用指令跟随）。

评估结果显示强劲表现：LMSYS Chatbot Arena 总分 1356，排名全球第 7，超越 Gemini-2.0-Flash-001（1352）和 o4-mini-2025-04-16（1345）。在 23 个自动化基准测试上平均得分 77.9%。Hunyuan-TurboS 在保持高性能的同时，推理成本显著低于同级推理模型。

> 🔍 **深入理解：摘要中的核心定位**
>
> **为什么这篇论文有趣？** 它同时挑战了两个"常识"：(1) 认为 Mamba 架构无法与 Transformer 在质量上竞争的常识——TurboS 是第一个工业部署的大规模 Mamba 模型，打破了"Mamba 只适合学术实验"的偏见；(2) 认为推理模型必须消耗大量 token 的常识——TurboS 用仅 52.8% 的 DeepSeek-R1 token 量达到同等 Arena 分数。
>
> **对 Shopify Horizon RL 的直接启示**：TurboS 的"自适应长短 CoT"本质上是一个**计算预算控制器**——根据问题难度动态分配思考 token。这与 Horizon agentic RL 中的一个核心问题高度同构：agent 在 multi-turn 决策时，应该为每一步分配多少"思考深度"？简单页面导航 vs. 复杂结账逻辑，所需推理深度天壤之别。TurboS 的 difficulty-adaptive reward 方案可以直接迁移到 Horizon 的步骤级计算预算控制上。

---

## 1. 引言

大语言模型（LLMs）正在以前所未有的速度向前发展，GPT-4o、Gemini 2.5、DeepSeek-R1、Qwen3 等先进系统已经显著缩小了专用 AI 与人类通用智能之间的差距。为进一步突破这一边界，我们推出 **Hunyuan-TurboS**——一个大型混合 Transformer-Mamba MoE 模型。

TurboS 的核心特征：
1. **协同架构**：将 Mamba 的高效长序列处理能力与 Transformer 的上下文理解能力融合，实现性能与效率的平衡
2. **自适应 CoT 机制**：简单问题自动激活"无思考"模式，复杂问题切换至深度推理（逐步分析、自我反思、回溯）
3. **混合架构规模**：128 层（57 Mamba + 7 Attention + 64 FFN），激活 56B 参数，总参数 560B；FFN 层采用 32 专家 MoE，每次激活 1 shared + 2 specialized 专家
4. **首个业界部署的大规模 Mamba 模型**，支持 256K 上下文

后训练流程四阶段：
- SFT → 自适应长短 CoT 融合 → 多轮蒸馏学习 → 两阶段 GRPO 大规模 RL

> 🔍 **深入理解：为什么是 Mamba-Transformer 混合？**
>
> **纯 Transformer 的瓶颈**：Transformer 的自注意力机制具有 O(n²) 的序列长度复杂度，KV 缓存随上下文线性增长。在 256K 长上下文场景下，纯 Transformer 的内存和计算开销极为巨大。
>
> **纯 Mamba 的局限**：Mamba 基于状态空间模型（SSM），序列处理复杂度为 O(n)，但其"压缩记忆"特性在需要精确检索特定位置信息时表现不及 Transformer——它更擅长"流式处理"而不是"随机访问"。
>
> **混合的智慧**：TurboS 的 AMF（Attention→Mamba2→FFN）和 MF（Mamba2→FFN）块交替模式，让 Attention 层负责精确的上下文锚定，Mamba 层负责高效的序列处理，FFN MoE 层负责知识存储。三者分工明确，各司其职。实验显示 FFN 层占 50%、Attention 占 5.5%、Mamba2 占 44.5% 时达到最优的激活参数与总参数预算下的性能-效率平衡。

---

## 2. 预训练

### 2.1 预训练数据

预训练数据是 LLM 的基础燃料。TurboS 在数量、质量、多样性三个维度上对 Hunyuan-Large 进行了全面提升。

**数据处理流水线**（见图 2）：
- **预处理**：URL 级去重 → URL 过滤 → 主题分类 → 块级剪枝
- **基于模型的提取**：文本提取模型 + 数学/代码专项提取模块
- **后处理**：启发式过滤 → 语义级去重

最终 TurboS 在包含 **16 万亿 token** 的语料库上预训练，使用与 Hunyuan-Large 相同的分词器（词表大小 128K）。

### 2.2 模型架构

**核心设计**：混合 Transformer + Mamba2 + FFN，遵循 scaling law 设计为 56B 激活参数 / 560B 总参数。

| 配置项 | 数值 |
|--------|------|
| 总层数 | 128 |
| Attention 头数 | 64 |
| KV 头数 | 8 |
| Mamba2 SSM Group | 16 |
| MoE 共享专家数 | 1 |
| MoE 特化专家数 | 32 |
| 每次激活特化专家数 | 2 |
| 训练 token 数 | 16T |
| Mamba2 d_state | 128 |
| Mamba2 chunk size | 128 |
| 词表大小 | 128K |
| 隐层维度 | 5120 |

**块模式设计**：
- **AMF 块**（Attention → Mamba2 → FFN）：作为基本原子配置，平衡效率与性能
- **MF 块**（Mamba2 → FFN）：进一步提升效率，嵌入 AMF 块之间交替使用

**注意力层优化**：使用 GQA（64 query heads + 8 KV heads），大幅降低 KV 缓存开销；实现 QK normalization 提升训练稳定性。

> 📐 **公式解释：Mamba2 的状态空间模型**
>
> Mamba2 的核心是离散化的状态空间模型（SSM）。对输入序列 $x_t$，其递推公式为：
>
> $$h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t$$
> $$y_t = C_t h_t$$
>
> 其中 $h_t \in \mathbb{R}^{d_{state}}$ 是隐状态，$\bar{A}_t, \bar{B}_t, C_t$ 是依赖输入的参数矩阵（这是 Mamba 相对于 S4 的关键创新——**选择性**）。序列长度 $n$ 的处理复杂度为 $O(n)$ 而非 $O(n^2)$。
>
> TurboS 使用 d_state=128，即每个通道维护 128 维的"压缩记忆"向量。chunk_size=128 则是并行化训练的分块大小，平衡了内存效率与训练速度。
>
> **直觉**：相比 Attention 的"全局查询表"，Mamba 更像一个"有限记忆的流式处理器"。它能高效处理长序列，但对需要精确检索早期信息的任务有天然局限——这正是保留少量 Attention 层（5.5%）的原因。

### 2.3 退火与长上下文扩展

**退火阶段**：预训练完成后，使用余弦衰减学习率（从预训练终止学习率快速衰减至 5e-6），分配 300B token，混合数据包含高质量预训练数据、代码、数学、STEM 语料、指令跟随数据集和合成样本。

退火阶段的关键发现：
1. 保留高质量预训练数据子集至关重要，精心调配比例可显著提升下游性能
2. 大量指令跟随数据提前到退火阶段引入，减少了 SFT 阶段需要的指令调优量，并为后续 RL 阶段保留更大的改进空间
3. 适量保留网络爬取内容，对 QA 风格数据选择性应用目标损失，防止基础模型偏向生成测试题风格的输出

**长上下文扩展**：基于课程式策略，从 4K → 32K → 256K token 分阶段扩展，使用 NTK-aware 位置编码（32K 阶段 α=50，256K 阶段 α=1000）。上下文扩展时数据比例为短:长 = 3:1（32K 阶段 30B token，256K 阶段 20B token）。

---

## 3. 后训练：四阶段流水线

TurboS 的后训练流水线（见图 3）包含四个关键模块，按顺序执行：

```
Hunyuan-Base
    ↓
[步骤1] 融合式 SFT（Fusion SFT）
    ↓
[步骤2] 蒸馏学习 SFT（Deliberation Learning SFT）
    ↓
[步骤3] 推理 GRPO（Reasoning GRPO）
    ↓
[步骤4] 通用 GRPO（General GRPO）
    ↓
Hunyuan-TurboS
```

### 3.1 监督微调（SFT）

SFT 阶段构建了 **300 万条**指令数据集，涵盖 13 大类：数学、代码、逻辑、科学、语言任务、创意写作、英语/多语言、复杂指令、角色扮演、知识 QA、多轮对话、金融/法律/医学、安全。

**数据处理的两种路径**：
1. **推理数据**（数学/代码/科学/逻辑）：使用内部教师模型生成**自适应长短 CoT 响应**，格式统一为 `<problem, response>`，响应中可能包含详细推理过程，允许模型根据问题难度动态激活思考模式
2. **非推理数据**：直接使用原始响应参与 SFT

### 3.2 自适应长短 CoT 融合（核心创新）

> 🔍 **深入理解：为什么"自适应"是关键词**
>
> 纯长 CoT 模型（如 DeepSeek-R1）面对"1+1=?"也会花大量 token 反复验证，造成巨大推理浪费。纯短 CoT 模型则在复杂推理题上频繁出错。TurboS 的关键洞察是：**这是一个路由问题，不是一个固定策略问题**。

**方法分两阶段**：

**阶段一：自适应长短 CoT SFT 训练**

训练数据构造流程：
1. 对全量推理数据，先用短 CoT 模型推理，若答案正确 → 直接加入训练集
2. 若短 CoT 答案错误 → 将问题和错误答案喂给 Hunyuan-T1（长推理模型），生成完整推理过程 → 将长推理压缩改写为短 CoT 风格
3. 反复迭代至得到正确答案
4. 将所有失败尝试 + 最终正确答案**拼接**，作为自适应长短融合教师模型的训练数据

**阶段二：RL 强化自适应选择能力**

两类 RL reward 设计：

**1. 难度自适应奖励（Difficulty-Adaptive Reward）**：
- 在 GRPO 采样时，对每个 prompt 生成具有不同推理深度的响应
- 在线拒绝采样机制评估 prompt 难度
- 给复杂问题分配长 CoT，给简单问题分配短 CoT

**2. 长 CoT 压缩奖励（Long CoT Compression Reward）**：

$$r_{compress} = r_{correct} - \lambda \cdot \frac{L_{response}}{L_{threshold}} \cdot \mathbf{1}[L > L_{threshold}]$$

当多条推理路径均达到正确答案时，**更短的路径获得更高奖励**，最小化冗余同时保持准确性。

> 📐 **公式解释：长度惩罚的设计哲学**
>
> 这个 reward 设计的精妙之处在于**条件惩罚**：只有当响应长度超过阈值 $L_{threshold}$ 时才施加惩罚，且只对正确答案的响应施加（$r_{correct}$ 项保证错误答案直接得 0 分，不会因"短而错"获得奖励）。
>
> 这避免了一个常见的 reward hacking 陷阱：如果无条件惩罚长度，模型可能学会"短而错"的策略（反正不正确的短回答也有高分）。条件长度惩罚确保了**正确性优先，效率次之**的优化方向。
>
> **对 Horizon RL 的迁移**：在 agentic 设置中，可以设计类似的步骤压缩奖励：完成相同购物任务，用更少 agent 步骤的 trajectory 获得奖励加成。这直接优化了 agent 的执行效率。

**效果**：TurboS 在 LMSYS Chatbot Arena 的 token 消耗仅为 DeepSeek-R1 的 **52.8%**，同时在多个推理任务上保持可比或更优的性能。

### 3.3 多轮蒸馏学习（Multi-round Deliberation Learning）

这是 TurboS 最独特的后训练创新之一，本质是**通过竞争发现弱点并迭代修复**的数据飞轮。

> 🔍 **深入理解：蒸馏学习 vs. 传统 RLHF**
>
> 传统 RLHF：人工标注偏好 → 训练奖励模型 → PPO 优化。瓶颈在人工标注的速度和覆盖范围。
>
> Deliberation Learning：**让模型与更强的模型竞争**——在竞争中暴露弱点 → 弱点分析 → 针对性 SFT 修复 → 重新竞争。这是一个 self-play 式的数据飞轮，可以持续运转无需大量人工介入。

**三阶段循环**：

**1. 评判（Judging）**：
- 建立竞争环境：TurboS SFT 模型 vs. Hunyuan Large / Hunyuan Turbo / Hunyuan T1
- 对精心筛选的训练 prompt 集，所有模型生成响应
- **多 LLM 评判委员会**（基于 Hunyuan-TurboS 微调）从多维度评分：准确性、helpfulness、无害性、连贯性、简洁性、指令遵循度
- 使用多数投票或加权评分聚合多维度判断，对抗单模型偏见

**2. 弱点蒸馏（Weakness Deliberation）**：
- 人类专家 + LLM 监督共同审查竞争结果中的复杂失败案例
- 自动化指标难以捕捉的细粒度失败模式由领域专家识别
- 生成详细的**"弱点画像"**（weakness profile），指导数据选择和增强

**3. 迭代 SFT（Iterative SFT）**：
- 针对弱点画像，开发定制化训练批次，频繁引入"损失数据"（loss data）
- 这些批次由人类专家以高质量输出精心标注
- 采用课程学习：随着模型掌握度提升，逐步增加任务复杂度
- 每轮 SFT 后重新评估，形成数据飞轮的闭环

> 🔍 **深入理解：Deliberation Learning 与 Multi-turn Agent 的同构性**
>
> 这对 Shopify Horizon agent RL 有极强的直接价值：
>
> **同构关系**：TurboS 的"模型对战 → 弱点识别 → 针对性修复"与 Horizon 的"agent 在不同购物场景失败 → 分析失败模式 → 针对性数据增强"在结构上完全一致。
>
> **具体迁移方案**：
> - **评判阶段**：让多个 Horizon agent checkpoint 在相同的购物任务上运行，记录完成率差异
> - **弱点蒸馏**：分析哪类任务（结账流程？搜索过滤？地址填写？）各版本 agent 存在能力差距
> - **迭代 SFT**：针对弱点场景，构造高质量的 expert trajectory 并加入训练集
>
> **关键优势**：这种方法不依赖环境奖励的密度——即使 Horizon 的某些场景只有稀疏的成功/失败信号，通过竞争比较也能识别能力边界。这是对 sparse reward 的一种有效补充。

### 3.4 通用奖励系统

TurboS 设计了一个涵盖 16 个子主题、30+ 评分服务的通用奖励系统，包含三个核心组件：

**1. 带参考答案的生成式奖励模型（GRM）**：
- 训练使用 pairwise 偏好方案：给定同一 prompt 的两个响应，判断哪个更好
- 从多个 TurboS checkpoints 采样多样化响应，构建训练对
- 人工标注员达到 93% 以上的标注一致率，共收集 20 万条高置信度标注
- 使用 **GRM-CoT** 变体（带推理链的 GRM），显著提升多步推理任务的判断准确性
- 支持 critic 模型调用外部工具验证，检查长度统计和任务约束

**2. 答案一致性模型**：轻量级分类器，验证生成答案是否与参考答案一致，归一化空白、单位格式、同义词等表面差异，提供二元奖励（1=匹配，0=不匹配）

**3. 代码沙箱**：支持 36 种编程语言（Python、C/C++、Java、Go、JavaScript 等主流语言及 Haskell、Erlang 等小众语言），部署于分布式 CPU 集群，支持 1000+ 并发执行，包含严格的文件和网络隔离安全措施

**奖励聚合**：
- 单个 prompt 可能触发多个评分服务
- 使用**组级归一化（Group Reward Adjustment）**：在每组生成的响应中，重新缩放奖励，使差响应获得负 advantage、好响应获得正 advantage，保证训练稳定性

### 3.5 两阶段 GRPO 强化学习

> 📐 **公式解释：GRPO（Group Relative Policy Optimization）**
>
> GRPO 是 PPO 的一个高效变体，核心思想是在**组内相对比较**而非绝对奖励值。对一个 prompt $q$，采样 $G$ 条响应 $\{o_1, ..., o_G\}$，计算各自奖励 $\{r_1, ..., r_G\}$。
>
> 组内归一化 advantage：
> $$\hat{A}_i = \frac{r_i - \text{mean}(\{r_1,...,r_G\})}{\text{std}(\{r_1,...,r_G\})}$$
>
> GRPO 损失（token 级别）：
> $$\mathcal{L}_{GRPO} = -\mathbb{E}\left[\min\left(\frac{\pi_\theta}{\pi_{ref}} \hat{A}, \text{clip}\left(\frac{\pi_\theta}{\pi_{ref}}, 1-\epsilon, 1+\epsilon\right) \hat{A}\right)\right] + \beta \cdot D_{KL}(\pi_\theta \| \pi_{ref})$$
>
> TurboS 在 **token 级别**重新公式化 GRPO 损失（而非 response 级别），配合近似 K3 KL 损失项（clipped 到 [0, 10]），有效防止极端 log-probability spike 和模型崩溃。

**阶段一：推理 GRPO（Reasoning GRPO）**
- 目标域：逻辑、代码、数学、科学
- 训练数据：300K，混合比例 Code:Math:Logic&Science = 2:2:1
- 由于 SFT backbone 在这些任务上已有强基础（输出熵较低），使用**相对较小的 KL 散度约束**，鼓励更广泛的探索

每个推理域的数据构建特点：
- **逻辑**：筛选高方差（不稳定）prompt，使用短答案、已验证的样本
- **代码**：challenging prompt + 自动化评估系统，拒绝采样 + 难度感知过滤
- **数学**：排除证明题/多选/判断题，边界情况转化为可操作形式，基于模型的拒绝采样精炼语料库
- **科学**：生成式验证器，处理多步推理/单位换算/近似/化学符号

**阶段二：通用 GRPO（General GRPO）**
- 目标域：文本理解、翻译、长上下文、创意写作、Agent、多轮对话、复杂指令、角色扮演、安全、知识 QA、多语言、金融/法律/医学
- Stage I 的 10% 推理数据保留在训练混合中，防止推理能力遗忘
- KL 散度惩罚系数提高（防止 160K 通用指令训练时的灾难性遗忘或性能崩溃）

**GRPO 工程细节**：
- **采样温度 1.0**：实验发现低温采样导致 entropy 过快衰减，抑制探索，最终性能上限更低
- **动态采样策略**：随训练进行，早期难题变为易题，通过提示过滤（过滤掉模型始终成功或始终失败的 prompt）保留"不稳定 prompt"作为最佳 RL 训练样本
- **零 advantage 样本丢弃**：批次构建时丢弃零 advantage 样本，加速收敛、提升训练稳定性
- **Best-of-N（BON）损失**：仅对正 advantage 样本选择性应用，保持 policy entropy、防止过早收敛、鼓励持续探索

> 🔍 **深入理解：两阶段 RL 的设计逻辑**
>
> **为什么不直接一阶段做所有域？** 这涉及 RL 中的多任务学习困境：推理任务（数学/代码）和通用任务（创意写作/多轮对话）的 reward 信号性质截然不同。推理任务有明确的对/错标准（binary reward），通用任务依赖主观的偏好判断（soft reward）。
>
> **两阶段的核心价值**：Stage I 先在有清晰 reward 信号的任务上建立稳固的推理基础，Stage II 再在这个基础上扩展通用能力。顺序关键——先推理后通用，而不是反过来。原因是通用 GRPO 的训练信号噪声更大，如果先做 Stage II，推理能力就很难在噪声环境中再建立起来。
>
> **对 Horizon RL 的启示**：Shopify Horizon 也可以考虑分阶段 RL：先用有明确 binary reward 的子任务（如页面元素定位是否成功）建立基础感知-行动能力，再扩展到需要软奖励评估的高层任务（如结账流程的用户体验质量）。

---

## 4. 评估结果

### 4.1 LMSYS Chatbot Arena 排名

Hunyuan-TurboS-20250416 在 LMSYS Chatbot Arena 获得 **1356 分，总排名第 7**（共 239 个模型），优于 DeepSeek-R1（1355）、Gemini-2.0-Flash-001（1352）、o4-mini-2025-04-16（1345）。

语言细项：中文、法语、西班牙语三语**第一**，韩语**第二**。

任务细项：Hard Prompts、Creative Writing、Multi-Turn、Longer Queries 均进入 **Top 5**。

| Rank | 模型 | Arena Score |
|------|------|-------------|
| 1 | Gemini-2.5-Pro-Preview-05-06 | 1446 |
| 2 | o3-2025-04-16 | 1409 |
| 2 | ChatGPT-4o-latest | 1405 |
| 4 | GPT-4.5-Preview | 1395 |
| 7 | **Hunyuan-TurboS-20250416** | **1356** |
| 8 | DeepSeek-R1 | 1355 |
| 9 | Gemini-2.0-Flash-001 | 1352 |
| 10 | o4-mini-2025-04-16 | 1345 |

### 4.2 自动化基准评测

在 23 个自动化基准测试上平均得分 **77.9%**，关键数据：

**数学推理**（非推理模型中第二，仅次于 DeepSeek-V3-0324）：
- GSM8k: 94.4（GPT-4.5: 91.9）
- MATH: 90.0（GPT-4.5: 86.2）
- AIME 2025: 40.0（GPT-4.5: 30.0，DeepSeek-R1: 50.0）
- OlympiadBench: 76.1（GPT-4.5: 67.6）

**代码生成**：
- HumanEval: 89.0（GPT-4.5: 93.0）
- LiveCodeBench: 43.0（GPT-4.5: 43.4）

**中文任务**：
- C-Eval: 88.1（Doubao1.5 Pro-32k: 91.8）
- CMMLU: 89.4（Doubao1.5 Pro-32k: 90.9）

### 4.3 自适应 CoT 的推理效率

| 模型 | 平均输出 token 数 |
|------|------------------|
| DeepSeek-R1 | 2283.5 |
| Qwen3-235B-A22B | 2979.2 |
| **Hunyuan-TurboS** | **1207.8** |

TurboS 仅需 DeepSeek-R1 **52.8%** 的 token、Qwen3-235B-A22B **40.5%** 的 token，同时在 LMSYS Arena 达到可比分数。这直接对应推理成本的大幅下降。

---

## 5. 基础设施：Angel-RL 与 Mamba MoE 推理优化

**Angel-RL**：TurboS 构建了高效 RL 训练框架，支持全面并行化：
- TP（张量并行）、PP（流水线并行）、EP（专家并行）、CP（上下文并行）
- 创新的 state passing 机制用于上下文并行（Mamba 状态依赖历史，需要跨设备传递隐状态）

**Mamba MoE 推理优化（AngelHCF）**：
- Mamba kernel 增强（prefill/decode 专项优化）
- MoE 专家并行
- Mamba 状态使用 fp32 精度（提升长文本生成质量）
- 相比纯 Transformer MoE 的 Hunyuan-Turbo，**推理速度提升 1.8x**

---

## 译者关键洞察

### 洞察 1：Mamba-Transformer 混合是长上下文 Agent 的正确方向

TurboS 证明了 Mamba-Transformer 混合在工业规模上的可行性。对于 Shopify Horizon 这类 multi-turn agentic RL 场景，长上下文处理是核心瓶颈之一——每轮对话都需要维护完整的行动历史、页面状态和任务上下文。TurboS 的 O(n) Mamba 层配合少量 Attention 层的策略，提供了一个将来可以考虑的架构路线。当前主流 Transformer agent 在超长上下文下的 KV 缓存问题，可能会通过类似的混合架构得到根本性解决。

### 洞察 2：难度自适应计算预算是 Agent RL 的隐藏杠杆

TurboS 的自适应 CoT 本质上解决了**计算预算分配**问题：不同难度的任务应该获得不同数量的"思考 token"。在 Horizon agent RL 中，这个问题的 multi-turn 版本是：不同步骤应该分配不同的"推理深度"。简单的"点击确认按钮"不需要深度推理，而"解析复杂的优惠券叠加逻辑"需要多步推断。如果 Horizon 的 agent 能学会按需分配每步的推理预算，将大幅提升 inference 效率和用户体验延迟。

### 洞察 3：Multi-round Deliberation Learning 直接对应 Multi-turn RL 的数据飞轮

这是本文对 Horizon 最有直接借鉴价值的内容。TurboS 的蒸馏学习流程（竞争 → 弱点识别 → 针对性 SFT → 再竞争）与 multi-turn agent 的改进循环天然同构。具体而言：

- **竞争对象**：不同版本的 Horizon agent checkpoint（或不同配置的 agent）
- **评判维度**：任务完成率、步骤效率、错误恢复能力、用户体验
- **弱点识别**：某类商品搜索场景失败率高？结账地址填写频繁出错？多 SKU 选择逻辑混乱？
- **针对性 SFT**：针对弱点场景的 expert demonstration 数据增强

关键优势是这种方法**不依赖 dense reward**——即使 Horizon 环境只能提供任务成功/失败的二元信号，竞争比较本身就能揭示能力差距，指导数据驱动的改进。

### 洞察 4：两阶段 RL 中 KL 约束的差异化使用

Stage I（推理 GRPO）用小 KL 约束鼓励探索，Stage II（通用 GRPO）用大 KL 约束防止遗忘。这个**自适应 KL 系数**策略对 Horizon RL 有重要参考价值：在早期训练阶段应该允许更大的 policy 偏移（探索新的 agent 策略），在后期应该收紧约束（防止已习得的能力退化）。这与课程学习的思路一脉相承，但 TurboS 是通过 KL 系数而非数据难度来实现课程控制的。

---

**参考文献要点**：
- Mamba2 架构：Dao & Gu (2024)
- GRPO 算法：Shao et al. (2024)
- GQA 注意力：Ainslie et al. (2023)
- Deliberation Learning 灵感：Luo et al. (2024)
- NTK-aware 位置编码：Peng & Quesnelle (2023)
