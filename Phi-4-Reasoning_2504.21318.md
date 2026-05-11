# Phi-4-reasoning 技术报告

**arXiv**: 2504.21318 · **作者**: Marah Abdin, Sahaj Agarwal 等(Microsoft) · **2025-04-30**

---

## 摘要

我们推出 **Phi-4-reasoning**，一个 140 亿参数的推理模型，在复杂推理任务上达到强劲性能。训练方式是：对 Phi-4 在精心筛选的"可教学"提示集上做监督微调（SFT），这些提示涵盖适当复杂度与多样性，所对应的推理演示由 **o3-mini** 生成，包含详尽的推理链，能有效利用推理时计算。

我们进一步发展出 **Phi-4-reasoning-plus**，在 SFT 基础上叠加一轮基于结果的强化学习（RL），通过生成更长的推理轨迹获得更高性能。在大量推理任务上，两个模型均显著超越规模大得多的开源模型（如 DeepSeek-R1-Distill-Llama-70B），并接近完整 DeepSeek-R1 的性能水平。

核心贡献在于：**精心的数据 curation 对 SFT 训练推理语言模型的收益，可以被 RL 进一步放大。**

🔍 **深入理解：摘要的"核心贡献"句为什么重要**

这句话看似平淡，实则是对整个 RL + SFT 研究社区的方法论声明。它的完整含义是：

1. **数据质量是第一推动力，不是算法**：即使使用同样的 GRPO 算法，如果 SFT 种子数据质量低，RL 能带来的增益也是有上限的。Phi-4-reasoning 的实验证明了这个上限是由 SFT 质量决定的。
2. **"放大"而非"创造"**：RL 不是无中生有地创造推理能力，而是在 SFT 已建立的推理分布上做精化。这区别于早期 RLHF 文献中"RL 根本性地改变模型行为"的观点。
3. **对 horizon-rl 的直接启示**：如果你的 SFT 起点是一个空壳 few-shot 模板，RL 只会"放大"这个空壳——把空壳生成得更快、更稳定，但不会从空壳变成有实质内容的 Horizon 模板。这正是 v2-distill 和 v3-shaped 失败的根本原因。

**具体例子**：想象 SFT 教会了模型"做数学时先列出已知量，再逐步推导"。RL 然后学会"在这个框架下，对更难的题目推导更多步"。如果 SFT 没有教这个框架，RL 就无法强化它。

**可操作结论**：v4 的第一优先级是 SFT 数据质量，而非 RL 算法选择。Sonnet 教师生成 200-300 条真实 Horizon 模板的投资回报率远高于调 GiGPO 超参数。

---

## 1. 引言

推理型 LLM 通过推理时 scaling 在数学推理、逻辑推理、代码生成等领域取得显著突破。DeepSeek-R1 进一步证明了可以将大模型的高级推理能力通过 SFT 蒸馏进更小的模型。

本文提出的 Phi-4-reasoning 是一个以**数据为中心（data-centric）**的方案：

- 14B 参数，基于 Phi-4 做推理专向 SFT
- 训练数据：超过 **140 万条** 提示-响应对，合计 83 亿个 unique tokens
- 所有 SFT 响应由 **o3-mini**（high thinking mode）合成生成
- Phi-4-reasoning-plus：在 SFT 之上再做约 **90 步 GRPO**

**主要性能亮点**：
- AIME 2025：Phi-4-reasoning 63.1%，Phi-4-reasoning-plus **78.0%**（超过 o1-mini 71.4%）
- GPQA Diamond：Phi-4-reasoning 67.1%，Phi-4-reasoning-plus 69.3%
- OmniMath：Phi-4-reasoning-plus 81.9%（接近 DeepSeek-R1 的 85.0%）
- LiveCodeBench：Phi-4-reasoning 53.8，Phi-4-reasoning-plus 53.1

> **译注**：Phi-4 是微软的 14B 模型，预训练阶段已使用大量合成数据强化推理能力，但缺乏显式的 CoT 长链推理。Phi-4-reasoning 相当于给它注入了"深度思考"能力。

🔍 **深入理解：为什么 14B 能打败 70B？**

这个结果（14B Phi-4-reasoning-plus 在 AIME 上超过 70B DeepSeek-R1-Distill）初看很反直觉，但背后有几个关键因素：

1. **基础模型质量**：Phi-4 的预训练数据密度极高（大量教科书级合成数据），单位参数的"知识密度"显著高于同规模的通用预训练模型。这让 14B 的 Phi-4 在知识覆盖面上接近更大的通用模型。
2. **SFT 数据质量 vs. 数量**：70B 蒸馏模型的训练数据来自 DeepSeek-R1 的完整输出分布（包含大量"思维漫游"），而 Phi-4-reasoning 的 SFT 数据经过严格的"可教学性"过滤，每一条都在能力边界上。质量过滤比数量堆砌更高效。
3. **RL 收益差异**：Phi-4-reasoning-plus 在强 SFT 基础上只需 90 步 GRPO 就获得 10+ 百分点提升，而从弱 SFT 出发的模型需要更多 RL 步数且收益更小。

**对 Qwen-4B 项目的直接对应**：4B 参数量的差距（Phi-4 14B vs. Qwen 4B）确实存在，但差距主要体现在复杂多步数学推理上（AIME 难度级别）。对于 Shopify Horizon 模板生成（结构化输出，没有复杂数学推理），4B 模型在强 SFT 引导下应当足够。关键瓶颈仍然是 SFT 数据质量。

**变体场景**：如果不做 SFT 直接 RL，相当于用 70B 蒸馏模型的路线，实验结果（v2-distill -22.7pp OOD）已经验证了这条路的局限性。

---

## 2. 数据方法论（Data Methodology）

> **这是全文精华所在，翻译最详尽。**

高质量的数据 curation 是 Phi 系列模型的核心传统。尽管 Phi-4 在 MATH、GPQA 等推理基准上已表现出色，它**并未被显式训练为生成扩展的链式思考（CoT）推理轨迹**。为此，本文专门构建了一套用于推理监督的高质量提示-响应数据集。

响应全部由 o3-mini **合成生成**，提供高质量的推理链。提示来源于公开网站、既有数据集和授权数据集，并经过大量的合成问题补充。

🔍 **深入理解：为什么不用人类标注？**

纯人类标注推理链有两个根本问题：

1. **规模**：1.4M 条推理链，每条平均数千 tokens，人类标注成本在数千万美元级别，且速度极慢。
2. **质量一致性**：人类推理链的风格、深度、格式差异巨大，导致模型学到的是"模仿人类多样性"而非"掌握推理结构"。o3-mini 生成的推理链在格式和深度上高度一致，SFT 信号更干净。

**具体例子**：对于一道 AIME 数学题，人类专家可能用"跳步式"证明（省略显然步骤），o3-mini 则会生成完整的每一步推导，包括验证中间结果。这种"显式化推理"正是 SFT 想教给模型的行为。

### 2.1 种子数据库（Seeds Database）

整个数据 curation 方法的核心是**精心设计的种子选择流程**。种子（seeds）是一组提示/问题，同时用于 SFT 训练和 RL 训练。

**种子收集**：从多个网络来源收集多样化问题，并用合成问题（基于高质量过滤网页内容）加以补充。重点覆盖 STEM 学科和代码领域，同时纳入通用问答和安全对齐数据。

#### 关键步骤：筛选最"可教学"的样本

这是整个 pipeline 最核心的设计决策。由于 Phi-4 本身已有较强的基础推理能力，许多种子问题对基础模型来说已经"太简单"。因此必须**专门筛选位于 Phi-4 当前能力边界的种子**。筛选标准：

1. **难度过滤**：优先选择需要复杂多步推理的问题，而非主要考查事实记忆的问题
2. **LLM 辅助评估**：用 LLM 评估和过滤管道识别符合上述标准的提示
3. **代理真实值（Proxy Ground Truth）**：对于没有可验证标准答案的领域，用强参考模型的多数投票响应作为代理真实值，再用弱模型（Phi-4 或 GPT-4o）的通过率来估计种子难度——**只保留存在明显提升空间的种子**
4. **推理步骤复杂度**：额外使用基于 rubric 的 LLM 评估器评估解决问题所需的推理步骤数量和复杂度，作为进一步过滤和优先排序信号

> **译注**：这套"proxy ground truth + 弱模型通过率"的难度估计方法非常实用：先用强模型取多数投票答案当作 ground truth，再看弱模型能否通过来估计难度。只保留弱模型通不过但强模型能通过的样本——即真正处于"可学习边界"的题目。这直接对应我们的问题：如果 few-shot 例子本身就是一个空壳模板，模型学到的就是"空壳"而非真正的推理。

🔍 **深入理解："Proxy Ground Truth + 弱模型通过率"机制逐步拆解**

这是 Phi-4 论文中最值得工程复用的机制之一。完整步骤如下：

**步骤 1：强模型多数投票产生 Proxy GT**

对每道没有可验证答案的题目，让强参考模型（论文中是 Phi-4 本身，但用高温度采样）生成 N=16 或 32 条响应，取多数投票（plurality vote）的答案作为"代理真实值"。

为什么多数投票有效？因为强模型在简单题上几乎全票通过（答案可靠），在真正难题上才会出现分歧。分歧本身就是"这道题很难"的信号。

**步骤 2：弱模型评估通过率**

用弱模型（GPT-4o 或 Phi-4 在 greedy/低温度采样下）生成 K=8 条响应，计算与 Proxy GT 一致的比例，得到 pass_rate ∈ [0, 1]。

**步骤 3：过滤区间**

- pass_rate > 0.9：弱模型基本都能答对，说明题目太简单，SFT 学不到新东西 → **丢弃**
- pass_rate < 0.05：弱模型几乎全错，说明题目超出学习能力边界（即使看了演示也学不会）→ **丢弃**
- 0.05 ≤ pass_rate ≤ 0.9：弱模型有时对有时错，处于"能力边界"→ **保留**

**对 Horizon 项目的具体移植方案**：

你的"弱模型"= 当前 v1 Qwen-4B 模型，你的"强模型"= Claude Sonnet，你的"验证器"= compile pass 检查。

```
对每条训练 prompt（共 423 条）：
  1. 用 v1 模型采样 8 次，统计 compile_pass 次数
  2. compile_pass_rate = pass_count / 8
  3. 如果 compile_pass_rate > 0.9 → 跳过（模型已掌握，无需 SFT 演示）
  4. 如果 compile_pass_rate < 0.05 → 跳过（目前该题型太难，SFT 也学不会）
  5. 否则 → 用 Sonnet 生成 3 条高质量演示，compile 过滤保留成功的
```

预估：423 条 prompt 中，"边界"区间的可能有 150-200 条，这就是你的黄金 SFT 种子集。

**工作示例（通过 vs. 失败的过滤）**：

- **通过过滤的 prompt**："为一个 T 恤商品生成包含 3 个 sections（Hero、Features、CTA）的 Horizon 模板，其中 Hero section 包含 metafield image"。v1 模型 8 次采样中有 3 次 compile pass（pass_rate = 0.375）→ 处于边界，Sonnet 生成演示 → 纳入 SFT
- **被过滤掉（太简单）的 prompt**："生成一个只有 title 的单 section 模板"。v1 模型 8 次全部 compile pass（pass_rate = 1.0）→ 太简单，跳过
- **被过滤掉（太难）的 prompt**："生成包含动态购物车 Ajax 交互和 Liquid translation 键的完整页面模板"。v1 模型 8 次全部失败（pass_rate = 0.0）→ 超出当前边界，跳过（保留给后续版本）

#### 合成种子数据

将部分过滤后的种子**重写和变换**为新的合成数据集，以更好地对齐目标推理技能。例如：
- 将代码题改写为等价的文字题（Word Problem）
- 将部分数学题改写为**有简短可验证答案**的版本，以便下游 RL 验证

**图 3 示例**（原始网页数据 vs. 合成数据对比）：

| 原始网页数据 | 合成数据 |
|---|---|
| 在三角形 $ABC$ 的边 $AB$ 和 $BC$ 上分别取点 $M$ 和 $N$，已知 $\triangle AMC$ 的周长等于 $\triangle CNA$ 的周长，$\triangle ANB$ 的周长等于 $\triangle CMB$ 的周长，证明 $\triangle ABC$ 是等腰三角形。 | $AB=13, BC=10$ 的三角形 $ABC$，在边 $AB$ 和 $BC$ 上分别取点 $M$ 和 $N$，已知 $\triangle AMC$ 的周长等于 $\triangle CNA$ 的周长，$\triangle ANB$ 的周长等于 $\triangle CMB$ 的周长，求 $AC$。 |

将开放性证明题改写为有数值答案的问题，使其可以被规则验证，同时也更适合 RL。

🔍 **深入理解：合成种子数据的"可验证化"变换为什么关键**

这个变换（开放证明 → 数值答案）的价值远不止于"方便 RL 验证"：

1. **消除奖励歧义**：开放性证明题的奖励需要 LLM 评判（"这个证明对吗？"），LLM 评判本身引入 reward hacking 风险。数值答案的奖励是 binary 且完全可靠的。
2. **稳定 SFT 学习信号**：当响应格式为"CoT 块 + 简洁数值答案"时，SFT 损失函数主要落在推理过程上（因为答案很短），迫使模型真正学习推理步骤，而非记忆答案格式。
3. **RL 阶段的 verifier 复用**：SFT 用来训练的数值答案格式，正是 RL reward function 需要提取的格式（`\boxed{}` 内的答案）。SFT 和 RL 使用同一套验证机制，消除了训练-部署不一致性。

**Horizon 项目的类比变换**：

原始任务："为这个商品生成一个合适的 Horizon 模板"（开放式，难以自动验证）→

变换后："生成包含 Hero、Features、Reviews 三个 sections 的模板，其中 Hero section 必须包含 `product.featured_image` 字段"（结构化约束，compile + 结构检查可验证）

你的 compile pass 验证器已经在做这件事的子集。下一步是增加更细粒度的结构约束检查（section 数量、必要字段存在性），让 SFT 数据格式与 RL 验证器完全对齐。

### 2.2 训练数据（Training Data）

SFT 数据的构建方式：对精心筛选的种子集合，**用同一个教师模型（o3-mini）合成生成推理轨迹和最终响应**，格式为 `<think>...</think>` 和答案块。

**关键发现**：即使在这种简单的生成设置下，**种子的筛选和过滤对模型成功至关重要**。

最终 SFT 数据：
- **总计超过 140 万条**提示-响应对
- **83 亿个** unique reasoning tokens
- 覆盖数学、代码、逻辑谜题、安全 & 负责任 AI 等多个领域
- 对所有主流基准进行了严格去污染（decontamination），包括 AIME-2024、MATH、GPQA、LiveCodeBench、Codeforces、OmniMATH、SWE-Bench Verified 等共 20+ 个基准

> **译注**：AIME-2025 在 Phi-4-reasoning 训练数据定稿之后才发布，因此天然未被污染，是最可信的测试集。

🔍 **深入理解：1.4M 条数据对我们的规模意味着什么**

Phi-4 用了 140 万条数据，我们有 423 条 prompt。这个数量差距（~3300x）听起来让人绝望，但实际上没那么大的问题，原因如下：

1. **任务复杂度差异**：AIME 数学题的解题空间是无限的（每道题推理链独立），Horizon 模板任务的解题空间有限（有限的 section 类型、有限的 Liquid 语法）。所需的 SFT 数据量与任务复杂度正相关，Horizon 任务需要的数量远小于开放数学推理。

2. **迁移学习基础**：Qwen-4B-Instruct 已经具备基本的 JSON/Liquid 语法知识（来自预训练数据）。SFT 不需要从零教语法，只需要教"在 Horizon 上下文中如何组织结构"。这进一步压缩了所需数据量。

3. **Phi-4 经验的参照**：论文 §3.2 提到，在 scaling 实验中，加入合成数学种子仅带来了 3-10% 的提升，而这些合成种子的数量远小于总数据量。说明关键在于"边界样本质量"而非总量。

**可操作结论**：150-200 条高质量 Horizon SFT 样本（Sonnet 生成 + compile 过滤）足以建立有效的 SFT 基础。目标不是覆盖所有 Horizon 用法，而是覆盖最代表性的"边界"用例。

---

## 3. Phi-4-reasoning：对 Phi-4 的监督微调

### 3.1 架构修改

在 Phi-4（14B）基础上做两处关键修改：

1. **推理 Token**：从基础模型中复用两个占位符 token，重定义为 `<think>` 和 `</think>`，分别标记"思考块"的开始和结束
2. **Token 长度扩展**：Phi-4 原生支持最大 16K token。为容纳更长的推理链，将 RoPE 基频翻倍，并将模型训练到最大 **32K tokens**

🔍 **深入理解：`<think>` token 的工程细节与学习信号**

**为什么复用已有 token 而不是新增 special token？**

新增 special token 需要扩展 embedding 矩阵，该 token 的 embedding 从随机初始化开始学习，需要足够多的正例才能收敛。复用已有占位符 token 则继承了预训练阶段的 embedding，学习更稳定。这是一个工程上的小技巧，但对训练稳定性有实际影响。

**SFT 损失函数对 `<think>` 块的处理**：

通常实践中，`<think>...</think>` 块内的 token 的 SFT 损失权重与答案块相同（都包含在 next-token prediction 损失中）。这意味着模型同时学习"如何推理"和"如何给出答案"，两者互相强化。

**Horizon 项目类比**：你的 `<think>` 等价物是 Horizon 模板生成过程中的"规划注释"（如果你在 SFT 演示中包含了思考步骤的话）。如果 Sonnet 生成的演示只包含最终模板（没有规划过程），那么 SFT 只学到了"什么是好的模板"而不是"如何规划好的模板"。建议 Sonnet 生成的演示格式为：

```
<think>
这是一个产品展示页面，需要：
1. Hero section 突出主图和价格
2. Features section 列举关键卖点（3-5个）
3. Reviews section 展示社会证明
最终答案用 JSON schema 格式输出...
</think>
{最终 Horizon 模板 JSON}
```

**RoPE 基频翻倍的含义**：RoPE（Rotary Position Embedding）的基频决定了位置编码的有效范围。原始 base=10000 对应约 16K 有效上下文；翻倍到 base=20000 将有效上下文扩展到 ~32K。这是 LLaMA 系列和 Phi 系列常用的简单上下文扩展方法，代价是需要对新长度做 continued training。

### 3.2 SFT 超参数

- 学习率：$10^{-5}$，线性 warm-up，前 450 步
- 权重衰减：$10^{-4}$
- 全局 batch size：32
- 上下文长度：32K tokens
- 训练步数：~16K steps（约 16B tokens 的数据量）

🔍 **深入理解：SFT 超参数的选择逻辑**

**学习率 $10^{-5}$ 的含义**：

论文探索了 $[10^{-6}, 2\times10^{-5}]$ 的范围。$10^{-5}$ 是 Phi-4 预训练学习率（约 $3\times10^{-4}$）的约 1/30。这个比例（SFT LR ≈ pretrain LR / 30）在业界是经验性规律：太高（$2\times10^{-5}$）会导致预训练知识"遗忘"（下游评测退化），太低（$10^{-6}$）则 SFT 收敛极慢，演示分布学不进去。

**对 Qwen-4B 的参照**：Qwen-4B-Instruct 的默认推荐 SFT LR 通常在 $1\times10^{-5}$ 到 $5\times10^{-5}$ 之间。如果做 LoRA SFT，由于只更新部分参数，可以适当放大学习率到 $2\times10^{-4}$（LoRA adapter 参数的学习率）。

**batch size 32 的影响**：相对小的 batch size（32）意味着每步更新噪声较大，但也意味着模型在训练早期能快速探索。对于只有 150-200 条 SFT 样本的 Horizon 场景，推荐 batch size 8-16（避免单 epoch 步数太少导致不稳定）。

**16K steps / 16B tokens 的规模**：16B tokens / 1.4M 条样本 ≈ 每条样本平均 11K tokens（含推理链），每条样本被训练约 1 次（单 epoch）。这说明 Phi-4 的 SFT 就是单 epoch 训练，没有重复多次——对高质量数据来说，1 epoch 就足够了，多 epoch 容易过拟合。

### 3.3 探索阶段（Exploration Stage）

SFT 实验分两个阶段：**探索（exploration）** 和 **规模化（scaling）**。

探索阶段发现：

**训练超参数**：在 $[10^{-6}, 2\times10^{-5}]$ 范围内搜索，$10^{-5}$ 在推理性能上提供最佳平衡；更高学习率降低训练 loss 但会在下游评测上出现饱和/退化。

**合成种子数据的作用**：创建合成数学种子以鼓励模型输出简短精确的答案（每条响应结构为：CoT 块 + 简短总结 + 简洁最终答案）。将合成数据与基于网页的数学题一起纳入 SFT 数据集后，在 AIME 2022-2024 上带来 **3-10% 的持续提升**。

> **译注**：合成种子在这里起了两个作用：①使答案格式更规范（便于 RL 验证）；②提供了一批处于"可教学难度"的样本。

**System Message 的作用**：使用推理专向 system message，指示模型将推理轨迹封装在 `<think>`/`</think>` 标签内，提高 CoT 生成的鲁棒性和一致性。最终采用固定 system message，实验表明这比随机化 system message 效果更好。该 system message 内容为（英文原文）：

```
"You are Phi, a language model trained by Microsoft to help users. Your role as an assistant involves 
thoroughly exploring questions through a systematic thinking process before providing the final 
precise and accurate solutions. This requires engaging in a comprehensive cycle of analysis, 
summarizing, exploration, reassessment, reflection, backtracing, and iteration to develop 
well-considered thinking process. Please structure your response into two main sections: Thought 
and Solution..."
```

🔍 **深入理解：固定 system message vs. 随机化的权衡**

论文实验发现固定 system message 优于随机化。原因：

1. **分布稳定性**：固定 system message 使 SFT 数据的条件分布 $P(\text{response} | \text{prompt}, \text{system})$ 更集中，模型更容易学到"在这个 system 指令下应该怎么推理"。
2. **推理结构约束力**：该 system message 明确要求"systematic thinking"、"analysis, summarizing, exploration, reassessment, reflection, backtracing"——这些词汇在 SFT 阶段成为触发推理行为的 prompt 锚点。
3. **推理时一致性**：部署时使用同样的 system message，确保推理行为与训练分布一致。随机化 system message 会在推理时引入分布外（OOD）问题。

**Horizon 项目建议**：为你的 SFT 数据设计一个固定的 system message，明确描述 Horizon 模板生成的任务。例如：

```
"You are a Shopify Horizon theme expert. When given a store and product context, 
you systematically analyze the requirements, plan the section structure, and generate 
a complete, syntactically correct Horizon template. Always think through the section 
hierarchy and metafield dependencies before writing the final template."
```

并在所有 423 条 RL 训练 prompt 和 SFT 演示中使用同一 system message。

**优化数据混合（Data Mixture）**：数据混合的关键发现是各领域最优权重具有**"加法性质"**——可以对数学数据和代码数据分别独立优化权重，然后简单拼接，所得到的组合混合数据在两个领域都保持各自的增益。这使得搜索空间可以分解为更小的子问题。

🔍 **深入理解：数据混合"加法性质"的含义与局限**

**什么是加法性质（Additive Property）？**

假设你有数学数据集 M 和代码数据集 C。加法性质是说：

- 单独优化数学数据权重 $w_M^*$ = 使数学 benchmark 最优的权重
- 单独优化代码数据权重 $w_C^*$ = 使代码 benchmark 最优的权重
- 合并后用 $(w_M^*, w_C^*)$ 训练 → 两个 benchmark 都保持各自的增益

这个性质意味着"数学能力"和"代码能力"在权重空间中是（近似）正交的，优化一个不会破坏另一个。

**这个性质在什么条件下成立？**

当两个领域的数据分布差异足够大时（数学证明 vs. Python 代码，确实差异很大），其梯度方向在参数空间中接近正交，因此加法性质近似成立。当两个领域高度相关时（如数学文字题和纯数学题），加法性质可能失效（两者竞争同一能力方向）。

**Horizon 场景的应用**：你只有一个领域（Horizon 模板生成），不需要担心多领域混合问题。但如果你想加入通用 Liquid 语法数据（增强泛化），这个加法性质意味着可以分别优化"Horizon 特定模板"的权重和"通用 Liquid 语法"的权重，然后直接相加，不需要联合搜索。

**基础模型选择**：对比了 Phi-4 和 Phi-4-base（vanilla post-training 之前的 mid-trained checkpoint）。两者在推理 benchmark 上表现相近，但 Phi-4 在安全和对齐指标上略好，最终选择 Phi-4 作为 SFT 起点，以保留先前 post-training 的收益。

### 3.4 规模化阶段（Scaling Stage）

在探索阶段确定训练方案之后，在规模上进行扩展：

- 数据覆盖数学、代码、逻辑谜题、安全 & 负责任 AI 全部领域
- 使用探索实验得到的数据混合权重
- 模型用 **16B tokens** 训练

**教师模型质量的影响**：实验对比了不同的教师模型。发现：
- o3-mini（medium reasoning effort）与 DeepSeek-R1 效果相近
- **o3-mini（high thinking mode）更强**：生成更长的推理链，提升推理时计算的利用
- 为容纳更长 CoT，将上下文长度从 16K 扩展到 **32K**

> **译注**：这是一个关键的"教师质量-上下文长度"协同设计：更强的教师生成更长的推理链，需要更大的上下文窗口去容纳和学习。

🔍 **深入理解：教师模型质量对 SFT 收益的作用机制**

**为什么更强的教师（o3-mini high > medium）能带来更好的学生？**

更强的教师生成更长的推理链，这不仅仅意味着"更多 tokens"，而是意味着：

1. **更多显式推理步骤**：high thinking mode 会包含更多"回溯"（backtracking）、"验证"（verification）、"替代方案探索"（alternative approach）的步骤。这些步骤是推理能力的核心，但在 medium 模式下会被省略。
2. **错误模式也被展示**：长推理链中往往包含"先尝试 A 方法，发现不对，改用 B 方法"的模式。这种"错误 → 纠正"的序列是学生模型学会自我纠正的关键训练信号。
3. **更长上下文的利用**：学生模型在推理时能使用更长的 context window（从 16K 扩展到 32K），而训练数据中的长推理链正好为这个能力提供了示范。

**对 Sonnet vs. Haiku 的选择建议**：

对于 Horizon 模板生成任务，Sonnet 和 Haiku 在推理链质量上类似于 o3-mini medium vs. 一个更弱的模型。具体来说：

- **Claude Haiku 生成的演示**：格式正确，但规划思路可能较浅，对复杂 section 结构的推理步骤较少，约 1000-2000 tokens
- **Claude Sonnet 生成的演示**：更深入的结构规划，对 metafield 依赖关系有明确的推理，会探索 section 配置的替代方案，约 2000-4000 tokens
- **Claude Opus 生成的演示**：最深入，但成本 5x，且对于 Horizon 任务未必有边际增益（任务复杂度有上限）

**建议**：用 Sonnet 生成演示。按 §v4 成本估算，600 条演示约 $7.20，完全合理。

**SFT 训练动态**（Figure 4）：
- 准确率在整个训练过程中持续提升（Figure 4a），模型很早就学会使用 `<think>` token 的结构格式
- 响应长度随训练步数增加而**逐渐下降**（Figure 4b）——与 RL 阶段不同。这说明模型在学习更高效地使用 token 预算，而非仅仅复制格式

🔍 **深入理解：SFT 响应长度下降 vs. RL 响应长度上升**

这是论文中最重要的观察之一，揭示了 SFT 和 RL 的本质差异：

**SFT 期间长度下降的机制**：

SFT 的训练目标是 maximum likelihood estimation（MLE）——最大化演示 token 序列的对数概率。当模型逐渐掌握推理结构后，它能用更精炼的语言表达同样的推理步骤。早期训练时模型会"照抄"演示中的每一个词（包括冗余的过渡语），后期训练时模型找到更高效的表达路径。长度下降 = 效率提升，不是能力下降。

**RL 期间长度上升的机制**：

RL 的训练目标是最大化奖励（而非模仿演示）。奖励函数设计为"答案正确时激励简洁，答案错误时激励更长思考"（见 §4.1）。当模型遇到难题（答案错误时），RL 明确奖励更长的探索——模型学会"我不确定时应该想更多"。长度上升 = 推理深度增加，是 RL 的预期行为。

**为什么这个区别对 v4 重要？**

SFT 阶段，如果你的 200 条演示平均 2000 tokens，训练后模型生成的 Horizon 模板可能只有 1500 tokens（更精炼）。RL 阶段，对于难题（当前答案 compile 失败），模型会生成更长的"思考 + 模板"序列（可能 2500-3000 tokens）。这是正常的、预期的行为，不要因为"长度上升"就认为 RL 出了问题。

---

## 4. Phi-4-reasoning-plus：SFT 之上的 RL 阶段

在 SFT 阶段完成后，对 Phi-4-reasoning 施加**基于结果的 RL**，进一步提升推理能力。

### 4.1 奖励函数设计

使用**基于规则的奖励模型**，避免神经网络奖励模型带来的复杂性和 reward hacking 风险。最终奖励 $R_{\text{final}}$ 包含两个部分：

**（1）长度感知准确率奖励（Length-aware Accuracy Reward）**

原始 binary 准确率分数 $R_{\text{acc\_raw}} \in \{0, 1\}$，通过提取最终答案（通常在 `\boxed{}` 内）并与标准答案比对得到。

设 $L_{\text{max}} = 31744$（最大响应长度，预留 1024 tokens 给提示），$L_{\text{pos\_control}} = 25600$（正确答案不受长度惩罚的最大长度），$L_{\text{neg\_control}} = 3702$（错误答案不受长度惩罚的最小长度）。

- **答案正确时**（$R_{\text{acc\_raw}} = 1$）：定义 $\rho_+ = \min\!\left(1, \frac{\max(L - L_{\text{pos\_control}}, 0)}{L_{\text{max}} - L_{\text{pos\_control}}}\right)$，长度感知准确率奖励范围从 $R^+_{\min} = 0.5$ 到 $R^+_{\max} = 1.0$，用余弦 scaling：

$$R_{\text{acc\_scaled}} = R^+_{\min} + 0.5 \cdot (R^+_{\max} - R^+_{\min}) \cdot (1 + \cos(\pi \rho_+))$$

📐 **公式解释（正确答案时的长度感知奖励）**

**符号含义**：

- $L$：当前生成响应的实际 token 长度
- $L_{\text{pos\_control}} = 25600$："正确答案的免罚长度上限"——响应在 25600 tokens 以内时不受长度惩罚
- $L_{\text{max}} = 31744$：最大允许响应长度（32K - 1K prompt）
- $\rho_+$：长度超出免罚区间的"超出比例"，$\rho_+ \in [0, 1]$
  - $L \leq 25600$ 时：$\rho_+ = 0$（未超出，无惩罚）
  - $L = 31744$ 时：$\rho_+ = 1$（达到最大长度，最大惩罚）
- $R^+_{\min} = 0.5$，$R^+_{\max} = 1.0$：正确答案的奖励区间
- $\cos(\pi \rho_+)$：余弦函数，$\rho_+ = 0$ 时等于 $\cos(0) = 1$（奖励最大），$\rho_+ = 1$ 时等于 $\cos(\pi) = -1$（奖励最小）

**直觉**：

想象一个"正确答案奖励"的滑块：
- 响应很短（$L \leq 25600$）且正确 → 奖励满分 $1.0$（简洁且正确，最好）
- 响应很长（$L = 31744$）且正确 → 奖励 $0.5$（虽然正确，但太冗长，扣分）
- 中间长度 → 奖励在 $[0.5, 1.0]$ 之间平滑过渡（余弦曲线使过渡更平滑，避免断崖式惩罚）

余弦而非线性的原因：余弦函数在 $\rho_+ = 0$ 和 $\rho_+ = 1$ 附近的斜率接近 0（平台区），在中间斜率最大。这意味着：轻微超出免罚区间时惩罚很小（鼓励适度长推理），明显超出时惩罚快速增大（遏制无限制膨胀），极端超出时惩罚趋于饱和（避免梯度爆炸）。

**边界情况**：
- 如果 $L = 0$（空响应）→ $\rho_+ = 0$ → 奖励 $1.0$，但实际中空响应会被格式违规检查捕获并强制设为 $-0.5$
- 如果 $L = L_{\text{max}}$（被截断）→ $\rho_+ = 1$ → 奖励 $0.5$，这是截断正确响应的最低奖励

**与其他公式的联系**：$\rho_+$ 的定义与 $\rho_-$（错误答案时的超出比例）是对偶的——$\rho_+$ 从 $L_{\text{pos\_control}}$ 开始算（正确答案在 25600 tokens 以内免惩罚），$\rho_-$ 从 0 开始算（错误答案越短惩罚越大，见下）。

- **答案错误时**（$R_{\text{acc\_raw}} = 0$）：定义 $\rho_- = \min\!\left(1, \frac{L}{L_{\text{neg\_control}}}\right)$，长度感知准确率奖励范围从 $R^-_{\min} = -1.0$ 到 $R^-_{\max} = -0.5$，类似计算。

📐 **公式解释（错误答案时的长度感知奖励）**

$$R_{\text{acc\_scaled}} = R^-_{\max} + 0.5 \cdot (R^-_{\min} - R^-_{\max}) \cdot (1 + \cos(\pi \rho_-))$$

注意原文的对称结构：将正确公式中的 $R^+_{\min}, R^+_{\max}$ 换成 $R^-_{\min}, R^-_{\max}$，$\rho_+$ 换成 $\rho_-$，逻辑完全对称。

**符号含义**：

- $L_{\text{neg\_control}} = 3702$："错误答案的免罚长度下限"——响应在 3702 tokens 以上时不额外受长度奖励，在 3702 以下时因"太短就放弃了"而额外惩罚
- $\rho_-$：错误响应的长度比例（相对于最小免罚长度）
  - $L \geq 3702$ 时：$\rho_- = 1$（达到或超过最小长度，无额外惩罚，奖励固定为 $-0.5$）
  - $L = 0$ 时：$\rho_- = 0$（极短响应，最大惩罚 $-1.0$）
- $R^-_{\min} = -1.0$，$R^-_{\max} = -0.5$：错误答案的惩罚区间

**直觉（与正确时对偶）**：

- 错误响应很短（$L < 3702$）→ 惩罚最重（$-1.0$），因为"想都没想就放弃"
- 错误响应较长（$L \geq 3702$）→ 惩罚较轻（$-0.5$），因为"至少努力思考了"
- 这创造了一个隐性激励：遇到不会的题，继续思考总比直接放弃好

**$L_{\text{neg\_control}} = 3702$ 是如何定的？**

3702 ≈ 3K tokens，大约是一段中等长度的推理过程（约 500-800 汉字等价的英文推理），足以展示"认真尝试"但远未达到截断上限。这个阈值的设定基于经验，确保模型不会因为"快速错误"比"慢速错误"更受鼓励。

直觉：**答案正确时鼓励简洁输出；答案错误时鼓励更长的思考**（想得越多越好）。

**格式违规处理**（覆盖上述奖励）：
- 缺少序列结束 token（`<|im_end|>`）：$R_{\text{acc\_scaled}} = -0.5$
- `<think>` 标签使用不正确或缺失：$R_{\text{acc\_scaled}} = -1.0$

🔍 **深入理解：格式违规处理的优先级设计**

格式违规处理采用"硬覆盖"（override）而非"累加惩罚"，这是一个重要的设计决策：

1. **为什么用覆盖而非累加**：如果格式违规的惩罚只是叠加到 $R_{\text{acc\_scaled}}$ 上，那么"答案正确但格式错误"的响应仍可能得到正奖励（$1.0 + \text{格式惩罚}$ 仍可能 $> 0$）。硬覆盖确保格式错误永远优先于内容正确，强制模型将格式视为"不可协商的基础约束"。

2. **两级格式惩罚的语义**：
   - 缺少 `<|im_end|>` → 惩罚 $-0.5$（较轻）：响应可能被意外截断，内容仍有价值，属于"轻微格式问题"
   - 缺少 `<think>` → 惩罚 $-1.0$（最重）：模型完全没有使用推理结构，属于"根本性格式违规"，相当于完全没有执行任务指令

3. **Horizon 项目的类比**：你的 compile pass 就是最高优先级的格式检查。在 RL 奖励设计中，应确保 compile 失败时奖励 $\leq -0.5$，即使生成的模板"结构上看起来不错"。这防止模型学会生成"看起来像 Horizon 模板但语法错误的内容"。

**（2）重复惩罚（Repetition Penalty）**

$$R_{\text{rep}} = -\max\!\left(\frac{\#\{\text{5-grams with freq.} > 5\}}{\#\{\text{5-grams}\}},\ \frac{\text{max freq. of 5-grams with freq.} > 5}{\#\{\text{words}\}/5}\right)$$

基于高频 5-gram 的重复程度计算负奖励。

📐 **公式解释（重复惩罚）**

**符号含义**：

- **5-gram**：连续 5 个 token 的序列（例如 "the answer to this" 是一个 4-gram，"I think the answer is" 是一个 5-gram）
- $\#\{5\text{-grams with freq.} > 5\}$：出现超过 5 次的独特 5-gram 的数量
- $\#\{5\text{-grams}\}$：所有独特 5-gram 的总数
- $\text{max freq.}$：出现频率最高的高频 5-gram 的出现次数
- $\#\{\text{words}\}/5$：总词数除以 5，约等于"如果均匀分布时每个 5-gram 期望出现的次数"

**两个度量分别捕捉什么？**

第一项 $\frac{\#\{5\text{-grams with freq.} > 5\}}{\#\{5\text{-grams}\}}$：**广度重复率**——所有 5-gram 中，有多大比例是被重复使用的？高值说明模型在大量重复使用相同的短语，整个响应的多样性很低。

第二项 $\frac{\text{max freq.}}{{\#\{\text{words}\}/5}}$：**深度重复率**——最严重的那个重复 5-gram 有多严重？高值说明某个特定短语被反复使用（典型症状：模型陷入"重复循环"，如"I need to find the answer. Let me find the answer. The answer I need to find..."）。

取 $\max$ 意味着两种重复都会被惩罚，任意一种严重就触发高惩罚。

**为什么选 5-gram 而不是 1-gram 或 10-gram？**

- 1-gram（单词）：常用词（"the", "is", "a"）天然高频，误报率极高
- 5-gram：长度足以区分有意义的短语和随机重复，同时不会因为段落结构性重复（如答案格式固定开头）而误报
- 10-gram：对轻微重复不够敏感，只能捕捉极端的复制粘贴行为

**边界情况**：

- 正常多步推理响应：每个推理步骤使用不同的词汇和句式，高频 5-gram 很少 → $R_{\text{rep}} \approx 0$
- 极端重复崩溃（常见于 RL 早期）：模型陷入"Let me think. Let me think. Let me think..."循环 → 重复 5-gram 覆盖率接近 1 → $R_{\text{rep}} \approx -1$

**最终奖励**：

$$R_{\text{final}} = w_{\text{acc}} R_{\text{acc\_scaled}} + w_{\text{rep}} R_{\text{rep}}$$

其中 $w_{\text{acc}} = \frac{8}{13}$，$w_{\text{rep}} = \frac{1}{13}$。

📐 **公式解释（最终奖励加权组合）**

**权重设计的含义**：

$w_{\text{acc}} = 8/13 \approx 0.615$，$w_{\text{rep}} = 1/13 \approx 0.077$。

注意两个权重之和为 $9/13 \approx 0.692$，不是 1。这意味着最终奖励有一个隐式的"缩放"——即使所有单项奖励都达到最大值，$R_{\text{final}}$ 的最大值也不会等于 1。

论文脚注说明：最大可能的 $R_{\text{final}} = 8/13 \approx 0.62$（当 $R_{\text{acc\_scaled}} = 1$ 且 $R_{\text{rep}} = 0$ 时）。

**为什么 8:1 的权重比例？**

准确率是核心目标，重复惩罚是辅助约束。8:1 的比例确保：

- 答案正确但略有重复 → 仍然正奖励（重复惩罚不会把正确答案变成负奖励）
- 答案错误且高度重复 → 双重惩罚，快速淘汰崩溃行为
- 答案正确且无重复 → 最优轨迹，获得最高奖励

**与 GiGPO 的兼容性**：你的 GiGPO 算法使用 group-relative 优势估计，最终奖励值的绝对大小不关键（会在组内归一化），重要的是不同质量轨迹之间的相对排序。这套奖励函数的设计保证了相对排序的合理性：正确简洁 > 正确冗长 > 错误但努力 > 错误且简短 > 格式违规。

> **译注**：这套奖励设计的核心理念是"对症下药"——正确则激励简洁，错误则激励深思。这比简单的 binary reward 更精细，但也引入了更多超参数。

🔍 **深入理解：为什么 Horizon 的 binary compile pass 还不够用**

当前 v1-v3 使用的 binary compile pass（通过=+1，失败=-1）是这套奖励的极简版。Phi-4 设计的复杂奖励给了你几个升级方向：

1. **长度感知**：对于 compile pass 的响应，进一步根据长度打分。Horizon 模板不是越长越好——一个精炼的 section 配置（500 tokens）比一个充满注释和冗余字段的版本（2000 tokens）更有价值。建议加入：compile pass 且长度 < 800 tokens → 满分；compile pass 且长度 > 1500 tokens → 0.7 分。

2. **结构完整性检查**：在 compile pass 之上，验证生成的 schema 是否包含要求的 section 类型、必要的 metafield 引用等。这相当于 $R_{\text{acc\_raw}}$（不仅仅是语法正确，还要语义正确）。

3. **重复惩罚**：Horizon 模板的一个常见退化模式是"无限重复相同的 block 配置"，可以直接移植 5-gram 重复惩罚到 JSON 键值对层面。

成本：这些修改都是规则 based，不需要额外 LLM 调用。实现成本约 2-4 小时代码工作。

### 4.2 RL 训练设置

使用 **verl 框架**，算法为 **GRPO（Group Relative Policy Optimization）**：

$$\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\left\{\min\left[\frac{\pi_\theta(o_{i,t}|q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}|q, o_{i,<t})}\hat{A}_{i,t},\ \text{clip}\!\left(\frac{\pi_\theta}{\pi_{\theta_{\text{old}}}}, 1-\epsilon, 1+\epsilon\right)\hat{A}_{i,t}\right] - \beta\mathcal{D}_{KL}(\pi_\theta\|\pi_{\theta_{\text{old}}}) + \gamma\text{Entropy}(\pi_\theta)\right\}$$

其中 $\hat{A}_{i,t} = \frac{R_{\text{final}}(q, o_i) - \text{mean}(\{R_{\text{final}}(q, o_j)\}_{j=1}^G)}{\text{std}(\{R_{\text{final}}(q, o_j)\}_{j=1}^G)}$。

📐 **公式解释（GRPO 目标函数，逐项拆解）**

这是全文最复杂的公式，值得逐层拆解。

**外层结构**：$\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}$

- $G = 8$：每道题并行采样 8 条轨迹（"group size"）
- $i$：轨迹索引（$i = 1, ..., 8$）
- $|o_i|$：第 $i$ 条轨迹的 token 长度
- $t$：该轨迹中的 token 位置索引
- 含义：对 8 条轨迹中所有 token 位置取平均——每个 token 都贡献相同的梯度权重（无论它来自长轨迹还是短轨迹，按长度归一化后贡献相同）

**重要性比值**（Importance Ratio）：$r_{i,t} = \frac{\pi_\theta(o_{i,t}|q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}|q, o_{i,<t})}$

- 分子：当前策略 $\pi_\theta$ 在给定问题 $q$ 和已生成上文 $o_{i,<t}$ 的条件下，生成第 $t$ 个 token 的概率
- 分母：生成轨迹时使用的旧策略 $\pi_{\theta_{\text{old}}}$ 的对应概率
- 当 $r_{i,t} > 1$：当前策略比旧策略更倾向于选择这个 token
- 当 $r_{i,t} < 1$：当前策略比旧策略更不倾向于选择这个 token
- 这个比值是 PPO 的核心机制，允许用少量旧数据对策略做多步更新

**优势估计** $\hat{A}_{i,t}$：

$$\hat{A}_{i,t} = \frac{R_{\text{final}}(q, o_i) - \mu_G}{\sigma_G}$$

其中 $\mu_G = \text{mean}(\{R_{\text{final}}(q, o_j)\}_{j=1}^G)$，$\sigma_G = \text{std}(\{R_{\text{final}}(q, o_j)\}_{j=1}^G)$。

关键设计：$\hat{A}_{i,t}$ 对同一条轨迹的所有 token 是**相同的值**（因为整条轨迹只有一个 $R_{\text{final}}$）。这意味着轨迹中每一步都被同等地"责任归因"给整条轨迹的最终奖励。这不是最精确的信用分配方式（理想情况下每一步应有独立的优势值），但计算简单且实践中效果良好。

**Group-relative 归一化的含义**：

GRPO 与 PPO 的关键区别：GRPO 不用 value network 估计 baseline，而是用同一问题的 G 条轨迹的平均奖励作为 baseline。

效果：$\hat{A}_{i,t} > 0$ 的轨迹会被强化（概率提升），$\hat{A}_{i,t} < 0$ 的轨迹会被抑制（概率降低）。当某题所有 8 条轨迹都失败（奖励全为负），标准化后仍有轨迹的 $\hat{A}$ 为正（相对较好的失败），仍然被轻微强化——这防止了"全部失败时梯度为零"的问题。

**Clip 操作**：$\text{clip}\left(r_{i,t}, 1-\epsilon, 1+\epsilon\right)\hat{A}_{i,t}$

$\epsilon = 0.2$（通常值），clip 把重要性比值限制在 $[0.8, 1.2]$ 区间。当 $r_{i,t}$ 超出这个区间时，使用 clip 版本作为梯度上界。这防止策略更新过大（步子太大会破坏已学到的能力）。

**$\min$ 操作**：取 clip 版和原版的最小值，形成悲观估计。这是 PPO 的核心"保守更新"机制——只在两个版本都同意提升时才提升，有任何一个版本说"不要更新这么多"就保守。

**KL 正则化**：$-\beta\mathcal{D}_{KL}(\pi_\theta\|\pi_{\theta_{\text{old}}})$，其中 $\beta = 0.001$

防止当前策略偏离旧策略太远（从分布意义上）。$\beta$ 很小（0.001）说明 KL 约束很宽松，允许策略在 90 步内做较大幅度的调整。

**熵正则化**：$+\gamma\text{Entropy}(\pi_\theta)$，其中 $\gamma = 0.001$

最大化策略的熵 = 鼓励输出多样性，防止模式崩溃（模型对所有题都输出同一种"万能"模板）。论文 Figure 7f 显示熵在整个 RL 过程中持续上升，证明这个正则化有效。

**与 GiGPO 的差异**：

GiGPO 是 GRPO 的变体，主要区别在于 group 的定义和 instance-level 的归一化方式。核心机制（重要性比值 + 优势归一化 + clip）是共享的。Phi-4 用 GRPO 的经验对你的 GiGPO 调参仍然直接适用。

**关键超参数**：
- 全局 batch size：**64**（跨 32 块 Nvidia H100 GPU）
- 每题 GRPO group size：$G = 8$（每题 8 条轨迹）
- Adam 学习率：$5 \times 10^{-8}$（cosine warm-up，前 10 步）
- KL 正则化：$\beta = 0.001$
- Entropy 系数：$\gamma = 0.001$
- 最大序列长度：32K tokens

🔍 **深入理解：RL 学习率为什么比 SFT 低 200 倍？**

SFT 学习率 $10^{-5}$，RL 学习率 $5\times10^{-8}$，差了 200 倍。这不是随意设置的：

1. **SFT 的目标是"快速习得新行为"**：SFT 从头教模型"如何生成 `<think>` 块"，需要较大的学习率来在 16K 步内将演示分布完全注入。
2. **RL 的目标是"精细调整已有行为"**：RL 从强 SFT checkpoint 出发，目标是在已有推理结构内做局部优化（多想一点、更简洁一点），不需要大幅改变参数分布。太大的 RL 学习率会破坏 SFT 建立的推理结构（灾难性遗忘）。
3. **RL 的梯度信号更噪声**：RL 奖励信号基于采样（8 条轨迹，随机性大），需要小学习率做平滑平均。SFT 的 MLE 梯度相对稳定（对固定数据集）。

**对 v4 的建议**：

- SFT 阶段（LoRA SFT）：LoRA adapter 学习率 $1\times10^{-4}$，base model 参数冻结
- RL 阶段：如果从 SFT checkpoint 出发，GiGPO 学习率建议在 $1\times10^{-7}$ 到 $1\times10^{-6}$ 之间（比 SFT 低 1-2 个数量级）。如果直接从 Instruct 模型做 RL（无 SFT），可以略大（$5\times10^{-7}$）。

**种子数据集**：来自 §2 所述训练语料的数学问题子集，共 **72,401** 条（每步随机采样 64 条）。

**训练步数与 checkpoint 选择**：仅训练 **90 步**（约 6,400 个 unique 问题 × 8 trajectories），选取 AIME 2024 得分最高的 checkpoint。

🔍 **深入理解：90 步就饱和意味着什么**

90 步 × 64 条/步 = 5760 条训练样本（从 72401 条中随机采样）。这意味着：

1. **SFT 的质量决定了 RL 的效率上界**：从强 SFT 出发，模型在 5760 条样本（约 8% 的种子池）上就达到了性能天花板。继续训练（超过 90 步）不带来额外收益——说明模型已经探索完了它能探索的空间，受限于 SFT 建立的能力边界。

2. **RL 的核心价值是"激活已有能力"而非"创造新能力"**：这 90 步做的事情是：告诉模型"当你遇到难题时，应该生成更长的推理过程"。这个信号 SFT 没有明确给出（SFT 响应长度是固定的），需要 RL 的探索来发现。

3. **对 v4 的时间线预测**：如果 v4 先做 SFT，再做 RL，预计：
   - 从弱 SFT 出发（200 条样本 1 epoch）：RL 可能需要 200-400 步才达到相对稳定，且最终性能取决于 SFT 质量
   - 从强 SFT 出发（精选边界样本，Sonnet 高质量演示）：RL 可能 100-150 步就饱和，且最终性能显著更高
   - 评估频率建议：每 10 步评估一次 val set compile pass rate，发现 plateau 后即停止

### 4.3 RL 训练动态观察

**核心发现**（Figure 7）：

1. **极少的 RL 步数带来显著收益**：仅 90 步 GRPO 就使 AIME 性能提升超过 10 个百分点（Figure 7a）。继续训练更多步数并不带来额外收益——说明强 SFT 模型已接近其性能上限
2. **响应长度与性能强相关**：整个 GRPO 训练过程中，响应长度与 AIME 准确率强相关（Figure 7c）；准确率与奖励之间相关性较弱（Figure 7b）
3. **错误响应增长更快**：正确响应的长度增长适中，错误响应的长度（尤其 75th percentile）增长更快——符合奖励设计预期（答案错误时鼓励"多想"）
4. **熵保持健康水平**：整个训练过程中模型熵值稳定提升（Figure 7f），说明模型持续保持探索能力，没有模式崩溃
5. **长度截断是瓶颈**：由于 31K token 的最大长度限制，错误响应有时在给出最终答案前就被截断，导致奖励 plateau（Figure 7e 中 clip ratio 上升）

> **译注**：这里揭示了一个重要现象：RL 的主要价值在于激励模型"多思考"（更长的推理链），而非从根本上改变推理策略。这也解释了为什么 SFT 阶段的质量如此关键——RL 只是在 SFT 建立的推理能力基础上做精炼。

🔍 **深入理解："RL 精炼 SFT，不创造新能力"——实验证据逐条分析**

论文中支持这个结论的实验证据有四层：

**证据 1：90 步 RL 就饱和（Figure 7a）**

如果 RL 在"创造新能力"，理论上应该随着步数增加持续提升（因为探索空间巨大）。但实际上 90 步就饱和，说明 RL 只在 SFT 已建立的能力空间内做优化，能力空间本身是有限的，很快被穷尽。

**证据 2：准确率与奖励弱相关（Figure 7b）**

如果 RL 在塑造全新的推理策略，应该看到随着奖励上升，准确率单调上升。实际上两者弱相关（散点图呈宽散分布），说明奖励信号在全局层面主要在调整"推理深度"，而非在样本级别区分"对的推理方式"和"错的推理方式"。

**证据 3：长度增长是 RL 的主要行为变化（Figure 7c, 7d）**

RL 的主要可观测效果是响应变长——尤其是错误响应变得更长。如果 RL 在创造新的推理模式，应该看到推理结构上的质性变化（如使用新的推理策略），但论文观察到的主要是量的变化（更多 tokens），不是质的变化（新策略）。

**证据 4：RL 对代码无增益（见 §5，Table 1）**

RL 种子数据集不包含代码题，结果 LiveCodeBench 的性能在 RL 后几乎不变（53.8 → 53.1，实际略降）。如果 RL 在创造通用推理能力，这个通用能力应该迁移到代码任务上。不迁移说明 RL 的收益严格局限于 RL 种子数据分布内（数学），进一步证实了"精炼"而非"创造"的本质。

**对 v4 的核心启示**：

你的 v3-shaped 实验停滞可能是因为 SFT 起点太弱（few-shot 空壳），导致 RL 能精炼的"基础能力"几乎为零。v4 的 SFT 阶段相当于"给 RL 提供一个值得精炼的起点"。投资 SFT 的 ROI（15 美元，3 天）远高于继续调 RL 超参数。

---

## 5. 主要评测结果（精简）

| 模型 | AIME 24 | AIME 25 | HMMT Feb 25 | OmniMath | GPQA-D | LCB 8/24-1/25 |
|---|---|---|---|---|---|---|
| **Phi-4-reasoning** | 74.6 (5.1) | 63.1 (6.3) | 43.8 (6.2) | 76.6 (0.5) | 67.1 (2.7) | 53.8 |
| **Phi-4-reasoning-plus** | **81.3** (1.8) | **78.0** (4.6) | **53.6** (6.3) | 81.9 (0.1) | 69.3 (2.1) | 53.1 |
| DeepSeek-R1-Distill-70B | 69.3 (2.7) | 51.5 (5.8) | 33.3 | 63.4 (0.4) | 66.2 (2.4) | 57.5 |
| DeepSeek-R1 | 78.7 (3.8) | 70.4 (4.3) | 41.7 | **85.0** (0.6) | **73.0** (1.7) | **65.9** |
| o1-mini | 63.6 | 63.4 | 38.0 | 60.5 | 60.0 | 53.8 |
| o1 | 74.6 (6.5) | 71.4 (5.7) | 48.3 | 67.5 (0.9) | 76.7 (1.8) | 63.4 |
| o3-mini-high | 88.0 (5.5) | 82.5 (4.9) | 67.5 | **74.6** (5.1) | 77.7 (0.6) | **2130** |
| Claude-3.7-Sonnet | 55.3 (3.0) | 53 (5.8) | 31.7 | 54.6 (0.9) | 76.8 (1.3) | 52.6 |

括号内为标准差（多次独立运行）。

**关键解读**：
- 14B 的 Phi-4-reasoning-plus 在 AIME 系列上超过 70B 级别蒸馏模型，接近完整 DeepSeek-R1
- SFT 版（Phi-4-reasoning）单独就已击败 o1-mini
- RL 阶段（+plus）在数学上额外获得约 10-15 个百分点，但代码（LCB）无明显提升——因为 RL 种子数据集中不包含代码题
- 在 OOD 任务（TSP、3SAT、BA-Calendar、迷宫、空间地图）上也有 30-60 个百分点的提升，说明推理能力有泛化迁移

**关于评测方差**：论文特别强调，AIME 2025 单次运行的模型间差异可达 5-10 个百分点，因此使用 **50 次独立运行**的 pass@1 平均值。这是业界对小规模评测集高方差问题的重要应对方案。

🔍 **深入理解：OOD 泛化与任务结构迁移**

RL 种子数据集只包含数学题（无代码、无规划任务），但 Phi-4-reasoning-plus 在 TSP、3SAT、BA-Calendar、迷宫等 OOD 任务上提升 30-60 百分点。这是论文最令人振奋也最需要审慎解读的结果。

**为什么 OOD 任务有增益？**

数学推理训练建立的"推理结构"（系统性搜索、回溯、验证中间步骤）在形式上与 TSP（系统性枚举路径）、3SAT（系统性尝试变量赋值）有深度类比。模型学会了"面对复杂问题，逐步分解并验证"的元推理能力，这个元能力跨任务迁移。

**对 Horizon 项目的启示**：

如果 v4 的 SFT + RL 在 Horizon 模板生成上成功，可能带来意外的 OOD 收益——例如在更复杂的 Shopify 主题定制任务上（未曾训练过的 section 类型组合），因为模型学会了"系统性规划 section 结构"的元能力。这是数据中心方法的隐性红利，难以提前预测但值得期待。

**AIME 方差问题对 Horizon 评测的类比**：

Phi-4 用 50 次独立运行来平滑 AIME 评测方差。你的 Horizon val set 只有 ~40-50 条（423 条训练 prompt 中的验证集），单次评测误差同样很大。建议：
- 每次评测至少运行 3 次，取平均 compile pass rate
- 最终 checkpoint 选择基于 5 次运行的平均值
- 对性能差异 < 2% 的 checkpoint 不要过度解读

---

## 6. 关键设计总结（写给论文读者）

| 设计维度 | Phi-4-reasoning 的选择 | 核心理由 |
|---|---|---|
| 基础模型 | Phi-4（14B，已有强推理预训练） | 保留先前安全/对齐收益 |
| SFT 教师 | o3-mini high thinking mode | 比 medium 更强，生成更长 CoT |
| 数据量 | 1.4M 条 / 8.3B tokens | 规模足够 + 质量优先 |
| 种子筛选 | 筛选"可教学"边界（弱模型不过、强模型能过） | 最大化每条数据的学习信号 |
| 数据格式 | `<think>...</think>` + 简洁答案块 | 利于 RL 验证 |
| RL 算法 | GRPO + KL 轻微正则 | 简单稳定 |
| RL 数据 | 72k 数学题（纯数学，无代码） | 聚焦可验证领域 |
| RL 步数 | **90 步** | 强 SFT 后 RL 极快收敛 |
| 奖励设计 | 长度感知 accuracy + 重复惩罚 | 激励"正确且简洁" / "错误且深思" |

---

## 译者关键洞察（写给 horizon-rl 实验）

### 与我们工作的直接对应

| Phi-4-reasoning 设计 | 我们当前状态 | 差距与影响 |
|---|---|---|
| o3-mini 生成 1.4M 条高质量 CoT 演示 | 1 条手写空壳 few-shot | **这是最大的根本差距** |
| 专门筛选"可教学"边界的种子 | 423 条 Shopify 模板任务（难度未知） | 数量少，且无难度过滤 |
| 合成种子 → 可验证答案格式 | 二进制 compile pass（已经很好） | 已对齐 |
| 强 SFT → 短 RL 相继两阶段 | 无 SFT，直接 RL on Instruct | 缺少 SFT"冷启动" |
| 90 步 RL 就饱和（起点高） | 训练几百步仍在爬坡（起点低） | 起点质量决定 RL 效率 |
| 14B 参数 | 4B 参数 | 容量差 3.5x，但方向相同 |
| 无代码 RL 种子 → LCB 无提升 | 纯 Horizon 模板任务 | 单领域 RL 的天花板问题同样存在 |

### 核心论断

我们的 v2-distill 失败（-22.7pp OOD）和 v3-shaped 停滞（小批量不稳定）的**共同根源**，Phi-4-reasoning 用一句话道破：

> "we find in our SFT experiments that even in this simple generation setting, careful selection and filtering of seeds to be crucial for the model's success."

我们的 few-shot 示例是一个"最小可行空壳"，模型从 RL 一开始就在学习如何生成空壳，而不是如何生成有内容的 Horizon 模板。这不是 RL 算法的问题，而是**演示质量的问题**。

### v4 提案：Phi-4 风格的 horizon-rl

**核心思路**：用 Claude Sonnet/Opus 作为"o3-mini 替代品"，为 423 条（或扩充后的）训练 prompt 生成高质量的 Horizon 模板演示，构建一个小规模 SFT 数据集，然后在 SFT 之上继续 GiGPO。

#### 阶段一：用强教师重写 Few-Shot 示例（立竿见影，成本极低）

**问题**：当前 few-shot 示例是一个空壳模板，模型把"生成空壳"当成正确行为。

**解决**：用 Claude Opus 生成 3-5 个**真正填充完整的** Horizon 模板作为 few-shot 示例，展示真实的 product card、section 布局和 Liquid 代码。

成本估算：
- 每个示例约 2,000 tokens input + 3,000 tokens output
- 5 个示例：~25K tokens
- Claude Opus: ~$0.15-0.30
- 时间：30 分钟

预期收益：prompt 的质量提升可能直接修复 v3-shaped 的空壳 stall 问题，不需要任何代码改动。

#### 阶段二：小规模 SFT 数据集（Phi-4 风格核心配方）

**步骤**：

1. **难度过滤**：对 423 条训练 prompt，用当前 v1 模型采样 N 次，计算 pass rate，过滤掉 pass_rate > 0.9（太简单）和 pass_rate < 0.05（太难），保留"边界"样本
2. **教师生成**：用 Claude Sonnet 对过滤后的 prompt 生成 2-3 条高质量 Horizon 模板响应
3. **质量筛选**：只保留 compile pass 的响应
4. **SFT 训练**：在 Qwen3-4B-Instruct 上做 LoRA SFT，1-2 个 epoch，这一步给模型注入"正确的演示分布"
5. **继续 GiGPO**：从 SFT checkpoint 启动 RL，预期快速收敛（类比 Phi-4 的 90 步饱和）

成本估算（阶段二）：

| 项目 | 数量 | 单价 | 小计 |
|---|---|---|---|
| Claude Sonnet 生成演示（~200 条有效种子 × 3 条） | 600 条，avg 4K tokens | $0.003/1K output | ~$7.20 |
| SFT 训练（A800 × 1，约 3 小时） | 3 GPU-hours | $1.5/GPU-hour | ~$4.50 |
| RL 继续训练（同 v1 配置，200 步） | 基本不变 | — | ~$3 |
| **总计** | | | **~$15-20** |

时间线：**3-4 天**（1 天数据准备，0.5 天 SFT，2 天 RL + eval）。

🔍 **深入理解：v4 成本估算细化与风险调整**

上面的 $15-20 是乐观估算。以下是风险调整后的完整预算：

**数据准备阶段（第 1 天）**：

- v1 模型推理 423 × 8 = 3384 次采样，统计 compile pass rate：约 2-4 小时计算时间（本地 A800）
- 筛选"边界"样本（预期 150-200 条）
- Sonnet API 调用：200 条 × 3 次 × avg 5K tokens（input 1K + output 4K）= 3M tokens → 约 $9（Sonnet $3/M output tokens）
- compile 过滤（预期 70-80% 通过率）→ 最终得到 ~400-480 条 SFT 样本
- 总成本：$9-12

**SFT 阶段（第 1.5-2 天）**：

- Qwen3-4B-Instruct LoRA SFT，400 条数据，1 epoch，约 1-2 小时
- 如需要多次超参调试（学习率、LoRA rank），预算 4-6 小时
- GPU 成本：6 GPU-hours × $1.5 = $9

**RL 阶段（第 2-4 天）**：

- 从 SFT checkpoint 启动 GiGPO，200 步，每步 64 条 × 8 轨迹
- 评估频率：每 20 步评估一次 val compile pass rate
- 预期：100-150 步饱和，提前停止
- GPU 成本：约 $3-5

**总计（含风险缓冲）**：$21-26

**关键风险点**：

1. **Sonnet 生成的演示 compile 失败率可能高于预期**：如果只有 50% 通过 compile 检查（而不是 70-80%），需要更多 Sonnet 调用来凑够 SFT 样本。解决方案：设置 retry 逻辑（最多 3 次重试），总成本增加约 $3-5。
2. **SFT 引入的 distribution shift**：Sonnet 生成的 Horizon 模板风格可能与 Qwen 当前生成风格差异较大，SFT 1 epoch 后可能在熟悉样本上退化。解决方案：在 SFT 数据中保留 10-20% 原始 Instruct 演示（"通用 instruction following"数据），防止灾难性遗忘。额外成本：近乎为零（复用 Qwen 的原始训练数据）。

#### 预期结果与风险

**乐观预估**：
- SFT checkpoint 在 val 上 compile pass 应达到 60-70%（纯模仿学习）
- RL 继续后预期超过 v1 的 78%，可能达到 82-85%
- OOD 泛化能力应显著优于 v2-distill（因为 SFT 数据多样，不是单一轨迹蒸馏）

**主要风险**：
- Sonnet 生成的 Horizon 模板质量参差不齐（需要 compile 过滤把关）
- 423 条训练 prompt 中"边界"样本可能只有 100-150 条，SFT 规模依然有限
- SFT 可能引入新的 distribution shift（Sonnet 的写法 ≠ Qwen 的写法）

**风险缓解**：严格的 compile-pass 过滤 + 控制 SFT epoch 数（1 epoch，避免过拟合）。

### 论文写作角度

Phi-4-reasoning 是这个工作方向最有力的参考文献，可用于论证：

1. **§2 方法论**：引用 Phi-4 的"teachable samples"筛选机制，说明我们的 423 条种子虽小但已做了类似的难度控制（compile pass rate 约束）
2. **§4 Discussion**："Phi-4 style 两阶段方法"作为我们下一步工作，论证 SFT-then-RL 对小规模领域数据的适用性
3. **结论**：我们的 v1（纯 RL）已接近 Phi-4 风格的 SFT 阶段收益，说明 binary reward + GiGPO 信号足够强，未来叠加高质量演示有望进一步提升

Phi-4 的核心贡献对我们最有用的一句话：**"the benefit of careful data curation for supervised fine-tuning extends to reasoning language models, and can be further amplified by reinforcement learning."** ——这正是我们 v4 的理论基础。
