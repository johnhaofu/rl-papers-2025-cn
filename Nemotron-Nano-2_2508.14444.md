# NVIDIA Nemotron Nano 2：精准高效的混合 Mamba-Transformer 推理模型

**arXiv**: 2508.14444 · **作者**: NVIDIA · **2025-09-02**

---

## 摘要

我们介绍 **Nemotron-Nano-9B-v2**，一个混合 Mamba-Transformer 语言模型，专为推理工作负载设计，在提升吞吐量的同时达到同尺寸模型中的 SOTA 精度。

Nemotron-Nano-9B-v2 基于 **Nemotron-H 架构**——将传统 Transformer 中大多数自注意力层替换为 Mamba-2 层，从而在生成长推理链时显著提升推理速度。

构建流程分三步：**先预训练一个 12B 基础模型**（Nemotron-Nano-12B-v2-Base），使用 FP8 精度在 20 万亿 token 上训练；**再对齐**；**最后通过 Minitron 策略压缩蒸馏**，目标是在单张 NVIDIA A10G GPU（22GiB bfloat16）上支持 128k 上下文推理。

与 Qwen3-8B 等同尺寸模型相比，Nemotron-Nano-9B-v2 在推理 benchmark 上达到相当或更优精度，同时在 8k 输入 / 16k 输出的推理场景下实现 **最高 6.3 倍吞吐量**。

> 🔍 **深入理解：这篇论文的核心主张**
>
> **为什么 Mamba-Transformer 混合架构在推理场景下有优势？** 推理任务（数学、代码、科学）的核心挑战是需要生成超长 thinking trace——通常 8k-32k 个输出 token。纯 Transformer 的 KV cache 会随序列长度线性增长，导致长序列时显存爆炸、批处理量暴跌。Mamba 的 SSM（状态空间模型）使用固定大小的状态矩阵替代 KV cache，内存占用与序列长度无关，因此在长输出场景下具有天然的吞吐优势。
>
> **与你的 Qwen3-4B 对比**：你在 Horizon 上用的是纯 Transformer 的 Qwen3-4B，受限于 KV cache 的显存压力。Nemotron 的技术路线提供了一个思路：**如果未来要在有限 GPU 上部署更大推理模型，Mamba-Transformer 混合架构是值得关注的替代路线**。
>
> **12B→9B 压缩的工程意义**：NVIDIA 把 12B 模型压缩到 9B 并不是随意的，而是精确计算了在 A10G 22GiB 内存预算下，128k 上下文长度对应的 KV cache 大小，逆推出最大允许的参数量。这种"以硬件约束反推模型架构"的设计哲学，对资源有限的部署场景非常有参考价值。

---

## 1. 引言

NVIDIA Nemotron Nano 2 在 3×-6× 更高吞吐量的同时，在复杂推理 benchmark 上与 Qwen3-8B 持平或超越。

**三个开源检查点**：
- `NVIDIA-Nemotron-Nano-9B-v2`：对齐后的最终推理模型
- `NVIDIA-Nemotron-Nano-9B-v2-Base`：压缩后的基础模型
- `NVIDIA-Nemotron-Nano-12B-v2-Base`：对齐和压缩前的原始基础模型

**预训练数据集**（Nemotron-Pre-Training-Dataset-v1，6T token 以上）也同步开源，包含：
- `Nemotron-CC-v2`：8 个 Common Crawl 快照 + 合成改写 + 15 语言翻译
- `Nemotron-CC-Math-3+`：133B token 数学数据集（Lynx + LLM pipeline）
- `Nemotron-Pretraining-Code-v1`：11 种编程语言，多阶段过滤
- `Nemotron-Pretraining-SFT-v1`：STEM、多语言、学术、推理领域合成 SFT 数据

---

## 2. 预训练

### 2.1 模型架构

Nemotron-Nano-12B-v2-Base 基于 **Nemotron-H 架构**，混合了 Mamba-2、自注意力和 FFN 层。

**层分布模式**（图 2）：
```
[Mamba-2 → FFN] × 3 → [Mamba-2 → Attention → FFN] → [Mamba-2 → FFN] × 6 → ... × 1
```
整个模型约 **8% 的层是自注意力层**，均匀分散在模型中。

**关键架构参数**（表 1）：

| 参数 | 值 |
|---|---|
| 总层数 | 62 |
| 模型维度 | 5120 |
| FFN 维度 | 20480 |
| Query heads | 40 |
| KV heads | 8（GQA） |
| Mamba 状态维度 | 128 |
| Mamba groups | 8 |

**其他设计选择**：无位置编码（不使用 RoPE 等），使用 RMSNorm，FFN 激活函数为 squared ReLU，embedding 和输出层权重分离，无 dropout，线性层无 bias。

> 📐 **公式解释：Mamba-2 层与 Transformer 注意力的本质区别**
>
> **Transformer 自注意力**的 KV cache 内存复杂度：对于序列长度 $L$，需要存储 $O(L \cdot d_{kv})$ 的 cache，批量推理时总显存 $\propto L \times B$（$B$ 为批大小）。
>
> **Mamba-2（SSM）** 的核心递推公式：
>
> $$h_t = A_t h_{t-1} + B_t x_t, \quad y_t = C_t h_t$$
>
> - $h_t \in \mathbb{R}^{d_{state}}$：固定大小的隐状态（本文 $d_{state}=128$）
> - $A_t, B_t, C_t$：由输入动态生成的参数矩阵
> - **关键点**：无论序列多长，$h_t$ 的维度始终是 128，**内存占用恒定，与 $L$ 无关**
>
> **直觉**：Mamba 像一个"压缩的记忆"——它把过去的信息蒸馏进一个固定大小的状态向量，而不像 Transformer 那样保留所有历史 token 的完整表示。代价是：某些需要精确检索特定历史位置的任务（例如"第 3 段第 2 句说了什么"）Mamba 会稍弱于 Transformer。这正是为什么这篇论文**保留了 8% 的注意力层**——用少量 Transformer 层处理需要精确位置检索的场景。
>
> **为什么 8% 是一个合理的比例？** 先前的 Nemotron-H 实验表明，注意力层占比在 7-8% 时能在 KV cache 大小和长上下文性能之间取得良好平衡。

> 🔍 **深入理解：62 层中仅 6 层是注意力层**
>
> 这个设计非常激进。绝大多数当代 LLM（包括 Qwen3-4B）每一层都有注意力。这里 56 层是纯 Mamba（每层 ~1/8 的 KV cache 开销），6 层是注意力（需要 KV cache）。
>
> **吞吐量优势的来源**：假设在 8k 输入 / 16k 输出场景，纯 Transformer 的 KV cache 约需 6-8 GiB（以 8B 参数模型为例），而混合模型只需 ~0.6-0.8 GiB（注意力层只有 6/62）。省出的显存可以容纳更大的批量，batch size 增大直接转化为吞吐量提升——这就是论文中 6.3× 数字的来源。

### 2.2 预训练数据

#### 2.2.1 精选数据

**英文 web 爬取数据**：基于 Nemotron-CC 数据集，更新到 CC-MAIN-2025-13（新增 8 个快照），使用 Qwen3-30B-A3B 进行合成改写。同时纳入 CC-NEWS 数据（截至 2025-04-23）以提升知识截止日期。

**多语言数据**：从 15 种语言的 3 个 Common Crawl 快照提取，语言包括阿拉伯语、中文、丹麦语、荷兰语、法语、德语、意大利语、日语、韩语、波兰语、葡萄牙语、俄语、西班牙语、瑞典语、泰语。使用启发式过滤（无可靠的多语言质量分类器），辅以维基百科和 FineWeb-2。

**数学数据**：这是本文的亮点之一。作者发现现有数学提取工具（OpenWebMath、MegaMath、jus Text 等）**都无法可靠保留数学公式**——会丢弃方程或破坏代码格式。

为此，团队从零构建了新 pipeline：
1. 从 InfiMM-WebMath、OpenWebMath、FineMath、MegaMath 聚合数学相关 URL
2. 用 `lynx` 文本浏览器重新抓取原始 HTML（98 个 Common Crawl 快照，2014-2024）
3. 用 Phi-4（14B）去除样板文字、标准化为 LaTeX、修正公式
4. 用 FineMath 分类器保留高质量文档
5. MinHash LSH 模糊去重，LLM Decontaminator 去污染

结果产出 **133B token（Nemotron-CC-Math-3+）**，高质量子集 **52B token（Nemotron-CC-Math-4+）**，在 MATH-500、HumanEval+、MMLU 等上全面超越先前数学数据集。

**代码数据**：从 GitHub 爬取原始源码，经 license 检测过滤、精确 + 模糊去重（MinHash），并用 OpenCoder 的启发式过滤器去除低价值文件。

#### 2.2.2 合成数据

**STEM 数据**：从 88.6k 题目（GSM8K、MATH、AOPS + Stemez、OpenStax、Open Textbook Library）出发，用 Qwen3-30B-A3B、Qwen3-235B-A22B、DeepSeek-R1、DeepSeek-V3 进行三轮迭代扩题（相似题、更难题、变形题），并用多数投票保留质量最高的解答。

**Math-MIND 数据**（NVIDIA 原创）：以 52B token 高质量数学内容为种子，用 7 种提示模板（Teacher-Student, Debate, Interview 等）生成结构化数学对话，用 Phi-4 处理，生成 **73B token 合成数学语料**，显著优于原版 MIND。

**SFT-style 数据**：在预训练末段加入 SFT 风格数据（已在 SmolLM2 等工作中验证有效），涵盖代码、数学、MMLU-style 选择题和通用指令跟随。

**基础推理 SFT 数据**：针对逻辑推理、阅读理解、分析推理的专项数据，种子来自 LSAT、LogiQA、AQuA-RAT，由 DeepSeek-V3 和 Qwen3-30B 各生成 4B + 4.2B token，并用多数投票过滤。

> 🔍 **深入理解：20T token 预训练的数据策略**
>
> **三阶段课程学习**（图 3）：
> - **阶段 1**（0-60%）：优先多样性——爬取数据占主导（medium + medium-high + high），代码 20%，syn-crawl-high 16.2%
> - **阶段 2**（60-90%）：提升质量——syn-crawl-high 提升到 21%，math 从 3.2% 升至 9.5%，stem-sft 加入 14.5%
> - **阶段 3**（90-100%）：冲刺推理——stem-sft 暴增至 32%，math 11%，code 16%，爬取数据大幅缩减
>
> **直觉**：这类似于人类教育：先博览群书建立通识（阶段 1），再专注理工科（阶段 2），最后密集刷题考前冲刺（阶段 3）。注意阶段 3 的 stem-sft 32% 已经是预训练数据，而不是 SFT 阶段——边界正在变模糊。
>
> **对你的参考价值**：你在 Horizon RL 上训练 Qwen3-4B。这里的数据课程设计表明：**即使在 RL 之前，预训练数据的质量和配比对推理能力的影响远超一般认知**。高质量的 52B token 数学子集 vs 普通 133B token 全量，在下游 benchmark 上有明显差距。

### 2.3 数据混合与顺序

13 种数据类别，基于 Nemotron-CC 质量分级（crawl-medium/medium-high/high/syn-crawl-high），并辅以 math、wiki、code、academic、crawl++、multilingual、synthetic SFT（general-sft/stem-sft/code-sft）。

**多语言消融**（表 2）：四类多语言数据在 Global-MMLU 上的对比显示，DiverseQA-crawl（从英文翻译）平均分 **47.0** 远超 Common Crawl（37.0）和 FineWeb-2（35.1）。

**基础推理 SFT 消融**（表 3）：加入 FR-SFT 数据使 Nemotron-H 8B 的 MMLU-Pro 从 44.24 → **56.36**（+12 分），MATH 提升约 2 分，且 commonsense、code 无损。

### 2.4 FP8 训练配方

采用 **DeepSeek 的 FP8 训练配方**：
- E4M3 格式用于所有张量
- 权重量化块：128×128
- 激活量化块：1×128（tile）
- **关键改动**：模型权重直接保存为 E4M3（不像 DeepSeek-V3 保留 BF16 master weights 中的 optimizer states），支持分布式参数 all-gather 直接在 FP8 进行
- 第一和最后四个线性层保留 BF16（与 Nemotron-H 一致）
- Optimizer states 保留 FP32
- 训练过程中**未出现任何不稳定现象**

> 📐 **公式解释：E4M3 FP8 格式**
>
> 标准 float16 = 1 sign + 5 exponent + 10 mantissa bits，可表示 $\approx \pm 6.5 \times 10^4$
>
> E4M3 FP8 = 1 sign + 4 exponent + 3 mantissa bits，范围 $\approx \pm 448$，精度约 1/8 的 float16
>
> **为什么 FP8 能用于预训练？** 关键是**分块量化**（128×128 的权重块，每块独立计算 scale factor）。本质是把一个大矩阵分成小块，每块内部做局部归一化，防止少数极端值（outlier）破坏整体精度。
>
> **内存节省**：FP8 相比 BF16 减少 50% 显存，对 20T token 的大规模训练意义重大——同样的 GPU 预算可以多训练一倍数据。
>
> **与你的相关性**：vLLM 现在支持 FP8 KV cache 和 FP8 weight，如果未来要在 A10G 上部署推理服务，FP8 是显著提升吞吐量的直接手段。

### 2.5 超参数

| 参数 | 值 |
|---|---|
| 训练 token 数 | 20 万亿（20T） |
| 序列长度 | 8192 |
| 全局 batch size | 768（~6.03M tokens/batch） |
| 学习率调度 | WSD（Warmup-Stable-Decay） |
| Stable 学习率 | $4.5 \times 10^{-4}$ |
| 最小学习率 | $4.5 \times 10^{-6}$ |
| Decay 阶段 | 最后 3.6T tokens |
| Weight decay | 0.1 |
| Adam $\beta_1, \beta_2$ | 0.9, 0.95 |

### 2.6 长上下文扩展

在阶段 3 后，增加 **Phase LC（长上下文连续预训练）**，序列长度扩展至 **524,288（512k）** token，恒定学习率 $4.5 \times 10^{-6}$，共 18.9B token。

**关键发现**：虽然目标上下文长度是 128k，但用 512k 序列长度训练比 256k 或 128k 效果更好（表 4）。直觉是：更长的训练序列能有效降低 Concat & Chunk 算法切割长文档的概率，让模型更好地学习长程依赖。

合成长上下文数据：将学术文档切成 1024 token 的 chunk，随机抽取 10% 送入 Qwen-2.5-72B-Instruct 生成 QA 对，拼接到原文末尾。

### 2.7 基础模型评估结果

表 5 中，**Nemotron-Nano-9B-v2-Base**（9B 蒸馏版）与 Qwen3-8B-Base、Gemma3-12B-Base 对比：

| 类别 | N-Nano-V2 9B Base | Qwen3-8B Base | Gemma3-12B Base |
|---|---|---|---|
| MMLU-Pro | **59.43** | 56.27 | 45.12 |
| GSM8K CoT | **91.36** | 84.00 | 74.45 |
| MATH | **80.50** | 55.40 | 42.40 |
| MATH Level 5 | **63.64** | 29.91 | 17.71 |
| HumanEval+ | **58.50** | 57.55 | 36.68 |
| RULER-128K | **82.22** | — | 80.70 |

> 🔍 **深入理解：9B 蒸馏版为什么比 8B 竞品强这么多？**
>
> MATH Level 5 上 63.64 vs Qwen3-8B 的 29.91——**翻倍**的性能差距不是靠参数多实现的（9B vs 8B 差距微小），而是靠：
> 1. **更好的预训练数据**：133B token 高质量数学数据 + MIND 合成数据
> 2. **更好的老师模型**：蒸馏自 12B 的对齐版本，知识转移效率高
> 3. **课程学习**：阶段 3 末段 stem-sft 32% 的高强度理工科训练
>
> **对你的启示**：如果你在 Qwen3-4B 上做 RL，预训练的数学底子是 RL 能提升多少的上界。RL 本质上是从模型已有能力中挑选和强化正确路径，而不是凭空创造新能力——这就是为什么好的 base model 如此重要。

---

## 3. 对齐训练

### 3.1 后训练数据

SFT 阶段约 **80B token** 的 prompt-response 对，领域分布：

| 领域 | 样本数 |
|---|---|
| Math | 1.5M |
| Coding | 1.1M |
| Science | 2.0M |
| Tool-calling | 400K |
| Conversational | 1.5M |
| Safety | 2K |
| Multilingual（所有领域） | 5.0M |

数学、科学、代码响应使用 DeepSeek-R1-0528 生成；Tool-calling 通过 Qwen3-235B-A22B 模拟三角色对话（User-Agent、Assistant-Agent、API-Server-Agent）构建；多语言数据采用逐行翻译 + 格式强制验证策略。

### 3.2 后训练流程

**三阶段 SFT**（图 4：Base → SFT1 → SFT2 → SFT3）：

- **SFT1**：全量数据 + 约 10% reasoning-off（空 thinking trace）样本，序列拼接到 128k，保留长上下文能力
- **SFT2**：专项修复 Tool-calling（SFT1 的样本拼接破坏了 tool-calling 学习，单独用 tool-calling 数据 + 代表性子集重训）
- **SFT3**：强化长上下文能力，加入 1-2k token 截断推理链数据（保留最终答案），训练预算控制鲁棒性

**IFEval RL**：从 LMSYS Chat 采样 16k 条 prompt，用规则验证器打分，专项提升指令遵循能力。

**DPO**：改善 Tool-calling（BFCL v3 benchmark，多步多轮工具调用），使用 WorkBench 环境（数据库状态比对验证）生成 on-policy 正/负样本对，迭代优化。

**GRPO**：用 HelpSteer3 数据提升整体对话能力（Arena-Hard），同时生成带/不带 thinking 的响应，用 Qwen-based reward model 评分。

**模型融合**：发现推理能力和对话能力存在 trade-off，采用**检查点线性插值**：

$$w_{merged} = (1-\alpha) \cdot w_{reasoning} + \alpha \cdot w_{chat}$$

在 $\alpha \in \{0.1, 0.2, ..., 0.9\}$ 上搜索，**约 0.5 效果最佳**。

### 3.3 对齐后评估（12B 模型，表 8）

| Benchmark | Nemotron-Nano-v2-12B | Qwen3-8B | Qwen3-14B |
|---|---|---|---|
| AIME-2024 | **85.42** | 75.83 | 81.53 |
| AIME-2025 | **76.25** | 69.31 | 66.6 |
| MATH-500 | **97.75** | 96.3 | 96.85 |
| GPQA-Diamond | **64.48** | 59.61 | 64.53 |
| LiveCodeBench | **70.79** | 59.5 | 63.08 |
| IFEval | 89.81 | **89.39** | 91.32 |
| BFCL v3 | **66.98** | 66.34 | 68.01 |
| RULER @ 128k | **83.36** | 74.13 | 73.55 |

### 3.4 推理预算控制

模型支持用户指定 thinking token 预算。实现方式：统计 `<think>` 之后生成的 token 数，达到预算时强制插入 `</think>`。

**两种失效模式及解决方案**：
1. **补偿效应**：模型在 think 被截断时，在最终答案里用更多 token 补偿——通过在 SFT3 加入截断样本解决
2. **"永远在思考"**：强制插入 `</think>` 后模型又生成一个，因为它没有"意识到"思考已结束——截断训练同样修复了这个问题

> 🔍 **深入理解：预算控制训练的工程实现**
>
> **这个功能比看起来要难**。模型在预训练时从未见过"中途被截断的思考链"，所以天然不知道如何在有限 budget 内快速收敛到答案。
>
> 解决方案是：在 SFT3 中加入**约 5% 的截断样本**——将完整推理链截短到 1-2k token，但保留最终正确答案。这相当于让模型学习"用简短思考得出答案"这个技能，而不仅仅是"用完整思考得出答案"。
>
> **对你的 Horizon RL 实验的启示**：你在做 code compilation 任务，reasoning trace 的长度控制可能也是一个值得探索的方向。过长的 trace 不仅浪费推理时间，还可能引入更多错误。是否可以加一个"简洁性奖励"或 trace 长度惩罚？但要注意平衡，参考 ORZ 的结论：过度 reward shaping 可能适得其反。

---

## 4. 剪枝与蒸馏（Minitron 压缩）

### 4.1 压缩目标

12B 模型（bfloat16）需要 22.9 GiB 显存，**超过 A10G 的 22 GiB**，无法直接运行 128k 上下文推理。目标是把模型压缩到 19.66 GiB 以内（22.06 GiB - 5% 框架 buffer - 1.3 GiB vision encoder 预留）。

### 4.2 重要性估计

**层重要性**：逐层迭代删除——临时移除候选层，计算被移除模型与原始模型 logits 的 MSE，选择 MSE 最小的层删除，重复直到目标深度。

**FFN 神经元重要性**：

$$F_{\text{neuron}}^{(i)} = \sum_{\mathbf{B,S}} \delta\left(\mathbf{X}(\mathbf{W}_1^i)^T\right)$$

> 📐 **公式解释：神经元重要性分数**
>
> - $\mathbf{X}$：输入激活矩阵（batch × seq × d_model）
> - $\mathbf{W}_1^i$：FFN 第一个线性层的第 $i$ 行（对应第 $i$ 个神经元）
> - $\delta(\cdot)$：squared ReLU 激活
> - $\sum_{\mathbf{B,S}}$：对 batch 维和 sequence 维求和
>
> **直觉**：一个神经元的重要性 = 它在校准数据集上的平均激活幅度之和。如果一个神经元总是输出接近 0 的值（dead neuron），那它对模型输出几乎没贡献，可以安全删除。
>
> 使用 mean 和 l2-norm 两种聚合方式，1024 个样本的校准集即可完成，无需梯度——计算量极小。

**Mamba 头重要性**：

$$s_d = \left\|\sum_{\mathbf{B,S}} s_{\cdot,d}\right\|_2, \quad f_h = \|s_{h,m_d}\|_2, \quad \mathcal{R}_g = \text{argsort}_{h \in \mathcal{G}_g}(f_h)$$

从 $W_x$ 投影矩阵获取激活分数，在每个 Mamba group 内部按重要性排序，保证 SSM 的 group-aware 语义结构完整。

> 📐 **公式解释：Mamba 头剪枝的 group-aware 策略**
>
> Mamba-2 有 8 个 group，每个 group 内有多个 head。剪枝时不能随意跨 group 删除 head（否则破坏卷积的 group 语义），必须在每个 group 内部独立排序、删低分头。
>
> $\mathcal{R}_g$ 是第 $g$ 个 group 内 head 的重要性排名，优先删除排名靠后的（重要性最低的）head。

**重要发现**：剪 Mamba 头的收益在这个压缩比（<15%）下有限，最终**只剪 FFN 维度和 embedding 维度**，不剪 Mamba 头。

### 4.3 轻量级神经架构搜索（NAS）

**搜索空间**（满足 19.66 GiB 约束）：
- 深度剪枝：从 62 层删除 6-10 层（目标 52/54/56 层）
- Embedding 维度：4480-5120
- FFN 维度：13440-20480
- Mamba 头：112-128

**深度优先**（表 9）：
- 52 层精度 44.92，54 层 47.35，**56 层 51.48**
- 固定深度为 56 层（保留 4 层注意力，维持约 7-8% 注意力比例）

**宽度 + 深度联合剪枝**，Top-3 候选（表 10）：

| 候选 | 层数 | Hidden | FFN | Params | 精度 | 吞吐 |
|---|---|---|---|---|---|---|
| Candidate 1 | 56 | 4480 | 17920 | 8.92B | 59.07 | 161.02 |
| **Candidate 2** | **56** | **4480** | **15680** | **8.89B** | **63.02** | **156.42** |
| Candidate 3 | 56 | 4800 | 14400 | 8.97B | 62.94 | 155.86 |

**选择 Candidate 2**：精度最高（63.02），吞吐合理（156.42 tokens/s/GPU）。

> 🔍 **深入理解：NAS 找到的反直觉结论**
>
> Candidate 2 的 FFN 维度（15680）比 Candidate 3（14400）更大，参数量反而更少（8.89B vs 8.97B），精度却更高（63.02 vs 62.94）。
>
> **为什么？** 因为 Candidate 3 用更大的 hidden dim（4800 vs 4480）来换取更小的 FFN——而 embedding 维度影响的是模型的"表示宽度"，FFN 影响的是"计算深度"。在这个压缩比下，保持较大 FFN（信息变换能力）比保持较大 embedding（表示容量）更重要。
>
> **对你的参考价值**：这个结论提示，当你需要在有限显存下设计/选择模型时，不同维度的剪枝对不同任务类型的影响差异很大。纯推理任务（数学）可能更依赖 FFN 的计算深度，而非 embedding 的表示宽度。

### 4.4 知识蒸馏（KD）

采用 logit-based 蒸馏，**前向 KL 散度**损失（KL divergence from teacher to student），在精度恢复阶段只用蒸馏损失，不用 CE loss。

**最优数据配比**（表 11）：
- 70% Reasoning-SFT + 30% Pretraining = **58.5**（最佳）
- 50/50 = 57.5，90/10 = 57.2

**Reasoning 模型的完整蒸馏流程**（7步）：
1. 深度剪枝到 56 层；KD ~60B tokens @序列长度 8192
2. 宽度剪枝 + KD：~50B tokens @8192 → ~25B @49152 → ~1B @262144
3. DPO（Tool-calling）
4. GRPO（对话能力）
5. KD ~0.4B tokens @262144（修复 RL 后精度下降）
6. RLHF（人类偏好对齐）
7. 步骤 5 和 6 之间进行 0.5 线性插值融合

**Base 模型蒸馏**：
- 深度剪枝 + KD ~120B tokens
- 宽度剪枝 + KD ~360B tokens @8192
- KD ~2.5B tokens @524288（长上下文）

> 🔍 **译者关键洞察：压缩管线的设计哲学**
>
> **观察 1：蒸馏后还要做 RL，RL 后还要做 KD 修复**
>
> 步骤 5（RL 后用 KD 恢复精度下降）是一个重要的工程发现。图 6 清晰显示：GRPO 提升了 BFCLv3 和 IFEval，但 MMLU-Pro 显著下降。这个 "能力跷跷板" 现象在 RL 社区已有共识——RL 在优化特定分布时会挤压其他能力的表达空间。NVIDIA 的解法是用少量（0.4B token）的 KD 来 "修补" RL 造成的遗忘，成本极低但效果显著。
>
> **观察 2：宽度剪枝的安全性高于深度剪枝**
>
> 论文数据（表 9）显示，从 62 层删到 56 层（精度 51.48）已经接近极限，删到 52 层就崩溃（44.92）。相比之下，FFN 从 20480 压到 15680（削减 23%），精度损失可通过蒸馏完全弥补。这意味着：**宽度是压缩安全带**，深度是 **红线**。在有限 GPU 上部署模型时，应优先压缩宽度（FFN, hidden dim），而非层数。
>
> **观察 3：对你的 Qwen3-4B 的直接借鉴**
>
> 如果你未来想将 Qwen3-4B 蒸馏到更小的 Qwen3-2B 用于快速 rollout（参考 MLX Agent RL 性能笔记中提到的 rollout 优化），可以参考这套流程：先做层重要性排序删最不重要的层，再做 FFN 神经元重要性排序削减宽度，用少量数据 KD 恢复精度。完整实现参考 Minitron 论文（Muralidharan et al., 2024）。

---

## 5. 结论

Nemotron-Nano-9B-v2 代表了在消费级 GPU（A10G）上部署高性能推理模型的一个完整工程案例：

1. **架构创新**：Mamba-Transformer 混合（92% Mamba + 8% Attention）从根本上解决长输出场景的 KV cache 瓶颈
2. **预训练工程**：FP8 精度 + 20T token + 三阶段课程学习 + 精心构建的数学/代码数据
3. **对齐完整链路**：SFT×3 → IFEval RL → DPO → GRPO → RLHF → 模型融合
4. **压缩蒸馏**：Minitron 扩展到推理模型（深度+宽度 NAS）→ 12B→9B，在 A10G 128k 上下文推理

最终 Nemotron-Nano-9B-v2 在 A10G 22GiB 内存约束下，以 6.3× 高于 Qwen3-8B 的吞吐量，在主要推理 benchmark 上持平或超越。

---

## 译者关键洞察汇总

**1. Mamba 架构是 RL 推理场景的长期赌注**

当前 RL 推理训练（你的 Horizon 实验、R1-Zero 等）面临的一个核心问题是：模型为了"想得更多"会生成更长的 trace，而更长的 trace 在纯 Transformer 推理时 KV cache 成本呈线性增长。Nemotron 的数据表明，在 8k 输入/16k 输出场景下，Mamba 混合架构能实现 6.3× 吞吐提升——这不是优化技巧，而是架构级的根本优势。

**2. 12B→9B 的压缩路线可以照搬**

NVIDIA 的压缩流程是经过严格消融验证的工程 recipe：层重要性（MSE-based 迭代删层）+ FFN 神经元重要性（activation-based 前向估计）+ 轻量 NAS（候选枚举 + 短期 KD 评估）。如果你在未来需要压缩 Qwen3 系列模型，这套 Minitron 方法已经开源，可直接复用。

**3. 预算控制是 inference-time scaling 的基础设施**

论文中 3.4 节的预算控制训练（5% 截断样本）解决了两个具体的失效模式。这提示：如果你想在 Horizon RL 中实现动态思考链长度（短问题用短 trace，硬问题用长 trace），需要在 SFT 阶段就注入截断样本，而不是在 RL 阶段靠 reward shaping 来强迫。

**4. "RL 造成的遗忘用少量 KD 修复" 这个 trick 值得记住**

GRPO 之后 MMLU-Pro 显著下降，用 0.4B token KD（约总训练的 0.03%）就修复了。这个比例极低，说明遗忘是局部的、可逆的——只需要"提醒"模型回想之前的知识，而不需要完整重训。

---

*本译文基于 arXiv:2508.14444，翻译并精注以服务中文 RL 工程师社区。*
