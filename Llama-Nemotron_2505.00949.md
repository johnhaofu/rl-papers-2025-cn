# Llama-Nemotron：高效推理模型

**arXiv**: 2505.00949 · **作者**: NVIDIA · **2025-09-09**

---

## 摘要

我们介绍 **Llama-Nemotron (LN)** 系列模型——一个开放的**异构推理模型家族**，在提供卓越推理能力的同时兼顾推理效率与企业级开源许可。该系列分三个规格：**LN-Nano (8B)**、**LN-Super (49B)**、**LN-Ultra (253B)**，性能可与 DeepSeek-R1 比肩，同时具备更高吞吐量和更低内存占用。

训练流程包含五个阶段：(1) 神经架构搜索（NAS）压缩架构，(2) 知识蒸馏 + 继续预训练，(3) 监督微调（SFT），(4) 大规模强化学习（RL），(5) 短对齐阶段。

Llama-Nemotron 是**首批开源支持动态推理切换**的模型，用户只需一个轻量系统提示 `"detailed thinking on/off"` 即可在推理模式与普通对话模式之间实时切换。

> 🔍 **深入理解：为什么"动态切换"是一个里程碑？**
>
> 推理模型（如 o1/R1）的长链条思维（CoT）在复杂任务上效果出色，但对简单对话（"帮我改个邮件标题"）是资源浪费——CoT 会让 latency 增加数倍、token 消耗暴增。以前的做法是维护两个独立模型（一个推理、一个指令遵循），或者彻底放弃其中一种能力。LN 证明了一个模型可以通过**系统提示信号**在推理和非推理模式间切换，相当于同一颗大脑既能"深度思考"也能"快速反应"。
>
> **对我们 GiGPO + Qwen3-4B Horizon 的启示**：我们目前的实验是纯推理任务（编译器 binary reward），不需要 toggle。但如果未来要做生产部署，LN 的 SFT 配对数据构造方式（§3.2）——对同一 prompt 分别生成 reasoning on / off 两条 response 并用对应系统提示标记——是实现 toggle 最直接可复用的工程方案。

---

## 1. 引言

大语言模型的发展近年加速，推理模型（OpenAI o1、DeepSeek-R1）开创了**在答题前深度思考**的新范式：长链条推理、自我验证、反思与回溯。这类长响应在 PhD 级 STEM 问题和竞赛数学上取得了前沿水准。

然而，推理能力越强，推理效率（inference efficiency）就越成为部署瓶颈——它不仅是运维问题，更是 agentic pipeline 的核心限制因素。LN 的设计哲学是：**在最高推理性能与最高推理效率之间同时优化**，而不是二选一。

LN 系列的核心贡献：

1. **三档开源模型**：LN-Nano / LN-Super / LN-Ultra，商业许可（NVIDIA Open Model License）
2. **完整后训练数据集**公开（3300 万样本）
3. **训练代码库**公开：NeMo、NeMo-Aligner、Megatron-LM
4. **首个动态推理切换**开源模型

截至 2025 年 4 月，LN-Ultra 是 Artificial Analysis Intelligence Index 上最智能的开源模型（综合 7 项评测：MMLU-Pro、GPQA Diamond、Humanity's Last Exam、LiveCodeBench、SciCode、AIME、MATH-500）。

---

## 2. 构建推理优化模型：NAS + FFN 融合

### 2.1 Puzzle 框架：神经架构搜索

LN-Super 和 LN-Ultra 通过 **Puzzle 框架**（Bercovich et al., 2024）进行推理优化——一种将大型语言模型转化为硬件高效变体的 NAS 框架。

**工作原理（两步流程）**：

**Step 1 — 构造"拼图块"**：从 Llama 3 Instruct 模型出发（LN-Super 用 Llama-3.3-70B，LN-Ultra 用 Llama-3.1-405B），对每个 Transformer 块并行进行*块级局部蒸馏*，构建备选块库。每个备选块在保留原始块功能的同时改善计算属性（延迟、内存、吞吐）。

备选块类型包括：
- **注意力移除（Attention Removal）**：完全省去 Attention 机制，同时降低计算量和 KV cache
- **可变 FFN 维度（Variable FFN）**：FFN 中间维度从原始的 87%、75%、50% 一直压缩到 10%

**Step 2 — 混合整数规划（MIP）组装**：用 MIP 求解器在给定硬件约束（兼容性、最大延迟、内存预算、目标吞吐）下，为每一层选择最优块，拼成完整的异构架构（heterogeneous architecture）。

> 📐 **公式解释：NAS 的本质是约束优化**
>
> 设模型共 $L$ 层，第 $l$ 层有 $K_l$ 个备选块，每个块有质量分 $q_{l,k}$ 和效率代价 $c_{l,k}$（延迟/内存）。NAS 求解：
>
> $$\max_{x_{l,k} \in \{0,1\}} \sum_{l=1}^{L} \sum_{k=1}^{K_l} q_{l,k} x_{l,k} \quad \text{s.t.} \sum_{l,k} c_{l,k} x_{l,k} \leq C,\; \sum_k x_{l,k} = 1 \;\forall l$$
>
> 即：在总代价不超过约束 $C$ 的前提下，选择使总质量最大的块组合，且每层恰好选一个块。这是一个标准的 0-1 背包问题变体，可用 MIP 高效求解。
>
> **为什么要"异构"**：均匀地压缩每一层（如统一缩减到 50% FFN）是次优的——有些层对压缩非常不敏感，有些层是关键瓶颈。NAS 允许前几层保留完整注意力（信息抽取关键），中间层激进压缩，输出层保留质量。

**部署效率目标**：

- **LN-Super（49B，单 H100）**：相比 Llama-3.3-70B-Instruct（TP1）吞吐提升 **5×**；即使 Llama-3.3-70B 用 TP4 最优配置，LN-Super 在 TP1 下仍有 **≥2.17×** 吞吐优势。缓存约束：单 H100 上 FP8 精度下约 300K cached tokens（batch 16 × sequence 18,750）。
- **LN-Ultra（253B，8×H100 节点）**：相比 Llama-3.1-405B-Instruct 延迟降低 **≥1.5×**；加上 FFN Fusion 后最终实现 **1.71×** 延迟改善；FP8 精度支持最多 3M tokens，BF16 支持 600K tokens。

### 2.2 FFN 融合（Vertical Compression）

LN-Ultra 特有的附加压缩技术：**FFN Fusion**（Bercovich et al., 2025）。

Puzzle 移除部分注意力层后，模型中出现连续的 FFN 块序列。FFN Fusion 将这些连续 FFN 块识别并**替换为更少但更宽的 FFN 层**，可并行执行。这减少了顺序步骤数，显著提升计算利用率——在多 GPU 场景下层间通信开销不可忽视时尤为关键。

> 🔍 **深入理解：LN-Ultra 的吞吐-精度 Pareto 优势**
>
> 图 4 的数据极具说服力：在 S1（ISL 500 / OSL 2000，250 并发用户）场景下，LN-Ultra 吞吐约为 DeepSeek-R1 的 **4×**，GPQA-D 准确率高出约 4 个点；在 S2（ISL 5000 / OSL 500）场景下吞吐约为 **1.9×**，精度同样领先。DeepSeek-R1 需要 8×H200，而 LN-Ultra 只需 8×H100，硬件门槛显著更低。
>
> 从 RL 工程角度看：LN-Ultra 能在单 8×H100 节点上运行，意味着我们可以用相同的集群资源既做 RL 训练（Megatron-LM）又做在线推理生成（vLLM），这正是他们在 §5.2 中实现的共址（co-location）策略。

### 2.3 NAS 后训练：知识蒸馏 + 继续预训练

NAS 引入的块级替换会损害跨块兼容性，需要额外训练恢复：

- **LN-Super**：在 *Distillation Mix* 数据集上用知识蒸馏目标训练 **40B tokens**
- **LN-Ultra**：先用知识蒸馏训练 **65B tokens**，再在 Nemotron-H Phase 4 预训练数据集上继续训练 **88B tokens**

表 1 显示，继续预训练后 LN-Ultra 在多项指标上不仅恢复到 Llama-3.1-405B-Instruct 的水平，甚至超越（MATH500: 80.4 vs 69.6；HumanEval: 88.4 vs 86.0；RULER 128K: 83.2 vs 73.7）。

---

## 3. 合成数据构造：推理 Toggle 的关键

### 3.1 整体数据规模

全部后训练数据共 **3301 万样本**，按领域分布：

| 领域 | 样本数 | 占比 |
|------|--------|------|
| 数学 | 22,066,397 | 66.8%（推理on: 6.7%，推理off: 60.1%） |
| 代码 | 10,108,883 | 30.6% |
| 科学 | 708,920 | 2.1% |
| 通用对话 | 39,792 | 0.12% |
| 指令遵循 | 56,339 | 0.17% |
| 安全 | 31,426 | 0.10% |

> 🔍 **深入理解：数据分布的隐藏信息**
>
> 数学 reasoning off 占 60%、数学 reasoning on 只占 6.7%——这个比例揭示了一个反直觉的事实：**大量数学题以"不思考"模式训练**。这有两层作用：(1) 防止模型在 reasoning off 模式下仍然输出思考链，(2) 让模型学到数学的"快速通道"——很多基础数学不需要 CoT 就能答对。
>
> 对比我们的 GiGPO 场景：我们只训练 reasoning on 的编译任务。如果未来要做 multi-task（既有推理任务又有普通指令遵循），就需要学习 LN 的配对数据构造策略。

### 3.2 推理模式数据（Reasoning On）

**数学数据构造流程**（来自 AoPS 社区论坛）：

1. **问题提取**：提示 LLM 从论坛帖子中识别提取数学题
2. **问题分类**：分为证明题/多选题/二元题/有效题，过滤掉前三类
3. **答案提取**：只提取最终答案表达式（不提取完整解题过程），用于自动验证
4. **Benchmark 去污（Decontamination）**：用 LLM 语义比较去除与主流 benchmark 相近的题目
5. **解题生成**：DeepSeek-R1 生成 16 次（reasoning traces）+ Qwen2.5-Math-7B-Instruct 生成 64 次（non-reasoning）
6. **解题过滤**：保留答案与 ground truth 匹配的解题过程

**代码数据**：来自 TACO、APPS、CodeContests、CodeForces，共 28,904 道竞技编程题，DeepSeek-R1 生成解题，用 Tree Sitter 验证 Python 语法，最终生成约 **48.8 万 Python 样本**。消融实验显示数据从 25k 扩展到 736k 样本有持续收益，scaling 曲线未饱和。

### 3.3 动态切换数据（Reasoning Off）

这是 LN 最核心的工程创新之一。构造方式：

1. 从 reasoning 数据集（§3.1）中随机采样 prompt
2. 为每个 prompt 生成对应的 **non-reasoning 响应**（用 Llama-3.1-Nemotron-70B-Instruct 处理通用 prompt，Llama-3.3-70B-Instruct 处理其他）
3. 每条 response 打上对应系统指令标签：reasoning → `"detailed thinking on"`，non-reasoning → `"detailed thinking off"`

> 📐 **公式解释：Toggle 的训练信号**
>
> SFT 阶段，模型看到的训练样本形式是：
>
> ```
> System: "detailed thinking on"
> User: "求解 ∫x²dx"
> Assistant: <think>先用幂次法则...</think> x³/3 + C
> ```
> 或者：
> ```
> System: "detailed thinking off"
> User: "求解 ∫x²dx"  
> Assistant: x³/3 + C
> ```
>
> 模型通过交叉熵损失同时学习两种条件分布：$P_\theta(\text{response} \mid \text{prompt}, \text{thinking=on})$ 和 $P_\theta(\text{response} \mid \text{prompt}, \text{thinking=off})$。
>
> 关键在于**相同 prompt 对应两种 response**——这迫使模型学到的不是"数学题该怎么答"，而是"根据系统提示信号决定用哪种答题策略"。系统提示成为了一个**条件路由器（conditional router）**。

---

## 4. 监督微调（SFT）

### 4.1 通用方法

所有模型用 token 级别交叉熵损失在指令微调数据上训练，训练批次混合 reasoning on 和 reasoning off 数据，每条数据对应其系统提示条件。

关键发现：
- 长推理链（reasoning traces）需要**更高学习率**（因为 token loss 按序列长度平均）
- 多 epoch 训练能提升性能，对小模型尤其显著
- 余弦学习率衰减 + 线性 warmup（约占总步数 10%）

### 4.2 三档模型各自的 SFT 细节

**LN-Nano（8B）——三阶段 SFT 流程**：
1. **阶段 1**：仅在代码/数学/科学 reasoning 数据上微调（lr=1e-4，4 epoch），防止重复输出等 failure mode
2. **阶段 2**：引入 non-reasoning 数据与 reasoning 数据混合，学习推理控制
3. **阶段 3**：聚焦对话/指令遵循/工具调用的小规模混合数据

配置：全局 batch size 256，序列拼接（sequence packing），有效序列长度 32k tokens

**LN-Super（49B）**：在完整 SFT 数据集上单 epoch 训练，固定学习率 5e-6，序列长度 16k，全局 batch size 256

**LN-Ultra（253B）**：序列拼接，有效序列长度 24k，全局 batch size 256。训练不稳定（梯度爆炸）是主要挑战——解决方案：warmup 到 1e-5 后余弦衰减到 1e-6（warmup ratio 10%）。训练在第一个 epoch 后遇到梯度爆炸，重新初始化优化器状态后成功收敛。

> 🔍 **深入理解：SFT 的上界问题与 RL 的突破点**
>
> §5 明确指出：通过 SFT 蒸馏，LN-Ultra 能接近 DeepSeek-R1 的性能，但无法超越。原因是**蒸馏本质上是上界有限的**——学生模型最好也只能复制教师。RL 是打破上界的唯一路径，因为它允许模型通过自我探索发现教师数据中不存在的推理路径。
>
> 表 5 的数据印证了这一点：LN-Ultra-SFT 在 GPQA-D 上达到 66.4，RL 后跃升到 76.0（+9.6 个点）；AIME24 从 74.6 提升到 80.8（+6.2 个点）。这是 RL 的贡献，不是 SFT 能给的。
>
> **对我们实验的启示**：我们的 GiGPO 实验直接从 Qwen3-4B 做 RL（没有 SFT 阶段），这对于 binary compile reward 是合理的——编译器输出是绝对客观的，不需要 teacher traces。但如果要做 general reasoning，LN 的 SFT → RL 两阶段范式提供了更稳固的起点。

---

## 5. 大规模强化学习

### 5.1 训练流程（仅 LN-Ultra）

> 🔍 **深入理解：为什么 RL 只用于 LN-Ultra？**
>
> LN 的实验发现，对较小模型（LN-Nano、LN-Super）而言，**RL 的收益不如蒸馏**——这与 DeepSeek-AI 的观察一致。直觉上，小模型的容量有限，exploration 空间小，RL 很难发现超越教师的新路径；大模型的"潜在推理能力"更大，更能从 RL 的自由探索中受益。

LN-Ultra 使用 **GRPO（Group Relative Policy Optimization）** 算法：

- rollout prompt 数：72，每 prompt 采样 16 条响应
- 温度 temperature = 1，top_p = 1（保持探索多样性）
- 全局 batch size：576，每轮 rollout 做 2 次梯度更新
- 训练直至 GPQA-D 收敛（约 500 步，图 5 展示全程曲线，从 0.60 稳定爬升到 0.75+）
- 总计算量：约 **14 万 H100 小时**

> 📐 **公式解释：GRPO 的 advantage 估计**
>
> GRPO 不用独立的 critic 网络，而是用**组内相对奖励**作为 baseline：
>
> $$\hat{A}_i = \frac{R_i - \mu_G}{\sigma_G}$$
>
> 其中 $R_i$ 是第 $i$ 条响应的奖励，$\mu_G = \frac{1}{G}\sum_{j=1}^G R_j$ 是同一问题 $G$ 条响应的均值，$\sigma_G$ 是标准差（标准化）。
>
> 直觉：同一个问题采样 16 条响应，有的答对（$R=1$），有的答错（$R=0$）。答对的 advantage 为正（高于组内均值），答错的为负。这避免了维护独立 critic 网络的计算开销和训练不稳定性。
>
> **与 PPO 的对比**：PPO 的 GAE 需要 critic 网络估计 $V(s_t)$，可以为序列内每个 token 提供细粒度的 advantage 估计。GRPO/GiGPO 同组内所有 token 共享相同 advantage，信用分配精度更低但训练更稳定、更省显存。

**两类奖励**：

1. **准确率奖励（Accuracy Reward）**：提供 ground truth 答案，用 Llama-3.3-70B-Instruct 作为裁判，判断 policy 输出是否与 ground truth 等价
2. **格式奖励（Format Reward）**：在 `"detailed thinking on"` 模式下，检查思考过程是否被 `<think>...</think>` 标签包裹；在 `"detailed thinking off"` 模式下，检查是否不存在思考标签

> 🔍 **深入理解：双重奖励设计的精妙之处**
>
> LN 的格式奖励直接服务于 reasoning toggle 机制：如果 `thinking off` 模式下出现了 `<think>` 标签，就给负奖励。这让 RL 阶段持续强化 SFT 学到的模式切换行为，确保 toggle 不会因为大量 reasoning 训练而退化（即模型不会"忘记"如何关掉思考）。
>
> 对比：DeepSeek-R1 的 format reward 只保证格式正确性，不涉及模式切换。LN 用 RL 本身来**维护**一个在 SFT 阶段建立的多模式能力，这是额外的工程负担，但也是让 toggle 在 RL 后依然有效的保障。

### 5.2 课程学习（Curriculum Training）

**难度过滤**：先用 LN-Super 对每个问题独立生成 8 条响应，计算通过率（pass rate），丢弃通过率 ≥0.75 的问题（太简单），专注于对模型有挑战的题目。

**渐进式批次策略**：实现基于高斯函数的动态难度分布：
- 早期批次：以高通过率（相对容易）题为主
- 随训练推进：逐渐转向低通过率（更难）题

图 6 的消融实验显示课程学习（绿线）明显优于随机采样（棕线）：约 200 步后绿线 GPQA-D 达到 0.72+，而随机采样停滞在 0.65 以下。

> 📐 **公式解释：高斯课程分布**
>
> 设当前训练步 $t$，目标通过率分布中心为：
>
> $$\mu_t = \mu_{high} \cdot e^{-\frac{t^2}{2\sigma^2}}$$
>
> 早期 $t$ 小，$\mu_t \approx \mu_{high}$（高通过率，易题）；后期 $t$ 大，$\mu_t$ 趋向 0（低通过率，难题）。每批次按目标分布从各通过率池中采样，保证平滑的难度递进。
>
> **为什么课程学习对 RL 特别重要？** 如果一开始就全是极难题（pass rate 接近 0），GRPO 的 16 条响应全部答错（$R_i = 0$），advantage 全为 0，无梯度信号，训练停滞。课程学习确保早期有足够的"成功案例"（$R_i=1$）提供正向梯度，让 policy 有信号可学。
>
> **对我们 GiGPO 实验的直接启示**：我们的 binary compile reward 也面临同样问题——难题上编译全部失败意味着全零 reward。如果训练早期引入课程学习（先用通过率 30-70% 的问题），可能显著改善 GiGPO 的训练稳定性。

### 5.3 RL 基础设施

**整体架构（72 节点 × 8×H100 = 576 个 H100）**：

- **生成阶段**（vLLM）：tensor parallel = 8，data parallel = 72
- **训练阶段**（Megatron-LM）：tensor parallel = 8，sequence parallel，context parallel = 2，pipeline parallel = 18，data parallel = 2
- **生成与训练共址于同一批 GPU**，通过共享内存（/dev/shm）传递权重

**权重同步流程**：
1. all-gather 训练权重（跨 pipeline parallel 维度）
2. 转换为 vLLM 格式并写入共享内存
3. 释放训练阶段 GPU 内存（或 offload 到 CPU）
4. vLLM 从共享内存加载最新权重，执行生成
5. 生成完成后，vLLM 释放 GPU 内存（sleep mode=2）
6. 训练阶段重新加载 GPU 内存，执行梯度更新

**FP8 推理生成优化**：生成阶段用 FP8 精度（每 token 激活 scaling + 每权重 scaling），相比 BF16 吞吐提升 **1.8×**（1.4× 来自 FP8 本身，0.4× 来自内存释放后可开启 cudagraph）。这是目前该规模推理训练中已知最高的解码吞吐。

> 🔍 **深入理解：共址架构的内存管理挑战**
>
> 253B 参数的模型在 BF16 下占约 500GB 显存（$253 \times 2 \approx 500$ GB）。8×H100 节点的总显存约 640GB，扣除 KV cache 和 activation，已经极度紧张。同时还要运行 vLLM（需要预分配 KV cache）几乎是不可能的。
>
> LN 的解决方案是"交替使用"：训练时 vLLM 完全释放显存，生成时训练状态 offload 到 CPU。关键技术是 FP8 生成——FP8 把每个 GPU 的显存需求从 ~62GB 压到更低，使 KV cache 有空间。整个系统精细地"拼内存"，任何一个环节超出都会 OOM。
>
> 对我们的 MLX Agent RL 场景：我们用 Apple Silicon 统一内存，没有 CPU/GPU 内存分离问题，但类似的"生成-训练权重同步"逻辑同样适用——生成时把优化器状态换出，训练时把 KV cache 清空。

---

## 6. 偏好优化对齐（RLHF / RPO）

RL for Reasoning 完成后，进行短对齐阶段：

**LN-Super**：
- 用迭代在线 RPO（Reward-based Policy Optimization），奖励模型为 Llama-3.1-Nemotron-70B-Reward
- 数据：HelpSteer2，lr = 4e-7，KL penalty β = 1e-5，reward scale η = 3.0，batch size 64，训练 500 步
- 两轮 RPO 将 Arena Hard 从 69.1 → **88.1**，且不损害其他 benchmark（IFEval 除外）

**LN-Ultra**：用 GRPO 替代 RPO，每 prompt 采样 8 响应，训练 30 步，lr = 3e-7，batch size 288，KL β = 1e-3

**LN-Nano**：两轮 offline RPO，第一轮用 reasoning + non-reasoning 混合数据改善推理控制，第二轮针对指令遵循改进；每轮最多 400 步，lr = 7e-7，KL β = 3e-2，batch size 512

此外，LN-Super 和 LN-Ultra 在推理 RL 后还做了一轮专门的**指令遵循 RL**（RLOO 算法，少于 120 步，batch size 128），用合成指令遵循 verifier 作为奖励。实验发现这一步同时提升 IFEval 和推理 benchmark 表现。

---

## 7. 评测结果

### 7.1 LN-Nano（8B）

表 3 数据（vs. DeepSeek-R1-Distilled-Llama-8B、Llama-3.1-8B-Instruct）：

| 任务 | LN-Nano (on) | LN-Nano (off) | DSR1-Distilled-8B | Llama-3.1-8B |
|------|-------------|--------------|-------------------|--------------|
| GPQA-D | **54.1** | 39.4 | 49.0 | 25.3 |
| AIME24 | 61.3 | 3.0 | 50.4 | 10.0 |
| AIME25-I | **47.1** | 0.0 | 40.0 | 10.0 |
| MATH500 | **95.4** | 36.6 | 89.1 | 50.4 |
| IFEval | 79.29 | **82.1** | 73.4 | 81.8 |

亮点：8B 模型在 GPQA-D 超过 DeepSeek-R1-Distilled-8B **5.1 个点**；reasoning off 模式下 IFEval 高达 82.1，优于所有同规格推理模型。

### 7.2 LN-Super（49B）

表 4 数据（vs. DeepSeek-R1-Distilled-Llama-70B、QwQ-32B、Llama-3.3-70B-Instruct）：

| 任务 | LN-Super (on) | LN-Super (off) | DSR1-Dist-70B | QwQ-32B | Llama-3.3-70B |
|------|--------------|---------------|---------------|---------|----------------|
| GPQA-D | **66.7** | 50.0 | 65.2 | 58.8 | 50.5 |
| AIME24 | 67.5 | 16.7 | 70.0 | **79.5** | 25.8 |
| MATH500 | **96.6** | 74.0 | 94.5 | 96.2 | 73.8 |
| BFCL V2 Live | 73.7 | **73.9** | 65.5 | 71.6 | 60.4 |
| IFEval | **89.2** | 89.0 | 85.1 | 86.3 | 92.1 |
| Arena Hard | 88.3 | — | 65.4 | **90.5** | 72.9 |

亮点：reasoning off 模式与 Llama-3.3-70B 基座性能相当，reasoning on 模式全面超越 DeepSeek-R1-Distilled-70B，真正实现"一模两用"。

### 7.3 LN-Ultra（253B）

表 5 数据（vs. DeepSeek-R1、Llama-4 Behemoth/Maverick）：

| 任务 | LN-Ultra-SFT (on) | LN-Ultra (on) | LN-Ultra (off) | DeepSeek-R1 |
|------|------------------|--------------|---------------|-------------|
| GPQA-D | 66.4 | **76.0** | 56.6 | 71.5 |
| AIME24 | 74.6 | **80.8** | 20.0 | 79.8 |
| AIME25 | 60.4 | **72.5** | 16.7 | 70.0 |
| MATH500 | 96.6 | 97.0 | 80.4 | **97.3** |
| BFCL V2 Live | 74.6 | 74.1 | **73.6** | — |
| IFEval | 83.2 | 88.9 | **89.5** | 88.8 |
| Arena Hard | — | 87.0 | — | — |

RL 阶段的贡献清晰可见：GPQA-D 从 SFT 的 66.4 跃升到 RL 后的 76.0（**+9.6 个点**），在 8×H100 上超越需要 8×H200 的 DeepSeek-R1。

---

## 译者关键洞察

### 洞察 1：五阶段流水线的"木桶效应"

LN 的训练流水线揭示了一个清晰的分工逻辑：

```
NAS（架构效率）→ CPT（知识恢复）→ SFT（行为注入）→ RL（超越上界）→ RLHF（对齐）
```

每个阶段解决前一阶段无法解决的问题。关键洞察是：**SFT 和 RL 是互补而非替代关系**——SFT 建立 teacher distribution 的良好先验，RL 在此基础上超越 teacher。试图跳过 SFT 直接做 RL（"zero-shot RL"）会因为初始 policy 质量太差而导致训练极不稳定（尤其对 253B 这样的大模型）。

### 洞察 2：Toggle 机制的本质——条件 policy 分解

`"detailed thinking on/off"` 的核心不是两个独立的模型，而是：

$$\pi_\theta(y \mid x, s) = \begin{cases} \pi_\theta^{reasoning}(y \mid x) & \text{if } s = \text{"on"} \\ \pi_\theta^{chat}(y \mid x) & \text{if } s = \text{"on"} \end{cases}$$

单个 $\theta$ 同时参数化两个条件分布。实现这个的关键：(a) SFT 阶段配对数据构造，(b) RL 阶段格式奖励维护 toggle 行为，(c) 对话数据量远大于推理数据（60% vs 6.7%），防止 reasoning 训练"污染"chat 模式。

对 GiGPO + Qwen3-4B 的参考价值：如果要在 Horizon 环境中实现"推理/直接输出"两种策略，可以借鉴这个配对数据构造范式，而不需要两套权重。

### 洞察 3：课程学习是大规模 RL 的稳定剂

LN 的课程策略与 DAPO 的 DAPO-clip 有异曲同工之妙：都是为了保证 RL 早期有足够的有效梯度信号。具体差异：

- LN：基于 pass rate 的数据采样课程（**外部**难度控制）
- DAPO：动态 clip 范围（**内部**梯度大小控制）

两种方法可以叠加使用。对于我们的 binary compile reward，如果当前训练存在"全失败批次"问题，引入 LN 式的 pass rate 过滤（保留 5%-75% 通过率的问题）可能是最直接的修复方案。

### 洞察 4：SFT 与 RL 的最优初始化点问题

LN 发现一个微妙现象：用更高 benchmark 分数的 SFT checkpoint 初始化 RL，最终 RL 结果反而不如用更早的 checkpoint。这与 "SFT 过拟合会压缩 RL 探索空间" 的假说一致——SFT 训练太久会让 policy 的熵降太低，RL 时 diversity 不足，容易陷入局部最优。

**实践建议**：RL 初始化点不是"SFT 最优点"，而是"SFT 收敛前某个熵足够高的检查点"。这是一个值得在 GiGPO 实验中验证的 hypothesis。

### 洞察 5：共址 RL 基础设施的 FP8 关键

LN 在 RL 生成阶段用 FP8 获得 1.8× 吞吐提升，使 14 万 H100 小时的训练可行。对于我们在 Apple Silicon 上的 MLX RL 实验，对应的优化是 **quantized rollout**（用 4-bit/8-bit 量化做生成，全精度做梯度更新），这在 MLX 框架中是可以实现的，且对 rollout 速度（而非 training 速度）的改善最显著。

---

*本文翻译覆盖 LN-Nano/Super/Ultra 三档架构、动态推理切换机制、NAS+蒸馏+SFT+大规模 RL 完整五阶段流水线及基础设施细节，结合作者的 GiGPO + Qwen3-4B Horizon 实验背景提供工程层面洞察。*
