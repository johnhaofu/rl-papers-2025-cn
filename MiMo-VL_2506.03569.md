# MiMo-VL 技术报告：多模态推理与混合在线强化学习

**arXiv**: 2506.03569 · **作者**: LLM-Core Xiaomi · **2025-06-04**

---

## 摘要

小米开源 **MiMo-VL-7B-SFT** 和 **MiMo-VL-7B-RL** 两个视觉语言模型（VLM），在通用视觉理解和多模态推理两个维度均达到业界领先水准。MiMo-VL-7B-RL 在 40 个评测任务中的 35 个上超过 Qwen2.5-VL-7B，OlympiadBench 得分 59.4，超越参数量高达 78B 的模型。

训练方案由两部分构成：**四阶段预训练**（消耗 2.4 万亿 token）与 **混合在线强化学习（MORL）** 的有机结合。MORL 将可验证奖励 RL（RLVR）与人类反馈 RL（RLHF）无缝整合，统一处理推理、感知、视觉定位、人类偏好等多类型奖励信号。

核心发现：(1) 在预训练后期注入大量长链式思维（CoT）推理数据是提升性能的关键；(2) 全在线（on-policy）RL 相比 vanilla GRPO 拥有更强的 scaling 潜力，但跨任务同时稳定优化依然是公开难题。

代码与评测套件：https://github.com/XiaomiMiMo/MiMo-VL

> 🔍 **深入理解：为什么这篇报告值得关注？**
>
> MiMo-VL 的价值不在于"又一个多模态模型"，而在于它把小米在纯文本推理（MiMo-7B）上积累的 RL 经验移植到了多模态场景，并将 GRPO-on-policy 变体与多类型奖励信号的结合（MORL）系统化地公开。对做单/多奖励信号 RL 的工程师而言，第 3 章是核心读物。

---

## 1. 引言

当前视觉语言模型（VLM）已成为多模态 AI 系统的基础骨干，支撑自主 agent 感知视觉世界、推理多模态内容，并在数字和物理环境中执行操作。

MiMo-VL-7B 由三个组件组成：

1. **原生分辨率 Vision Transformer（ViT）**：保留细粒度视觉细节；
2. **Multi-Layer Perceptron（MLP）投影器**：将视觉编码映射到语言模型的表示空间；
3. **MiMo-7B 语言模型**（小米，2025）：专为复杂推理优化的 LLM 主干。

训练分两个连续阶段：

- **第一阶段——四阶段预训练**：产出 MiMo-VL-7B-SFT；
- **第二阶段——MORL 后训练**：产出 MiMo-VL-7B-RL。

两个核心发现驱动整个设计决策：

**(1) 预训练阶段融入高质量广覆盖推理数据至关重要。** 传统 QA 数据（直接短答案）让模型停留在表面模式匹配，而合成的长 CoT 推理数据能让模型学会复杂逻辑关系，提供更丰富的监督信号，且不出现饱和。

**(2) MORL 进一步提升模型性能，但跨域稳定同步提升仍具挑战。** 响应长度的增长趋势在不同任务间存在冲突：推理任务鼓励更长的 CoT，而定位和计数任务则倾向于更短输出，二者同时训练会相互干扰。

---

## 2. 预训练

### 2.1 架构

MiMo-VL-7B 架构如下：

- **视觉编码器**：采用 Qwen2.5-ViT，支持原生分辨率输入；
- **投影器**：随机初始化的 MLP，负责视觉-语言对齐；
- **LLM 主干**：MiMo-7B-Base，初始化自小米预训练检查点。

### 2.2 四阶段预训练概览

| 阶段 | 目的 | 主要数据 | 训练 Token | 序列长度 | 可训练组件 |
|------|------|----------|-----------|---------|-----------|
| Stage 1 | Projector 热身 | 图文描述对 | 300B | 8K | 仅 Projector |
| Stage 2 | 视觉-语言对齐 | Interleaved 数据 | 167B | 8K | ViT + Projector |
| Stage 3 | 多模态全面预训练 | OCR、定位、视频、GUI、推理 | 1.4T | 8K | 全部 |
| Stage 4 | 长上下文 SFT | 长文档、高分辨率图、长推理 | 550B | 32K | 全部 |

**关键设计逻辑**：Stage 3 累积到 1.4T token，期间已引入少量 QA、指令跟随和推理数据做中间评测监控；Stage 4 将序列长度扩至 32K，并**大幅提高推理数据比例并引入长链式推理模式**——这是 MiMo-VL-7B-SFT 推理能力形成的决定性步骤。

> 🔍 **深入理解：为什么把推理数据"压到" Stage 4 而非 Stage 3？**
>
> Stage 3 的核心任务是让模型掌握视觉感知的基础能力（OCR、定位、视频理解、GUI）。此时大量引入长 CoT 推理数据会导致两个问题：
> (1) **干扰感知学习**：长 CoT 的序列特征（大量文字 token）与视觉 token 的比例失衡，削弱视觉对齐的梯度信号；
> (2) **计算效率低**：8K 序列长度下，长推理数据要么被截断，要么浪费大量 padding。
>
> Stage 4 在序列长度扩展到 32K 后，长推理数据才真正发挥作用——复杂 STEM 推理往往需要 4K-16K 的思考链。这与小米 MiMo-7B（纯文本推理模型）的训练经验一致：推理能力需要在"足够长的上下文窗口 + 足够高质量的推理数据"同时具备后，才会涌现稳定的 scaling。

### 2.3 合成推理数据的构建

这是整个预训练中**工程复杂度最高**的部分，直接决定 Stage 4 的效果：

1. **问题收集**：从感知问答、文档问答、视频问答、视觉推理等开源任务中广泛收集，并补充网页和文学作品中的 QA 对；
2. **答案重生成**：用大型推理模型对每个问题生成包含**显式推理过程**的长 CoT 回答（而非直接答案）；
3. **多阶段质控**：
   - 事实正确性验证（答案与 ground truth 对齐）；
   - 推理过程质量过滤（清晰度、无冗余、格式一致性）；
   - 拒绝采样（rejection sampling）确保质量下界。

> 📐 **方法论要点：合成数据的"二次 distillation"效应**
>
> 这套流程本质上是在做 **知识蒸馏 + 推理路径迁移**：大推理模型（教师）已经具备复杂 STEM 推理能力，通过让它对同一问题生成长 CoT 答案，将推理路径"压缩"到数据集中，再用这个数据集训练 MiMo-VL-7B（学生）。与直接拿大模型权重做传统 KD 不同，这种 data-level distillation 的优势在于：(1) 不受学生模型架构约束；(2) 数据可以反复用于不同任务；(3) 对教师模型没有任何特殊访问需求（只需 API 调用能力）。
>
> **对 Horizon RL 的迁移思路**：类似地，如果能为 Shopify template 生成"带推理过程的合成轨迹"（而非只有 pass/fail 结果），Stage 4 式的 SFT 热启动可以为 RL 提供更好的初始 policy，避免 cold start 时的 reward 稀疏问题。

---

## 3. 后训练：混合在线强化学习（MORL）

这是本文最核心的章节，也是对 Horizon RL 工程最有迁移价值的部分。

### 3.1 整体框架

MORL 将两类 RL 范式合并为**统一的训练流程**：

- **RLVR（Reinforcement Learning with Verifiable Rewards）**：基于规则的奖励函数，用于推理、视觉感知、定位任务；
- **RLHF（Reinforcement Learning from Human Feedback）**：基于奖励模型，用于人类偏好对齐（有用性、无害性、诚实性）。

```
Mixed Queries
├── Reasoning (几何/物理/代数...)
├── Perception (通用/GUI/计数/时序...)
└── RLHF (有用/无害/诚实...)
          ↓
    Seamless Rollout
          ↓ (Reward Router)
    Reward Service
    ├── Rule-based Reward (GIoU, Acc, ...)
    └── Reward Model (Bradley-Terry)
          ↓ (Reward Score)
    On-Policy Optimization
```

图 3（Figure 3）：MORL 框架中，Reward Router 根据查询类型动态路由到对应的奖励计算服务（RaaS），最终统一进行在线策略优化。

> 🔍 **深入理解：MORL 的核心思想是"奖励即服务（Reward-as-a-Service）"**
>
> 传统做法：每类任务训练一个独立 RL 模型，多任务需要多轮训练或复杂 curriculum。
> MORL 的做法：所有任务共享同一个 policy 网络，差异在于**奖励计算层**——通过 Reward Router 动态分发。
>
> 这个设计有几个关键优势：
> - **奖励归一化统一**：所有奖励归一到 [0, 1]，消除量纲差异；
> - **近零延迟**：奖励模型作为独立 HTTP 服务部署，与 rollout 并行，不阻塞训练；
> - **无额外 format reward**：不加格式奖励，避免 reward hacking（这点与 ORZ 的发现一致）。
>
> **对 Horizon 多奖励场景的直接启示**：如果未来 Horizon RL 需要同时优化 compile reward + style reward + semantic reward，MORL 的 RaaS 架构提供了一个干净的解耦方案——每种 reward 是独立服务，policy 训练代码无需修改，只需更换 reward router 配置。

### 3.2 RLVR：可验证奖励的具体设计

RLVR 针对五类任务设计了不同的规则奖励：

| 任务类型 | 奖励函数 | 输出格式 |
|---------|---------|---------|
| **视觉推理**（STEM） | Math-Verify 精确匹配 | 自由答案或数值 |
| **文本推理**（数学竞赛级） | Math-Verify 精确匹配 | 自由答案 |
| **图像定位（Grounding）** | GIoU（广义交并比） | 边界框坐标 |
| **视觉计数** | 计数准确率 | 整数 |
| **时序视频定位** | 时序 IoU | `[mm:ss, mm:ss]` 格式时间戳 |

> 📐 **公式解释：GIoU 奖励**
>
> 对于边界框预测任务，IoU（交并比）是经典评测指标：
>
> $$\text{IoU} = \frac{|B_{pred} \cap B_{gt}|}{|B_{pred} \cup B_{gt}|}$$
>
> 但 IoU 在预测框与真实框完全不重叠时恒为 0，无法区分"差一点"与"差很多"。**GIoU（Generalized IoU）** 的修正：
>
> $$\text{GIoU} = \text{IoU} - \frac{|C \setminus (B_{pred} \cup B_{gt})|}{|C|}$$
>
> 其中 $C$ 是同时包含预测框和真实框的最小外接矩形，$C \setminus (\cdot)$ 是 $C$ 中不被两框覆盖的区域。GIoU $\in [-1, 1]$，完全重合时 = 1，完全不重叠且差得越远越趋向 -1。这为 RL 提供了**连续而非二值**的定位奖励信号，避免稀疏奖励问题。
>
> **类比到 Horizon RL**：这个思路可以类比到代码生成的**软奖励设计**——compile pass 是二值奖励（IoU 的类比），而 AST 结构相似度或 token overlap 可以作为软奖励（GIoU 的类比），在完全编译失败时仍提供梯度方向。

**数据质量控制（以视觉推理为例）**：

- 过滤 MiMo-VL-7B rollout pass rate > 90% 的"太简单"问题；
- 过滤无视觉输入即可解答的问题（防止 VLM 不看图就答对）；
- 最终得到 80K 视觉推理问题数据集；
- 用 Bradley-Terry 难度评估模型过滤极端难题。

> 🔍 **深入理解：为什么要过滤太简单和太难的问题？**
>
> 这是 RL 训练中经典的 **"Goldilocks zone"（适当难度区间）** 设计原则：
>
> - **太简单（pass rate > 90%）**：模型几乎总能答对，advantage 方差接近零（reward 几乎恒为 1），无效梯度。等价于在做监督学习而非强化学习。
> - **太难（几乎从不答对）**：reward 恒为 0，advantage 方差同样接近零，模型得不到任何正向信号，探索无法收敛。
>
> 适当难度区间的 pass rate 约在 20%-80%，使得 group 内奖励存在方差，GRPO/advantage 估计有实际意义。这个原则在 DAPO、R1-Zero 等论文中均有类似体现。
>
> **对 Horizon RL 的具体建议**：定期评估当前 policy 在训练集上的 compile pass rate。如果某类 template 的 pass rate 趋近 1，应将其从 RL 训练集中移出（或降权），改为纯 SFT 稳固。

### 3.3 RLHF：基于奖励模型的人类偏好对齐

奖励模型构建：

- 开发**两个专用奖励模型**：文本奖励模型（基于 MiMo-7B）和多模态奖励模型（基于 MiMo-VL-7B）；
- 训练目标：**Bradley-Terry 目标函数**；

$$\mathcal{L}_{BT} = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma(r_\theta(x, y_w) - r_\theta(x, y_l)) \right]$$

其中 $y_w$ 为被偏好响应，$y_l$ 为被拒绝响应，$r_\theta$ 为奖励模型打分，$\sigma$ 为 Sigmoid 函数。

数据构建：

- 从开源指令微调数据集和内部人工撰写数据源收集多模态与纯文本查询；
- 通过 embedding 聚类控制多样性，平衡中英文及有用性/无害性比例；
- 对每个查询，用 MiMo-VL-7B 和多个顶级 VLM 生成响应，由高级 VLM 做 pairwise 排序；
- **关键细节**：同一查询集同时用于奖励模型训练和 RLHF 训练，以规避奖励 hacking（reward model 见过这些查询，不会被未见过分布的响应欺骗）。

### 3.4 MORL 核心算法：在线 GRPO 变体

MORL 使用**全在线（fully on-policy）的 GRPO 变体**作为 RL 算法。

**GRPO 目标函数**：

$$\mathcal{J}_{GRPO}(\theta) = \mathbb{E}_{q \sim \mathcal{D}, \{o_i\}_{i=1}^G \sim \pi_\theta(\cdot|q)} \left[ \frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{j=1}^{|o_i|} A_{i,j} \right]$$

**Advantage 计算（group 内标准化）**：

$$A_{i,j} = \frac{r_i - \text{mean}(\{r_i\}_{i=1}^G)}{\text{std}(\{r_i\}_{i=1}^G)}$$

> 📐 **公式解释：GRPO 目标函数逐符号拆解**
>
> - $q \sim \mathcal{D}$：从训练数据集 $\mathcal{D}$ 中采样问题 $q$；
> - $\{o_i\}_{i=1}^G \sim \pi_\theta(\cdot|q)$：当前策略 $\pi_\theta$ 对问题 $q$ 生成 $G$ 条响应；
> - $|o_i|$：第 $i$ 条响应的 token 数，分母归一化避免长响应支配梯度；
> - $A_{i,j}$：第 $i$ 条响应第 $j$ 个 token 处的 advantage——即该响应奖励相对于组内均值的标准化偏差；
> - $r_i - \text{mean}$：奖励中心化，使正/负 advantage 对称；
> - $\div \text{std}$：奖励标准化，控制梯度量级稳定。
>
> **与 PPO GAE 的本质区别**：GRPO 不需要独立的 critic 网络。advantage 完全由**同一 batch 内多条采样响应的奖励分布**给出。这大幅节省了内存和计算，但代价是 advantage 的粒度仅到响应级别（同一响应内所有 token 共享同一个 $A_{i,j}$）。
>
> **"在线变体"的具体含义**：相比 vanilla GRPO（可以使用 off-policy 数据），本文的 on-policy 变体要求**每次参数更新后立即重新采样**（single-step policy update following response rollout），不保留旧数据的 replay buffer，因此**不需要 clipped surrogate 目标**——没有 importance ratio $\rho_t$，没有 clip。这简化了实现，但也意味着每个 sample 只用一次。

**相比 vanilla GRPO 的额外改进**（继承自 MiMo-7B 纯文本 RL 经验）：

1. **移除 KL 散度惩罚**：与 ORZ 结论一致，KL 惩罚是多余的约束；
2. **动态采样**：在线调整采样策略，聚焦当前难度适中的问题；
3. **简单样本过滤（easy data filter）**：实时过滤 group 内 reward 方差为 0 的 batch（全对或全错），避免无效梯度；
4. **重采样策略**：对困难问题（reward 稀疏）做适当重采样，增加正向信号密度。

> 🔍 **深入理解：为什么在线 RL 的 scaling 优于 vanilla GRPO？**
>
> 图 7（Figure 7）展示了一个关键实验：在纯文本推理任务上，on-policy RL 的学习曲线持续上升（50K 样本内无饱和迹象），而 vanilla GRPO 在约 20,000 个训练样本后就出现明显的性能平台（early plateau）。
>
> 机制分析：
> - **Vanilla GRPO** 使用旧 policy 采样的数据做多步更新，随着 policy 更新，采样分布与当前 policy 的 divergence 不断增大。Clip 机制虽然能限制单步更新幅度，但多步累积后依然会产生 distribution shift，导致梯度信息失真。
> - **On-policy 变体** 每次更新后立即重采样，始终保证训练数据与当前 policy 对齐，不存在 distribution drift。代价是计算效率更低（每个样本只用一次），但在 scaling 潜力上更优。
>
> **对 Horizon RL 的直接参考价值**：如果当前 GiGPO/GRPO 实验观察到性能平台（类似 ORZ 观察到的 vanilla GRPO 在 20K 步后停滞），切换到 fully on-policy 更新（每步 rollout 后立即更新，丢弃旧 buffer）可能是突破瓶颈的关键选项。

---

## 4. 实验结果

### 4.1 主要性能数据（精选）

**推理任务**（Table 3）：

| 基准 | MiMo-VL-7B-SFT | MiMo-VL-7B-RL | Qwen2.5-VL-7B | InternVL3-78B | Qwen2.5-72B |
|------|----------------|----------------|----------------|---------------|-------------|
| OlympiadBench | 59.4 | **59.4** | 20.4 | 12.3 | — |
| MathVision | 57.9 | **60.4** | 35.9 | 38.1 | — |
| MATH500 | 95.0 | **95.4** | 83.8 | 68.8 | 82.8 |
| AIME24 | 66.4 | **67.5** | 25.2 | 16.7 | 19.4 |
| AIME25 | 50.9 | **52.5** | 18.1 | 10.8 | 11.7 |

MiMo-VL-7B-RL 在纯文本数学推理（MATH500/AIME）上超过 Qwen2.5-72B（10 倍参数量），在多模态推理（OlympiadBench）上超过 InternVL3-78B（同样约 10 倍参数量）。

**通用能力**（Table 2 精选）：

- MMMU: 66.7（vs. Qwen2.5-VL-7B 的 58.6）
- VibeEval: 54.7（vs. Qwen2.5-VL-7B 的 47.7）
- OSWorld-G: 56.1（超越专门的 GUI agent UI-TARS）

### 4.2 关键对比：在线 RL vs. Vanilla GRPO

图 7 显示：在 AIME24-25 基准上，用 50K 训练样本评测：

- **On-policy RL**：AIME Avg@32 从 50 持续增长至 ~63，无饱和；
- **Vanilla GRPO**：初期增速相当，在约 20K 样本处出现明显 **early plateau**（早期平台），之后增益几乎为零。

这是本文最重要的消融实验之一，直接支持了 MORL 选用 fully on-policy 变体的设计决策。

### 4.3 RLHF 对 Elo 评分的影响

Elo 评分（基于 GPT-4o 判断的双语对比评测）：

- MiMo-VL-7B-RL 在所有开源 VLM 中 Elo 评分最高，接近 Claude 3.7 Sonnet；
- MORL 为 MiMo-VL-7B-SFT 带来 **+22 Elo 分**的提升，说明 RLHF 组件不仅对偏好对齐有效，也反向提升了推理类任务的用户体验感知。

---

## 5. 讨论：三个关键问题

### 5.1 预训练推理数据的增益有上限吗？

图 6 展示 Stage 4 训练过程中的学习曲线：大量合成长 CoT 推理数据被引入后，MMMU +9、OSWorld-G +14、OlympiadBench +16，且曲线**未见饱和**。响应长度指标佐证：MMMU 上模型平均响应 token 数从 680 增至 2500/题，推理深度显著提升。

结论：在当前数据规模下，推理能力仍处于 scaling 区间。这与 MiMo-7B 纯文本推理模型的训练经验完全一致。

### 5.2 在线 RL vs. Vanilla GRPO 的 scaling 机制

核心结论：在线 RL 在样本效率上不如 vanilla GRPO（初期 vanilla GRPO 更快），但在 **长训练段的 scaling 能力**上明显占优。Vanilla GRPO 约在 20K 样本后进入平台期，而在线 RL 在 50K 样本内持续改善。

机制推测：vanilla GRPO 的 off-policy 更新积累 distribution shift，最终导致梯度信息失真并引发性能停滞；在线 RL 通过持续对齐采样分布与当前 policy，保持了梯度质量。

### 5.3 MORL 的任务干扰问题

MORL 能提升几乎所有任务的性能，但**稳定的同步提升仍是挑战**。主要干扰来源：

1. **响应长度冲突**：推理任务鼓励生成更长的 CoT（推理任务 reward 与 response 长度正相关），而定位/计数任务要求简短精准输出。两类任务的梯度对响应长度偏好方向相反。
2. **任务难度不均衡**：不同任务的 reward 分布差异导致 advantage 估计的有效范围不同，即使归一化后仍存在实际权重不平衡。
3. **潜在 reward hacking**：多任务混合训练中，模型可能在某类任务的简单样本上过拟合，牺牲其他任务的改善。

> 🔍 **深入理解：任务干扰是多奖励 RL 的普遍问题**
>
> 这个问题在 multi-task RL 文献中早有记录，本质是**梯度冲突（gradient conflict）**：来自不同任务的梯度可能方向相反，简单加权求和会导致互相抵消或不稳定的训练动态。
>
> 小米团队目前尚未给出解决方案，这是一个公开挑战。已知的几个方向：
> - **PCGrad（2020）**：检测梯度冲突并投影掉冲突分量；
> - **MGDA（多目标梯度下降）**：寻找 Pareto 最优梯度方向；
> - **任务优先级调度（curriculum）**：动态调整不同任务的采样权重，在性能落后的任务上多训练。
>
> **对 Horizon RL 的迁移预判**：如果同时优化 compile reward（二值）与 style reward（连续），响应长度的倾向性类似于 MiMo-VL 的定位 vs. 推理冲突——compile 任务不关心长度，style reward 可能偏好更丰富的视觉属性表达（更长 JSON）。提前设计任务权重调度机制比后期调试更节省计算。

---

## 译者关键洞察

**洞察 1：MORL = RLVR + RLHF 的"奖励即服务"架构，而非单纯的算法创新**

MiMo-VL 的 MORL 最重要的贡献不是一个新算法公式，而是一套**工程架构**：Reward Router + 独立 Reward Service + 奖励归一化到 [0, 1]。这套架构使得增加/修改奖励信号只需要修改 Reward Router 配置，不需要改动 RL 训练主干代码。这对任何需要多类型奖励的场景（包括 Horizon 的 compile + style + semantic）都是值得直接借鉴的系统设计。

**洞察 2："去掉 KL 惩罚 + 无 format reward + on-policy"三件套再次被验证**

继 ORZ、DAPO 之后，MiMo-VL 的 MORL 再次证明：(1) KL 惩罚是多余的约束，不加反而更稳；(2) 不加 format reward 是防 reward hacking 的有效手段；(3) fully on-policy 更新在长训练段的 scaling 优于带 replay buffer 的 off-policy 变体。这三条原则已在多个独立团队、不同任务类型上被复现，可以视为当前 RLVR 的工程共识。

**洞察 3：在线 RL 的代价是计算效率，收益是 scaling 上限更高**

On-policy 每个 sample 只用一次，计算效率约为 vanilla GRPO（多步更新）的 1/N（N 为更新步数）。但在 50K+ 样本的长训练段上，on-policy 的 scaling 曲线持续上升而 vanilla GRPO 停滞。这是一个工程上的权衡决策：**如果训练预算有限（< 20K 样本），用 vanilla GRPO 更高效；如果追求性能上限，切换到 on-policy**。

**洞察 4：Stage 4 的"晚期推理数据注入"策略值得在 LLM-only 场景复现**

将高质量推理数据集中在 Stage 4（序列长度已扩展后）引入，不仅避免了与感知学习的干扰，还利用了长上下文训练的"规模效应"（32K 窗口让复杂推理链不被截断）。对于 Horizon RL 的 SFT 热启动阶段，类似的"先用短样本建立编译基础能力，再用长轨迹样本建立规划推理能力"的两阶段策略，可能比混合训练更稳健。

**洞察 5：任务干扰问题是 MORL 尚未解决的公开挑战，也是下一步研究机会**

小米团队明确承认响应长度冲突导致无法在所有任务上同时稳定改善。这不是实现质量问题，而是多任务 RL 的根本性挑战。当前没有简单的通用解法，但这也意味着能解决这个问题的方法具有较高的发表/应用价值。

---

## 参考文献（精选）

- Shao et al. (2024). DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. *arXiv:2402.03300*. [GRPO 原始论文]
- Ouyang et al. (2022). Training language models to follow instructions with human feedback. *NeurIPS 2022*. [RLHF 基础]
- Rezatofighi et al. (2019). Generalized Intersection over Union. *CVPR 2019*. [GIoU 奖励]
- Bai et al. (2025). Qwen2.5-VL Technical Report. *arXiv:2502.13923*. [对比基线]
- Xiaomi (2025). MiMo-7B: Enhancing LLM reasoning abilities. [MORL 设计来源]
