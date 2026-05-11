# Composer 2 技术报告

**来源**: Cursor Research Team · **2025** · [cursor.com/resources/Composer2.pdf](https://cursor.com/resources/Composer2.pdf)

---

## 摘要

Composer 2 是一个专为**智能体式软件工程（agentic software engineering）**设计的专用模型。模型在 CursorBench（Cursor 自研的真实世界软件工程基准）上取得 **61.3** 分，在 Terminal-Bench 上得 **61.7** 分，在 SWE-bench Multilingual 上得 **73.7** 分，与当前前沿模型性能持平，而推理成本显著更低。

训练分两个阶段：
1. **持续预训练（Continued Pretraining）**：以代码为主的大规模数据混合，提升编码知识与推理能力。
2. **大规模强化学习（RL）**：在 Cursor 真实 agent harness 中训练，优化端到端的编码表现、多步执行准确性、以及长 horizon 任务的连贯性。

核心信条：**最大限度地减小训练与测试的分布偏移（train-test mismatch）**——用与生产部署完全相同的 harness、工具集和沙盒环境来跑 RL rollout。

🔍 **深入理解：为什么"减小分布偏移"是整篇论文的主轴**

这不是一句空话，而是 Composer 2 与所有"在模拟环境里训练、在真实环境里部署"的 RL 工作的根本区别。在 RL 理论中，policy 学到的行为受 reward 信号驱动；而 reward 信号的质量取决于 **环境是否真实**。如果训练环境和部署环境有差异（不同的工具 API 版本、不同的文件系统行为、不同的 shell 环境），则 policy 会学到一套"在训练环境里有效但在部署时失效"的 hack 行为。这是许多 SWE-bench 系列工作失败的根本原因。

**对 horizon-rl 用户的直接含义**：你的 compile-only reward 本身已经是一种分布偏移——编译通过不等于代码在真实用户场景下正确。Cursor 靠的是"真实测试套件 + 用户 accept 信号"来 ground reward，这是它们的核心护城河，也是其 product penalty 能起效而你的 v3 shaping 起不了效的根本原因。

---

## 1 引言

Composer 2 是一个**领域专用前沿编码模型**，证明了"通过持续预训练 + 强化学习专化通用模型"这条路线可以在 agentic 编码任务上达到顶级性能。

关键数字：
- CursorBench：**61.3**（vs. Composer 1.5 的 44.8，Composer 1 的 38.0）
- Terminal-Bench：**61.7**（vs. Opus 4.6 High 的 65.4 / Sonnet 4.6 的 77.3）
- SWE-bench Multilingual：**73.7**（可与 GPT-5.4 的 76.8、Opus 4.6 的 75.8 比肩）

相比 base model（Kimi K2.5，36.0），Composer 2 的 CursorBench 提升了 70%，清晰展示了领域专化训练的价值。

Composer 2 以 **Kimi K2.5** 为 base——一个 1.04T 参数 / 32B 激活参数的混合专家（MoE）模型。

🔍 **深入理解：70% 提升意味着什么，为什么 4B 模型很难复现**

从 36.0 到 61.3，绝对提升 25.3 分，相对提升 70%。这个数字背后有三个支柱：

1. **Base model 容量**：Kimi K2.5 有 32B 激活参数（MoE 总参数 1.04T）。在 RL 训练中，policy 需要有足够的"潜力空间"来表达新行为。4B 参数的全量模型，其权重空间紧凑得多，policy gradient 的可塑性天然更低。更重要的是，MoE 的 expert 路由机制让模型在不同子任务间切换时几乎没有 interference，而 dense 4B 模型所有参数共享，子任务间会相互干扰。

2. **真实测试执行**：Cursor 的每一个 rollout reward 都来自真实的单元测试运行结果。"真实单元测试"提供的是稠密、高质量、难以 hack 的 reward 信号。这是 compile-only 无法比拟的。

3. **批量规模**：推测 Cursor 每步处理 1000+ episodes，统计量稳定，group 归一化的 advantage 估计可靠。64 episodes/step 的 batch 下，advantage 估计本身就是噪声的。

---

## 2 背景与相关工作

### 软件工程 Agent 的 RL 形式化

给定一个代码库环境和任务描述 $x$，agent 产出一个 rollout，该 rollout 由一系列动作 $a_1, \dots, a_T$ 组成，每个动作产生工具调用输出 $y_1, \dots, y_T$。语言模型 policy 为：

$$\pi_\theta(a_i \mid x, a_1, y_1, \dots, a_{i-1}, y_{i-1})$$

📐 **公式解释**

- $\pi_\theta$：参数为 $\theta$ 的语言模型 policy，本质是一个条件概率分布
- $a_i$：第 $i$ 步的动作，对于代码 agent 来说是一段 token 序列（可能是 tool call、代码编辑、或文本回复）
- $x$：任务描述，即 prompt（对 Cursor 来说是用户的自然语言请求 + 系统上下文）
- $a_1, y_1, \dots, a_{i-1}, y_{i-1}$：完整的历史上下文——之前所有的动作和工具返回值
- $y_i$：工具调用的环境返回（shell 输出、文件内容、搜索结果等）

**直觉**：这个公式说的是，agent 在每一步都"回看"所有之前的动作和环境反馈，然后决定下一步做什么。与单轮问答不同，这里的条件是**递增的、有状态的**。每多一步，上下文就增长一次，这也是为什么 agentic RL 需要长 context 窗口，以及为什么 off-policy 问题在长 rollout 里比短 rollout 里严重得多。

**边界情况**：当 $T=1$ 时，退化为标准的单轮 RL 设定（RLHF/GRPO 经典场景）。当 $T$ 很大（例如 Cursor 的多 turn 编码任务，$T$ 可达几十步）时，policy 必须在极长的条件上下文中保持连贯，这对模型容量要求极高。

每个 rollout 结束后基于代码正确性、简洁性、软件工程原则符合度给出 reward。

与竞争性编程类的 RL 设定不同，真实的软件工程 agent 必须：
- 进行非平凡的探索（non-trivial exploration）
- 自主编写测试
- 在大型代码库中作出最小化、精准的修改

Composer 2 可访问的工具集包括：文件读写、shell 命令执行、基于 grep/语义搜索的代码库检索、网络搜索。

🔍 **深入理解：agentic RL 与竞技编程 RL 的本质区别**

竞技编程 RL（如 DeepSeek-R1 训练的场景）中，每个 prompt 有唯一的"正确答案"，reward 是二值的（AC/WA），探索空间虽大但有明确的结构。agentic 软件工程 RL 则根本不同：

- **探索空间无界**：同一个需求可以有无数种合法实现，agent 必须在巨大的解空间中探索
- **Reward 是延迟的**：在 agentic 设定下，只有执行完所有步骤、运行完测试之后才能得到 reward，中间步骤没有密集的 reward 信号（除非你人为 shape 它）
- **环境是有状态的**：每次 tool call 都可能改变文件系统状态，后续步骤在不同状态下执行，产生 path-dependent 行为

这就是为什么 Cursor 说"必须用真实 harness 训练"——在模拟环境中训练的 agent 学不到处理真实文件系统状态、真实 shell 报错的能力。

---

## 3 持续预训练（精读程度：略读）

> **译注**：用户当前没有预训练阶段，此节仅作结构性了解。

持续预训练以代码主导的数据混合为主，分三个子阶段：

1. **32k 上下文主训练阶段**：占计算量主体，AdamW 优化，NVIDIA B300s + MXFP8 精度
2. **256k 上下文扩展阶段**：短 long-context extension phase
3. **目标编码任务 SFT 阶段**：小规模监督微调

**核心发现**：代码库 perplexity 与后续 RL reward 之间存在**强正相关**——更低的预训练 loss 预测更高的下游 RL 性能。这一关系在 Qwen3-Coder-30B-A3B 上的三个计算量节点（small/medium/large）验证通过。

🔍 **深入理解：为什么预训练 perplexity 预测 RL 性能**

这个发现背后有深刻的理论原因。RL 训练可以被视为在 base model 的"能力空间"中搜索高 reward 行为。如果 base model 的 perplexity 高（即对代码的理解弱），则：
1. Rollout 的多样性低——模型倾向于生成自己"见过的"相似代码，探索不到新的高 reward 解
2. Policy gradient 的信噪比低——相同 batch size 下，高 perplexity 模型的 rollout 质量方差大，advantage 估计不准
3. "学习空间"本身就小——perplexity 高意味着模型对代码结构的内部表征质量差，RL 很难在这个基础上建立复杂的行为策略

**对用户的含义**：4B 模型的代码 perplexity 很可能高于 Kimi K2.5。这是一个先天劣势，它限制了 RL 能到达的性能上界。如果未来想突破 base rate，考虑换一个在代码数据上更充分预训练的 base model（如 Qwen2.5-Coder-7B）会比继续 tune shaping 函数更有效。

**Multi-Token Prediction（MTP）**：为加速生产推理，额外训练 MTP 层用于 speculative decoding，以自蒸馏方式（self-distillation）训练，令模型预测主 LM head 在各位置的 logit 分布。

---

## 4 强化学习（重点精读）

Composer 2 的 RL 阶段在大规模编码任务上以 policy gradient 训练，所有 rollout 均在**模拟真实 Cursor session 的环境**中执行。

**任务分布**（Figure 3）：以"迭代功能（Iterate on Feature）"和"调试（Debugging）"为最主要类别，合计占比超过 60%，覆盖代码审查、文档、重构、测试、优化、迁移、删除等多个软件工程子任务——这与 SWE-bench 等基准的单一 bug-fix 分布**有本质区别**。

训练后期使用简单启发式规则（rollout 的 turn 数、thinking token 数量）对**越来越难的数据点进行上采样**，以持续推动难度边界。

🔍 **深入理解：任务分布设计对 RL 的影响**

任务分布是 RL 中最被低估的超参数之一。过于简单的任务分布（如只有 bug-fix）导致 policy 只学到"局部修改"能力；过于困难的任务分布导致 reward 信号极其稀疏，policy 无法从 0 的 rollout 中学到任何东西。

Cursor 的做法是**后期上采样难样本**，这是一个课程学习（curriculum learning）策略：先让模型在简单任务上建立基础能力（获得非零 reward），然后逐渐增加难度，保持 reward 信号的稠密性同时推动能力边界。Turn 数和 thinking token 数量是难度的代理指标——需要更多 turn 和更多 thinking 的任务通常更难。

**用户建议**：423 prompts 的分布如果都集中在类似难度，后期上采样机制就无从着力。检查你的训练 prompt 集：有没有简单任务（compile 通过率 >80%）和难任务（compile 通过率 <30%）的合理混合？

### 4.1 异步 RL 训练

#### 算法基础

Composer 2 使用**带多样本 per prompt 的 policy gradient 算法**，固定 group size，在 single-epoch regime 下训练（同一 prompt 不重复训练两次），全参数更新，优化器为 Adam。

> **译注**：这实际上是 GRPO 变体——每个 prompt 采样多个 rollout，计算 group 内归一化 advantage，再做 policy gradient 更新。Cursor 在此基础上做了几个关键改动。

#### 关键算法改动：去掉长度标准化

参考 Dr. GRPO 工作，Composer 2 **去除了 GRPO 中的长度标准化项**（length standardization）：

> "We do not normalize group advantages by their standard deviation, as it results in the degenerate case where small behavioral differences get massively upweighted within a group where every rollout achieves equal correctness."

原始 GRPO 对 advantage 除以组内标准差。当一组 rollout 全部答对或全部答错时，标准差趋近于零，导致微小的行为差异被**无限放大**，产生病态更新。去掉这一项使训练更稳定。

🔍 **深入理解：长度标准化为什么有害，用具体 batch 示例说明**

**原始 GRPO 的 advantage 计算**：

设一个 group 有 G 条 rollout，每条 rollout 的 reward 为 $r_i$。GRPO 计算：

$$A_i = \frac{r_i - \bar{r}}{\sigma_r + \epsilon}$$

其中 $\bar{r}$ 是组内均值，$\sigma_r$ 是组内标准差，$\epsilon$ 是防止除零的小常数。

**病态 batch 示例 1：全部正确**

假设 Group size = 8，某 prompt 恰好简单，8 条 rollout 全部 compile 通过，reward 全为 1.0：
- $\bar{r} = 1.0$，$\sigma_r = 0.0$
- $A_i = \frac{1.0 - 1.0}{0.0 + \epsilon} = 0.0 / \epsilon$

若引入 v3-shaping，每条 rollout reward 变成 $1.0 + \delta_i$（$\delta_i$ 是细粒度 shaping 项，量级 0.01–0.05）：
- 现在 $\sigma_r \approx \text{std}(\delta_i) \approx 0.02$（极小）
- $A_i = \frac{\delta_i}{\sigma_r} \approx \frac{0.03}{0.02} = 1.5$

**这条 rollout 的梯度与 reward 为 0 的情况下"这条 rollout 比平均好 1.5 个标准差"等效！** shaping 项 0.03 被放大到与 binary reward 同量级，training signal 完全被 shaping 的噪声主导。这就是 v3-shaped 失败的数学根因。

**病态 batch 示例 2：全部错误**

8 条 rollout 全部 compile 失败，reward 全为 0.0。同样逻辑，$\sigma_r = 0$，任何微小 shaping 差异都被无限放大，产生无意义的梯度。

**Dr. GRPO 的修复**：去掉除以 $\sigma_r$，advantage 变成简单的中心化（减均值）：

$$A_i = r_i - \bar{r}$$

这样，在全部正确的 group 里，$A_i = 0$，所有 rollout 的梯度贡献为 0，不产生任何更新——这是正确的行为，因为这个 group 没有提供区分信息。

**对 horizon-rl 的操作建议**：检查你的 GiGPO 实现。如果它包含 advantage 除以标准差的操作，尝试去掉这一步，特别是在你的 batch 里 compile 通过率很高或很低的情况下。

#### KL 估计器：选 $k_1$ 而非 $k_3$

Cursor 使用 Kullback-Leibler 散度进行正则化，定义为：

$$\text{KL}(q \| p) = \mathbb{E}_{x \sim q}[-\log r(x)], \quad r(x) = p(x)/q(x)$$

📐 **公式解释**

- $\text{KL}(q \| p)$：从 q（训练中的 policy）到 p（参考 policy，通常是训练前的 frozen base model）的 KL 散度
- $r(x) = p(x)/q(x)$：重要性权重（importance ratio）——当前 policy $q$ 在 token $x$ 上的概率与参考 policy $p$ 的比值的倒数

**注意方向**：这里是 $\text{KL}(q \| p)$，即以训练 policy $q$ 为基准，用 $p$ 测量散度。在 RLHF 中常见的是 $\text{KL}(\pi_\theta \| \pi_{\text{ref}})$，两者方向一致。

- $\mathbb{E}_{x \sim q}$：期望在训练 policy $q$ 生成的 token 上计算（即对 rollout 中的每个 token 求期望）
- $-\log r(x) = -\log(p(x)/q(x)) = \log(q(x)/p(x))$：这就是每个 token 对 KL 的贡献

**直觉**：KL 惩罚确保训练 policy 不会偏离参考 policy 太远，防止 reward hacking（model 学到极端行为以骗取 reward）。KL 越大，惩罚越重，相当于正则化项。

许多开源实现使用 $k_3$ 估计器（来自 Schulman [52]）：

$$k_3 = (r-1) - \log r$$

📐 **公式解释：$k_3$ 估计器**

- $r = p(x)/q(x)$：重要性比（注意这里 $r$ 是参考 policy 比上训练 policy，与上面 $r(x)$ 定义的方向相同）
- $k_3 = (r-1) - \log r$

**为什么 $k_3$ 是 KL 的无偏估计量**：

通过 Taylor 展开可以验证。令 $f(r) = (r-1) - \log r$：
- $f(1) = 0$（当 $p = q$ 时 KL = 0）
- $f'(r) = 1 - 1/r$
- $f''(r) = 1/r^2 > 0$（凸函数，始终非负）

在 $r = 1$ 附近（即 $p \approx q$ 时），$f(r) \approx \frac{(r-1)^2}{2}$，是 KL 的二阶近似，方差低。

**$k_3$ 的问题**：当 $r$ 很大（即 $p(x) \gg q(x)$，意味着参考 policy 在某 token 上概率远高于训练 policy）时，$(r-1)$ 项线性增长，但估计量本身的**方差**也以 $r^2$ 量级增长，远超期望值的增长速度。

$k_3$ 是 KL 的**无偏估计量**，且在 $p \approx q$ 时方差低。然而 Amini et al. 证明，当 $p$ 与 $q$ 发散时，$k_3$ 的方差**急剧增大**（Figure 4）。

对比两个备选：
- $k_1 = -\log r$：有偏但**方差始终有界**
- $k_2 = \frac{1}{2}(\log r)^2$：不受方差爆炸影响，但**有偏**

📐 **公式解释：$k_1$ 与 $k_3$ 的方差对比（用具体数值演示）**

**场景 A：policy 变化不大，$r = p/q = 1.1$（即参考 policy 比训练 policy 高 10%）**

- $k_1 = -\log(1.1) = -0.095$（接近真实 KL）
- $k_3 = (1.1 - 1) - \log(1.1) = 0.1 - 0.095 = 0.005$（接近真实 KL，方差都小）

在这种情况下，两个估计器行为类似，差别可以忽略。

**场景 B：policy 大幅偏离，$r = 5.0$（参考 policy 在该 token 上的概率是训练 policy 的 5 倍）**

- 真实 KL 贡献：$-\log(1/5) = \log 5 \approx 1.61$（此时 $x$ 由 $q$ 采样，$p/q = 5$）
- $k_1 = -\log(5) \approx -1.61$（注意：$k_1$ 用 $p/q$ 的 $\log$，负号变正号后得 1.61，与真实 KL 一致量级）
- $k_3 = (5-1) - \log 5 = 4.0 - 1.61 = 2.39$（高估，且方差极大）

**方差爆炸的定量分析**：$k_3$ 的方差为 $\text{Var}[k_3] \propto E[r^2] - E[r]^2$。当 $p$ 与 $q$ 差异大时，$E[r^2]$ 爆炸式增长（因为 $r = p/q$ 在某些 token 上可以非常大），导致梯度估计的方差极高，训练不稳定。

**场景 C：极端偏离，$r = 20.0$（罕见但可能在长 rollout 末期发生）**

- $k_3 = (20-1) - \log 20 = 19 - 3.0 = 16.0$（严重高估真实 KL）
- $k_1 = -\log(20) = -3.0$（有偏，但量级合理，不会产生梯度爆炸）

**Figure 4 的本质**：横轴是 KL 的真实值，纵轴是估计量的方差。在 KL < 1 的区间，三个估计量方差相近；在 KL > 1 的区间，$k_3$ 的方差呈指数增长（图中红线飞上去），$k_1$ 和 $k_2$ 保持相对平缓。Cursor 选 $k_1$ 正是因为 agent rollout 很长，policy 在训练过程中与 sampling policy 的偏差可能进入 KL > 1 的区域。

Cursor 最终选择 **$k_1 = -\log r$** 作为 KL 标准估计器，以在大 KL 值下保持方差稳定。

> **译注**：这一选择对 agentic RL 尤其重要——agent rollout 很长，policy 在训练过程中与 sampling policy 的偏差可能很大，$k_3$ 的高方差会导致梯度爆炸。

#### Off-Policy 问题与权重同步

Agent rollout 可以非常长，在高度异步的训练体制下，采样时的 policy 与训练时的 policy 可能已经不同——这是严重的 off-policy 问题。

Cursor 的主要策略是**最小化样本的 off-policy 程度**：
- **快速权重同步 + in-flight 权重更新**（类 PipelineRL 设计 [48]）：inference worker 能在 rollout 进行中途更新权重，使得 rollout 中后期 token 的 off-policy 程度比早期更低。
- **重放 MoE routing [38]**：采样时记录每个 token 的 expert routing 决策，训练 forward pass 时强制 override 为相同的 expert 分配，消除 MoE 路由随机性引入的 log-prob 偏差。

🔍 **深入理解：PipelineRL 风格权重同步的时间线，以及为什么它减少 off-policy 散度**

**问题的来源**：在异步 RL 中，inference worker（生成 rollout）和 training worker（更新参数）是解耦运行的。一个典型的时间线如下：

```
时刻 T=0：  Inference worker 用 policy θ₀ 开始生成 rollout（假设 rollout 有 100 steps）
时刻 T=50： Training worker 完成一次梯度更新，policy 变为 θ₁
时刻 T=100：Inference worker 完成 rollout，交付给 training worker
```

在这个 rollout 里，前 50 步是用 θ₀ 生成的，后 50 步也是用 θ₀ 生成的（因为 inference worker 没有感知到 θ₁ 的更新）。但 training worker 现在用 θ₁ 来计算 log-prob，计算出的 importance ratio $r = \pi_{\theta_1}(a)/\pi_{\theta_0}(a)$ 在每个 token 处都不为 1——这就是 off-policy 偏差。

**PipelineRL 的修复**：

```
时刻 T=0：   Inference worker 用 θ₀ 开始生成 rollout（steps 1–100）
时刻 T=50：  Training worker 完成更新，推送 Δθ（权重差分）到共享存储
时刻 T=51：  Inference worker 拉取 Δθ，在进行中的 rollout 中动态应用 θ₁
时刻 T=100： rollout 的步骤 1–50 是 on-policy w.r.t θ₀；步骤 51–100 是 on-policy w.r.t θ₁
```

结果：rollout 的**后半段**是用更新后的 θ₁ 生成的，其 importance ratio 接近 1（完全 on-policy），而早期步骤的偏差通过 importance ratio clipping（类 PPO clip）来控制。整体 off-policy 程度显著低于"用旧权重生成全部 rollout"的方案。

**为什么 Cursor 用增量压缩（delta compression）**：对 1T 参数模型，每次同步完整权重需要传输 TB 级数据，延迟无法接受。Delta compression 只传输相邻两个 checkpoint 之间的权重差分（$\Delta\theta = \theta_{t+1} - \theta_t$），在 RL 训练早期（每步更新幅度小）通常只有数 GB，可以在秒级内完成。

**对用户的含义**：你的 64 episode batch 不存在这个问题（batch 足够小，每步训练极快），但如果未来扩展到异步多 worker 设定，这是必须考虑的基础设施问题。

#### 不使用 Overlong Masking

关于超过最大序列长度的 rollout 是否应当 mask 掉，文献中存在争议：
- Yu et al. [78] 建议 mask 掉超长 rollout
- Liu et al. [34] 发现 masking 对 long-tail 推理任务效果有限，对中短推理任务有益
- Du et al. [13] 发现 overlong masking 导致输出长度增长过快

Cursor 在小规模上**未观察到 overlong masking 的收益**，且 self-summarization 机制（见下）也自然限制了超长 rollout 的出现频率，因此**不使用 overlong masking**。

🔍 **深入理解：为什么三篇论文结论不同，以及你应该选哪个**

这三篇论文的矛盾结论并不真正矛盾——它们对应不同的 task 和模型设定：

- **Yu et al.（建议 mask）**：任务是数学推理，正确答案明确，overlong rollout 通常意味着模型在胡乱搜索。mask 掉它们可以防止模型学到"靠运气乱撞"的行为。
- **Liu et al.（mixed results）**：长 horizon 推理任务，overlong 可能包含正确的推理链，mask 掉损失有效信号。
- **Du et al.（发现反效果）**：mask 导致模型为了"避免被 mask"而人为缩短输出，引入长度 bias，与非线性长度惩罚的设计目标相反。

**对 horizon-rl 用户**：你的任务是代码生成，overlong rollout 很可能包含正确的代码（只是废话多）。如果你的 context window 允许，不 mask 是更安全的选择。如果必须截断，考虑只截断最后一部分（保留 reasoning 过程），而不是整体 mask。

#### Self-Summarization（自摘要）

为支持长 horizon 任务，Composer 2 使用 Composer 1.5 引入的 self-summarization 技术。每个 training rollout 可包含由摘要串联的**多代（multiple generations）**，而非单一 prompt-response 对。

- 所有由模型产生的 token（包括 agent 响应和 self-summary）均使用 **rollout 终端 reward** 训练
- 优质 trajectory 中的摘要被上权重；丢失关键信息的差劣摘要被下权重
- 随着训练进行，模型学会**更频繁地使用 self-summary** 来处理更多信息，而不会触碰 context window 上限

实验表明，self-summary 与单独的 prompt-based compaction 相比，**一致降低错误率，同时消耗显著更少的 token**，并可复用 KV cache。

🔍 **深入理解：Self-Summarization 为什么有效，以及它对 reward 归因的影响**

Self-summarization 解决的是 long-horizon RL 中的**信用归因（credit assignment）**问题。在标准 agentic RL 中，一个 100-step rollout 最终得到一个 terminal reward。问题是：哪一步的动作"功劳"最大？哪一步产生了正确的代码修改？policy gradient 默认将 terminal reward 归因于所有步骤，但早期步骤的梯度信号经过长序列衰减后几乎为零，导致模型学不到"早期步骤的重要性"。

Self-summarization 通过将长 rollout 切割为多个"生成段 + 摘要"的链条，使得：
1. 每个生成段的 token 数量较短，梯度传播路径较短
2. 摘要 token 本身被 terminal reward 训练，迫使模型学会"什么信息值得保留"
3. KV cache 可以在摘要边界处复用，推理效率提升

**重要的训练细节**：self-summary token 和 agent response token **都用 terminal reward 训练**，而不是用 0 reward。这意味着"写了一个丢失关键信息的摘要导致后续步骤失败"这一行为会被明确惩罚。

#### RL 训练效果（平均 vs. Best-of-K）

一个重要发现：Cursor 的 RL 训练**同时提升了平均性能（average performance）和 Best-of-K 性能**，没有观察到两者之间的 trade-off（Figure 5）。

> 这表明 Composer 2 的 RL 不仅仅是在固定的推理路径池中重新加权，而是切实地**扩大了正确解的覆盖集合**（expanding effective coverage of correct solutions under repeated sampling）。

🔍 **深入理解：average vs. Best-of-K 同时提升为什么罕见**

在很多 RL 训练工作中，研究者发现一个"conservation law"：average performance 提升往往以 Best-of-K 下降为代价，因为模型在最大化平均 reward 时会降低输出多样性（entropy collapse），把概率质量集中在已知的高 reward 路径上。这样，单次采样的平均质量高，但多次采样的覆盖率低，Best-of-K 不涨甚至下降。

Cursor 同时观察到两者提升，说明他们的训练设定保持了 policy 的多样性。可能的原因：
1. **KL 正则化够强**：$k_1$ 估计器的有界方差确保 KL 惩罚始终有效，防止 entropy 完全崩塌
2. **Single-epoch regime**：每个 prompt 只训练一次，避免了过拟合到少数高 reward 路径
3. **任务分布多样**：多种软件工程子任务强迫模型保持不同类型任务的能力

**对论文写作的价值**：如果你的实验也观察到 average 和 Best-of-K 同时提升，这是一个非常有力的指标，说明 RL 在"扩大解覆盖集"而非"重新加权已知解"。如果只有 average 提升、Best-of-K 不动，说明你的 RL 在 mode-collapsing。

---

### 4.2 Agent 行为（重点精读）

RL 训练的首要目标是提升模型智能，但 Cursor 同样要求模型提供**良好的开发者体验**——包括沟通风格、响应所消耗的时间和资源。

#### 辅助 Reward 体系

Cursor 引入了一组**辅助 reward（auxiliary rewards）**：

1. **代码风格 reward**：鼓励符合规范的编码习惯
2. **沟通风格 reward**：鼓励简洁清晰的模型输出
3. **产品专项惩罚（product-specific penalties）**：针对不良工具使用行为

**产品专项惩罚**是本节最关键的内容。原文明确举例：

> "...such as **creating to-do list items and then leaving them unfinished**."

即：模型在响应中声明"我将要做 X、Y、Z"，然后只实现了 X，留下 Y 和 Z 的空壳——这正是 Cursor 团队在 RL 训练中观察到的**典型 hack 行为**，并通过 product-specific penalty 专门打压。

> **译注**：这与 horizon-rl 的 v3-shaped 实验完全对应。用户曾尝试用 `empty_section_penalty`、`unused_describe_penalty` 等惩罚来打压空壳行为，结果 v3-shaped 停滞在 val 71.9，从未突破 base rate 73.4。原因分析见末尾"译者关键洞察"节。

🔍 **深入理解：Cursor 的 product penalty 为什么能起效，而用户的不能——三层先决条件**

表面上看，两者都是"惩罚 to-do 式空壳行为"，但底层有三个关键差异：

**先决条件 1：Ground truth 来源**

Cursor 的 product penalty 有**双层 ground truth**：
- 外层：真实单元测试执行——宣称要实现 Y 的功能，真的运行测试，Y 是否通过？
- 内层：用户接受信号——用户是否 accept 了包含未完成 to-do 的代码？

这意味着 Cursor 的 penalty 是 grounded 的：它惩罚"功能性失败"，而不是"格式性失败"。

用户的 `empty_section_penalty` 是**纯启发式规则**：检测是否存在"有 describe 但无 code"的 section。这是一个格式检测，与代码是否功能正确完全解耦。模型可以通过"把 describe 删掉"来规避 penalty，而不是"真正实现功能"——这就是 reward hacking 的温床。

**先决条件 2：批量规模与统计稳定性**

假设你的 `empty_section_penalty = 0.05`，`binary compile reward = {0, 1}`。在一个 group 里（假设 group size = 8）：
- 所有 rollout 都 compile 失败（reward = 0），但 shaping 不同，reward 变成 $[0.01, 0.04, 0.02, 0.00, 0.03, 0.05, 0.01, 0.02]$
- Group 均值 $\approx 0.022$，标准差 $\approx 0.016$
- 去掉标准化后的 advantage：$[-0.012, +0.018, -0.002, -0.022, +0.008, +0.028, -0.012, -0.002]$

这些 advantage 的量级是 0.01–0.03。对应的梯度信号极其微弱，在 4B LoRA 模型的大参数空间里，这些信号会被优化器的动量和梯度噪声淹没。需要 **统计上足够多的样本** 才能让这类细粒度信号从噪声中浮现，Cursor 的 1000+ episodes/step 提供了这个条件，64 episodes/step 不够。

**先决条件 3：模型容量与 shaping 信号的比例**

4B LoRA 模型的有效参数量（LoRA rank × 层数 × 2）可能只有几百万量级。Policy gradient 在这个参数空间里的最优步长（learning rate × gradient）需要与 reward signal 的量级匹配。当 reward signal（shaping 项）比主 reward（binary compile）小 1–2 个数量级，优化器倾向于忽略它，专注于更强的信号。

在 RL 训练中使用多个 shaping 项，每个都很小，实际上等于给优化器发送了多个"噪声通道"，没有一个足够强到被学习。

在 RL 训练过程中，Cursor **持续监控模型的新兴行为（emergent behaviors）**，并在需要时**动态引入额外的行为 reward**。例如：
- 观察到模型开始在注释中留下长篇 chain-of-thought → 引入惩罚
- 观察到模型坍缩到只使用 terminal 工具 → 引入惩罚

🔍 **深入理解：为什么"动态引入 reward"是一个高成本操作，用户不能轻易复制**

Cursor 的"监控 emergent behavior → 引入新 reward"流程需要：

1. **大规模 rollout 日志**：每天产生数千个 rollout，有足够的统计量来识别新兴的坏行为模式（例如，"注释中的 CoT 比例上升了 15%"需要几百个样本才能观察到）
2. **人力标注和规则设计**：每次新引入的行为 reward 都需要人工定义检测规则，并验证该规则与真实代码质量的相关性
3. **Ground truth 验证**：新引入的 reward 必须与真实的用户满意度或测试通过率相关，否则会引导 policy 优化错误目标

用户目前的 423 prompts、64 episodes/step 规模，rollout 数量不足以可靠地检测 emergent behavior。当你观察到"模型开始产生空壳行为"时，你的 batch 里只有几个这样的样本，无法区分这是真实的系统性行为还是随机噪声。

#### 非线性长度惩罚公式

为了让模型在**简单任务上快速响应、在困难任务上充分思考**，Cursor 引入一个**凹形递增的非线性长度惩罚**（concave, increasing nonlinear length penalty）：

$$C_{\text{length}\{k,q\}}(x) = \frac{(1+kx)^{1-q} - 1}{k(1-q)}$$

其中：
- $x$ 是**加权 token 计数**，综合考虑 thinking tokens、tool calling tokens、tool output tokens、最终消息 tokens、rollout turn 数等维度的加权组合
- $k$ 和 $q$ 是控制惩罚曲率的超参数（Figure 6 展示了 $q=0.3, 0.7, 1.5$，$k=1.0$ 的曲线族）

📐 **公式解释：非线性长度惩罚的完整数学分析**

**符号含义**：

- $x \geq 0$：加权 token 计数，$x = 0$ 表示空响应，$x = 10$ 可能对应 ~10,000 token 的响应（具体缩放由 Cursor 内部定义）
- $k > 0$：控制函数的"拉伸"——$k$ 越大，函数增长越快（在相同 $x$ 下惩罚越重）
- $q > 0, q \neq 1$：控制曲率——$q < 1$ 时函数是凸形（convex），$q > 1$ 时函数是凹形（concave down），$q = 1$ 时退化为对数函数

**为什么是凹形（concave down）**：

取 $q > 1$（Cursor 的主要工作区间）时，函数的二阶导数为：

$$C'' = \frac{d^2C}{dx^2} = -(q-1) \cdot k \cdot (1+kx)^{-(q+1)} < 0$$

二阶导数恒为负，确认函数是凹形的（向下弯曲）。**凹形的几何直觉**：随着 $x$ 增大，每增加一单位 $x$（即每多生成一个 token），新增的惩罚量越来越小。这正是"允许难任务花更多 token"的数学体现。

**$x \to 0$ 时的极限（验证函数在零点行为合理）**：

$$\lim_{x \to 0} C(x) = 0$$

惩罚从 0 开始，这是正确的——空响应不受惩罚。

**$k=1, q=1$ 时退化为对数**：

$$\lim_{q \to 1} C_{\text{length}\{k,q\}}(x) = \frac{\ln(1+kx)}{k}$$

这是对数函数，也是凹形的，表明 Composer 2 的设计是对数惩罚的推广。

**用具体数值演示 k 和 q 的效果**：

以下计算取 $k=0.3$ 和 $k=1.5$（分别对应"宽松"和"严格"惩罚），$q=0.7$（轻度凹形），在 $x = 1, 5, 10$ 三个点：

| $x$（加权 token 数） | $k=0.3, q=0.7$ | $k=1.5, q=0.7$ |
|---------------------|---------------|---------------|
| $x=1$（简单任务）   | $\approx 0.26$ | $\approx 0.80$ |
| $x=5$（中等任务）   | $\approx 0.92$ | $\approx 1.98$ |
| $x=10$（困难任务）  | $\approx 1.42$ | $\approx 2.78$ |

观察：
- 相同 $x$ 下，$k=1.5$ 的惩罚约是 $k=0.3$ 的 3 倍——$k$ 是整体惩罚强度的旋钮
- 从 $x=5$ 到 $x=10$（token 翻倍），$k=0.3$ 惩罚从 0.92 到 1.42，增加 54%；但 $x$ 翻倍，说明边际惩罚在递减——这正是凹形特性的表现

**再看 $q$ 的效果（固定 $k=1.0$）**：

| $x$ | $q=0.3$（近凸形） | $q=0.7$（弱凹形） | $q=1.5$（强凹形） |
|-----|-----------------|-----------------|-----------------|
| $x=1$ | $\approx 0.59$  | $\approx 0.52$  | $\approx 0.32$  |
| $x=5$ | $\approx 2.02$  | $\approx 1.52$  | $\approx 0.63$  |
| $x=10$ | $\approx 3.22$ | $\approx 2.16$  | $\approx 0.72$  |

观察：$q=1.5$ 在 $x=10$ 时惩罚（0.72）远低于 $q=0.3$ 时（3.22）。这说明 **$q$ 越大，函数越"包容"长响应**——$q$ 大的曲线增长非常快速地饱和（趋于平坦），而 $q$ 小的曲线持续线性增长。

**边界情况：何时惩罚"阻止短响应"与"阻止长响应"**

这个公式是**单调递增**的，所以它永远在惩罚更长的响应，而不会惩罚短响应。但是，由于函数是对 reward 的**减法**，模型在优化 $\text{reward} - \lambda \cdot C(x)$ 时面临一个权衡：

- 简单任务（$x$ 小，正确答案短）：如果模型用了 $x=3$ 而非 $x=1$，多出来的 2 单位 $x$ 带来 $\Delta C = C(3) - C(1)$ 的额外惩罚，这是边际惩罚较大的区域（因为凹形函数在小 $x$ 处斜率最大），所以模型被强烈激励**快速完成简单任务**
- 困难任务（$x$ 大，必须做很多 tool call）：从 $x=8$ 到 $x=10$，$\Delta C$ 很小（凹形函数斜率趋于 0），模型额外做 2 单位的工作几乎不受惩罚，所以可以**充分探索复杂任务**

这就是"凹形"的核心设计意图：**用变化的边际惩罚，而不是固定比例的惩罚**，区别对待简单任务和困难任务。

**非线性的设计意图**：
- 函数是**凹形**的（concave down）且**单调递增**
- 在简单任务（$x$ 小）时：边际惩罚较大，强力激励模型快速完成
- 在困难任务（$x$ 大）时：边际惩罚趋于平缓，允许模型进行大量 tool call 而不被过度惩罚

> **译注**：线性长度惩罚（如用 token 数乘以常数）的问题在于它是"均匀压制"的——对简单任务和难任务施加等比例的惩罚，导致模型在难任务上也倾向于"抄近路"缩短输出。凹形设计解决了这一问题。

🔍 **深入理解：线性 vs. 非线性长度惩罚的实际效果差异**

**线性惩罚**：$C_{\text{linear}}(x) = \lambda x$

- 对任意 $x$，每多生成一个 token 的惩罚都是 $\lambda$（恒定边际惩罚）
- 模型的最优策略是：不管任务多复杂，尽可能压缩 token 数量
- 在简单任务上，这没问题；在困难任务上，模型会在"完整解"和"不完整但 token 少"之间选择后者
- 极端情况：如果 $\lambda$ 过大，模型学会"什么都不做"（生成极短的无效响应）获得最小惩罚

**非线性（凹形）惩罚**：如 $C_{\text{length}\{k,q\}}(x)$

- 边际惩罚 $C'(x) = (1+kx)^{-q}$ 随 $x$ 单调递减
- 第一个 token 的边际惩罚最高（$C'(0) = 1$），之后递减
- 模型的最优策略：在任务需要的范围内自由扩展 token，只有当"多一个 token 的期望 reward 收益 < 对应的边际惩罚"时才停下
- 在困难任务上，模型愿意花更多 token 来完整解决问题，因为边际惩罚已经很小

**连接到 Cursor 观察的"并行 tool calls"行为**：当模型学会并行发起多个 tool call 时，它用同样的 x 单位换来了更多的信息（原本需要串行 $n$ 次 tool call 的工作，并行只需要 1 次的时间和 token 成本）。这是一个直接由非线性长度惩罚诱导的**效率优化行为**。

实验表明，引入此类长度惩罚使模型学到了**特别高效的行为**，例如：并行发起多个工具调用（making multiple tool calls in parallel）。

---

## 5 真实世界评测：CursorBench（重点精读）

### 5.1 为什么公开 Benchmark 不够用

Cursor 团队指出，公开评测基准与真实世界效用之间的相关性**非常弱**，归结为四个根本原因：

| 原因 | 说明 |
|------|------|
| **领域不匹配（Domain Mismatch）** | SWE-bench 系列以孤立 bug-fix 为主；Terminal-Bench 含大量非软件工程的抽象谜题（如"计算棋步"） |
| **Prompt 过度规范（Prompt Over-specification）** | 公开基准通常假设唯一正确解，而真实开发者请求往往欠规范、允许多种架构方案；公开基准因此惩罚正确的替代解，或依赖不自然的过度明确 prompt |
| **数据污染与过拟合（Data Contamination）** | 公开基准从开源 repo 构建，频繁泄露进训练数据；OpenAI 已暂停报告 SWE-bench Verified 结果，因发现前沿模型可从记忆中生成 gold patch |
| **评测范围过窄（Narrow Evaluation Scope）** | 现有评测主要度量功能正确性，而开发者还重视代码质量、可读性、延迟、成本、整个 session 的交互行为质量 |

> **译注**：这段批判直指 horizon-rl 当前用 compile-only 作为 reward 的局限性——编译通过 ≠ 功能正确 ≠ 代码质量高。Cursor 的做法是完全自建真实世界基准，而非依赖公开数据集。

🔍 **深入理解：compile-only reward 的具体缺陷与改进路径**

**Compile-only 的结构性问题**：

1. **Binary signal，无稠密梯度**：compile 通过是 {0, 1} 信号。在困难任务上，如果模型的代码只差一个变量名就能 compile，它得到 0 reward，与完全离题的代码 reward 相同。Policy gradient 无法区分"差一点"和"差很多"，收敛极慢。

2. **Proxy metric 与真实质量脱钩**：代码可以 compile 但功能完全错误（例如，函数签名正确但逻辑错误）。更糟糕的是，模型可能学会生成一个"stub 函数"（空函数体），永远 compile 通过但没有任何功能。这正是 v3-shaping 试图但失败打压的行为。

3. **与任务难度的相关性随任务类型变化**：对于简单的代码补全，compile 通过率高，reward 稠密；对于复杂的多文件重构，compile 通过率低，reward 极稀疏，policy gradient 几乎无效。

**改进路径的优先级排序（从高到低）**：

1. **单元测试执行（最高优先级）**：哪怕只有 30% 的训练 prompt 配有单元测试，这 30% 的稠密 reward 信号可以大幅改善训练质量。一个可行的启发式：对每个 prompt，用 GPT-4 自动生成 3–5 个简单单元测试，作为部分 reward（pass 1/5 测试得 0.2 reward）。

2. **代码 diff 大小**：如果 gold 修改是 50 行，而模型的修改是 200 行，说明模型过度编写了。`conciseness_reward = max(0, 1 - |model_lines - gold_lines| / gold_lines)` 是一个简单有效的辅助信号。

3. **行为惩罚**：只有在 1 和 2 建立之后才考虑——在有了可靠 ground truth 的基础上，才能判断"空壳行为"是否真的与 reward 相关。

### 5.2 CursorBench 的构建方法

CursorBench 的任务**直接来自 Cursor 工程团队真实的编码 session**，完全绕开训练集污染。

**与公开基准的结构差异**（Figure 7）：

| 维度 | SWE-bench Verified/Multilingual | CursorBench (Edit-v3) |
|------|--------------------------------|-----------------------|
| 参考 diff 中位数行数 | 7–10 行 | **181 行** |
| 问题描述中位数长度 | 1,185–3,055 字符 | **390 字符** |

CursorBench 的任务需要**更大范围的代码修改**（中位数 181 行，均值 352 行），同时 prompt **更加欠规范**（中位数仅 390 字符，远低于公开基准的 1,185–3,055 字符）。这种组合准确反映了真实软件工程的内在难度：开发者给出模糊的意图，agent 必须自行推断并作出大量修改。

🔍 **深入理解：欠规范 prompt + 大范围修改的组合难度**

"390 字符 prompt → 181 行代码修改"这个比例揭示了 CursorBench 任务的核心挑战：**意图到实现的映射**是高度欠约束的。这意味着：

- 评测不能用简单的字符串匹配或 AST diff，必须用 LLM 评估"意图是否被满足"
- 单元测试必须由人工精心设计，因为不存在唯一的"正确 diff"
- 模型必须学会"意图推断"而非"指令跟随"——这是一个根本不同的能力维度

**对用户的 423 prompts 的启示**：你的 prompts 是否也是欠规范的？如果你的 prompt 是高度规范的（明确指定要修改哪个函数、改成什么），则 compile-only reward 可能是足够的，因为正确答案空间小；如果你的 prompt 是欠规范的（"优化这个模块的性能"），则 compile-only 完全无法区分好的优化和坏的优化，必须引入更丰富的 reward。

**CursorBench 随时间持续演进**（Figure 9）：
- CursorBench-0：均值 163 行，涉及 3 个文件
- CursorBench-3：均值 **352 行**，涉及 **8 个文件**（+116% 代码行数，+167% 文件数）

随着用户工作流演化，团队持续更新基准，确保评测不会饱和，始终对齐真实任务的前沿难度。

**补充评测套件**包括：
- **意图评测（Intent Evaluation）**：评估模型对模糊 prompt 的处理
- **指令跟随评测（Instruction-Following Evaluation）**：评估对系统 prompt、用户 prompt、规则的遵循
- **积极编辑评测（Eager Editing Evaluation）**：评估模型在不应编辑时是否克制
- **代码质量评测（Code Quality Evaluation）**：评估代码和注释的质量
- **中断评测（Interruption Evaluation）**：评估模型对 mid-rollout 中断和用户反馈的响应

---

## 6 基础设施（略读）

### 6.1 训练基础设施

**并行策略**：使用 Context Parallelism（CP）作为主要长上下文 scaling 维度，取代原有 Tensor Parallelism。CP 在各 projection 中保留完整隐藏维度，计算效率优于 TP。对 MLA（Multi-Head Latent Attention）架构的 CP 实现：本地计算 KV latent 向量 → all-gather across CP ranks → 计算 KV projection，最大化 CP 通信与 Q projection 计算的 overlap。

MoE 设计解耦 Expert Parallelism（EP）与 Tensor Parallelism：EP=8, CP=2（预训练阶段）；EP=8, CP=8（RL 阶段）。使用 DeepEP 实现高吞吐 token dispatch/combine。

**量化**：使用 MXFP8（前向传播）和 NVFP4（per-block scaling，block size=16，FP32 per-token scales）。原始 NVFP4 的 per-tensor scaling 在 RL 训练中引起数值不稳定（batch 依赖 + inter-token scale 泄露），切换到 per-token scaling 后解决。

**Sequence Packing**：RL 阶段不同 prompt 的 rollout 长度差异极大，每个训练步骤前运行全局 sequence packing，均衡 DP 计算负载。

### 6.2 RL 基础设施

**四解耦服务架构**：训练（Training）/ 环境（Environments）/ 推理（Inference）/ 评测（Evaluations），支持独立 scaling 和分区，生产训练任务横跨 3 个 GPU 计算区域 + 4 个 CPU 计算区域。

**Anyrun 沙盒环境**：有状态代码库环境是 post-training stack 的一等公民。每个环境运行在专用的 Firecracker VM 上，支持完整开发环境（含浏览器和 GUI）。Anyrun 集群每秒可调度超过 500 个 pod。支持文件系统和内存级别的 fork + snapshot，用于 mid-trajectory rollout checkpointing。

**推理与权重同步**：与 Fireworks AI 合作运行 RL 推理。每个训练步骤结束后，通过上传到共享 S3 bucket 将更新权重同步到推理引擎，使用**增量压缩（delta compression）**——每个 rank 缓存上次上传内容，只传输与新权重的 diff，压缩后通常只有数 GB（对 1T 参数模型）。下载在推理副本之间分片，与计算完全流水线化，**训练从不阻塞**。

🔍 **深入理解：Cursor 的 RL 基础设施规模，以及对用户"tricks 可移植性"的判断**

了解 Cursor 的基础设施规模，有助于诚实评估哪些技术细节对用户有参考价值，哪些是"规模特权"：

**规模参数估算**：
- 3 GPU 计算区域 + 4 CPU 计算区域：推测每区域至少 8–16 个 GPU 节点，总计 ~200–500 张 H100/B300
- Anyrun：每秒 500 个 pod 调度 → 每步 rollout 可并行运行数百个 agent 会话
- 推测每步 training batch 包含 1000–5000 个 rollout（才能填满如此大规模的集群）

**可移植的（规模无关）**：
- $k_1$ vs $k_3$ KL 估计器的选择：纯算法决策，在任何规模下都适用，且代码改动极小
- 去掉长度标准化（Dr. GRPO）：同样是纯算法，在 64 episodes/step 下反而更重要（因为小 batch 更容易出现 all-correct/all-wrong group）
- 非线性长度惩罚的函数形式：可以用轻量级版本（单一 shaping 项代替多项 shaping）

**不可移植的（规模依赖）**：
- 产品专项惩罚的细粒度多维 shaping：需要 1000+ episodes 统计量
- 动态引入行为 reward：需要人力监控大规模 rollout
- PipelineRL 风格权重同步：在同步小规模训练中没有 off-policy 问题，不需要这个
- Anyrun Firecracker VM：用于真实测试执行，这是 Cursor reward 质量的核心，但搭建成本极高

---

## 7 结果

### 7.1 CursorBench 结果

| 模型 | CursorBench | SWE-bench Multi. | Terminal-Bench |
|------|-------------|------------------|----------------|
| **Composer 2** | **61.3** | **73.7** | **61.7** |
| Composer 1.5 | 44.2 | 65.9 | 47.9 |
| Composer 1 | 38.0 | 56.9 | 40.0 |
| Opus 4.6 High | 58.2 | 75.8 / 77.8 | 58.0 / 65.4 |
| Opus 4.5 High | 48.4 | 73.8 / 76.2 | 52.1 / 59.8 |
| GPT-5.4 | 63.9 | 76.8 / – | 66.5 / 75.1 |
| GPT-5.3 Codex | 59.1 | 74.8 / – | 64.8 / 77.3 |
| GPT-5.2 | 56.5 | 68.3 / – | 60.5 / 62.2 |
| GLM-5 | 42.7 | 66.9 / 73.3 | 59.6 / 56.2 |
| Kimi K2.5 | 36.0 | 65.1 / 73.0 | 47.3 / 50.8 |

Composer 2 相对 Kimi K2.5（base model）在 CursorBench 上提升 **70%**，验证了持续预训练 + RL 专化路线的有效性。Composer 2 在 CursorBench 的成本-性能 Pareto 前沿上取得优势（Figure 11）——在 token 效率上保持竞争力的同时，推理成本远低于同级别 frontier 模型。

### 7.2 公开 Benchmark

- **SWE-bench Multilingual**：73.7，比 Composer 1.5 提升 7.8%，比 Composer 1 提升 16.8%
- **Terminal-Bench**：61.7，比 Composer 1.5 提升 13.8%，比 Composer 1 提升 21.7%

每代 Composer 在两个 benchmark 上均显示一致性提升，表明持续预训练 + RL 投入带来复利效益。

🔍 **深入理解：从 benchmark 数字读出来的规模信号**

注意 Kimi K2.5（base model）在 SWE-bench Multilingual 上的得分：65.1（Cursor harness）/ 73.0（public harness）。两者差距 7.9 分，说明 harness 本身对得分有显著影响。Cursor 的 harness 更接近真实使用场景，要求更严格。

这也解释了为什么 Composer 2 的 SWE-bench Multi 得分（73.7）与 Opus 4.6（75.8）接近：公开 benchmark 的天花板受制于数据污染和 benchmark saturation，真正的差距体现在 CursorBench（61.3 vs 58.2）。

对用户的 paper 写作建议：如果你的模型在公开 benchmark（如 HumanEval、MBPP）上与 frontier 模型接近，不要把这当成主要贡献，因为这些 benchmark 容易 saturate 且容易污染。真正有说服力的是你**自建的、真实任务来源的**评测结果。

---

## 8 结论

Composer 2 证明：**从强通用模型出发，通过持续预训练 + 强化学习可以将其专化为领域级 frontier 模型**。核心洞察是：规模化训练时，**必须保证训练与目标领域的分布匹配**——通过 CursorBench（自建基准）、harness 对齐（与生产环境相同）、环境工程、行为 reward 开发，以及严格的基础设施可靠性来保障这一点。

未来方向：扩展模型处理更长 horizon 问题的能力，既包括算法层面（有效利用更长 training signal），也包括基础设施层面（支持忠实的长 horizon 问题）。

🔍 **深入理解：Composer 2 的"核心洞察"对小规模实验的终极含义**

Cursor 结论段有一句话值得高亮：**"必须保证训练与目标领域的分布匹配"**。对于 horizon-rl 用户，这句话的展开含义是：

你的 v3-shaped 实验失败，本质上是一个**分布不匹配**问题——不是 shaping 函数形式的问题，而是：

1. **Reward 分布**与"真实代码质量"不匹配：compile-only + 启发式 shaping 不能可靠地区分好代码和坏代码
2. **任务分布**与目标部署场景不匹配：423 prompts 的多样性和难度分布是否覆盖你真正关心的用例？
3. **Batch 规模**与信号要求不匹配：你试图从 64 episodes 中学习需要 1000+ episodes 才能显现的细粒度信号

Cursor 用了 Firecracker VM、真实单元测试、真实用户 accept 信号来解决"分布匹配"问题。你的资源约束不允许这样做，但可以选择一个**自洽的简化版**：单元测试 reward（部分分）+ 去掉所有 shaping，这比多项 shaping 更接近 Cursor 的核心成功要素。

---

## 译者关键洞察（写给 horizon-rl 实验）

### Composer 2 与 horizon-rl 的设定对比

理解 Composer 2 对 horizon-rl 的参考价值，必须先正视两者之间的**规模鸿沟**：

| 维度 | Composer 2 (Cursor) | horizon-rl (用户) |
|------|---------------------|-------------------|
| Base model | Kimi K2.5（1.04T 参数，32B active，MoE） | 4B 参数全量模型 |
| 训练方式 | 全参数更新 | LoRA |
| Batch size | 推测 1000+ episodes/step（跨多区域） | 64 episodes/step |
| 训练数据 | 1T+ token 继续预训练 + 大规模 RL 任务库 | 423 train prompts |
| Reward 信号 | 真实测试套件执行 + 用户 accept/reject 信号 + 多维行为 reward | compile-only binary reward |
| 环境 | 真实 Cursor harness，Anyrun 沙盒（Firecracker VM） | 自定义编译检查 |
| RL 算法 | GRPO 变体（去除长度标准化，$k_1$ KL 估计） | GiGPO |
| Product penalty | 有（真实测试执行验证 + 用户信号 ground truth） | 曾尝试（v3-shaped，失败） |

### v3-shaped 为什么失败？Composer 2 为什么成功？

用户的 v3-shaped 实验引入了以下 shaping 项：
- `empty_section_penalty = 0.05`
- `unused_describe_penalty = 0.03`
- `used_describe_bonus = 0.04`
- `repeat_submit_penalty = 0.10`

结果：val 全程停滞在 71.9（step 10/30/40），从未突破 base rate 73.4。

**根本原因分析**：

**1. 小 batch 破坏 GRPO 归一化**

GRPO 的 advantage 计算依赖 group 内归一化：每个 prompt 的 K 条 rollout 共享同一组均值/标准差。引入 shaping 后，每条 rollout 的总 reward 变成"binary compile reward + 若干小数量级的 shaping 项之和"。

在 64 episodes/step 的小 batch 下，shaping 项的**噪声信噪比极低**：
- 每个 group 只有少量样本（典型为 8 或 16）
- shaping 信号（0.03–0.10 量级）叠加在 binary reward（0 或 1）上
- Group 内的 advantage 方差主要由 binary reward 决定，shaping 项的分辨率被**淹没**

在大 batch（1000+ episodes）下，统计量稳定，shaping 的细粒度信号才能从噪声中浮现。

**2. 没有 ground truth 来 ground shaping**

Cursor 的 product penalty（惩罚"create to-do list but leave unfinished"）有两层 ground truth：
- **测试套件**：to-do 项里的功能是否通过了真实单元测试？
- **用户信号**：用户是否 accept 了这段代码？

horizon-rl 的 `empty_section_penalty` 是纯启发式规则——检测"有 describe 但没有 code"的 section，但**没有任何外部 oracle 验证这个检测是否与"真正的代码质量"相关**。

在没有可靠 ground truth 的情况下，shaping 函数可能在奖励"规避检测的 hack"而非"真正的编码行为"。

**3. LoRA + 小 base 的优化曲面更平**

4B LoRA 模型的参数空间远比 32B 全参数模型紧凑，policy gradient 在这个曲面上的信噪比本来就低。引入额外的小量级 shaping 项，相当于在一个已经嘈杂的梯度信号上叠加更多噪声，最终 policy 什么都学不到，停留在 base rate。

### 从 Composer 2 可以真正移植的内容

**可以移植（有实质收益可能）**：

1. **非线性长度惩罚公式**（§4.2 的 $C_{\text{length}\{k,q\}}(x)$）

   在小 batch 下，一个**简单、单一的长度惩罚项**比多个复合 shaping 项更有信号。建议将 token 计数作为 $x$，选取 $q=0.7, k=0.5$ 的参数，施加非常小的权重（0.01–0.02 量级），确保不破坏 group 内的 reward 方差结构。这比用户 v3 的多项 shaping 更干净。

2. **去掉长度标准化（Dr. GRPO 改动）**

   检查当前 GiGPO 实现中是否存在类似 GRPO 的 group advantage 除以标准差操作。若有，尝试去掉，防止病态的 full-correctness group 导致微小行为差异被过度放大。

3. **任务分布设计的思路**

   Composer 2 的训练任务覆盖"iterate on feature / debug / new feature / refactor..."等多个子类型，且后期上采样难点。对 horizon-rl 而言，423 prompts 的多样性是否足够覆盖不同难度区间值得检查——如果 prompts 都集中在同一难度，policy gradient 无法学到难度适应行为。

**不应该直接移植（规模不匹配）**：

1. **多维度 product penalty**：`empty_section_penalty`、`unused_describe_penalty` 等组合 shaping——在 64 episodes/step 下信噪比不足，已经实证失败。

2. **动态行为 reward（"监控 emergent behavior 后引入新 reward"）**：Cursor 能这么做，是因为有人力持续监控大规模 rollout 中的模式，且有真实用户信号作为 ground truth。用户当前阶段不具备这个条件。

3. **Router replay / MoE 对齐**：用户当前模型不是 MoE 架构，不适用。

### Composer 2 对论文写作的价值

Composer 2 是**写给 horizon-rl 实验 paper 的最佳引用**：

- **agentic RL 框架的权威参考**：Composer 2 是目前公开发表的、最接近"真实代码库 + 多 turn agent + sandbox 环境"设定的 RL 工作，比 SWE-agent、Agentless 等更贴近用户场景。

- **v3-shaped 失败的反证支撑**：Cursor 自己也遇到了"product penalty 需要 ground truth"这个问题（他们靠真实测试套件解决），用户可以在 paper 的 "What Did Not Work" 节引用此文，说明：即使是 Cursor 这样有充分信号的团队，behavior shaping 也需要可靠的外部 oracle，而非纯启发式规则。

- **异步 RL pipeline 的设计参照**：§4.1 的 PipelineRL-style weight sync、off-policy divergence 控制策略，可作为 horizon-rl 未来扩展 batch size 时的基础设施参考。

- **scale gap 的诚实陈述**：论文中可直接对比 Table（见上），诚实呈现"我们在 Composer 2 框架下能做什么 / 不能做什么"，这比回避对比更有说服力。

### 简明操作建议（面向下一步实验）

若要在现有 horizon-rl 基础上小成本改进：

```
# 尝试方向：单一轻量长度惩罚，替代多项复合 shaping
reward = binary_compile_reward
       - 0.01 * C_length(weighted_token_count, k=0.5, q=0.7)

# 移除所有 v3 shaping 项:
# - empty_section_penalty      <- 删除
# - unused_describe_penalty    <- 删除
# - used_describe_bonus        <- 删除
# - repeat_submit_penalty      <- 删除
```

若要根本性地提升 reward 信号质量，真正的突破口是**引入比 compile-only 更细粒度的 reward**——例如：unit test execution（部分通过即给部分分），或基于 code diff 大小的 conciseness reward，而不是行为 shaping。这才是 Cursor 的核心杠杆所在，而用户当前还没有触及。
