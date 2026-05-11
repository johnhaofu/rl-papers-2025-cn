# DeepSeek-R1：通过强化学习激励大语言模型推理能力

**arXiv**: 2501.12948 · **作者**: DeepSeek-AI · **2025-01**

---

## 摘要

通用推理长期以来是人工智能领域最艰难的挑战之一。以大语言模型（LLM）和思维链（CoT）提示为代表的近期突破，在基础推理任务上取得了显著成果，但这些成功高度依赖于大量人工标注的推理轨迹，且模型能力在更复杂问题上仍显不足。

本文证明：**LLM 的推理能力可以通过纯强化学习（RL）来激励，无需人工标注推理轨迹**。我们提出的 RL 框架能够促使模型涌现出自我反思、验证和动态策略适应等高级推理模式。由此训练的模型在数学、编程竞赛和 STEM 领域取得了卓越性能，超越了依赖人工示范的传统监督学习方法。此外，大规模模型涌现出的推理模式可以系统性地蒸馏到更小模型中，提升小模型的推理能力。

> 🔍 **深入理解：摘要的核心主张**
>
> **这篇论文在挑战什么？** 在 R1 之前，主流范式是：先用高质量人工标注的推理数据做 SFT，再用 RL 微调——RL 只是"锦上添花"，SFT 提供主要能力。R1-Zero 直接证明：跳过 SFT，纯 RL 就能让模型"自学"出高质量推理策略，包括人工标注数据里可能根本没有的推理路径。
>
> **为什么说这是范式级突破？** 传统 SFT 的天花板是"人类推理示范的质量上限"。纯 RL 的探索空间不受此限制——模型可以发现比人类教师数据更高效的推理策略，就像 AlphaGo 发现了人类棋手几千年来没有找到的落子法。
>
> **对 horizon-rl 的启示**：你的 Qwen3-4B 用 GiGPO + binary compile reward 做代码生成，本质上是同一范式——让 RL 从 binary 信号中自发发现"能编译通过"的生成策略。R1 的经验直接适用：纯 binary reward 足够，不需要人工设计推理步骤。

---

## 1. 引言

推理能力是人类智能的基石，使人能完成从数学解题到逻辑演绎、编程等复杂认知任务。近期研究表明，将 LLM 扩展到足够大的规模后，推理能力可以作为涌现行为出现；同时，CoT 提示通过让模型生成中间推理步骤，显著提升了复杂任务的性能。

然而，现有方法存在明显局限：**依赖人工标注的推理轨迹限制了可扩展性，并引入了认知偏差**。通过将模型约束为复现人类思维过程，其性能上限被人为锁定在人类提供的示例之内，阻止了对更优、非人类式推理路径的探索。

为此，我们探索通过 RL 框架让 LLM 自发进化出推理能力，对人工标注的依赖降至最低。具体而言，我们以 DeepSeek-V3-Base 为基础，采用**群体相对策略优化（GRPO）**作为 RL 框架，reward 信号仅基于最终答案相对于标准答案的正确性，不对推理过程本身施加约束。

我们绕过了 RL 训练前的传统监督微调（SFT）阶段。这一设计选择源于一个假设：人类预设的推理模式可能限制模型探索，而无约束的 RL 训练更有利于模型发展出新颖的推理能力。

通过这一过程（详见第 2 节），我们的模型——**DeepSeek-R1-Zero**——自然地发展出了多样化、复杂的推理行为：在解决推理问题时，模型表现出生成更长回答的倾向，并在每次回答中融入验证、反思和探索替代方案的过程。

尽管 DeepSeek-R1-Zero 推理能力出色，但它面临可读性差和语言混用的问题（中英文混杂在同一 CoT 回答中）。为此，我们引入了 **DeepSeek-R1**——通过集成拒绝采样、强化学习和监督微调的多阶段学习框架训练，继承了前者的推理能力，同时通过额外的非推理数据对齐了模型行为与人类偏好。

为了让强大的 AI 以更低的能耗被更广泛地使用，我们还蒸馏了数个更小的模型并公开发布。这些蒸馏模型在推理能力上表现出色，超过了同尺寸原始指令微调模型的性能。

> 🔍 **深入理解：R1-Zero vs. R1 的本质区别**
>
> | 维度 | DeepSeek-R1-Zero | DeepSeek-R1 |
> |------|-----------------|-------------|
> | 训练起点 | DeepSeek-V3-Base（纯 RL，无 SFT） | 冷启动 SFT → RL → SFT → RL（多阶段） |
> | 推理能力 | 强，AIME 77.9% pass@1 | 更强，79.8% pass@1 |
> | 可读性 | 差，语言混用 | 好，对话风格流畅 |
> | 泛化能力 | 仅限推理任务 | 推理 + 写作 + 开放域问答 |
> | 学术价值 | 证明"纯 RL 可以涌现推理" | 证明"多阶段可工程化推理模型" |
>
> **对 horizon-rl 的具体含义**：R1-Zero 的结论是"binary reward 足够激励出推理"。R1 的结论是"要做一个生产可用的模型，需要冷启动数据 + 多阶段训练"。你当前的 v1（val 78%）已经接近 R1-Zero 在 AIME 上的初始水平，这是一个好的起点，但要突破 v2-distill 的 OOD 问题，需要 R1 式的多阶段策略。

---

## 2. DeepSeek-R1-Zero

本节详细阐述 DeepSeek-R1-Zero 的训练过程——完全依赖强化学习，不使用监督微调。为实现大规模 RL 效率，我们采用**群体相对策略优化（GRPO）**。

### 2.1 群体相对策略优化（GRPO）

GRPO（Shao 等，2024）是我们用于训练 DeepSeek-R1-Zero 和 DeepSeek-R1 的 RL 算法，最初是为简化训练流程、降低 PPO 资源消耗而提出的。

对每个问题 $q$，GRPO 从旧策略 $\pi_{\theta_{old}}$ 中采样一组输出 $\{o_1, o_2, \cdots, o_G\}$，然后通过最大化以下目标来优化策略模型 $\pi_\theta$：

$$\mathcal{J}_{GRPO}(\theta) = \mathbb{E}[q \sim P(Q), \{o_i\}_{i=1}^G \sim \pi_{\theta_{old}}(O|q)]$$

$$\frac{1}{G} \sum_{i=1}^{G} \left( \min\left( \frac{\pi_\theta(o_i|q)}{\pi_{\theta_{old}}(o_i|q)} A_i, \text{clip}\left( \frac{\pi_\theta(o_i|q)}{\pi_{\theta_{old}}(o_i|q)}, 1-\varepsilon, 1+\varepsilon \right) A_i \right) - \beta \mathbb{D}_{KL}\left(\pi_\theta \| \pi_{ref}\right) \right) \tag{1}$$

$$\mathbb{D}_{KL}(\pi_\theta \| \pi_{ref}) = \frac{\pi_{ref}(o_i|q)}{\pi_\theta(o_i|q)} - \log \frac{\pi_{ref}(o_i|q)}{\pi_\theta(o_i|q)} - 1 \tag{2}$$

其中 $\pi_{ref}$ 是参考策略，$\varepsilon$ 和 $\beta$ 是超参数，$A_i$ 是优势值，由同组中所有输出对应的奖励 $\{r_1, r_2, \ldots, r_G\}$ 计算得出：

$$A_i = \frac{r_i - \text{mean}(\{r_1, r_2, \cdots, r_G\})}{\text{std}(\{r_1, r_2, \cdots, r_G\})} \tag{3}$$

> 📐 **公式解释：GRPO 目标函数**
>
> **符号含义**：
> - $\mathcal{J}_{GRPO}(\theta)$ — 对 actor 参数 $\theta$ 的优化目标，最大化此值
> - $G$ — 每个问题采样的输出数量（论文中 $G=16$）
> - $\frac{\pi_\theta(o_i|q)}{\pi_{\theta_{old}}(o_i|q)}$ — 重要性采样比率（importance ratio），记为 $\rho_i$
> - $A_i$ — 第 $i$ 条输出的优势估计（见公式 3）
> - $\text{clip}(\cdot, 1-\varepsilon, 1+\varepsilon)$ — 将概率比裁剪在 $[0.9, 1.1]$（$\varepsilon=0.1$）或 $[-9, 11]$（clip ratio=10）的安全范围内
> - $\beta \mathbb{D}_{KL}(\pi_\theta \| \pi_{ref})$ — KL 散度惩罚项，防止策略偏离参考模型过远（$\beta=0.001$）
> - $\pi_{ref}$ — 参考策略，每 400 步更新一次（替换为最新 policy）
>
> **关键设计：为什么用 group 内的标准化？**
>
> 公式 3 中，$A_i = \frac{r_i - \bar{r}}{\text{std}(r)}$，是对同一问题的 $G$ 条回答做 z-score 标准化。这有两个作用：
> 1. **去中心化**：$r_i - \bar{r}$ 使 advantage 以"同组均值"为基准，而不是以绝对奖励为准。如果所有回答都答对（$r_i=1$），$A_i=0$，没有学习信号——这反而省去了不必要的梯度更新。
> 2. **归一化**：除以标准差使得不同问题之间的 advantage 尺度一致，有助于训练稳定性。
>
> **GRPO 与 PPO 的核心差异**：PPO 用一个学到的 value network（critic）来计算 advantage，$A_t^{PPO} = r_t + \gamma V(s_{t+1}) - V(s_t)$。GRPO 没有 critic，直接用 group 内的统计量作为 baseline，每条 response 内所有 token 共享同一个 $A_i$。这省去了一个与 actor 同等大小的 value model，但代价是 token 级别的信用分配（credit assignment）粒度更粗。
>
> **边界情况**：
> - 若 $G=1$（只采样一条回答）：$\text{std}=0$，除以零，GRPO 退化；所以必须 $G \geq 2$
> - 若所有 $G$ 条回答 reward 相同（全对或全错）：$A_i=0$，对所有 token 都没有学习信号——这是 GRPO 面临 "all-correct" 或 "all-wrong" 问题时的盲区
> - 若 $G$ 很大：group 内的统计量更稳定，但计算成本线性增加
>
> **对 horizon-rl / GiGPO 的直接关联**：你使用的 GiGPO 是 GRPO 的变体，核心也是 group-level advantage。binary compile reward 的稀疏性意味着很多 group 会出现"全错"（都不能编译），此时 $A_i=0$，训练停滞。这正是 v3-shaped 中停滞的根本原因之一。

> 📐 **公式解释：GRPO 中的 KL 散度（无偏估计器）**
>
> $$\mathbb{D}_{KL}(\pi_\theta \| \pi_{ref}) = \frac{\pi_{ref}(o_i|q)}{\pi_\theta(o_i|q)} - \log \frac{\pi_{ref}(o_i|q)}{\pi_\theta(o_i|q)} - 1$$
>
> 这是 KL 散度的一个**无偏估计器**（Schulman, 2020），通过重要性采样构造，可以直接加入损失函数中反向传播，无需对 $\pi_{ref}$ 求梯度。其中：
> - 当 $\pi_\theta = \pi_{ref}$ 时，此值 = $1 - \log 1 - 1 = 0$（KL 为 0，两个分布相同）
> - 当 $\pi_\theta$ 与 $\pi_{ref}$ 相差较大时，此值 $> 0$，给出正的惩罚
>
> 在 PPO 中，KL 惩罚通常以 per-token 密集奖励的形式加入；GRPO 则直接将其加入目标函数，在 sequence 级别施加约束，这使 PPO 更容易因 KL 惩罚压缩 response 长度（因为每个 token 都被扣罚），而 GRPO 避免了这一副作用。

### 2.2 奖励设计

奖励是训练信号的来源，决定了 RL 优化的方向。对于 DeepSeek-R1-Zero，我们采用**基于规则的奖励**，在数学、编程和逻辑推理领域提供精确的反馈。我们的规则奖励系统主要包含两类：

**准确性奖励（Accuracy Rewards）**：评估回答是否正确。对于有确定性结果的数学题，模型需按指定格式（如带方框的答案）提供最终答案，从而实现可靠的规则验证。对于代码竞赛题，使用编译器对预定义测试用例评估代码的正确性。

**格式奖励（Format Rewards）**：通过强制执行特定格式要求来补充准确性奖励。具体而言，模型被激励将其推理过程封装在 `<think>` 和 `</think>` 标签内，确保思维过程被明确标注，提升可解释性并便于后续分析：

$$\text{Reward}_{rule} = \text{Reward}_{acc} + \text{Reward}_{format} \tag{4}$$

> 📐 **公式解释：规则奖励的加和结构**
>
> **符号含义**：
> - $\text{Reward}_{acc}$ — 准确性奖励：$\{0, 1\}$ 二值，答案与标准答案匹配则得 1
> - $\text{Reward}_{format}$ — 格式奖励：输出包含完整 `<think>...</think><answer>...</answer>` 结构则得分
> - 两者等权相加，最高得分为 2
>
> **为什么不用神经奖励模型（Neural RM）？** DeepSeek 团队明确指出：不使用基于模型的奖励（无论是结果导向还是过程导向的）来进行推理任务。原因是神经 RM 在大规模 RL 中容易被"reward hacking"——policy 会找到让 RM 打高分的捷径，而不是真正提升推理能力。基于规则的奖励没有可被利用的"漏洞"（数学答案对就是对，错就是错），因此更可靠。
>
> **格式奖励的微妙作用**：单独的 `<think>` 格式奖励不会教模型"如何思考"，只会强制模型"把思考过程写出来"。真正的推理策略完全由准确性奖励驱动。这是 R1-Zero 证明的关键点：格式奖励只是"容器"，内容完全由 RL 自发涌现。
>
> **对 horizon-rl 的启示**：你的 binary compile reward 等价于 $\text{Reward}_{acc}$。是否需要格式奖励（例如要求生成完整的 Liquid 模板结构）？根据 R1-Zero 的经验：**格式奖励在初期有助于让模型学会输出结构，但一旦模型学会基本格式后就可以移除，避免模型为了拿格式分而牺牲内容质量**。

准确性奖励和格式奖励以相同权重组合。值得注意的是，我们**刻意不使用基于神经网络的奖励模型**（无论是结果导向还是过程导向）来进行推理任务。这一决策基于我们的观察：神经奖励模型在大规模 RL 过程中容易遭受 reward hacking，并且重新训练奖励模型需要大量计算资源，还会引入额外的流程复杂性。

### 2.3 在 LLM 中激励推理能力

我们在 DeepSeek-V3-Base 上应用 RL 技术训练 DeepSeek-R1-Zero。训练期间，我们设计了一个简洁的模板（见表 1），要求模型先产生推理过程，再给出最终答案。我们有意将约束限制在这种结构化格式上，避免任何内容特异性的偏置，以便准确观察模型在 RL 过程中的自然演化。

**训练结果**：AIME 2024 上的 pass@1 分数从初始的 15.6% 跃升至 **77.9%**，通过 self-consistency（多数投票）解码可进一步提升至 **86.7%**，超越了人类参赛者的平均水平。这在编程竞赛、研究生级别的生物学、物理学和化学题上也得到了验证。

**响应长度的自然增长**：随着训练推进，DeepSeek-R1-Zero 展现出思考时间的持续增加——完全由内在适应而非外部修改驱动。模型通过长 CoT 进行渐进性推理优化，生成数百乃至数千个 token 来探索并改进问题求解策略。

这种思考时间的增加催生了复杂行为的自主发展，尤其是反思性推理和对备选方案的系统性探索。更值得关注的是，DeepSeek-R1-Zero 出现了**"Aha Moment"**（顿悟时刻）。

> 🔍 **深入理解："Aha Moment" 的完整机制**
>
> **什么是 Aha Moment？** 论文表 2 展示了一个中间版本 DeepSeek-R1-Zero 的典型案例：
>
> ```
> 问题：若 a > 1，则方程 √(a - √(a+x)) = x 实数解之和为？
>
> 模型回答（<think> 内）：
> To solve the equation, let's start by squaring both sides...
> (a - x²)² = a + x  →  x⁴ - 2ax² + ... = 0
> ...
> Wait, wait. Wait. That's an aha moment I can flag here.
> Let's reevaluate this step-by-step to identify if the correct sum can be...
> ```
>
> 模型自发使用"wait"这个词重新审视自己的推导，发现了潜在错误，并重新开始——这不是训练数据里有的模式，而是 RL 过程中涌现的**自我纠错行为**。
>
> **为什么这令人震惊？** 在 SFT 训练中，模型最多能学到"人类如何自我纠错"（模仿）。在纯 RL 训练中，模型发现"自我纠错"是提升准确率、获得更高 reward 的有效策略，**主动进化出**这种行为。
>
> **量化证据**：反思词语（"wait", "mistake", "however", "but", "retry", "verify", "wrong", "evaluate", "check"）的使用频率在训练过程中提升了 5-7 倍。"wait" 这个词在步骤 0-4000 几乎不出现，步骤 4000-7000 偶尔出现，步骤 8000 后出现显著峰值——这是一种有阶段性的"顿悟"，不是线性增长。
>
> **对 horizon-rl 的启示**：在 Shopify template gen 场景下，类似的"Aha Moment"可能表现为：模型尝试生成某个 Liquid 语法块，发现编译失败（reward=0），然后通过某种"回退并重新尝试"的模式找到了正确的语法。如果你的 batch 够大（64 episodes/step）且训练够长（>2K steps），这种模式有可能自然涌现。关键是：**不要过早停训！**

**DeepSeek-R1-Zero 的局限**：尽管推理能力强大，但存在两个主要问题：
1. **可读性差**：作为多语言语料训练的 DeepSeek-V3-Base，在 RL 过程中会产生语言混用（中英文混杂在同一 CoT 中）
2. **泛化范围有限**：基于规则的 RL 训练聚焦于推理任务，在写作、开放域问答等更广泛领域性能有限

---

## 3. DeepSeek-R1

为解决 R1-Zero 的问题，我们开发了 DeepSeek-R1，采用多阶段学习框架（见图 2），整合了拒绝采样、强化学习和监督微调。

### 3.1 多阶段训练流程概述

整个 DeepSeek-R1 的训练流水线如下：

**阶段 0：R1-Zero 基线**
在 DeepSeek-V3-Base 上直接运行 GRPO（不带冷启动 SFT），得到 DeepSeek-R1-Zero。

**阶段 1：冷启动 SFT（Dev1）**
收集少量（数千条）展示"对话式、人类友好思考过程"的长 CoT 数据，对 DeepSeek-V3-Base 做初始 SFT，得到 R1-Dev1。这些冷启动数据的特点：
- 推理过程以第一人称视角呈现
- 包含反思和验证步骤
- 语言一致（不混用）
- 最终用可读摘要总结答案

**阶段 2：第一阶段 RL（Dev2）**
以 Dev1 为起点，在推理 prompt（数学、代码、逻辑）上运行 GRPO，使用规则奖励 + 语言一致性奖励。语言一致性奖励（公式 7）定义为：

$$\text{Reward}_{language} = \frac{\text{Num}(\text{Words}_{target})}{\text{Num}(\text{Words})} \tag{7}$$

**阶段 3：拒绝采样 SFT + 扩展数据（Dev3）**
从第一阶段 RL 检查点做拒绝采样（每个 prompt 采样多次，保留正确且可读的），同时加入非推理数据（写作、事实问答等），对 DeepSeek-V3-Base 做第二轮 SFT，得到 R1-Dev3。

**阶段 4：第二阶段 RL（最终 R1）**
以 Dev3 为起点，用混合 reward 在推理 + 通用数据上做最终 RL：

$$\text{Reward} = \text{Reward}_{reasoning} + \text{Reward}_{general} + \text{Reward}_{language} \tag{8}$$

$$\text{Reward}_{reasoning} = \text{Reward}_{rule} \tag{9}$$

$$\text{Reward}_{general} = \text{Reward}_{reward\_model} + \text{Reward}_{format} \tag{10}$$

> 🔍 **深入理解：多阶段流水线的设计逻辑**
>
> **为什么需要冷启动数据？**
>
> R1-Zero 证明了纯 RL 能涌现推理，但代价是可读性差和语言混用。冷启动数据的作用不是"教模型如何推理"（RL 会处理这个），而是提供一个"格式模板"——告诉模型"用第一人称、保持语言一致、最后写摘要"。这是 RL 优化之前的最小先验注入。
>
> **Dev1 为什么在 AIME 上比 R1-Zero 差？**（见表 3）
>
> 冷启动数据量少，SFT 后推理能力略有退步（因为 SFT 给模型施加了格式约束，压缩了探索空间）。但 RL 阶段（Dev2）很快恢复并超越，且格式更好。这是一个经典的 SFT 与 RL 之间的 tension：SFT 提供稳定性但限制上限，RL 突破上限但需要时间预热。
>
> **第二阶段 RL 为什么只做 1700 步（且后 400 步才引入通用数据）？**
>
> 模型基于 preference reward model 做过多训练容易出现 reward hacking（见图 6）。论文发现：用神经 RM 做 preference reward 的轮次越多，代码能力越会下降（reward 上升但 Codeforces 性能下降）。因此第二阶段 RL 的目的主要是对齐，不是提升推理，步数刻意保持在 reward hacking 出现之前。
>
> **对 horizon-rl v2-distill 失败（-22.7pp OOD）的解释**：
>
> v2-distill 的失败与 R1-Distill 的设计形成鲜明对比。R1 蒸馏时用的是 800K 从 R1 采样的多样化数据，覆盖 math/code/STEM/logic/general 五类；而如果 v2-distill 的训练数据只有 423 个 Shopify 模板 prompt，distribution 太窄，SFT 会导致 OOD 性能崩溃。R1 的解决方案是：**蒸馏数据必须足够多样，甚至要包含非目标领域的数据**。

> 📐 **公式解释：语言一致性奖励**
>
> $$\text{Reward}_{language} = \frac{\text{Num}(\text{Words}_{target})}{\text{Num}(\text{Words})}$$
>
> **符号含义**：
> - $\text{Num}(\text{Words}_{target})$ — 回答中目标语言（如中文）的词数
> - $\text{Num}(\text{Words})$ — 回答中的总词数
> - 结果范围 $[0, 1]$，全目标语言时为 1
>
> **直觉**：这是一个简单但有效的代理指标，用于防止 CoT 中的语言混用。在 R1-Zero 中，由于 DeepSeek-V3-Base 的预训练数据以中英文为主，RL 过程中模型会根据 prompt 类型混用两种语言，严重影响可读性。语言一致性奖励通过直接激励"说一种语言"来解决这个问题。
>
> **副作用**：加入语言一致性奖励会在代码 benchmark 上略微降低性能（见图 7）——模型会更保守地选择词语以保持语言纯净，有时会放弃某些英文技术术语。论文认为这是可接受的 tradeoff，因为对用户体验的提升更重要。
>
> **对 horizon-rl 的意义**：你的任务是生成 Shopify Liquid 模板，本质上是代码（英文关键字为主）+ 可能的注释。语言一致性奖励在这个场景下可能反而有害，因为 Liquid 模板的"语言"本身就是混合的（HTML + Liquid 语法）。不建议引入类似奖励。

### 3.2 基于模型的奖励

对于通用数据（非推理任务），规则验证不再可行，我们转而使用奖励模型来捕捉人类偏好：

**有益性奖励模型**：通过 arena-hard prompt 格式生成偏好对，用 DeepSeek-V3 做四次评判取均值（消除位置偏差），保留分差 $\Delta > 1$ 的配对。共收集 66,000 对数据：

$$\text{Reward}_{helpful} = RM_{helpful}(Response_A, Response_B) \tag{5}$$

**安全性奖励模型**：使用 106,000 条 prompt，模型回答被标注为"安全"或"不安全"，使用 point-wise 方法训练（非 pairwise）：

$$\text{Reward}_{safety} = RM_{safety}(Response) \tag{6}$$

### 3.3 训练超参数

**第一阶段 RL（R1-Zero / Dev2）**：
- 学习率：3e-6，KL 系数：0.001，采样温度：1.0
- 每题采样 16 条输出，最大长度 32,768 token（8.2k 步后扩展至 65,536）
- 每训练步 32 道独立题目，batch size = 512
- 每 400 步将参考模型替换为最新策略
- 每轮生成 8,192 条输出，随机切分为 16 个 mini-batch，仅训练 1 个 inner epoch

**第二阶段 RL（最终 R1）**：
- 相同配置，但温度降至 0.7（高温在此阶段导致不连贯生成）
- 共 1,700 步，最后 400 步引入通用指令数据
- clip ratio $\varepsilon$ 设为 10（大 clip ratio 在大模型上稳定性更好，小 clip ratio 会截断过多梯度）

---

## 4. 实验结果

### 4.1 各阶段性能对比（表 3）

| Benchmark | R1-Zero | R1-Dev1 | R1-Dev2 | R1-Dev3 | R1 |
|-----------|---------|---------|---------|---------|-----|
| MMLU (EM) | 88.8 | 89.1 | **91.2** | 91.0 | 90.8 |
| GPQA Diamond (Pass@1) | **75.8** | 66.1 | 70.7 | 71.2 | 71.5 |
| AIME 2024 (Pass@1) | 77.9 | 59.0 | 74.0 | 78.1 | **79.8** |
| MATH-500 (Pass@1) | 95.9 | 94.2 | 95.9 | 95.4 | **97.3** |
| Codeforces (Rating) | 1444 | 1534 | 1687 | 1746 | **2029** |
| AlpacaEval2.0 (LC-winrate) | 24.7 | 50.1 | 55.8 | 62.1 | **87.6** |
| ArenaHard (GPT-4-1106) | 53.6 | 77.0 | 73.2 | 75.6 | **92.3** |

> 🔍 **深入理解：各阶段的性能动态**
>
> **关键观察 1：冷启动 SFT（Dev1）让 AIME 从 77.9% 跌至 59.0%**
>
> 这是教科书级别的 SFT-RL tension。冷启动 SFT 为了改善可读性，对 R1-Zero 的自由探索施加了约束，短期内推理性能退步。但随后的 RL（Dev2）不仅恢复了性能（74.0%），还在最终 R1 达到 79.8%——比 R1-Zero 的 77.9% 更高。结论：**短期的性能退步是可以接受的，只要后续 RL 阶段足够充分**。
>
> **关键观察 2：Codeforces rating 从 1444 稳步提升至 2029**
>
> 这不是单次跳升，而是每个阶段都有明显提升：RL（Dev2，+153）→ SFT（Dev3，+59）→ RL（最终，+283）。每次 SFT 提供新的多样性数据，每次 RL 将这些数据转化为策略改善。这印证了 SFT 和 RL 的互补性：SFT 拓展分布，RL 优化策略。
>
> **关键观察 3：AlpacaEval（87.6）和 ArenaHard（92.3）的巨幅提升主要来自 Dev3**
>
> Dev3 的关键贡献是把写作、事实问答等非推理数据加入 SFT，使模型从"会推理但不会对话"进化为"既会推理又会对话"。最后一轮 RL 的主要贡献是这些通用能力，而不是推理能力。
>
> **对 horizon-rl v3 停滞的诊断**：v3 停在 baseline（v1 的 78%）意味着 shaped reward 没有提供额外学习信号。对比 R1 的阶段进展，可能的原因是：(1) 训练步数太少（R1-Zero 跑了 10,400 步），(2) batch size 太小（R1 每步 512，你是 64），(3) shaped reward 引入了与 binary compile reward 相互干扰的梯度。

### 4.2 与其他模型的对比（表 8）

DeepSeek-R1 在主要 benchmark 上与 OpenAI-o1-1217 持平或超越：
- **AIME 2024**：79.8% vs. o1-1217 的 79.2%
- **MATH-500**：97.3% vs. o1-1217 的 96.4%
- **Codeforces**：2029 rating，达 96.3 百分位，超越人类参与者
- **GPQA Diamond**：71.5%（博士级科学题）vs. 人类专家的 81.2%（人类专家有网络访问权限）

> 🔍 **深入理解：测试时计算扩展（Test-Time Compute Scaling）**
>
> **关键发现**：DeepSeek-R1 能根据问题难度自适应分配计算量。对简单问题（1+1=?），使用少于 7,000 个思考 token；对最难的竞赛题，超过 18,000 个思考 token。平均 8,793 个思考 token/题（AIME 2024 集合）。
>
> **与非推理模型的差距有多大？** 在同一套 2024 数学竞赛题上：
> - GPT-4o 0513：24.7% pass@1，平均 711 个输出 token
> - DeepSeek-R1：61.8% pass@1，平均 8,793 个思考 token
> - 即使 GPT-4o 用 majority voting 采样 64 次（总 token 数超过 R1），pass@1 也只能从 9.3% 提升至 13.4%（AIME 2024）——仍远低于 R1 的 79.8%
>
> **核心洞察**：majority voting 的局限在于每次采样独立进行，无法利用已有采样的信息来优化下一次采样。而 R1 在单次推理中就能自我纠错、回溯和验证，这是 CoT 的本质优势。
>
> **对 horizon-rl 的意义**：如果 Qwen3-4B 能在 template gen 任务上发展出"先生成，发现不对就回退并重试"的 CoT 策略，单次推理的 pass@1 可以远超多次独立采样的 majority voting。这需要足够长的 max_new_tokens（至少 2K+）和足够多的训练步数。

---

## 5. DeepSeek-R1 蒸馏

### 5.1 蒸馏方法

LLM 对计算资源的高需求给民主化 AI 访问带来了重大障碍。为此，我们采用模型蒸馏方法，将 DeepSeek-R1 的推理模式迁移到更小的开源模型。

具体做法：用 DeepSeek-R1 生成的 **800K 条样本**（第 B.3.3 节详述）对 Qwen 和 LLaMA 系列基础模型做 SFT：

| 蒸馏模型 | 基础模型 | 初始学习率 |
|---------|---------|-----------|
| DeepSeek-R1-Distill-Qwen-1.5B | Qwen2.5-Math-1.5B | $1 \times 10^{-4}$ |
| DeepSeek-R1-Distill-Qwen-7B | Qwen2.5-Math-7B | $8 \times 10^{-5}$ |
| DeepSeek-R1-Distill-Qwen-14B | Qwen2.5-14B | $7 \times 10^{-5}$ |
| DeepSeek-R1-Distill-Qwen-32B | Qwen2.5-32B | $6 \times 10^{-5}$ |
| DeepSeek-R1-Distill-Llama-8B | Llama-3.1-8B | $5 \times 10^{-5}$ |
| DeepSeek-R1-Distill-Llama-70B | Llama-3.3-70B-Instruct | $2 \times 10^{-5}$ |

训练配置：cosine decay 学习率调度，最终降至初始值的 1/10，最大 context 32,768 tokens，batch size 64，训练 2-3 epochs。

**重要设计决策**：蒸馏模型只做 SFT，**不包含 RL 阶段**。这是刻意的——目的是演示蒸馏技术的效果，将 RL 阶段的探索留给社区。加入 RL 可以进一步大幅提升性能。

### 5.2 蒸馏结果（表 15）

| 模型 | AIME 2024 pass@1 | MATH pass@1 | GPQA Diamond | LiveCodeBench | Codeforces Rating |
|-----|-----------------|-------------|--------------|---------------|-------------------|
| GPT-4o-0513 | 9.3 | 74.6 | 49.9 | 32.9 | 759 |
| Claude-3.5-Sonnet | 16.0 | 78.3 | 65.0 | 38.9 | 717 |
| **R1-Distill-Qwen-1.5B** | 28.9 | 83.9 | 33.8 | 16.9 | 954 |
| **R1-Distill-Qwen-7B** | 55.5 | 92.8 | 49.1 | 37.6 | 1189 |
| **R1-Distill-Qwen-14B** | 69.7 | 93.9 | 59.1 | 53.1 | 1481 |
| **R1-Distill-Qwen-32B** | 72.6 | 94.3 | 62.1 | 57.2 | 1691 |
| **R1-Distill-Llama-70B** | 70.0 | 94.5 | 65.2 | 57.5 | 1633 |

> 🔍 **深入理解：蒸馏 vs. 直接 RL 的巨大差距**
>
> 论文表 16 给出了关键对比：
>
> | 模型 | 方法 | AIME 2024 pass@1 | MATH pass@1 |
> |-----|------|-----------------|-------------|
> | QwQ-32B-Preview | 独立 RL 训练 | 50.0 | 90.6 |
> | Qwen2.5-32B-Zero | 独立 RL（10K+ 步） | 47.0 | 91.6 |
> | **R1-Distill-Qwen-32B** | **蒸馏 R1** | **72.6** | **94.3** |
>
> **结论 1：蒸馏 > 同规模独立 RL**。用 R1 输出蒸馏的 32B 模型（AIME 72.6%），远超用同等计算量从头做 RL 的 32B 模型（47%）。原因：蒸馏把 671B 参数 R1 的推理模式压缩进 32B 的小模型，而独立 RL 的 32B 受限于自身容量上限。
>
> **结论 2：突破人类智能边界可能仍需更大模型 + 更大规模 RL**。蒸馏经济有效，但上限受制于教师模型（R1）的推理能力。要超越 R1，需要更强的基础模型和更大规模的 RL。
>
> **对你的 v2-distill 失败（-22.7pp OOD）的直接教训**：
>
> R1 的 800K 蒸馏数据是 multi-domain 的（math 395K, code 211K, STEM 10K, logic 10K, general 178K），专门维护分布多样性。你的 v2-distill 如果只用了 Shopify 模板数据，相当于用了"单一 domain SFT"，这是 OOD 崩溃的根本原因。**建议**：在蒸馏数据中混入 20-30% 的通用代码和推理数据（哪怕与 Shopify 无关），以维持基础推理能力不退化。
>
> **1.5B 模型超越 GPT-4o**（AIME 28.9% vs. 9.3%）是什么意思？这意味着推理能力不完全是模型尺寸的函数，而更多是推理模式（长 CoT、自我纠错）的函数。一个被正确"教会"推理模式的 1.5B 模型，在数学上可以碾压一个没有推理模式的 1000B 模型。**这对你的 Qwen3-4B 是重大利好**：4B 参数完全足够，关键是 RL 训练的质量和充分性。

### 5.3 蒸馏的 800K 数据构成

蒸馏数据来自两个部分：

**推理数据（约 600K）**：从第一阶段 RL 的检查点做拒绝采样，收集数学、代码、STEM、逻辑 prompt，每个 prompt 采样多次，保留答案正确且格式可读的。同时用 DeepSeek-V3 作为判断模型（见清单 4 的 prompt）评估正确性，过滤语言混用和长段落的 CoT。

**非推理数据（约 200K）**：写作、事实 QA、自我认知、翻译等任务，直接采用 DeepSeek-V3 的 SFT 数据集，另加软件工程（程序修复、前端开发）。对某些非推理任务，先让 DeepSeek-V3 生成潜在的 CoT 再回答（但对"hello"这类简单 query 不生成 CoT）。

**数据统计（表 5）**：

| 领域 | 样本数 | 平均轮次 | 平均 Token 数 |
|-----|--------|---------|-------------|
| 数学 | 395,285 | 1.0 | 6,094 |
| 代码 | 211,129 | 1.1 | 7,436 |
| STEM | 10,124 | 1.0 | 4,929 |
| 逻辑 | 10,395 | 1.0 | 2,739 |
| 通用 | 177,812 | 1.1 | 1,420 |
| **合计** | **804,745** | 1.0 | **5,355** |

---

## 6. 关键设计讨论与失败案例

### 6.1 关键发现总结

**基础检查点的重要性**：在早期实验中，DeepSeek 在 7B 稠密模型和 16B MoE 模型上尝试 RL 训练，均**未能在 AIME 上取得有意义的改善**——响应长度增加时，这些小模型出现重复倾向，无法有效利用长 CoT 提升推理精度。只有切换到更大的模型（32B 稠密、230B MoE、671B MoE）后，才观察到显著的 RL 性能收益。

> 🔍 **深入理解：模型尺寸是 RL 成功的必要条件**
>
> **为什么小模型 RL 不管用？** 长 CoT 要求模型具备：(1) 足够大的 context window 利用能力，(2) 足够强的 in-context 规划能力，(3) 能在 2000+ token 的推理链中保持逻辑一致性。这些能力在小模型中先天不足，RL 无法补救——它只能"激励"已有的潜力，无法"创造"不存在的能力。
>
> **对你的 Qwen3-4B 的含义**：4B 是一个边界尺寸。Qwen3 系列在架构设计上针对推理进行了优化（dense attention + extended RoPE），可能比 4B 老架构模型有更强的推理基础。但如果 v3-shaped 持续停滞，需要考虑换更大基础模型，或者先确认 Qwen3-4B 在无 RL 的情况下已经能部分生成正确模板（验证基础能力是否存在）。

**可信验证器的重要性**：R1-Zero 成功的高度依赖于 reward 信号的可靠性。规则验证（数学答案匹配、编译器测试）是防止 reward hacking 的护城河。LLM-as-judge 对简短确定性答案也有效，但对长篇开放式生成可靠性有限。

**迭代流水线（SFT + RL）的必要性**：RL 能发现人工标注推理轨迹所无法覆盖的推理路径；但对难以定义可靠 reward signal 的任务（开放式写作），SFT 是不可替代的。纯 RL 会在 ill-posed 任务上导致 reward hacking，纯 SFT 会限制推理上限。**两者必须交替使用**。

### 6.2 失败案例

**过程奖励模型（PRM）**：PRM 三个主要限制：(1) 显式定义推理步骤边界本身就难；(2) 自动标注中间步骤是否正确非常困难；(3) 一旦引入模型化 PRM，不可避免地会出现 reward hacking（policy 学会欺骗 PRM），且重新训练 PRM 增加复杂性。结论：PRM 作为 reranker 有价值，但在大规模 RL 训练中不如规则奖励稳定。

**蒙特卡洛树搜索（MCTS）**：受 AlphaGo 启发尝试 MCTS，但 LLM 的 token 生成与棋盘游戏有本质不同——搜索空间呈指数级，无法设置有效节点扩展限制；精确的 value model 难以训练，价值模型的错误会累积并引导搜索进入死路。结论：MCTS 可以提升推理时性能（与已有 long CoT 结合），但通过自搜索迭代提升模型能力在当前设置下仍是开放挑战。

---

## 7. 伦理与安全声明

DeepSeek-R1 面临若干伦理风险：
- 增强的推理能力使其更容易生成切实可行的危险内容（如爆炸物制造）
- 公开模型易受进一步微调，可能破坏内置的安全防护

安全评测结果（表 9）：R1 的内在安全水平与 GPT-4o 大体相当（平均分 95.0%），但在有风险控制系统时安全性显著提升（96.0%）。主要弱点是知识产权（版权）相关问题（HarmBench 测试中表现较弱）。

**越狱脆弱性**（表 11）：R1 在越狱场景下不安全率从 25.2% 急剧上升至 85.9%，风险控制系统可以将其压低至 4.3%。这表明**开源推理模型在本地部署时必须配套风险控制系统**。

---

## 8. 结论、局限与未来工作

### 8.1 结论

DeepSeek-R1-Zero 和 DeepSeek-R1 证明：预训练检查点内在地蕴含解决复杂任务的巨大潜力，解锁这种潜力的关键不是大规模人工标注，而是**提供高质量推理题目、可靠验证器和充足计算资源**。高级推理行为（自我验证、反思）在 RL 过程中自然涌现。

### 8.2 局限

- **结构化输出和工具使用**：R1 的结构化输出能力弱于部分现有模型，目前不支持工具调用。这对软件工程任务影响较大，下一版本将通过 rejection sampling on software engineering data 或 asynchronous evaluation 来改善。
- **Token 效率**：对简单问题仍存在"过度思考"现象，需要进一步优化 token 预算分配。
- **语言混用**：目前主要优化中文和英文，其他语言的查询可能出现语言混用。
- **Few-shot 性能退化**：R1 对 few-shot prompting 敏感，few-shot 会一致性地降低其性能。推荐在 zero-shot 设置下直接描述问题并指定输出格式。
- **软件工程任务**：由于评估时间长影响 RL 效率，大规模 RL 在软件工程任务上应用有限，未来将通过异步评估解决。

---

## 译者关键洞察（写给 horizon-rl 实验）

### 洞察 1：你的 binary compile reward 是 DeepSeek 方法论的核心设计

R1-Zero 的成功核心在于：使用**规则可验证的、不可被 hack 的 binary reward**（数学答案对/错，代码编译通过/失败）。你的 compile reward 与此完全一致。论文明确警告：神经 RM 和过程奖励模型在大规模 RL 中容易被 hack。

**v3-shaped 的停滞根本原因**：shaped reward 很可能引入了可被 hack 的"语法接近度"或"结构相似度"信号，policy 学会了获取这些 shaped reward 的捷径（生成"看起来对"但实际不能编译的模板），而不是真正提升 compile pass rate。**建议**：回到 pure binary compile reward + 可能的 format reward（要求输出包含必要的 Liquid 标签结构），彻底移除任何 shaped/partial credit reward。

### 洞察 2：R1 的 4 阶段流水线对你的 v2-distill OOD 问题有直接处方

R1 蒸馏数据的关键是**多样性**：800K 数据中 22% 是通用非推理任务，防止模型在 SFT 后 OOD 崩溃。

**你的 v2-distill -22.7pp OOD 失败的修复方案**：在蒸馏数据中加入 20-30% 的通用代码生成数据（如 HumanEval、MBPP、Stack Overflow 代码片段），即使这些数据与 Shopify Horizon 无关，也能维持基础代码能力，防止 OOD 崩溃。R1-Distill-Qwen-7B 在 LiveCodeBench 上达到 37.6%（表 15），秘诀就是蒸馏数据的多样性。

### 洞察 3：423 prompt + batch=64 是高风险配置，R1 有具体数字对标

R1-Zero 使用：每步 32 道题 × 16 samples/题 = 512 episodes/step，共训练 10,400 步（约 1.6 epoch）。

你的配置：每步 8 prompt × 8 samples = 64 episodes/step，共 423 prompt。如果每步 8 prompt，一个 epoch 约 53 步；10,400 步相当于约 196 epoch。**这个数量级是合理的**，但要注意：(1) 423 prompt 的多样性能否覆盖 Shopify 模板的所有关键生成模式？(2) 如果 prompt 多样性不足，模型可能很快收敛到少数几种"安全"模板，失去探索能力。建议：在 423 个 train prompt 之外，另设 50-100 个 validation prompt 做 held-out 评估，防止训练过拟合到训练 prompt 而 OOD 崩溃。

### 洞察 4：R1 的冷启动 SFT 策略可以直接复用于 horizon-rl v4

R1 的冷启动数据有三个关键特征：(1) 数量少（"数千条"而非数十万），(2) 展示反思/验证过程，(3) 语言一致、格式整洁。

**horizon-rl v4 建议**：
1. 用 v1（val 78%）的训练数据中，挑选 200-500 条"compile 成功"的样本
2. 用 GPT-4o 或 DeepSeek-V3 将这些样本改写成"包含自我反思"的长 CoT 格式（类似：先尝试 → 发现问题 → 修正 → 最终答案）
3. 用这 200-500 条数据对 Qwen3-4B 做冷启动 SFT（1-2 epoch）
4. 再运行 GiGPO + binary compile reward（不加 shaped reward）

这个流水线直接对应 R1 的 Dev0 → Dev1 → Dev2 路径。

### 洞察 5：verl 框架与 R1 的 RL 基础设施的对应关系

R1 的 RL 框架（见图 5）分为四个模块：Rollout（vLLM workers）→ Inference（reference + reward model）→ Rule-based Reward（code executor, answer matcher）→ Training（actor + optional critic）。verl 框架提供了类似的解耦架构。关键差异：R1 使用 GRPO（无 critic），你使用 GiGPO（也无 critic，group-level advantage）。

**建议**：在 verl 中确认 `gamma=1.0`（而非默认的 0.95），这对长 response 的 advantage 计算至关重要（见 ORZ 关于 $\gamma$ 的分析）。R1 对 clip ratio 的设置为 $\varepsilon=10$（大 clip），在 verl/GiGPO 中可能对应 `clip_ratio_high=10`，这对大模型上的梯度稳定性有帮助。

### 洞察 6：对 Aha Moment 和 OOD 泛化的统一解释

R1 的 Aha Moment 是模型学到"当前策略有问题时，重新审视并修正"的元认知。这种元认知能力是 OOD 泛化的关键——面对训练分布外的 prompt，具有自我纠错能力的模型可以通过多轮尝试找到答案，而没有此能力的模型会直接失败。

v2-distill 的 OOD 崩溃（-22.7pp）很可能是因为纯 SFT 压制了基础模型的探索能力，而没有通过 RL 重建这种能力。**R1 流水线的正确顺序是：冷启动 SFT（不超过 2 epoch）→ RL → rejection sampling SFT → RL**，而不是只有 SFT。下一版本（v4）应该让 RL 阶段充分发挥，而 SFT 只作为"格式引导"的轻量先验。

---

*译注：本文基于 DeepSeek-R1 论文（arXiv: 2501.12948）翻译，重点关注与 horizon-rl 实验直接相关的技术细节。公式编号与原文保持一致。*
