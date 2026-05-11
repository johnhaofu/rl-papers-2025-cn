# Magistral：Mistral 的首个推理模型与可扩展 RL 训练框架

**arXiv**: 2506.10910 · **作者**: Mistral AI 核心团队（Abhinav Rastogi, Guillaume Lample 等） · **2025-06-12**

---

## 摘要

我们介绍 **Magistral**——Mistral 自研的首个推理模型，以及配套的可扩展强化学习（RL）训练流水线。区别于依赖已有推理模型实现或从中蒸馏 RL traces，我们从零出发，**完全基于自有模型和基础设施**构建整个系统。

核心贡献：
- 展示了**纯 RL 训练**的极限：不依赖任何 reasoning SFT cold-start，在 AIME-24 上取得近 **50% 的提升**（pass@1）
- 设计了简洁有效的**多语言 CoT 策略**：CoT 推理与最终答案均以用户语言书写
- 开源 **Magistral Small（24B，Apache 2.0）**，可直接商用
- 系统性分析哪些方法有效、哪些失败（包括部分奖励、熵正则等）

**两个模型**：Magistral Medium（在 Mistral Medium 3 基础上纯 RL 训练）；Magistral Small（在 Mistral Small 3 基础上先 SFT cold-start，再 RL）。

> 🔍 **深入理解：摘要中的关键信号**
>
> 摘要有一句话极其耐人寻味："RL on text data alone maintains most of the initial checkpoint's capabilities"——即纯文本 RL 训练**不会**破坏模型原有的多模态能力、函数调用能力和指令跟随能力。这颠覆了很多人的直觉：以为只训练数学/代码会让模型"遗忘"其他能力。Magistral 的实验证明这种担忧在一定程度上是多余的。
>
> **对 horizon-rl 实验的直接启示**：你目前在 Qwen3-4B 上做纯 RL（无 SFT），这正是 Magistral Medium 的训练范式。Mistral 用更大的模型（123B 量级的 Medium 3）验证了这条路可行，且在 AIME 上取得了 73.6%（pass@1）、90%（maj@64）的成绩。小模型同样适用：Magistral Small 的纯 RL-only 分支也能在 AIME'24 上达到 65.8%（pass@1）。

---

## 1. 引言

推理模型（如 OpenAI o1）与传统聊天机器人的核心区别在于：通过生成更长的**思维链（Chain-of-Thought）**来提升复杂任务的性能。DeepSeek-R1 的工作向社区揭示了**基于可验证奖励的强化学习（RLVR）**配方。Magistral 在此基础上，独立从头搭建完整 RL 栈，主要贡献包括：

1. **纯 RL 训练细节**：Magistral Medium 完全不依赖推理蒸馏，AIME-24 提升约 50%
2. **异步在线 RL 基础设施**：Generator 持续生成，Trainer 异步更新，weight 广播延迟 < 5 秒
3. **多语言策略**：简单有效——把 10% 的英文题翻译成六种语言，配合语言一致性奖励
4. **反例分析**：部分奖励（proportional reward）、熵正则等常用技巧在此均无效或有害
5. **开源 Magistral Small**（Apache 2.0）

**基准性能**（Magistral Medium，pass@1 / maj@64）：
- AIME'24：73.6% / 90.0%（vs. Mistral Medium 3 基线 43.3% / 26.8%）
- AIME'25：64.9% / 83.3%
- GPQA Diamond：70.8%
- LiveCodeBench v5：59.4%

---

## 2. 方法论

### 2.1 强化学习算法：改进版 GRPO

Magistral 以 **GRPO（Group Relative Policy Optimization）** 为基础算法。GRPO 无需单独的 critic 模型，而是用同一 prompt 的多条生成结果计算组内相对 advantage。标准 GRPO 目标函数为：

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q \sim P(Q),\{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot|q)} \left[ \sum_{i=1}^{G} \sum_{t=1}^{|o_i|} \frac{1}{|o_i|} \min\left[ \frac{\pi_\theta(o_{i,t}|q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}|q, o_{i,<t})} \hat{A}_{i,t},\ \text{clip}\left(\frac{\pi_\theta(o_{i,t}|q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}|q, o_{i,<t})}, 1-\varepsilon, 1+\varepsilon\right) \hat{A}_{i,t} \right] - \beta D_{\text{KL}}\left[\pi_\theta(\cdot|q) \| \pi_{\text{ref}}(\cdot|q)\right] \right]$$

> 📐 **公式解释：GRPO 目标函数**
>
> **符号含义**：
> - $q$ — 从训练数据集中采样的 prompt（问题）
> - $G$ — 每个 prompt 采样的生成条数（group size）
> - $o_i$ — 第 $i$ 条生成结果，长度为 $|o_i|$
> - $\pi_\theta$ / $\pi_{\theta_{\text{old}}}$ — 当前策略 / 生成时的旧策略
> - $\hat{A}_{i,t} = \frac{r_i - \mu}{\sigma}$ — 组内归一化 advantage：用该组所有生成的奖励均值 $\mu$ 和标准差 $\sigma$ 做归一化
> - $\varepsilon$ — PPO 裁剪阈值，控制每步更新幅度
> - $\beta D_{\text{KL}}$ — KL 散度惩罚项，限制当前策略偏离参考策略的程度
>
> **直觉**：GRPO 的关键创新是用"组内相对排名"代替 critic。如果某条生成的奖励高于组内平均，它的 advantage > 0，会被增强；反之则被抑制。这避免了训练一个独立 value network 的额外开销。

**Magistral 对 GRPO 的四项关键改动**：

**① 删除 KL 散度惩罚**

KL 项的作用是防止 policy 偏离参考模型太远。但 Magistral 发现：在实践中，policy 在训练过程中本就会大幅漂移；维护一个参考模型副本的计算成本不划算。因此**直接删除 KL 项**。

> 🔍 **深入理解：为什么可以删 KL？**
>
> KL 惩罚的直觉来自 RLHF：防止模型为了刷奖励而输出无意义内容（reward hacking）。但在 RLVR 设置中，奖励本身就是可验证的（数学答案对不对、代码过不过测试），很难被 hack。因此 KL 约束变成了多余的枷锁，反而限制了模型探索有效推理路径的空间。这与 Open-Reasoner-Zero（ORZ）的发现完全一致。
>
> **对你 GiGPO + binary reward 实验的意义**：如果你的奖励是干净的 binary（编译通过/不通过），KL 项基本上只会拖慢收敛。建议确认 GiGPO 的实现中 KL 权重是否为 0 或极小值。

**② Loss 归一化**

为避免同一组内不同长度生成之间的 loss 偏差，将 loss 在**所有生成的所有 token 上求和后除以总 token 数**（$\sum_{i=1}^G |o_i|$），而非对每条生成单独平均再求和。这防止了短生成对梯度的不成比例贡献。

**③ Advantage 归一化（双重归一化）**

- **组内归一化**：$\hat{A}_{i,t} = r_i - \mu$（减去组内奖励均值）
- **Minibatch 归一化**：在每个 minibatch 内，进一步对所有 advantage 做标准化：$\hat{A}_{i,t}^{\text{norm}} = (\hat{A}_i - \hat{A}^{\text{mean}}) / \hat{A}^{\text{std}}$

> 📐 **公式解释：双重归一化的作用**
>
> 第一层（组内）归一化消除了"不同问题难度"带来的 advantage 绝对值差异——难题的奖励方差天然更大，如果不归一化，难题会主导梯度更新。
>
> 第二层（minibatch）归一化则在批次维度上稳定训练，防止某个 minibatch 中恰好所有问题都很简单（所有奖励接近 1）时梯度几乎为零。两者叠加，使训练信号在整个训练过程中保持稳定的尺度。

**④ 放宽信任域上界（Clip-Higher 策略）**

标准 GRPO 使用对称裁剪 $[1-\varepsilon, 1+\varepsilon]$。Magistral 采用**非对称裁剪** $[1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}}]$，其中 $\varepsilon_{\text{high}} > \varepsilon_{\text{low}}$。

**为什么**：对称裁剪阻止了低概率 token 概率的大幅增长（即使它们对应正确推理步骤）。放宽上界让模型能强化那些"罕见但正确"的推理路径，有助于防止熵坍塌、保持输出多样性。Magistral 在训练过程中将 $\varepsilon_{\text{high}}$ 在 0.26~0.28 之间动态调整，以维持组熵稳定。

**⑤ 过滤零 advantage 组**

若一个 group 内所有生成要么全对要么全错，则该组 advantage 全为 0，对梯度没有贡献，只会带来噪声。Magistral 在构建训练 batch 时**直接过滤掉这些组**。

> 🔍 **深入理解：这与 GiGPO 的关系**
>
> GiGPO（Group-in-Group Policy Optimization）的核心思想之一也是处理组内多样性问题。过滤零 advantage 组与 GiGPO 中对"无信息组"的处理思路一脉相承。如果你的 binary reward 导致大量 all-correct 或 all-wrong 的 group，这个过滤步骤尤其关键——它可以显著减少梯度噪声，加速有效收敛。

最终 GRPO 损失（突出显示修改项）：

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\left[ \frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \min\left[ \frac{\pi_\theta}{\pi_{\theta_{\text{old}}}} \hat{A}_{i,t}^{\text{norm}},\ \text{clip}\left(\frac{\pi_\theta}{\pi_{\theta_{\text{old}}}}, 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}}\right) \hat{A}_{i,t}^{\text{norm}} \right] \right]$$

约束条件：$\exists\ 1 \leq m < n \leq G,\ r_m \neq r_n$（即组内奖励不全相同）。

---

### 2.2 奖励设计

训练奖励沿四个维度评估每条生成：格式、正确性、长度、语言一致性。

#### 2.2.1 格式奖励

要求模型响应必须满足：
1. 以 `<think>` 开头、包含 `</think>` 结尾的思考块
2. 数学题答案必须用 `\boxed{}` 包裹
3. 代码题答案必须包含 markdown 代码块（三反引号 + 语言标识）

**不满足格式要求**：奖励直接为 0，不进行后续评分。**满足格式**：获得 +0.1 的基础奖励，继续评分。

#### 2.2.2 正确性奖励

- **数学**：从最后一个 `\boxed{}` 中提取答案，用规则验证器（结合 SymPy）与 ground truth 比对。答案正确则额外获得 +0.9，合计总奖励 **1.0**
- **代码**：提取第一个 markdown 代码块，C++ 代码用 C++20 标准编译（10秒超时）；随机抽取 20 个测试用例（每个 4 秒超时，300MB 内存限制）；全部通过则额外 +0.9

> 🔍 **深入理解：为什么总奖励是 1.0 而不是简单的 0/1？**
>
> 这个两步设计（0.1 格式奖励 + 0.9 正确性奖励）有一个微妙的工程考量：在训练早期，模型几乎不会给出正确答案，但可以学会遵守格式。0.1 的格式奖励给了模型一个"踏脚石"——先学会用 `<think></think>` 包裹推理，再慢慢学会推理正确。如果只有纯 binary 0/1，冷启动时的信号极度稀疏。
>
> **与你 GiGPO 二元奖励的对比**：你目前用的是 binary compile reward。若编译通过率很低（如 <10%），可以考虑类似的两步奖励：格式正确（如代码能解析）给一个小的正奖励，编译通过给大奖励。这能在 cold-start 阶段提供更密集的学习信号。

#### 2.2.3 长度惩罚

$$R_{\text{length}}(y) = \begin{cases} 0, & |y| \leq l_{\max} - l_{\text{cache}} \\ -0.1 \cdot \frac{|y| - l_{\max} + l_{\text{cache}}}{l_{\text{cache}}}, & l_{\max} - l_{\text{cache}} < |y| \leq l_{\max} \\ -0.1, & l_{\max} < |y| \end{cases}$$

> 📐 **公式解释：软长度惩罚**
>
> - $l_{\max}$：最大允许生成长度
> - $l_{\text{cache}}$：惩罚缓冲区长度
> - 当生成长度在"安全区" $|y| \leq l_{\max} - l_{\text{cache}}$ 内：无惩罚
> - 进入"缓冲区"时：线性惩罚，从 0 渐增到 -0.1，给模型发出"快结束"的信号
> - 超过 $l_{\max}$：固定惩罚 -0.1
>
> **为什么用软惩罚而非硬截断？** 硬截断（直接截掉超长生成）会让模型的最后几个 token 永远没有机会出现，破坏了 token-level 的梯度信号。软惩罚保留完整生成，只是在奖励上打折扣，让模型学会"在有限空间内完整推理"。

训练时分阶段扩大 $l_{\max}$：初始 16k → 24k → 32k，同步扩大 $l_{\max} - l_{\text{cache}}$（从 16k 扩至 24k，再到 32k）。

#### 2.2.4 语言一致性奖励

这是 Magistral 最独特的设计之一。**核心原则**：模型的 CoT 和最终答案应与用户输入语言一致。

**实现方式**：
1. 将 10% 的英文训练题翻译成法语、西班牙语、意大利语、德语、中文、俄语
2. 对生成结果的三元组（问题、思考过程、答案）分别去除 LaTeX 和代码块后，用 fastText 语言分类器检测语言
3. 如果三者语言**完全一致**：额外 +0.1 奖励

> 🔍 **深入理解：多语言 CoT 为什么重要，又为什么难？**
>
> 没有任何语言约束时，RL 训练会自发产生"语言混杂"输出——混合英文、中文、俄文词汇的 CoT，在逻辑上连贯但对用户不友好。这是因为某些语言（尤其是英文）在数学/代码推理词汇上更"高效"（token 数少）。
>
> Magistral 的发现令人惊讶：**仅翻译 10% 的训练题**，模型就能学会在任意语言下进行完整的母语推理，且性能损失很小（中文下 AIME-24 仅下降约 10pp，从 73.6% 降至 63.7%）。
>
> **对中文 RL 工程师的实践提示**：如果你的目标场景包含中文用户，在训练数据中混入 10%~20% 的中文题，并加上语言一致性奖励，成本极低但效果显著。不需要专门的多语言 SFT。

**系统提示（System Prompt）设计**：Magistral 的系统提示明确指定了格式（`<think>...</think>`）和语言要求，并包含关键指令 `"Be as casual and as long as you want"`——这句话显著提升了熵，改善了 RL 早期的探索性。

---

## 3. 分布式训练基础设施

Magistral 采用三类 worker 协同工作：

- **Trainers**：持有主模型权重，执行梯度更新
- **Generators**：执行 rollout，持续从当前 policy 采样生成
- **Verifiers**：对生成结果打分，返回奖励

**核心挑战**：sequence 长度分布高度倾斜——最长的 completion 可达最短的 5 倍。这使得同步批处理（等所有 sequence 生成完再更新）会造成大量 GPU 空闲。

**解决方案：异步生成**

Generators 以最大吞吐量持续运行，不等待 Trainers。Trainers 在收到足够多的 completions 后立即更新。更新完成后，通过 NCCL broadcast 将新权重推送到 Generators（单次广播 < 5 秒，即便对大模型和大集群）。

> 🔍 **深入理解：异步 RL 的 on-policy 近似**
>
> 异步设计的代价是 off-policy 问题：Generator 生成时用的是"旧版本"权重，而 Trainer 更新时已经是"新版本"权重了。Magistral 的 solution 是：KV cache 中的历史计算（旧权重下的 hidden states）虽然略微过时，但 loss function 本身的 importance sampling 修正（probability ratio $\pi_\theta / \pi_{\theta_{\text{old}}}$）已经能部分补偿这种偏差。他们发现重新计算 KV cache 并非必要——PPO 的裁剪机制本身就有一定的 off-policy 鲁棒性。
>
> **对 verl 用户的参考**：verl 框架也支持类似的异步生成模式。关键参数是 `n_async` 和 `n_batch` 的比值——Magistral 建议保持 $n_{\text{async}} / n_{\text{batch}} \leq 2$，超过这个比值训练容易不稳定。

**Trainer 优化**：将一个 batch 定义为固定数量的 completions（而非固定 token 数）。使用**贪心合并算法**将 completions 按长度降序排列，填入固定 token 大小的 micro-batch，padding 减少 19%。

---

## 4. 数据筛选

训练数据限于有可验证答案的题目（数学答案或代码测试用例）。

### 4.1 数学题筛选

两阶段漏斗：699k 初始数据 → 格式过滤 → 501k → 难度过滤 → **38k 最终数据**。

**格式过滤**：去除证明题、多部分题；将选择题改写为填空/简答题。

**难度过滤（两阶段 Goldilocks 策略）**：
1. 用 Mistral Large 2 对每道题采样 16 个解，去除"全对"和"全错"的题
2. 用第一阶段训练出的 RL 模型（更强）重新打分，进一步过滤边界样本

> 🔍 **深入理解：为什么需要两阶段难度过滤？**
>
> 单阶段（用弱模型打分）的问题：Mistral Large 2 能力有限，真正难的题会被误判为"不可解"而过滤掉，导致训练集缺乏足够的挑战性样本。
>
> 两阶段设计的精妙之处：先用弱模型筛出"中等难度"集训练出一个更强的 RL 模型，再用这个强模型回过头来重新评估原始数据集，捞回之前被误判的难题。最终 38k 的数据集是"黄金难度带"——既不太简单（模型已经会了）也不太难（模型永远学不会）。
>
> **对 Qwen3-4B 实验的参考**：你的 horizon-rl 训练若遭遇性能平台，很可能是训练数据难度分布问题，而不是算法问题。可以尝试周期性地用当前 checkpoint 重新评估训练集，动态替换已被"攻克"的简单题。

### 4.2 代码题筛选

从竞赛编程数据中收集 35k 题。关键处理：过滤测试用例不足的题；当没有任何解通过某测试时，将该测试答案改为所有解的众数输出；对缺少测试的题目自动生成额外测试用例。题目被复制为 Python 和 C++ 两个版本。

---

## 5. 实验结果

### 5.1 Magistral Medium：纯 RL 从零出发

基础模型：**Mistral Medium 3 Instruct**（无任何推理 SFT）。分多阶段训练，每阶段动态调整：

| 标准 | 策略 |
|------|------|
| 数据集不能太简单 | 随模型能力提升，动态增加更难的数据，移除已被完全攻克的题 |
| 生成长度不能停止增长 | 分阶段扩大 $l_{\max}$：16k → 24k → 32k |
| KV cache 内存不能过大 | 随长度增加，同步缩减 $n_{\text{async}}$、$n_{\text{batch}}$、$n_{\text{minibatch}}$（8k→4k→2k）|

**Table 2 关键数据**（对比 DeepSeek 系列）：

| 任务 | Mistral Medium 3（基线） | Magistral Medium（纯 RL） | DeepSeek-R1-Zero | DeepSeek-R1 |
|------|--------------------------|---------------------------|-----------------|-------------|
| AIME'24 | 26.8 / 43.4 | **73.6 / 90.0** | 71.0 | 79.8 |
| AIME'25 | 21.2 / 30.0 | **64.9 / 83.3** | — | 70.0 |
| MATH-500 | 91.0 | **94.3** | 95.9 | 97.3 |
| GPQA | 59.6 | **70.8** | 73.3 | 71.5 |
| LiveCodeBench v5 | 29.1 | **59.4** | 50.0 | 65.9 |

> 🔍 **深入理解：纯 RL 能达到接近 DeepSeek-R1 的水平**
>
> DeepSeek-R1-Zero 也是纯 RL，但 Magistral Medium 在 AIME'24 上达到了与 R1-Zero 相近的 73.6%（pass@1）。更惊人的是 maj@64 达到 90%，几乎与 R1（有 SFT cold-start）持平。这说明：**在足够大的模型上（100B+ 量级），纯 RL 能追上 SFT+RL 的组合**。
>
> 但注意：这个结论在小模型上可能不成立。Table 3 显示，Magistral Small（24B）的 RL-only 在 pass@1 上略低于 SFT（65.8% vs. 65.4%，基本持平），但在 maj@64 上显著落后（86.7% vs. 90.0%）。**Magistral 的发现与 DeepSeek-R1 的结论不同**：他们认为小模型纯 RL 也能达到与蒸馏版相近的性能（在 MATH-500 上纯 RL 甚至更好：95.4% vs. 93.2%）。

### 5.2 Magistral Small：SFT 冷启动 + RL

Magistral Small 的训练路径：Mistral Small 3 → SFT（用 Magistral Medium 生成的 traces）→ RL。SFT 阶段关键细节：
- 从 Magistral Medium 的 RL traces 中提取有正确答案的轨迹，过滤掉短 CoT
- 混入 OpenThoughts、OpenR1 代码数据集
- 加入 10% 通用指令调优数据（保持通用能力）
- Fine-tune 4 epochs，选 AIME'24 最优 checkpoint

RL 阶段使用 batch size 2048，$\varepsilon_{\text{high}} = 0.3$（因 SFT 后模型熵更低，需要更强的探索鼓励）。

**Table 3 三种训练范式对比**（Magistral Small / 24B）：

| 任务 | SFT | RL-only | SFT + RL |
|------|-----|---------|----------|
| AIME'24 pass@1 | 65.4 | 65.8 | **70.7** |
| AIME'24 maj@64 | **90.0** | 86.7 | 83.3 |
| MATH-500 | 93.2 | **95.4** | 95.9 |
| GPQA | 63.4 | **68.8** | 68.2 |
| LiveCodeBench v5 | **52.2** | 46.4 | 55.8 |

> 🔍 **深入理解：SFT + RL 并非在所有指标上都最优**
>
> 这个 Table 值得仔细咀嚼：SFT + RL 在 AIME pass@1 和 LCB 上最好，但 RL-only 在 MATH-500 和 GPQA 上更好，SFT 在 AIME maj@64 上最好。没有一个配方全面胜出。
>
> **原因分析**：SFT 给模型注入了 Magistral Medium 的"推理风格"，在需要 pass@1（即第一次就答对）的任务上有优势；但 SFT 也带来了先验偏置，限制了 RL 阶段的探索多样性，反而在 maj@64（多次采样选最优）时表现不如纯 SFT。
>
> **对你 Qwen3-4B 的参考**：4B 参数级别比 24B 更小，纯 RL 的难度更大。如果当前 binary reward 的信号密度足够（即编译通过率不是太低），坚持纯 RL 路线是合理的。若遭遇长期停滞，可以考虑先用少量高质量 SFT traces 做一次 cold-start，再做 RL。

### 5.3 多语言基准测试

Magistral Medium 在多语言版本 AIME-24 上的 pass@1：

| 语言 | 英语 | 法语 | 西班牙语 | 德语 | 意大利语 | 俄语 | 中文 |
|------|------|------|----------|------|----------|------|------|
| AIME'24 | 73.6 | 68.5 | 69.3 | 66.8 | 66.7 | 65.0 | **63.7** |

相较英语，多语言版本下降 4.3~9.9 pp（对应 1~3 道 AIME 题的差距）。中文下降最多（约 10pp），但仍远超未做语言训练的基线模型。重要：所有多语言评测均要求模型**全程使用输入语言**推理，不允许切换到英文。

---

## 6. 消融实验

### 6.1 跨领域泛化

仅在数学数据上训练的模型在代码任务上也有提升（+15.6pp），反之亦然（+17.5pp）。RL 学到的是**通用推理能力**，而不是领域特定的知识。

### 6.2 小模型：蒸馏 vs. 纯 RL

Magistral 的 24B 模型纯 RL 在 AIME'24 上达到与蒸馏版相近的水平（65.8% vs. 65.4%），**与 DeepSeek-R1 的结论相悖**（R1 认为小模型纯 RL 远弱于蒸馏）。差异可能来自：
- Magistral 的 Clip-Higher 策略更好地保持了探索性
- 更严格的数据筛选（38k 高质量题 vs. 泛化数据集）
- 更大的 $\varepsilon_{\text{high}}$ 设置（0.3）

### 6.3 Batch 和 Minibatch 大小

关键发现：**性能对 batch size 不敏感，但对 minibatch/batch 比值极敏感**。

当 $n_{\text{minibatch}} < n_{\text{batch}}$（即一个 batch 做多次梯度更新）时，性能急剧下降。原因：每个 sequence 在生成时可能经历了多次权重更新，导致 off-policy 程度过高。Magistral 的建议：保持 $n_{\text{async}} / n_{\text{batch}} \leq 2$，且 $n_{\text{batch}} = n_{\text{minibatch}}$。

### 6.4 Advantage 归一化

三种归一化方式（minibatch 归一化、组归一化、不归一化）在最终性能和长度增长上**差异不显著**。Magistral 选择 minibatch 归一化作为默认选项。

---

## 7. 训练动态分析

### 7.1 RL 在低维空间中运动

通过 PCA 分析训练过程中的模型权重轨迹，发现 RL 训练的权重更新**高度集中在少数几个主方向上**（低维流形）。

关键观察：在 reward 与 output length 的二维平面中，存在明显的"长度方向"——模型沿这个方向移动时，reward 和 output length 同步增长，直到触碰长度惩罚上限。

**奖励与长度的对数关系**（Figure 9）：

$$\text{Raw Reward} \approx a \cdot \log(\text{Output Length}) + b$$

这揭示了 RL 推理能力提升的根本机制：**更长的推理链** = **更高的准确率**，且提升是对数关系（边际递减）。

> 🔍 **深入理解：对数 scaling 意味着什么？**
>
> 对数关系意味着：把生成长度从 2000 token 增加到 4000 token 带来的收益，与从 4000 增加到 8000 token 的收益相同。这有两层含义：
> 1. 对于当前性能较低的模型，增大 $l_{\max}$ 是最直接的提升手段
> 2. 但这个提升是边际递减的——一味增加 $l_{\max}$ 终将饱和
>
> 对于 4B 参数的小模型，当前 $l_{\max}$ 可能尚未饱和，扩大上限可能仍有显著收益。

### 7.2 多模态能力免费提升

在**纯文本 RL 训练**之后，Magistral 的多模态能力不仅没有下降，反而有所提升：
- MMMU：+5%（达到 70%）
- MMMU-Pro-Standard：+4.4%（达到 57.9%）
- MMMU-Pro-Vision：+12%（达到 52.1%）

机制推测：文本 RL 训练的"更深度思考"能力迁移到了多模态问题。模型学会了在回答前做更充分的分析，这种能力是跨模态的。

### 7.3 失败的尝试

**① 代码任务的部分奖励（Proportional Reward）**

想法：用"通过测试用例的比例"代替 binary 0/1 奖励，提供更密集的信号。

结果：训练速度加快（丢弃的数据减少 3 倍），但最终性能反而低 **2%**（LiveCodeBench），且生成长度增长更慢（Figure 11）。

原因推测：部分奖励可能给某些"局部正确但整体错误"的解法提供了错误正信号，混淆了学习方向。

> 🔍 **深入理解：这个发现与你的 GiGPO 实验直接相关**
>
> 你目前用的是 binary compile reward（编译通过/不通过）。Magistral 的实验结果支持了你当前的设计选择——binary reward 在代码任务上**优于**部分奖励。这背后的逻辑是：代码的正确性是全局属性，"通过 7/10 个测试"的代码可能在策略上就是错误的，部分奖励反而会强化这种"差不多能用"的次优解。

**② 熵正则（Entropy Bonus）**

想法：在损失函数中加入熵奖励项，防止熵坍塌、维持探索性。

结果：**高度不稳定**——在纯数学数据上，熵 bonus 会降低熵（与预期相反）；在数学+代码混合数据上，熵 bonus 导致熵爆炸。原因不明，可能与不同类型数据的熵动态有深层差异。

Magistral 的实践选择：用 **Clip-Higher**（调节 $\varepsilon_{\text{high}}$）控制熵，而非熵正则项。这种方式更稳定且可预测。

---

## 8. 开源推理 Traces 上的 SFT + RL

作为额外实验，Magistral 还测试了：先在开源推理数据（OpenThoughts + OpenR1 代码子集，共约 1.3M 条生成）上对 Mistral Medium 3 做 SFT，再做 RL。

结果（Figure 13）：RL 在 SFT 基础上进一步提升 >10pp（AIME'25），最终达到与 DeepSeek-R1 相当的水平。这说明：**无论 SFT 数据来自自家模型还是开源数据，RL 都能提供显著的额外增益**。

---

## 9. 结论

Magistral 证明了三件事：
1. **纯 RL 路线可行**：在足够大的底座模型上，无 SFT 冷启动的纯 RL 能达到接近 SFT+RL 的水平
2. **多语言 CoT 成本极低**：10% 的翻译数据 + 语言一致性奖励，可实现跨语言推理
3. **RL 是无损的**：文本 RL 不破坏多模态能力、函数调用和指令跟随，反而有所提升

未来方向：更优的 loss 和优化算法、自举（self-play bootstrapping）、更大规模计算，以及工具使用、多模态推理、智能体等应用。

---

## 译者关键洞察

**对 horizon-rl + Qwen3-4B + GiGPO + binary reward 工程实践的直接建议：**

**1. 纯 RL 路线的有效性已被工业界验证**

Magistral Medium 是目前最有力的"纯 RL 无 SFT 冷启动"工业级证明（与 DeepSeek-R1-Zero 并列）。你的 horizon-rl 做法方向正确。关键在于数据难度分布和足够大的 $l_{\max}$。

**2. GiGPO + binary reward 的设计是合理的**

Magistral 明确验证：binary reward（0/1 pass/fail）在代码任务上**优于**部分奖励。不要被"信号密度不够"的担忧所动摇，除非你的 pass rate 极低（<5%）。

**3. 删 KL、用 Clip-Higher 是值得考虑的改进**

如果你的 GRPO/GiGPO 实现中还保留着 KL 项，删除它可能加速收敛。同时，设置非对称裁剪（$\varepsilon_{\text{high}} = 0.26 \sim 0.30$，$\varepsilon_{\text{low}} = 0.20$）有助于维持 4B 小模型的探索多样性。

**4. 过滤零 advantage 组非常重要**

在小模型上，binary reward 导致 all-correct 或 all-wrong 组的比例可能更高。确保你的 GiGPO 实现过滤掉这些组，否则等效训练效率极低。

**5. 多语言训练成本极低**

若目标场景有中文用户，只需在训练集中混入 10% 中文题并加 +0.1 的语言一致性奖励。Qwen3 本身中文能力强，这一改造可能更有效。

**6. Batch/Minibatch 比值比绝对大小更关键**

保持 $n_{\text{batch}} = n_{\text{minibatch}}$（每个 batch 只做一次梯度更新）。在资源受限时，宁可缩小 batch size，也不要用多 minibatch。

**7. 训练停滞时，先扩大 $l_{\max}$**

根据"奖励与长度的对数关系"，如果性能停滞，最简单的干预是把 $l_{\max}$ 从当前值扩大 1.5~2 倍，同时动态补充更难的训练数据。

---

*翻译与注解：Claude Sonnet 4.6 · 2026-05-09*
