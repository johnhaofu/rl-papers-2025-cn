# Open-Reasoner-Zero: 在基础模型上扩展强化学习的开源方案

**arXiv**: 2503.24290 · **作者**: Jingcheng Hu 等(StepFun, 清华) · **2025-07**

---

## 摘要

我们提出 **Open-Reasoner-Zero (ORZ)** —— 首个聚焦"在基础模型上做大规模面向推理的 RL 训练"的开源实现,目标是可扩展性、简洁性、可复现性。

通过大量实验我们证明:**一个 minimalist 配方就够了** —— vanilla PPO + GAE($\lambda=1, \gamma=1$)+ 简单的规则 reward,**不需要任何 KL 正则化**,就足以在 benchmark 性能和响应长度两个维度上 scale up,复刻 DeepSeek-R1-Zero 观察到的 scaling 现象。

使用与 DeepSeek-R1-Zero-Qwen-32B 相同的 base model(Qwen2.5-32B base),我们的实现在 AIME2024、MATH500、GPQA Diamond 上**全面超过对方,而且只用了 1/10 的训练步数**。我们的分析不仅覆盖训练动态和关键设计选择的消融,还**定量展示了 learned critic 如何有效识别并贬值"重复模式"**,从而给出更稳健的 advantage 估计和更稳的训练。

我们开源所有代码、训练数据和不同尺寸的模型权重,推动该领域的可复现性研究。

> 🔍 **深入理解：摘要中的核心主张**
>
> **为什么这个摘要令人惊讶？** RL 社区的通识是：训练越复杂越好——需要 KL 约束防止 policy 跑偏、需要 format reward 塑造输出结构、需要精细 advantage 设计。ORZ 直接挑战这个通识，用最朴素的配方打败了 R1-Zero 的精心设计。
>
> **直觉上的反常**：去掉 KL 正则化后 policy 不会"跑飞"吗？答案是：在足够大、足够多样的数据集上，policy 的探索空间天然受限——能答对数学题的 token 序列就是有限的，不需要额外约束。KL 反而是一道多余的枷锁。
>
> **对 horizon-rl 实验的启示**：我们的 v3-shaped 失败（基线停滞）与 ORZ 的 minimalist 成功形成鲜明对比。v3 额外加了 shaped reward，ORZ 连 format reward 都不要。这暗示：**在 binary compile reward 足够清晰的情况下，任何额外 reward shaping 都可能引入 reward hacking 而不是真实提升**。

---

## 1. 引言

大规模 RL 训练已经成为掌握复杂推理能力的有前景的范式。OpenAI o1 和 DeepSeek R1-Zero 都展示了**惊人的训练时 scaling**:计算量增加,benchmark 性能和响应长度持续稳定增长,看不到饱和迹象。

受此启发,我们 explore 这种 scaling 现象,直接在 base model 上做大规模 RL —— 我们称之为 **Reasoner-Zero 训练范式**。

本文贡献:
1. **首个完整开源** 的 Reasoner-Zero 训练实现
2. **稳定 scaling 训练的核心 insight**,包括关键设计选择和 advantage 估计的深入研究
3. **代码 / 数据 / 模型** 全套资源开放给社区

ORZ 基于 Qwen2.5-32B base,在 AIME24/MATH500/GPQA Diamond 上超过 DeepSeek-R1-Zero-Qwen-32B,**只需 1/10 训练步数**。

通过广泛消融,我们总结关键发现:
> Vanilla PPO + GAE($\lambda=1, \gamma=1$)+ 简单规则 reward,**不加任何 KL 正则化**,在精心 curated 的大规模数据集上,足以让 benchmark 性能和响应长度持续 scale。

> 🔍 **深入理解：Reasoner-Zero 范式的本质**
>
> **Reasoner-Zero vs. 两阶段方法的区别**：传统 RLHF 流程是 SFT → RL，SFT 给模型"注入"正确行为的先验，RL 再微调。Reasoner-Zero 直接跳过 SFT，让 base model 在 RL 的探索中从零发现推理策略。这更像让一个没上过学的孩子通过反复做题、只靠对错反馈来自学数学。
>
> **为什么这更难但也更有力**：更难是因为 cold start 时 policy 完全随机，能答对的概率极低，reward 信号极稀疏。更有力是因为没有 SFT 的先验偏置，模型可能发现人类教师数据里没有的推理路径——这正是 o1/R1-Zero "Aha moment" 的来源。
>
> **数据规模是隐藏的关键变量**：1/10 训练步数能超过 R1-Zero，看似魔法，实际上 ORZ 用了 57k 精挑细选的数据，而很多复现工作用的是 MATH 7.5k 这种小集合。步数少不代表计算量少，而是每一步的"信息密度"更高。

---

## 2. 在基础模型上扩展 RL

### 2.1 RL 算法

我们用 PPO 作为核心算法,不同于 DeepSeek-R1-Zero 用的 GRPO。

**Rollout**: 对每个输入问题 $q$,policy 生成一组响应 $\{o_1, ..., o_n\}$。每条响应 $o_i$ 构成 trajectory $\tau_i = (s_0, a_0, ..., s_{T_i-1}, a_{T_i-1})$。最终拿到 binary terminal reward $R_i \in \{0, 1\}$,中间步骤 $r_t = 0$。

> 🔍 **深入理解：Trajectory 的语言模型解释**
>
> 在 LLM 的 RL 语境中，上面的符号有具体对应：
> - **状态 $s_t$**：当前生成到第 $t$ 个 token 时，完整的上下文序列（prompt + 已生成的 $t$ 个 token）
> - **动作 $a_t$**：在位置 $t$ 生成的那一个 token（词表大小通常 10w+，动作空间巨大）
> - **Trajectory $\tau_i$**：一整条完整的 response，从第一个 token 到 EOS
> - **Terminal reward $R_i \in \{0,1\}$**：只有在生成完整 response 后才知道对不对
>
> **稀疏 reward 的核心挑战**：一条 response 可能有 2000 个 token，但 reward 只在最后一个 token 之后给出。前 1999 个 token 的 $r_t = 0$。这意味着 RL 必须把最终的 0/1 信号"回传"给每一个 token，判断哪些 token 是"贡献了正确答案"、哪些是"浪费或有害的"——这正是 credit assignment 问题，也是 PPO 的 critic 存在的意义。
>
> **数值例子**：假设模型对问题 "2+2=?" 生成了 "Let me think... 2+2 equals... \<answer\>4\</answer\>"，共 15 个 token，reward=1。RL 需要让每个 token（包括 "Let me think..." 这些看似废话的 token）都获得合理的 advantage 估计，从而决定这些"思考过渡词"值不值得被强化。

**GAE Advantage 估计**:

$$\hat{A}_t^{GAE(\gamma, \lambda)} = \sum_{k=0}^{T-t-1} (\gamma\lambda)^k \delta_{t+k}$$

其中 $\delta_{t+k} = r_{t+k} + \gamma V_\phi(s_{t+k+1}) - V_\phi(s_{t+k})$ 是 TD error,$V_\phi$ 是 critic 网络。

> 📐 **公式解释：广义优势估计 GAE**
>
> **符号含义**：
> - $\hat{A}_t^{GAE(\gamma,\lambda)}$ — 在时间步 $t$（即第 $t$ 个 token 处）的广义优势估计值
> - $\gamma \in [0,1]$ — 折扣因子，控制未来 reward 的"贬值速率"
> - $\lambda \in [0,1]$ — GAE 的 bias-variance 平衡参数
> - $(\gamma\lambda)^k$ — 对 $k$ 步之后的 TD error 施加的指数衰减权重
> - $\delta_{t+k}$ — 第 $t+k$ 步的 Bellman 残差（TD error）
> - $r_{t+k}$ — 第 $t+k$ 步的即时 reward（ORZ 中除最后一步外均为 0）
> - $V_\phi(s_{t+k+1})$ — critic 网络对下一状态价值的预测
> - $V_\phi(s_{t+k})$ — critic 网络对当前状态价值的预测
>
> **直觉：GAE 是什么在计算？**
>
> GAE 是对"这个 token 位置的优势值"的估计——即在状态 $s_t$ 采取动作 $a_t$，比平均水平好多少。它是一个**加权求和**：把从当前位置 $t$ 一直到 trajectory 末尾的所有 TD error 加起来，越远的 TD error 权重越小（$(\gamma\lambda)^k$ 指数衰减）。
>
> 直觉上：如果 $k=0$ 的 TD error 很大（当前一步表现超出预期），那 advantage 就高；如果远处 $k=100$ 的 TD error 也很大，它的贡献被 $(\gamma\lambda)^{100}$ 压得很小。
>
> **TD error $\delta_{t+k}$ 的意义**：$\delta = r + \gamma V(s') - V(s)$ 是"实际得到的 + 预期未来价值"与"当前预期价值"的差。如果 $\delta > 0$，说明这一步比 critic 预期的更好；如果 $\delta < 0$，说明比预期差。
>
> **极端情况分析**：
>
> | 参数取值 | 效果 |
> |---------|------|
> | $\gamma=0$ | $\delta_{t+k}$ 中 $\gamma V(s')$ 项消失，$\delta = r_t - V(s_t)$，只看当前步 reward，完全忽略未来，等同于 1-step TD |
> | $\gamma=1$ | 未来 reward 与当前 reward 等权，适合长序列推理任务（LLM 生成的 1000+ token 序列每个位置等价） |
> | $\lambda=0$ | 只有 $k=0$ 项有贡献，$\hat{A}_t = \delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$，纯 1-step TD，bias 大（依赖 $V_\phi$ 准确性），variance 小 |
> | $\lambda=1$ | 所有 $k$ 均参与（权重只由 $\gamma^k$ 衰减），退化为 Monte Carlo return 减去 baseline，bias 小，variance 大 |
> | $\gamma=1, \lambda=1$ | $\hat{A}_t = R - V_\phi(s_t)$，见下文简化公式，是 ORZ 实际使用的配置 |
>
> **与 GRPO 的关系**：GRPO 没有 $V_\phi$，用 group 内多条 response 的平均 reward 作为 baseline，即 $\hat{A}_i^{GRPO} = R_i - \bar{R}$（$\bar{R}$ 为同一问题所有 response 的均值）。这相当于一个非常粗糙的 baseline——它不能区分"同一 response 内不同 token 位置"的贡献差异，所有 token 共享同一个 advantage 值。
>
> **对我们实验的意义**：我们的 GiGPO 用 group-level baseline，本质上与 GRPO 类似，没有 token-level 的细粒度信用分配。这解释了为什么空壳 hack 难以被 GiGPO 识别——重复循环的 token 和真正有信息量的 token 拿到一样的 advantage。

**PPO 目标函数**:

$$\mathcal{J}_{PPO}(\theta) = \mathbb{E}_\tau \left[ \sum_{t=0}^{T-1} \min(\rho_t(\theta) \hat{A}_t, \text{clip}(\rho_t(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_t) \right]$$

> 📐 **公式解释：PPO Actor 损失（带 clip 的代理目标）**
>
> **符号含义**：
> - $\mathcal{J}_{PPO}(\theta)$ — 对 actor 参数 $\theta$ 的优化目标，最大化此值
> - $\mathbb{E}_\tau$ — 对 rollout buffer 中所有 trajectory 取期望（实践中就是均值）
> - $\sum_{t=0}^{T-1}$ — 对 trajectory 内所有 token 位置求和
> - $\rho_t(\theta) = \pi_\theta(a_t|s_t) / \pi_{\theta_{old}}(a_t|s_t)$ — 概率比（importance ratio），当前策略与生成时旧策略的概率之比
> - $\hat{A}_t$ — 位置 $t$ 的 advantage 估计（由 GAE 给出）
> - $\text{clip}(\rho_t, 1-\epsilon, 1+\epsilon)$ — 将 $\rho_t$ 硬截断在 $[0.8, 1.2]$（$\epsilon=0.2$）
> - $\min(\cdot, \cdot)$ — 取两项中的较小值（保守更新的核心机制）
>
> **直觉：为什么要 clip？**
>
> 没有 clip 的朴素 PG 目标是 $\rho_t \hat{A}_t$。如果 $\hat{A}_t > 0$（这个 token 比平均好），最大化目标会让 $\pi_\theta(a_t|s_t)$ 尽量大，即无限增大 $\rho_t$——这会导致单次更新步幅过大，policy 剧烈改变，破坏 on-policy 假设（采集数据的 $\pi_{old}$ 与当前 $\pi_\theta$ 差太远，importance sampling 失效）。
>
> Clip 机制的含义：当 $\hat{A}_t > 0$ 时，$\min(\rho_t \hat{A}_t, \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\hat{A}_t) = \min(\rho_t, 1+\epsilon) \hat{A}_t$——即使当前 policy 把这个 token 的概率提得再高，超过 $1+\epsilon=1.2$ 倍后就不再给额外激励。当 $\hat{A}_t < 0$ 时，下界 $1-\epsilon=0.8$ 保证 policy 不会把概率压得太低。
>
> **数值示例**：
> - 某 token 在旧策略下概率 0.1，当前策略概率 0.15，$\rho_t = 1.5$，$\hat{A}_t = +2$
> - 未 clip 项：$1.5 \times 2 = 3.0$
> - clip 后：$\text{clip}(1.5, 0.8, 1.2) = 1.2$，clip 项：$1.2 \times 2 = 2.4$
> - $\min(3.0, 2.4) = 2.4$，取保守值，阻止了过大更新
>
> **极端情况**：
> - $\epsilon \to 0$：clip 窗口极窄，每步几乎不更新，训练极慢
> - $\epsilon \to \infty$：退化为无约束 PG，容易不稳定
> - $\epsilon = 0.2$（ORZ 使用）：标准值，允许每次更新最多 ±20% 的概率比变化
>
> **与 KL 惩罚的关系**：Clip 是硬约束，KL 惩罚是软约束。ORZ 选择只用 clip，不加 KL 惩罚，简化了超参调节（KL 惩罚系数 $\beta$ 很难调）。

$$\mathcal{J}_{value}(\phi) = \tfrac{1}{2} \mathbb{E}_\tau \left[ \sum_{t=0}^{T-1} (V_\phi(s_t) - V_t^{target})^2 \right]$$

其中 $\rho_t(\theta) = \pi_\theta(a_t|s_t) / \pi_{\theta_{old}}(a_t|s_t)$,clip 参数 $\epsilon = 0.2$。

> 📐 **公式解释：PPO Critic 损失（价值函数回归）**
>
> **符号含义**：
> - $\mathcal{J}_{value}(\phi)$ — 对 critic 参数 $\phi$ 的损失，最小化此值（注意这是损失，不是目标）
> - $V_\phi(s_t)$ — critic 网络对状态 $s_t$ 的价值预测（即"从这个 token 位置开始，预期能拿到多少 reward"）
> - $V_t^{target}$ — 目标价值，通常为 $\hat{A}_t^{GAE} + V_\phi(s_t)$，即 GAE advantage 加上旧的 value 估计，等价于 discounted return $G_t$
> - $\frac{1}{2}$ — 求导时消掉平方的系数
>
> **直觉：critic 在学什么？**
>
> Critic 是一个回归模型，输入是当前上下文（prompt + 已生成的 token），输出是"预期未来 reward"的标量预测。训练 critic 的目标是让 $V_\phi(s_t)$ 尽量接近真实的 discounted return $G_t$。
>
> 在 ORZ 的 $\gamma=\lambda=1$ 设定下，$V_t^{target} = R$（终端二值 reward），即 critic 需要学会从任意中间状态预测"这条 response 最终会答对吗"。这是一个分类-回归混合任务——输出是 [0,1] 之间的概率性预测。
>
> **为什么 critic 能识别重复模式？**
>
> 训练足够多步后，critic 观察到：凡是出现重复 token 循环的 response，其最终 reward 大概率为 0（因为模型陷入死循环，无法给出正确答案）。因此 critic 学会了：$V_\phi(s_t) \approx 0$ 当 $s_t$ 包含重复模式。这个低 value 估计会使 advantage $\hat{A}_t = R - V_\phi(s_t) \approx 0 - 0 = 0$，甚至在 $R=0$ 且 $V_\phi$ 略高时给出负 advantage，从而惩罚这些 token。
>
> **与 GRPO 的差异量化**：GRPO 的 baseline 是同 group 所有 response 的均值 reward $\bar{R}$。假设 8 条 response 中 3 条正确（reward=1），5 条错误（reward=0），$\bar{R} = 0.375$。对一条有重复模式的错误 response，GRPO 给的 advantage = $0 - 0.375 = -0.375$（对所有 token 均等）。PPO 的 critic 可能给重复区域的 token 赋值 $V_\phi \approx 0.05$（已学到几乎必败），advantage = $0 - 0.05 = -0.05$，但对重复开始**之前**的 token 赋值 $V_\phi \approx 0.4$，advantage = $0 - 0.4 = -0.4$（更强的惩罚）。PPO 的惩罚更**有针对性**：在重复发生的临界点给出最强的负信号。

### 2.2 关键设计原则

#### 选 PPO 不选 GRPO

**核心理由**:PPO 的 learned critic 能给出更准的 value 估计。这个 critic 可以有效**识别并贬值"重复"等不良模式**(即所谓的"信用分配")。GRPO 没有专门的 value network,**无法区分"真正正确的回答"和"被困在重复 loop 里碰巧 reward 高的回答"**,这种缺陷会**误导强化方向,导致训练不稳定、最终崩溃**。详细分析见 §3.3。

> **译注**:这一段是 ORZ 整篇最有 punch 的论点,直接反对 R1-Zero 选 GRPO 的决定。

> 🔍 **深入理解：GRPO 崩溃的机制**
>
> **GRPO 崩溃的完整链条**（基于 ORZ §3.3 + OpenR1 社区讨论）：
>
> 1. **训练初期**：Policy 随机探索，偶尔生成重复 token 的 response（例如"...因此答案是 4，因此答案是 4，因此答案是 4..."）
> 2. **GRPO 误判**：如果这个重复 response 碰巧包含正确答案，或者同 group 其他 response 全错（$\bar{R}=0$），这个重复 response 的 advantage 可能为正
> 3. **错误强化**：GRPO 把正 advantage 均匀分配给所有 token，包括重复的 token，这等于在**鼓励重复行为**
> 4. **正反馈循环**：Policy 学到"重复更容易拿到正 advantage"，开始更多地生成重复 token
> 5. **崩溃**：重复占据越来越多的 context，有效信息减少，reward 下降，但此时 policy 已经"专门化"于重复，难以恢复
>
> **PPO 如何打断这个链条**：在步骤 2-3，PPO 的 critic 已经学到"包含重复的状态未来 reward 很低"，给出低 value 估计，因此重复 token 的 advantage = $R - V_\phi(s_t) = 0 - V_{low} < 0$（负 advantage），惩罚而非奖励重复行为。
>
> **为什么这对代码生成尤其重要**：在 Horizon template gen 场景中，"空壳 hack"（生成语法正确但语义空洞的模板）类似于 LLM 推理中的重复 loop。GiGPO 没有 critic，无法识别"空壳"是因为它依赖 compile pass 这一个 binary 信号，而 critic 可以学习更细粒度的"这个中间状态离最终成功有多远"。
>
> **反直觉点**：你可能以为 GRPO 因为用了 group 内比较所以更"公平"，但公平≠精准。Group-level baseline 的精度天花板是 $1/n$（$n$ 为 group size），而 critic 的精度随训练步数提升没有理论上限。

#### 算法实现

我们的实验发现:**vanilla PPO 已经足够稳定且鲁棒**,跨模型尺寸和训练时长都不需要额外修改。GAE 的 $\gamma$ 和 $\lambda$ 选择**关键**:
- $\gamma$ 控制训练考虑的有效序列长度:**$\gamma$ 越低,未来 reward 被指数压低,模型倾向于"早结束"以更快拿到 reward**
- $\lambda$ 平衡 advantage 估计的 bias-variance

**关键发现**:大规模训练时数据量足够大,natural 缓解了 variance 问题,所以我们采用 **bias-free 配置** —— 设 $\gamma = 1, \lambda = 1$,完整捕获推理任务关键的长距离依赖,达到稳定训练。

> 🔍 **深入理解：$\gamma$ 对 LLM 训练的独特影响**
>
> **$\gamma < 1$ 在 LLM 中的问题**：在经典 RL（Atari、MuJoCo）中，$\gamma < 1$ 是合理的——游戏确实会持续很长时间，需要折扣让问题"可解"。但 LLM 的 RL 不同：
>
> - 一条 response 只有一个终端 reward，时间跨度是固定的（几百到几千 token）
> - 用 $\gamma=0.95$ 对 1000 token 的 response，第 1 个 token 的 reward 被折扣为 $0.95^{999} \approx 5.6 \times 10^{-22}$，几乎为 0
> - 这意味着 policy 学到"尽早结束 response 以减少折扣损失"，导致**生成的 response 越来越短**
>
> **数值对比**：
> - $\gamma=0.95$，response 长度 100 token：首个 token 的有效 reward 权重 $= 0.95^{99} \approx 0.006$（几乎被忽略）
> - $\gamma=1.0$，response 长度 100 token：首个 token 的有效 reward 权重 $= 1.0^{99} = 1.0$（完整保留）
>
> **这就解释了 Figure 3 Left 的观察**：$\lambda=0.95$ 导致 length dynamics 崩塌——模型学会了"短答案更优"的错误归纳。对于需要 chain-of-thought 长推理的任务，这是致命的。
>
> **对我们 v3-shaped 实验的诊断**：如果我们用了 $\gamma=0.95$ 且 response 长度是 500+ token，实际上在训练一个"尽量简短"的 policy，与"生成完整 Shopify template"的目标完全相反。切换到 $\gamma=1$ 是高优先级修复。

化简后:

$$\hat{A}_t^{GAE(\gamma=1, \lambda=1)} = R - V_\phi(s_t)$$

> 📐 **公式解释：ORZ 实际使用的简化 Advantage 公式**
>
> **推导过程**：当 $\gamma=1, \lambda=1$ 时，$(\gamma\lambda)^k = 1^k = 1$，所有 $k$ 的权重相同：
>
> $$\hat{A}_t^{GAE(1,1)} = \sum_{k=0}^{T-t-1} \delta_{t+k} = \sum_{k=0}^{T-t-1} (r_{t+k} + V(s_{t+k+1}) - V(s_{t+k}))$$
>
> 这是一个"望远镜求和"（telescoping sum）：
> $$= \left(\sum_{k=0}^{T-t-1} r_{t+k}\right) + V(s_T) - V(s_t)$$
>
> 在 ORZ 设定中，$r_t=0$ for $t < T-1$，$r_{T-1} = R$（终端 reward），$V(s_T) = 0$（终态价值为 0），因此：
> $$= R + 0 - V_\phi(s_t) = R - V_\phi(s_t)$$
>
> **符号含义**：
> - $R \in \{0, 1\}$ — 整条 response 的终端二值 reward（正确=1，错误=0）
> - $V_\phi(s_t)$ — critic 在位置 $t$ 预测的"从此处到末尾的期望 reward"
> - $R - V_\phi(s_t)$ — 实际结果与 critic 预期的差值
>
> **直觉解释**：
> - 如果 $R=1$（答对了）且 $V_\phi(s_t)=0.3$（critic 觉得只有 30% 概率对），则 advantage = $1-0.3 = +0.7$（比预期好，强化这些 token）
> - 如果 $R=0$（答错了）且 $V_\phi(s_t)=0.7$（critic 觉得有 70% 概率对），则 advantage = $0-0.7 = -0.7$（比预期差，惩罚这些 token）
> - 如果 $R=1$ 且 $V_\phi(s_t)=0.95$（critic 早就预料到会对），则 advantage = $1-0.95 = +0.05$（与预期相符，只有微弱的强化信号）
>
> **这个公式的优雅之处**：它把 credit assignment 问题转化为"surprise"——只有超出或低于 critic 预期的 token 才会获得强学习信号。这意味着 critic 的准确性直接决定了 advantage 信号的质量，也解释了为什么 PPO 的 critic 如此重要。
>
> **边界情况**：
> - 若 critic 完全准确（$V_\phi(s_t) = \mathbb{E}[R|s_t]$），advantage 方差最小，训练最稳定
> - 若 critic 完全不准（随机输出），退化为高方差的 Monte Carlo，等同于没有 critic（但不等于 GRPO，因为 baseline 仍然存在）
> - 若 $V_\phi(s_t) = \bar{R}$（用 group 均值作为 baseline），则退化为 GRPO——这是 GRPO 的 critic-free 近似！

$$\mathcal{J}_{value}(\phi) = \tfrac{1}{2} \mathbb{E}_\tau \left[ \sum_{t=0}^{T-1} (V_\phi(s_t) - R)^2 \right]$$

其中 $R$ 是单一 terminal reward。

> 📐 **公式解释：$\gamma=\lambda=1$ 下的简化 Critic 损失**
>
> **符号含义**：
> - $V_\phi(s_t)$ — critic 在位置 $t$ 的价值预测，是 $[0,1]$ 范围的实数
> - $R \in \{0,1\}$ — 该 trajectory 的终端 binary reward
> - $(V_\phi(s_t) - R)^2$ — MSE 损失：预测值与真实 reward 的均方误差
>
> **直觉**：这是一个简单的回归任务——给定当前上下文（prompt + 部分 response），预测"这条 response 最终会答对吗"。Critic 在做的事情非常接近一个**二分类器**（0/1），只不过用 MSE 而不是交叉熵训练（因为 advantage 计算需要差值，MSE 更自然）。
>
> **与 target $V_t^{target}$ 的关系**：在一般情况下，$V_t^{target} = \hat{A}_t^{GAE} + V_\phi(s_t)$（return estimate）。当 $\gamma=\lambda=1$ 时，$V_t^{target} = (R - V_\phi(s_t)) + V_\phi(s_t) = R$，因此 critic 损失直接变成对终端 reward 的回归，形式极为简洁。
>
> **训练动态**：随着训练进行，critic 越来越能准确预测"从当前 token 状态，最终答对的概率"。对于包含重复模式的状态，critic 会学到 $V_\phi \approx 0$；对于推理清晰、接近答案的状态，critic 会学到 $V_\phi \approx 1$。这种细粒度的状态评估正是 PPO 优于 GRPO 的核心。
>
> **与我们实验的对应**：在 verl 框架中，开启 PPO（而不是 GiGPO）意味着需要同时训练一个 critic head（通常在 policy model 的 transformer 上接一个线性层）。额外的显存开销约为 policy model 的 5-10%，对单 A800 是可以接受的代价。

#### 去掉 KL 正则化

我们**不依赖任何 KL 相关正则化**(KL shaped reward 或 KL loss),与 RLHF 主流社区和 R1-Zero 不同。

直觉:**KL 把 policy 锁在 base model 分布附近,可能限制了 policy 优化的探索空间**。

去掉 KL 的实际好处:
1. **免去 KL 那一大堆难调的设计选择**,训练流程大大简化
2. **省显存省算力**(不用 load reference model,不用算 log prob)

> 🔍 **深入理解：为什么去掉 KL 是反直觉但正确的**
>
> **KL 正则化的标准形式**：在 RLHF 中，reward 通常被修改为 $\tilde{r}_t = r_t - \beta \log\frac{\pi_\theta(a_t|s_t)}{\pi_{ref}(a_t|s_t)}$，其中 $\pi_{ref}$ 是固定的参考模型（通常是 SFT model）。$\beta$ 控制惩罚强度。
>
> **KL 的原始动机**：在 RLHF 中，reward model 是不完美的（人类标注有噪声），policy 可能通过 reward hacking 获得高分但实际输出质量很差。KL 惩罚确保 policy 不偏离"被 reward model 正确评估的区域"。
>
> **为什么在 Reasoner-Zero 中 KL 有害**：
> 1. ORZ 的 reward 是**规则 based 的**（答案匹配），没有 reward model 的不完美性，不需要防止 reward hacking via KL
> 2. Base model 的先验分布是"通用语言建模"，而不是"推理专家"。KL 惩罚会让 policy 保持接近这个不擅长推理的先验，**正好阻止了我们想要的探索**
> 3. 需要加载和维持 reference model 占用额外显存——在 4B 模型/单 A800 这种受限场景下，这可能意味着 batch size 减半
>
> **数值感受**：假设 $\beta=0.01$，policy 学到的某个推理 token 的 log prob 从 reference model 的 -3 变成 -1（概率从 5% 到 36%，即学到了使用这个 token）。KL 惩罚 = $0.01 \times (-1 - (-3)) = 0.02$。对于 binary reward 0/1，这个惩罚在训练后期（reward 差异不大时）可能**主导梯度方向**，阻止策略进一步偏离 reference。
>
> **风险**：去掉 KL 后，policy 理论上可以无限偏离 base model。实践中 PPO 的 clip 机制和数据多样性提供了隐式约束，防止极端偏移。ORZ 的实验证明这种隐式约束足够——MMLU 等泛化 benchmark 上 ORZ 甚至**超过了 Instruct 模型**，说明没有出现灾难性遗忘。

#### Minimal Reward Function 设计

不同于 DeepSeek R1 用专门的 format reward 强制结构化推理(如 `<think>...</think>`),我们证明**最简单的规则 reward 不仅够用,而且最佳** —— minimal design 不给 reward hacking 留任何空间。

**惊讶发现**:连 unaligned base model 在我们的 prompt 下都能很快 adopt desired format,说明这是简单任务,不需要复杂 reward engineering。

> 🔍 **深入理解：Format reward 是必要的吗？**
>
> **R1-Zero 的 format reward 设计**：R1-Zero 用 `<think>...</think>` 格式强制 CoT，通过 format reward 奖励产生这个格式的 response。直觉是：如果没有 format 约束，base model 可能直接输出答案，没有中间推理步骤。
>
> **ORZ 的反驳**：只要 prompt 设计得好（引导模型"先思考再回答"），base model 就会自然产生 format 良好的 response。Figure 4 Left 证明：**在 ORZ 训练开始后 25 步内，正确格式率就从 60% 快速上升到接近 100%**。这说明 format 对 base model 来说是"小菜一碟"，不需要专门 reward 强化。
>
> **Format reward 的潜在危害**：格式正确≠内容正确。如果同时有 format reward 和 correctness reward，policy 可能学到"格式好比答案对更容易拿分"，逐渐倾向于生成格式漂亮但内容空洞的 response——这正是一种 reward hacking。
>
> **对我们工作的启示**：在 Horizon template gen 中，我们的 reward 是 binary compile pass。如果我们额外添加"生成了正确的 liquid 语法标签"的 format reward，可能会训练出"语法标签正确但逻辑错误"的模板——即 v3-shaped 失败的根本原因之一。ORZ 的教训支持：**一个 reward 信号足矣，多个 reward 信号增加 hacking 风险**。

#### 数据规模扩大

我们识别 **数据规模和多样性的提升对 Reasoner-Zero 训练至关重要**。在 MATH 7.5k 这种小学术数据集上训练会很快 plateau;而我们 curate 的大规模多样数据集展示了持续提升不饱和的潜力。

> 🔍 **深入理解：数据规模是最被低估的变量**
>
> **为什么小数据集会 plateau？**
>
> 从 RL 的角度看，训练数据就是"探索的环境"。如果只有 7.5k 道题，policy 很快就会：
> 1. 把简单题全部学会（通过率接近 100%，reward 不再提供信息）
> 2. 把超难题全部标记为"几乎不可能"（通过率接近 0%，reward 也不再提供信息）
> 3. 剩下的中等难度题很快被充分利用
>
> 结果：**所有题目的 advantage 趋向 0**（要么全对，要么全错），梯度消失，训练停止。
>
> **57k 数据如何延缓 plateau？**：更多题目意味着更多"当前 policy 在边界上的题"（一些做对一些做错），这些边界题提供最强的学习信号。57k 数据的覆盖范围更广，不同难度的题目"边界"随 policy 提升而移动，持续提供有信息量的训练信号。
>
> **对我们的直接影响**：423 prompts 对于 RL 训练来说严重不足。理论上，在 8 prompts × 8 responses = 64 rollouts/step 的设置下，423 题只有 ~6.6 个 epoch 才能覆盖一遍，且容易 overfit。ORZ 的建议很明确：**扩数据集是比调算法更高回报的投资**，目标至少 5k 以上，10k 更好。

### 2.3 详细设置

我们用 Qwen2.5-{7B, 32B} 作为 base model,**直接启动大规模 RL**,跳过任何 SFT 或蒸馏。

#### 数据 Curation

训练数据包含数万条 carefully curated 的问答对,来自 AIME(2023 之前)、MATH、Numina-Math、Tülu3 MATH、OpenR1-Math-220k 和 AoPS 论坛。我们还**合成了通用推理任务**(逻辑谜题、多步推理、反事实场景)作为补充。

考虑 RL 范式对精确 reward 的依赖,我们**排除难以用规则验证的问题**(如证明题)。还用 **LLM 评估问题难度**,移除 extreme pass rate 的样本以保持平衡数据集。

> 🔍 **深入理解：数据 curation 的关键决策**
>
> **为什么要移除 extreme pass rate 样本？**
>
> 这是 RL 训练的核心设计决策，直接影响梯度质量：
>
> - **Pass rate ≈ 1.0 的题（太简单）**：Policy 对所有 rollout 都答对，advantage ≈ 0（所有 response 的 reward 相同，没有差异化信号），梯度 ≈ 0。保留这些题只是浪费计算。
> - **Pass rate ≈ 0.0 的题（太难）**：Policy 对所有 rollout 都答错，advantage ≈ 0（类似原因）。保留这些题也是浪费，且可能产生不稳定的负梯度。
> - **Pass rate ≈ 0.3-0.7 的题（最优）**：部分 rollout 对，部分错，advantage 信号最强。Policy 在这个"学习区"上能有效更新。
>
> **LLM 难度评估的实践**：在 ORZ 中，用一个预训练 LLM 对每道题进行 N 次采样，统计通过率，然后过滤 pass rate < 0.05 或 > 0.95 的样本。这与课程学习（Curriculum Learning）类似，但更简单——不是按难度排序，而是按"对当前 policy 的信息量"过滤。
>
> **对 Horizon-rl 的启示**：423 prompts 中有多少 pass rate 极端的样本？如果 Shopify template 任务的样本大部分 pass rate 接近 0（太难），这就是 v3-shaped 停滞的原因之一。建议对训练集做一次 pass rate 统计，移除两端的 outlier。

#### Reward Function

不同于 R1-Zero,我们用**最简化的规则 reward —— 只检查答案正确性,没有 format reward**。具体设计:从 `<answer>...</answer>` 标签中提取内容,跟标准答案比对完全匹配。

```
R = 1  if extracted == reference
R = 0  otherwise
```

惊讶发现:**base model 在我们的 prompt 下也能产出格式良好的输出,并且能很快通过 reward 强化这个格式 —— 完全不需要 format reward**。

> 🔍 **深入理解：Binary reward 的力量与局限**
>
> **为什么 binary reward 有效？**
>
> Binary reward 的优点是**无歧义**：0 就是错，1 就是对，没有中间地带，没有 reward hacking 的空间。Critic 有清晰的训练目标，policy 有清晰的优化目标。
>
> **Binary reward 的局限**：reward 稀疏，credit assignment 困难。假设一条 2000 token 的 response，前 1500 token 推理正确，最后 500 token 出现计算错误导致答案错，reward=0。Binary reward 把这 2000 token 全部"惩罚"，实际上前 1500 token 的推理是好的，不应该被惩罚。这就是 shaped reward 试图解决的问题——但 ORZ 证明 critic 能隐式处理这个问题（critic 给前 1500 token 高 value，给后 500 token 低 value）。
>
> **与 compile reward 的类比**：Shopify template 的 compile pass 是 binary reward 的完美类比。Template compile 成功=1，失败=0。compile 失败可能因为：第 1 行语法错误、第 50 行变量未定义、第 200 行逻辑循环。Binary reward 无法区分。这正是 PPO 的 critic 需要学习的东西：在 compile 之前就预测"这段代码最终会成功吗"。

---

## 3. 实验

### 3.1 训练结果

Figure 2 显示 ORZ-{32, 7, 1.5, 0.5}B 的训练 reward 和平均响应长度曲线 —— 两个指标都**持续稳定提升**,表明模型有效学到了推理行为。

我们识别 5 种"反思"行为模式("wait", "recheck", "retry", "alternatively", "however"),分析包含这些模式的"反思性响应"。**正确反思性响应的平均长度始终大于整体平均响应长度**,且两个长度指标都呈现训练中的明显上升趋势(Figure 4 右图)。

> 🔍 **深入理解：反思行为的涌现机制**
>
> **为什么"反思"会自发涌现？**
>
> 这是 Reasoner-Zero 范式最令人惊叹的发现——没有人告诉 policy"你应该 recheck 你的答案"，但它自己学会了这样做。机制如下：
>
> 1. **探索阶段**：Policy 偶尔生成包含"wait, let me reconsider"这类词的 response
> 2. **Reward 反馈**：这类包含反思步骤的 response **更可能答对**（因为反思给了改正错误的机会）
> 3. **强化学习**：高 reward 的 response 中的 token（包括反思词）被强化
> 4. **行为稳定**：Policy 学到"反思 → 更高 reward"的关联，反思行为越来越频繁
>
> **"正确反思性响应长度 > 平均长度"的深层含义**：这不仅说明反思的 response 更长，更说明**更长的 response 更可能是正确的**（因为有空间展开推理）。这与直觉吻合：复杂数学题需要多步推理，简短答案通常是猜测。
>
> **对 code gen 的类比**：在 Shopify template gen 中，类似的反思行为可能是模型生成"先写一个简单版本，然后检查 liquid 语法，再完善逻辑"的 thought process。如果我们的 prompt 引导模型"思考后再生成代码"，可能也会出现类似的涌现反思行为。

### 3.2 消融研究

#### GAE 分析

**$\lambda = 1.0$ 给出最佳训练稳定性和最终性能**。Figure 3 左图:$\lambda=1.0$ reward 快速上升后稳定增长;$\lambda=0.95$ 上升慢得多。响应长度方面,$\lambda=1.0$ 保持合理增长,$\lambda=0.95$ 导致 length dynamics 崩塌。

**$\lambda=1.0$ 在训练稳定性和生成质量上达到更好平衡**。

> 🔍 **深入理解：$\lambda=0.95$ 为什么在 LLM RL 中特别有害**
>
> **传统 RL 中 $\lambda=0.95$ 是"安全选择"**：在 Atari/MuJoCo 等经典任务中，$\lambda=0.95$ 被广泛使用，因为它在 bias-variance 之间取得良好平衡。很多 RL 框架（包括 verl）的默认值也是 $\lambda=0.95$。
>
> **但在 LLM RL 中，$\lambda=0.95$ 与 terminal reward 的组合是危险的**：
>
> 对长度 $T=1000$ 的 response，第 $t=0$ 的 token，GAE 的有效 TD error 权重：
> - $\lambda=1.0$：所有位置权重相同，等价于 Monte Carlo return
> - $\lambda=0.95$：第 $k$ 步 TD error 权重为 $0.95^k$，第 $500$ 步权重 $0.95^{500} \approx 5 \times 10^{-12}$，几乎为 0
>
> 这意味着：对于 $\lambda=0.95$，advantage 估计**几乎只考虑最近几十步的 TD error**（有效 horizon ≈ $1/(1-\lambda) = 20$ 步）。对于一个 1000 token 的 response，20 步的有效 horizon 意味着 policy **几乎只优化 response 的最后 20 个 token**，完全忽略前面的推理过程。
>
> **$\lambda=0.95$ 导致 length collapse 的机制**：Policy 学到"只要最后几个 token 正确（即 `<answer>X</answer>` 标签格式正确）就行"，于是倾向于生成极短的 response，快速跳到答案标签。这与"推理要求长思维链"的目标完全对立。
>
> **实操建议**：在 verl 中，将 `algorithm.lam=0.95` 改为 `algorithm.lam=1.0` 是最简单且收益最大的单行修复，优先级高于其他所有修改。

#### KL 正则化分析

我们评估 KL Loss 和 KL Penalty 对 ORZ-7B 训练动态的影响。Figure 3 中图清晰显示:**省掉 KL Loss 和 KL Penalty(W/O KL)取得最佳训练稳定性、性能和响应长度 scaling**。两种 KL 机制都会拖慢训练,而且消耗额外算力。

> 🔍 **深入理解：两种 KL 的差异及其对训练的影响**
>
> **KL Loss vs KL Penalty 的区别**：
>
> - **KL Loss**：在总损失中直接加一项 $\beta \cdot \text{KL}(\pi_\theta || \pi_{ref})$，与 PPO 损失联合优化
>   $$\mathcal{L}_{total} = -\mathcal{J}_{PPO} + \beta \cdot \mathbb{E}\left[\log\frac{\pi_\theta(a_t|s_t)}{\pi_{ref}(a_t|s_t)}\right]$$
> - **KL Penalty（Reward Shaping）**：将 KL 项加到 reward 中，$\tilde{r}_t = r_t - \beta \log\frac{\pi_\theta}{\pi_{ref}}$，通过 advantage 传播影响 policy
>
> **为什么两种方式都有害（在 ORZ 场景）**：
> 1. **都需要 reference model**：额外占用 7B 或 32B 参数的显存
> 2. **都减慢探索**：$\pi_{ref}$ 是 base model，不擅长推理，KL 惩罚把 policy 拉向这个弱先验
> 3. **$\beta$ 难调**：$\beta$ 太大 → policy 被锁死；$\beta$ 太小 → 无效。调 $\beta$ 需要大量实验，不符合 ORZ 的 minimalist 精神
>
> **Figure 3 中图的深层信息**：KL Loss 和 KL Penalty 两条曲线的 reward 增长都明显慢于 W/O KL。这不仅是速度问题——**最终性能上限也更低**。说明 KL 不仅慢，而且确实限制了 policy 能达到的最优点。

#### 数据规模

用 57k ORZ 数据集 vs 经典 MATH train 7.5k(Figure 3 右图)。前者让训练 reward 和响应长度持续提升;**后者很快 plateau**。数据规模是 scaling 的核心。

#### 小模型上的 Reasoner-Zero 训练

为了验证 ORZ 配方的鲁棒性,我们扩展到 Qwen2.5-{0.5, 1.5}B。即使 0.5B 这种小尺寸,**minimalist RL 配方也能持续提升推理能力**。

> 🔍 **深入理解：小模型 RL 的特殊挑战与意义**
>
> **为什么 0.5B 能 work 是令人惊讶的**：0.5B 模型的参数量极小，世界知识和推理先验都极为有限。在没有 SFT 冷启动的情况下，base 0.5B 几乎不能做任何推理。RL 从这个随机起点出发，仍然能观测到持续提升，说明 RL 的效果不依赖模型大小，而依赖**可验证的 reward 信号 + 足够的探索**。
>
> **对我们的意义**：我们用 Qwen3-4B，处于 0.5B 和 7B 之间。ORZ 在两端都验证有效，4B 应该同样 work。核心约束不是模型大小，而是数据量（我们的 423 prompts 太少）和算法选择（GiGPO vs PPO）。

#### 在蒸馏模型上训练

应用 ORZ pipeline 到 distilled 模型上(两阶段方法,类似 R1)。Table 3 展示 **ORZ-R1-Distill-Qwen-14B 超过 R1-Distill-Qwen-32B**。

| Model | AIME2024 | AIME2025 | MATH500 | GPQA Dia. |
|-------|----------|----------|---------|-----------|
| R1-Distill-Qwen-14B | 69.7 | 49.1 | 93.9 | 59.1 |
| R1-Distill-Qwen-32B | 72.6 | 60.0 | 94.3 | **62.1** |
| **ORZ-R1-Distill-Qwen-14B** | **75.2** | **60.0** | **95.6** | 60.4 |

> 🔍 **深入理解：蒸馏模型上 RL 为什么效果更好**
>
> **两阶段方法的逻辑**：SFT 蒸馏给模型注入"如何推理"的先验（从 R1 的 CoT 数据中学习推理模式），然后 RL 在这个强先验基础上进一步优化。相比直接从 base model 做 RL（cold start），两阶段方法：
> 1. 探索效率更高：蒸馏模型已经知道推理的"形状"，RL 只需要微调而不是从零发现
> 2. 初始 reward 更高：更多 rollout 能答对，提供更密集的正向信号
> 3. 收敛更快：从更好的初始点出发，需要更少的步数到达最优
>
> **14B 超过 32B 的含义**：这不是说 14B 比 32B 更聪明，而是说**RL 的效果量**（从蒸馏模型出发能提升多少）大于模型参数规模的效果量。14B + ORZ RL > 32B + 无 RL 优化，这是一个重要的工程权衡点——用更多计算换更小模型，在推理部署时成本更低。
>
> **对 paper writing 的意义**：这个结果支持了"RL 比 scale 更高效"的论点，可以直接引用在我们自己的 paper §4 "Related Work" 中，作为"小模型 + 精准 RL 能超过大模型"的佐证。

### 3.3 Critic 与 Advantage 估计分析

为了进一步验证 PPO over GRPO 的选择,我们详细分析了 learned value function(critic)和它的下游影响。

#### 定性观察

PPO 训练学到的 $V_\phi(s_t)$ **有效识别"过度重复"模式**,这正是 vanilla GRPO 训练崩溃前的典型先兆。如 Figure 5 右图所示,**包含重复 pattern 的状态 $s_t$ 被 critic 赋予较低的 $V_\phi$ 值**(即较低的预期未来回报),这一现象正是"信用分配(credit assignment)"在工作。

> 🔍 **深入理解：Critic 的"预警系统"功能**
>
> **Credit assignment 的直观解释**：假设一个学生在考试中，前 45 分钟做题做得很好，最后 5 分钟突然开始抄隔壁同学的答案（重复 pattern）。最终成绩不好。老师（critic）能看出来：**前 45 分钟的工作是有价值的，最后 5 分钟的"重复抄写"是问题所在**。GRPO 是一个只看最终成绩、不看答题过程的老师——无法区分哪段时间做得好、哪段时间做得差。
>
> **数值上的 Critic 行为（基于 Figure 5 Right）**：
> - 状态 A（清晰的推理步骤）：$V_\phi(s_A) = 0.7$（critic 预测 70% 概率最终答对）
> - 状态 B（开始出现重复 token）：$V_\phi(s_B) = 0.1$（critic 发现重复信号，大幅降低预测）
> - Advantage at B：$R - V_\phi(s_B) = 0 - 0.1 = -0.1$（对重复 token 施以适度惩罚）
> - Advantage at B（如果是 GRPO，$\bar{R}=0.3$）：$0 - 0.3 = -0.3$（惩罚更重，但均匀分配给所有 token，包括之前正确的推理步骤——这反而惩罚了好的行为）
>
> **为什么 Critic 能学到识别重复**：在大量训练样本中，critic 观察到"包含重复 token 的 trajectory 的终端 reward 几乎总是 0"这一规律，通过 MSE 回归学会了这个模式。这是 critic 的"归纳推理"能力——从大量样本中提炼出"重复 → 失败"的规律。

#### 定量分析

借鉴 Kimi k1.5 的方法,我们识别出"在首次出现 noteworthy 重复模式后所有 token"—— 称为 **"tokens with repetitive patterns"**。然后比较 PPO GAE($\lambda=1, \gamma=1$)和假设的 GRPO 配置 分别会给这些 token 多少 advantage。

Figure 5 左图显示:**ORZ-7B 训练中,PPO 给重复 token 的 advantage 始终比 GRPO 更低(更负)**,跨越大多数训练迭代。

**这说明 PPO 能更精准地惩罚不良模式**,从而提供更精确、鲁棒的学习信号,主动阻止退化输出、推动更高质量的响应。

> **译注**:§3.3 是整篇论文的"杀手锏" —— 用 advantage 分布直方图实证 critic 能贬值 hack pattern。

> 🔍 **深入理解：Figure 5 Left 的统计学意义**
>
> **实验设计**：ORZ 用同一批 rollout 数据，分别用 PPO（有 critic）和 GRPO（无 critic，用 group mean 作 baseline）计算重复 token 的 advantage，然后比较分布。这是一个**受控对比实验**，排除了其他变量（数据、模型大小等）的影响。
>
> **"Advantage Difference on Repetitive Tokens"的含义**：Figure 5 Left 的 x 轴是 $A^{PPO}_{rep} - A^{GRPO}_{rep}$（PPO advantage 减 GRPO advantage，针对重复 token）。**分布中心在 x < 0 的位置**（即 PPO advantage < GRPO advantage），说明 PPO 对重复 token 的惩罚系统性地强于 GRPO。
>
> **为什么这能防止训练崩溃**：
>
> 从梯度的角度，policy 更新方向是：
> $$\nabla_\theta \mathcal{J} = \mathbb{E}\left[\hat{A}_t \nabla_\theta \log\pi_\theta(a_t|s_t)\right]$$
>
> 对重复 token $a_{rep}$：
> - PPO：$\hat{A}_{rep}^{PPO} << 0$，梯度方向是**强烈降低** $\pi_\theta(a_{rep}|s)$ 的概率
> - GRPO：$\hat{A}_{rep}^{GRPO}$ 较小负值甚至可能接近 0，梯度**几乎不惩罚**重复 token
>
> 经过足够多步骤，PPO 的 policy 对重复 token 的概率被压得很低，而 GRPO 的 policy 没有这个压制，重复 token 概率可能越积越高，最终进入重复循环。
>
> **对我们的 GiGPO 实验**：GiGPO 的 advantage 是基于 instance-level group（同一问题的多次 rollout），比 GRPO 稍微精细，但仍然没有 token-level 的 critic。如果我们的 v3-shaped 出现了空壳 hack，GiGPO 识别并惩罚它的能力比 PPO 弱，这与 ORZ 的分析完全一致。切换到 PPO + critic 是解决这个问题的直接路径。

### 3.4 评测结果

**Table 1** ORZ-32B 与 R1-Zero-Qwen-32B 和 DAPO-Qwen-32B 在推理 benchmark 上对比:

| Model | AIME 2024 | AIME 2025 | MATH500 | GPQA Dia. |
|-------|-----------|-----------|---------|-----------|
| DeepSeek-R1-Zero-Qwen-32B | 47.0 | - | 91.6 | 55.0 |
| DAPO-Qwen-32B | 50.0 | - | - | - |
| DAPO-Qwen-32B (我们的评测) | 48.3 | 37.9 | 71.8 | 16.0 |
| **Open-Reasoner-Zero-32B** | **48.1** | **36.0** | **92.2** | **55.5** |

- ORZ-32B AIME 表现与 DAPO comparable,**训练步数远少**
- MATH500 和 GPQA Diamond 上明显超过 DAPO
- 我们假设 DAPO 局限性来自其 data curation 和 format(把答案 都格式化为 integer 用于验证消歧)

> 🔍 **深入理解：DAPO 在 MATH500/GPQA 上崩溃的原因**
>
> **DAPO 的 GPQA Diamond 只有 16%**（而 R1-Zero 是 55%，ORZ 是 55.5%）——这个差距极其悬殊，几乎是随机水平（GPQA 选择题随机为 25%）。ORZ 的解释是 DAPO 的 **data format 问题**：
>
> - DAPO 将所有答案格式化为 integer（例如 "答案是 42"），便于程序验证
> - GPQA Diamond 的问题通常是多选题或需要科学推理，答案不是简单 integer
> - DAPO 的训练把 policy 锁定为"输出 integer 答案"的模式，在 GPQA 这种不同格式的 benchmark 上完全失灵
>
> **教训**：Reward function 的设计（包括答案提取和验证方式）会深刻影响 policy 的泛化能力。过于特定化的 reward format 会导致 distribution shift 问题。ORZ 用 exact string match，虽然简单，但覆盖范围更广，泛化性更好。
>
> **对 Horizon-rl paper**：这个 DAPO vs ORZ 的对比可以用来说明"reward function 设计对泛化能力的影响"，是 related work 中的好例子。

**Table 2** 泛化能力(MMLU, MMLU_PRO):

| Model | MMLU | MMLU_PRO |
|-------|------|----------|
| Qwen2.5-32B-Base | 83.3 | 55.1 |
| Qwen2.5-32B-Instruct | 83.2 | 69.2 |
| DAPO-Qwen-32B | 79.7 | 64.5 |
| **Open-Reasoner-Zero-32B** | **84.9** | **74.4** |

ORZ-32B **甚至超过 Qwen2.5-Instruct**,完全靠在推理任务上做 RL 训练,没有额外 instruction tuning。

> 🔍 **深入理解：RL on Reasoning 带来的泛化收益**
>
> **ORZ 超越 Instruct 模型的反常**：Instruct 模型经过大量 instruction following 数据的 SFT + RLHF，理应在通用能力上更强。ORZ 只在数学/推理任务上做了 RL，却在 MMLU/MMLU_PRO 上超越 Instruct，说明：
>
> 1. **推理能力的泛化性**：数学推理训练出的"结构化思维"能力泛化到 MMLU 的知识型问答（两者都需要从题干出发、逐步推理、给出答案）
> 2. **没有灾难性遗忘**：ORZ 在没有 KL 约束的情况下，仍然保留了 base model 的通用知识，甚至因为推理能力提升而更好地"使用"这些知识
> 3. **DAPO 的下降（83.3→79.7 on MMLU）**：说明 DAPO 的训练**导致了部分通用能力的退化**，可能是因为 DAPO 的 data format 过于特定化，影响了 MMLU 的格式适应
>
> **对我们 paper 的意义**：这个结果是"RL on specific task → general capability improvement"的有力证据，可以用在我们 paper 的 §6 "Discussion" 中，论证 GiGPO on Shopify template 可能带来跨任务的代码生成能力提升。

---

## 4. 相关工作

### Reasoner-Zero 训练扩展

直接在 base model 上做 RL 学复杂推理这一范式由 R1-Zero 引起广泛关注。近期工作如 Logic-RL、Understanding R1-Zero-Like Training、SimpleRL-Zoo 都提出 detailed training recipes,**但 ORZ 是首个完整开源的实现**。

**与 DAPO/VAPO 的并行工作**:DAPO 匹配 ORZ AIME 性能,但**使用约 5 倍的训练迭代**,在其他 benchmark 上不如 ORZ —— 可能是 data processing 策略所致。VAPO AIME 表现更强,但 scaling 效率显著低于 ORZ(同等迭代预算下只能达到 ORZ 60% 的分数)。

**ORZ 算法设计更简单,避免了 value function 学习挑战**,是更有效、可复现的基线。

### Reasoning-Enhanced 模型上的 RL Scaling

另一条线是在 reasoning-enhanced 模型上做 RL(R1-Distill、Deepcoder、Skywork 等)。这些模型通过 SFT 蒸馏或其他 cold-start 方法**预先获得 advanced reasoning pattern**,后续 RL 更稳定,在同等 RL 预算下能达到比 Reasoner-Zero 更优的性能。

我们验证 **ORZ 配方对这种 distilled model 也高度有效**(Table 3)。

### 我们的贡献

1. 简单可扩展的 RL 算法实现,可作为强基线
2. 0.5B-32B 的完整训练配置和 benchmark 结果
3. 推理任务上**目前最大的已验证数据集**
4. State-of-the-art 训练效率(明显少于其他工作的迭代数)

---

## 5. 结论与未来方向

我们呈现 Open-Reasoner-Zero(ORZ)—— 首个完整的大规模面向推理的 RL 开源实现。实验证明 **vanilla PPO + GAE($\lambda=1, \gamma=1$)+ 简单规则 reward,不要 KL 正则化**,能有效 scale up 推理能力。这个 minimalist 方法与 R1-Zero 比较,**用显著更少的训练迭代取得 competitive 结果**。

我们的工作提供训练动态、模型行为、advantage 估计的深入分析,为 scaling RL on complex reasoning 提供实用指导,解决稳定性和收敛问题。开源所有训练资源以民主化推理 RL 研究。

未来方向:
- **数据 scaling**:扩大训练数据的数量、质量、多样性
- **模型 scaling**:更大模型 + 多模态 + 更长 sequence
- **测试时 scaling**:multi-turn 交互、value model 评估推理 trajectory、multi-agent 推理
- **场景 scaling**:推广到 creative writing、scientific discovery、social interaction 等领域

> 🔍 **深入理解：未来方向对代码生成 RL 的意义**
>
> **"测试时 scaling"** 这一方向与我们的工作最相关：
> - **Value model 评估推理 trajectory**：训练一个 value model（即 critic）在测试时评估"当前的代码生成 trajectory 是否在朝着 compile 成功的方向走"，可以用于 best-of-N 采样或者 beam search 引导
> - **Multi-turn 交互**：模型生成代码 → compile → 看 error → 修复 → 再 compile，这个闭环是代码生成 RL 的自然延伸，也是我们 verl-agent 框架的优势场景
>
> **"场景 scaling"** 直接映射到我们的工作：ORZ 在数学推理上证明了 Reasoner-Zero 范式，我们正在把它扩展到 Shopify template generation（一种特定的代码生成场景）。这是 ORZ 提出的"场景 scaling"未来方向的具体实践。

---

## 译者关键洞察(写给 horizon-rl 实验)

### 与我们工作的直接对应

| ORZ 设计 | 我们 v3-essa 当前 | 是否对齐 |
|---------|------------------|---------|
| 无 KL | 无 KL | ✅ |
| binary rule-based reward | binary compile pass | ✅ |
| 无 format reward | 无 format reward(只 prompt 引导) | ✅ |
| base 直接 RL(无 SFT) | base 直接 RL | ✅ |
| PPO + critic | GiGPO(无 critic) | ❌ |
| $\gamma=\lambda=1$ | $\gamma=0.95$ | ❌ |
| 57k 高质量数据 | 423 prompts | ❌ |

### 我们应该抄什么

**最该抄**:**PPO + critic + $\gamma=\lambda=1$** 路线
- 解决我们 v3-shaped 失败的根因(GiGPO 无 critic 无法识别空壳 hack)
- verl 原生支持,一行 config 改

**其次该抄**:**Phi-4 风格 SFT 数据扩量**(参见 README "Tier 2")
- 423 太少,扩到 5k+ 是真正瓶颈

### 实操路径

```bash
# v4 = ORZ recipe on Horizon
algorithm.adv_estimator=gae         # 不是 gigpo
algorithm.gamma=1.0                 # 不是 0.95
algorithm.lam=1.0
actor_rollout_ref.actor.use_kl_loss=False  # 已对齐
algorithm.use_kl_in_reward=False           # 已对齐
critic.optim.lr=5e-6
critic.warmup=10
```

预期收益:critic 学到"空壳"模式的低 V,自然贬值这种 hack,policy 学到真正的内容生成。

> 🔍 **深入理解：v4 实验的预期失败模式与应对**
>
> **引入 PPO critic 后可能遇到的新问题**：
>
> 1. **Critic 学习不稳定（early training）**：训练初期 critic 随机初始化，value 预测很差，advantage 质量低。缓解方法：`critic.warmup=10`（先只训练 critic 10 步再开始训练 actor）+ 较小的 critic lr
>
> 2. **Critic overfit**：如果数据量太少（423 prompts），critic 可能 overfit 到训练集，给训练样本高 value、给 OOD 样本低 value，导致 advantage 估计在 OOD 场景失效。缓解：扩大数据集（最重要）+ critic 正则化（weight decay）
>
> 3. **Value function collapse**：如果所有 response 的 reward 都是 0（任务太难，没有正确答案），critic 会学到 $V_\phi \approx 0$，advantage $\approx 0$，梯度消失。这与 v3-shaped 停滞的症状相同。缓解：检查训练集的 pass rate 分布，确保有足够多的正确 response（目标 20%-60% pass rate）
>
> **监控指标**：
> - `critic/loss`：应在前 50 步快速下降，之后缓慢收敛
> - `critic/values`：均值应在 0.2-0.8 之间（如果全是 0 或全是 1，说明 critic 崩溃）
> - `advantage/mean`：应接近 0（对称分布）
> - `advantage/std`：不应趋向 0（如果方差消失，说明 advantage 崩溃）

### 论文写作角度

ORZ 是 paper 写作的**最强引用**:
- 我们的 v1 / v3-shaped 实验**与 ORZ 的 minimalist 论断 1:1 对应**
- 论文 §3 "What Did Not Work" 已经引用了 ORZ
- ORZ 的 critic-vs-group-mean 分析($§3.3$ + Figure 5)是反 GRPO 最有力的实证 —— 直接增强了我们 paper 的论证

> 🔍 **深入理解：如何在 paper 中最大化利用 ORZ**
>
> **引用策略**：
>
> 1. **§2 Method 中**：当我们介绍 PPO+critic 选择时，引用 ORZ §3.3 的 Figure 5 分析。句子模板："受 Open-Reasoner-Zero [ORZ] 的启发，我们选择 PPO 而非 GRPO，因为 learned critic 能有效识别并惩罚 reward hacking patterns，这在代码生成的空壳模板问题中尤为关键。"
>
> 2. **§3 Experiments 中**：当我们报告 v1 vs v2-distill vs v3-shaped 的消融时，可以类比 ORZ 的 $\lambda=1.0$ vs $\lambda=0.95$ 消融（Figure 3 Left），说明超参选择对 length dynamics 的影响。
>
> 3. **§4 Related Work 中**：ORZ 代表"数学推理 RL"这一流派的 SOTA，我们的工作是"代码生成 RL"的类似探索。两者的相同点（binary reward、no KL、PPO）和不同点（agentic multi-step、compile feedback、Shopify-domain specific）是 paper 创新点的来源。
>
> **ORZ 的核心论点总结（可直接放入 paper 相关工作）**：
> - Vanilla PPO + GAE($\lambda=1, \gamma=1$)，无 KL，binary reward，大规模数据，足以 scale up reasoning
> - Critic 的 credit assignment 能力是 PPO 优于 GRPO 的关键机制
> - 数据规模（57k vs 7.5k）对 scaling 的影响比算法选择更基础
