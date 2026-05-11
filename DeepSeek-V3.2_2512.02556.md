# DeepSeek-V3.2：推动开源大语言模型的前沿边界

**arXiv**: 2512.02556 · **作者**: DeepSeek-AI · **2025-12-02**

---

## 摘要

我们介绍 **DeepSeek-V3.2**，一个将高计算效率与卓越推理和智能体性能相融合的模型。其核心技术突破有三：

1. **DeepSeek Sparse Attention（DSA）**：一种新型稀疏注意力机制，在大幅降低计算复杂度的同时，保持模型在长上下文场景中的性能；
2. **可扩展强化学习框架**：通过构建稳健的 RL 协议并扩大后训练计算量，DeepSeek-V3.2 在推理能力上与 GPT-5 持平。其高算力变体 **DeepSeek-V3.2-Speciale** 超越 Gemini-3.0-Pro，在 2025 年国际数学奥林匹克（IMO）和国际信息学奥林匹克（IOI）中均获得**金牌**；
3. **大规模智能体任务合成流水线**：为将推理能力整合进工具使用场景，我们开发了一套系统性合成训练数据的新型流水线，显著提升了模型在复杂交互环境中的泛化能力和指令遵从鲁棒性。

> 🔍 **深入理解：三大突破的内在逻辑**
>
> 这三个突破并非独立，而是相互依存的系统工程：DSA 解决了长序列的计算瓶颈，让模型能够处理 agentic 任务中动辄数万 token 的多轮对话；可扩展 RL 框架则是利用节省下来的计算资源去做更多后训练；agentic 任务合成流水线为 RL 提供了高质量的多样训练信号。三者缺一不可——没有 DSA，RL 训练的 rollout 会因长上下文而代价高昂；没有合成数据，RL 只能在有限的真实任务上过拟合。
>
> **对 horizon-rl 工程师的启示**：你们目前面临"423 个 prompt 极少"的问题，DeepSeek 这套合成流水线生成了 85,000+ 个复杂 prompt，这正是小规模训练与工业级训练之间的核心鸿沟。后文 Section 3.2 详细描述合成配方，值得重点参考。

---

## 1. 引言

推理模型（DeepSeek-R1、OpenAI o1）的发布标志着大语言模型演化的关键转折点，催生了可验证领域性能的大幅跃升。然而，过去数月间，开源社区与闭源专有模型之间出现了明显的性能分化——Anthropic Claude、DeepMind Gemini、OpenAI GPT 等闭源系统以更陡峭的速率持续提升。

通过分析，DeepSeek 团队识别出制约开源模型的三个核心缺陷：

1. **架构层面**：主流 vanilla attention 对长序列的计算效率极低，制约了可扩展的部署与有效的后训练；
2. **资源分配层面**：后训练阶段计算投入不足，限制了模型在难题上的性能；
3. **智能体能力层面**：相比专有对手，开源模型在泛化能力和指令遵从鲁棒性方面明显落后。

为此，DeepSeek-V3.2 给出三管齐下的解决方案：引入高效稀疏注意力 DSA；构建稳定可扩展的 RL 协议（后训练计算预算超过预训练的 10%）；以及提出新型流水线——先用 DeepSeek-V3 冷启动，再大规模合成智能体任务（1,800+ 个不同环境，85,000 个复杂 prompt）。

**性能概览**：DeepSeek-V3.2 在多个推理 benchmark 上与 Kimi-K2-Thinking 和 GPT-5 旗鼓相当，在智能体任务（EvalSys、Li et al.、Luo et al. 基准）上显著领先开源同类，成为极具成本效益的替代方案。DeepSeek-V3.2-Speciale 通过放宽长度约束，在 IOI 2025、ICPC World Final 2025、IMO 2025 和 CMO 2025 中均斩获**金牌**。

---

## 2. DeepSeek-V3.2 架构

### 2.1 DeepSeek Sparse Attention（DSA）

DeepSeek-V3.2 使用与 DeepSeek-V3.2-Exp 完全相同的架构。相比 DeepSeek-V3.1-Terminus（V3.1 最终版），唯一的架构改动是通过持续训练引入了 DSA。

#### DSA 原型

DSA 主要由两个组件构成：**闪电索引器（Lightning Indexer）** 和 **细粒度 token 选择机制（Fine-Grained Token Selection）**。

**闪电索引器**计算查询 token $\mathbf{h}_t \in \mathbb{R}^d$ 与前驱 token $\mathbf{h}_s \in \mathbb{R}^d$ 之间的索引分数 $I_{t,s}$，决定哪些 token 被该查询 token 选中：

$$I_{t,s} = \sum_{j=1}^{H^I} w_{t,j}^I \cdot \text{ReLU}\!\left(\mathbf{q}_{t,j}^I \cdot \mathbf{k}_s^I\right) \tag{1}$$

其中 $H^I$ 为索引器头数；$\mathbf{q}_{t,j}^I \in \mathbb{R}^{d^I}$ 和 $w_{t,j}^I \in \mathbb{R}$ 由查询 token $\mathbf{h}_t$ 导出；$\mathbf{k}_s^I \in \mathbb{R}^{d^I}$ 由前驱 token $\mathbf{h}_s$ 导出。选用 ReLU 而非 Softmax 是出于吞吐量考虑，且索引器头数少、可用 FP8 实现，计算效率极高。

> 📐 **公式解释：闪电索引器得分 $I_{t,s}$**
>
> **直觉**：$I_{t,s}$ 本质上是一个"相关性分数"——对于当前要生成的 token $t$，它与历史 token $s$ 的相关性有多高？分数越高，越值得在正式注意力计算中保留。
>
> **与标准注意力的区别**：标准 Softmax attention 中，$\text{score}(t,s) = \frac{\mathbf{q}_t \cdot \mathbf{k}_s}{\sqrt{d}}$，对序列中**所有** $s$ 都要算，复杂度 $O(L^2)$。DSA 的 lightning indexer 使用更轻量的线性结构（无 $\sqrt{d}$ 缩放，用 ReLU 而非 Softmax），先粗略估算每个历史 token 的"值得被关注程度"，然后只把 top-k 个 token 送入正式注意力。这是一个**两阶段近似**：粗筛（线性）→ 精算（full attention 但只作用于 k 个 token）。
>
> **为什么用 ReLU 而不是 Softmax**：ReLU 可以输出 0，天然稀疏。Softmax 永远给出正值概率分布，即使很不相关的 token 也会得到非零权重，无法做硬截断。ReLU 的稀疏性让 FP8 低精度实现更稳定。

给定每个查询 token $\mathbf{h}_t$ 的索引分数集合 $\{I_{t,s}\}$，**细粒度 token 选择机制**只检索对应 top-k 索引分数的 key-value 条目 $\{\mathbf{c}_s\}$，然后在查询 token $\mathbf{h}_t$ 与稀疏选中的 key-value 条目之间计算注意力输出 $\mathbf{u}_t$：

$$\mathbf{u}_t = \text{Attn}\!\left(\mathbf{h}_t,\ \{\mathbf{c}_s \mid I_{t,s} \in \text{Top-k}(I_{t,\cdot})\}\right) \tag{2}$$

> 📐 **公式解释：细粒度 token 选择**
>
> $\text{Top-k}(I_{t,\cdot})$ 表示在序列长度 $L$ 个历史 token 里，只保留索引分数最高的 $k$ 个。论文中 $k = 2048$，而序列长度可达 128K，即**只看约 1.6% 的历史 token**就完成注意力计算。
>
> **计算复杂度分析**：
> - 标准 MHA：主注意力 $O(L^2)$，无法回避
> - DSA：闪电索引器 $O(L^2)$（但运算极轻，FP8，头数少），主注意力 $O(Lk)$（k << L）
> - 净效果：在 128K token 时，DeepSeek-V3.2 的 decode 成本约为 V3.1-Terminus 的 1/8（见图3）

#### 在 MLA 上实例化 DSA

出于从 DeepSeek-V3.1-Terminus 持续训练的考量，DSA 基于 MLA（Multi-head Latent Attention，DeepSeek-AI 2024）实例化。在内核层面，每个 key-value 条目需要在多个查询之间共享以提升计算效率（Yuan et al. 2025）。因此，DSA 基于 MLA 的 MQA（Multi-Query Attention，Shazeer 2019）模式实现，其中每个潜在向量（MLA 的 key-value 条目）将跨查询 token 的所有查询头共享。

> 🔍 **深入理解：MLA 的 MQA 模式与 DSA 的协同**
>
> **背景**：MLA（Multi-head Latent Attention）是 DeepSeek 系列的核心创新，通过低秩压缩显著减少 KV cache 内存。MLA 有两种运行模式：
> - **MHA 模式**：训练和预填充时使用，每个头有独立的 K/V，注意力计算更精确
> - **MQA 模式**：解码时使用，所有头共享同一个 K/V，大幅节省 KV cache
>
> **DSA 为何选 MQA 模式**：DSA 的 fine-grained token selection 需要一个 key-value 条目被多个查询头共享（因为同一个历史 token 被 top-k 选中后，要对所有查询头都可用）。MQA 天然满足这个"共享"需求，而 MHA 则不行（每个头有自己的 KV）。
>
> **对 horizon-rl 项目的参考价值**：你们在 verl 上跑 Qwen3-4B，Qwen3 使用 GQA（Grouped Query Attention），不是 MLA。DSA 的精髓（两阶段稀疏选择）理论上可以移植到 GQA 架构，但需要重新设计索引器与共享机制。短期内不建议实施，但这是长期提升 Qwen 系列长上下文效率的有价值方向。

#### 2.1.1 持续预训练

DeepSeek-V3.2 从 DeepSeek-V3.1-Terminus 的基础检查点出发（上下文长度已扩展至 128K），进行持续预训练，共分两个阶段：

**密集预热阶段（Dense Warm-up Stage）**：先使用短暂的预热阶段初始化闪电索引器。此阶段保持密集注意力，冻结除索引器外的所有模型参数。为使索引器输出与主注意力分布对齐，对第 $t$ 个查询 token 的注意力分数跨所有头求和后做 L1 归一化，得到目标分布 $p_{t,:} \in \mathbb{R}^l$，然后将 KL 散度作为索引器训练目标：

$$\mathcal{L}^I = \sum_t \mathbb{D}_{\mathrm{KL}}\!\left(p_{t,:} \,\|\, \text{Softmax}(I_{t,\cdot})\right) \tag{3}$$

学习率 $10^{-3}$，训练 1000 步，每步 16 条序列（128K tokens），共 2.1B tokens。

> 📐 **公式解释：索引器对齐损失 $\mathcal{L}^I$**
>
> **目标**：让索引器学会"预测"完整密集注意力会关注哪些 token。$p_{t,:}$ 是将 $L$ 个 token 的注意力分数加权平均后归一化得到的分布（"真正值得关注的 token 分布"）；$\text{Softmax}(I_{t,\cdot})$ 是索引器预测的分布。
>
> **KL 散度的方向**：$D_{\mathrm{KL}}(p \| q)$ 表示"以 $p$ 为基准，$q$ 与它的差异"。这里用 $p$（真实注意力）作为基准，鼓励索引器的预测 $q$ 向真实分布靠拢，特别惩罚索引器"漏掉"高注意力 token 的情况。
>
> **预热阶段只训练 2.1B tokens 的原因**：索引器是轻量小网络，只需快速学会"哪些位置重要"的粗略判断，不需要深度学习。精细对齐在下一阶段完成。

**稀疏训练阶段（Sparse Training Stage）**：索引器预热完成后，引入细粒度 token 选择机制，优化所有模型参数以使模型适应 DSA 的稀疏模式。此阶段仍保持索引器输出与主注意力分布的对齐，但只考虑选中的 token 集合 $\mathcal{S}_t = \{s \mid I_{t,s} \in \text{Top-k}(I_{t,\cdot})\}$：

$$\mathcal{L}^I = \sum_t \mathbb{D}_{\mathrm{KL}}\!\left(p_{t,\mathcal{S}_t} \,\|\, \text{Softmax}(I_{t,\mathcal{S}_t})\right) \tag{4}$$

值得注意的是，索引器输入从计算图中分离，单独优化。主模型的训练信号仅来自语言建模损失 $\mathcal{L}^I$。此阶段学习率 $7.3 \times 10^{-6}$，每个查询 token 选择 2048 个 key-value token，训练 15000 步，每步 480 条 128K token 序列，共 943.7B tokens。

> 🔍 **深入理解：两阶段训练设计的精妙之处**
>
> **为什么要分阶段**：直接用稀疏注意力训练会遇到鸡生蛋问题——索引器还没学会"选哪些 token"，稀疏注意力就已经在做有损计算，导致主模型退化。两阶段设计：第一阶段让索引器先"见习"（用密集注意力做导师），第二阶段再切换到稀疏模式一起优化。
>
> **梯度分离的工程意义**：`索引器输入从计算图中分离` 意味着索引器和主模型有不同的梯度来源——主模型只看语言建模损失，索引器只看对齐损失。如果两者共享梯度，主模型可能会"反向影响"索引器，使其选择对语言建模有利但不忠实于密集注意力的 token 集合，破坏稀疏近似的准确性。
>
> **2048 这个数字的含义**：128K 序列中选 2048 个 token，即 top-1.6%。这个比例是效率与精度的经验最优点——太少则信息丢失严重，太多则失去稀疏化的意义。实际 decode 图（图3）显示，在 128K 位置时 DSA 的 decode 成本约为 V3.1-Terminus 的 1/8。

### 2.2 等价性评估

**标准 Benchmark**：2025 年 9 月在 DeepSeek-V3.2-Exp 上评估，与 V3.1-Terminus 对比，短上下文和长上下文任务均无显著性能退化，验证了 DSA 在保持模型质量的前提下大幅提升计算效率。

**人类偏好**：使用 ChatbotArena 作为间接评估框架。V3.1-Terminus 和 V3.2-Exp 使用相同的后训练策略，2025 年 11 月 10 日的 Elo 分数高度接近，说明新基础模型在引入稀疏注意力后未损失人类偏好质量。

**长上下文评估**：AA-LCR 基准中，V3.2-Exp 比 V3.1-Terminus 在推理模式下高出 4 分；Fiction.liveBench 上全面超越 V3.1-Terminus。

### 2.3 推理成本

DSA 将主模型核心注意力的复杂度从 $O(L^2)$ 降至 $O(Lk)$，其中 $k \ll L$ 为选中 token 数。闪电索引器虽然复杂度仍为 $O(L^2)$，但比 V3.1-Terminus 中的 MLA 计算量少得多。综合优化实现后，**DSA 在长上下文场景中实现了显著的端到端加速**。

> 🔍 **深入理解：成本曲线背后的经济学**
>
> 图3 的两条曲线揭示了一个重要信号：在 128K token 位置，V3.1-Terminus 的 prefill 成本约 $0.65/百万token，而 V3.2 约 $0.22，节约 ~66%。Decode 成本节约更显著（约节约 85%）。
>
> **对你们的 verl 训练意义**：RL rollout 中的 decode 是瓶颈。如果未来要训练或部署支持长上下文 agentic 任务的模型，DSA 这类稀疏注意力的工程价值极高。Qwen3 系列目前没有类似机制，这是 DeepSeek 架构的护城河。
>
> 短序列（< 32K）时两个模型成本接近，这也解释了为什么你们当前 Shopify Horizon 任务（通常 < 8K token）用 Qwen3-4B 不会感受到太大压力——稀疏注意力的红利在短序列上不显著。

---

## 3. 后训练（Post-Training）

完成持续预训练后，执行后训练生成最终的 DeepSeek-V3.2。后训练同样在稀疏训练阶段的持续预训练方式下使用稀疏注意力，与 DeepSeek-V3.2-Exp 的后训练流水线相同，包括专家蒸馏（Specialist Distillation）和混合 RL 训练（Mixed RL Training）。

**专家蒸馏**：对每个任务单独开发专注于该领域的专家模型，所有专家模型均从同一个预训练 V3.2 基础检查点微调而来。框架涵盖六个专业领域：数学、编程、通用逻辑推理、通用智能体任务、智能体编码和智能体搜索，所有领域均支持 thinking 和 non-thinking 两种模式，每个专家均使用大规模 RL 计算训练。此外使用不同模型为 long-CoT 推理（thinking 模式）和直接响应生成（non-thinking 模式）分别生成训练数据。专家模型准备完毕后，用于为最终检查点生成领域特定数据。实验表明，用蒸馏数据训练的模型性能仅略低于领域专家，而这个差距在后续 RL 训练中有效消除。

**混合 RL 训练**：采用 **GRPO（Group Relative Policy Optimization）** 作为 RL 训练算法，与 DeepSeek-V3.2-Exp 一致。将推理、智能体和人类对齐训练合并为一个 RL 阶段，有效平衡了多领域性能，避免了多阶段训练范式常见的灾难性遗忘问题。推理和智能体任务使用基于规则的 outcome reward + 长度惩罚 + 语言一致性 reward；通用任务使用生成式 reward 模型，每个 prompt 有专属评估 rubric。

**DeepSeek-V3.2 与 DeepSeek-V3.2-Speciale**：DeepSeek-V3.2 整合了从专家蒸馏的推理、智能体和人类对齐数据，经过数千步持续 RL 训练到达最终检查点。DeepSeek-V3.2-Speciale 是专门探索扩展 thinking 潜力的实验性变体——它**只在推理数据上训练，RL 期间使用更宽松的长度惩罚**，并融入 DeepSeekMath-V2（Shao et al. 2025）的数学证明数据集和 reward 方法。

### 3.1 可扩展 GRPO

#### GRPO 目标函数

GRPO 通过最大化以下目标优化策略模型 $\pi_\theta$，对旧策略 $\pi_{\text{old}}$ 给定每个问题 $q$ 采样的一组响应 $\{o_1, \ldots, o_G\}$：

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q \sim P(Q), \{o_i\}_{i=1}^G \sim \pi_{\text{old}}(\cdot|q)} \!\left[\frac{1}{G}\sum_{i=1}^G \frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \min\!\left(r_{i,t}(\theta)\hat{A}_{i,t},\ \text{clip}(r_{i,t}(\theta), 1\!-\!\varepsilon, 1\!+\!\varepsilon)\hat{A}_{i,t}\right) - \beta\mathbb{D}_{\mathrm{KL}}(\pi_\theta(o_{i,t}) \| \pi_{\text{ref}}(o_{i,t}))\right] \tag{5}$$

其中重要性采样比：

$$r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} | q, o_{i,<t})}{\pi_{\text{old}}(o_{i,t} | q, o_{i,<t})} \tag{6}$$

$\varepsilon$ 和 $\beta$ 分别控制截断范围和 KL 惩罚强度。$\hat{A}_{i,t}$ 是对输出 $o_{i,t}$ 的优势估计，通过对组内 outcome reward 归一化计算：$\hat{A}_{i,t} = R_i - \text{mean}(\mathbf{R})$，其中 $\mathbf{R} = \{R_1, \ldots, R_G\}$。

> 📐 **公式解释：GRPO 与 PPO 的关键差异**
>
> GRPO 的 advantage 估计方式是本文的核心设计之一，与 PPO 有根本差别：
>
> - **PPO**：$\hat{A}_t = \sum_k (\gamma\lambda)^k \delta_{t+k}$（GAE，需要 critic 网络 $V_\phi$）
> - **GRPO**：$\hat{A}_{i,t} = R_i - \text{mean}(\mathbf{R})$（组内 reward 归一化，**不需要 critic**）
>
> GRPO 的直觉：对同一个问题 $q$，采样 $G$ 个响应，计算各自的 reward，然后减去组均值。高于均值的响应得到正 advantage（强化），低于均值的得到负 advantage（抑制）。**这完全绕开了 critic 训练的不稳定性**。
>
> **对 horizon-rl（你们使用 GiGPO）的参考**：GiGPO（Group-in-Group Policy Optimization）正是对 GRPO 的进一步改进，通过分层分组（instance-level + step-level）得到更细粒度的 advantage 估计。DeepSeek-V3.2 规模化 GRPO 的经验——特别是下文的三个稳定化技巧——对你们的 verl 实现有直接参考价值。

#### 无偏 KL 估计

给定 $o_{i,t}$ 从旧策略 $\pi_{\text{old}}(\cdot|q, o_{i,<t})$ 采样，使用 K3 估计器（Schulman 2020）进行校正，基于当前策略 $\pi_\theta$ 和旧策略 $\pi_{\text{old}}$ 之间的重要性采样比得到无偏 KL 估计：

$$\mathbb{D}_{\mathrm{KL}}(\pi_\theta(o_{i,t}) \| \pi_{\text{ref}}(o_{i,t})) = \frac{\pi_\theta(o_{i,t}|q, o_{i,<t})}{\pi_{\text{old}}(o_{i,t}|q, o_{i,<t})} \left(\frac{\pi_{\text{ref}}(o_{i,t}|q, o_{i,<t})}{\pi_\theta(o_{i,t}|q, o_{i,<t})} - \log\frac{\pi_{\text{ref}}(o_{i,t}|q, o_{i,<t})}{\pi_\theta(o_{i,t}|q, o_{i,<t})} - 1\right) \tag{7}$$

> 📐 **公式解释：K3 无偏 KL 估计器**
>
> **为什么需要修正**：当 $\pi_\theta \ll \pi_{\text{ref}}$（当前策略概率远低于参考策略）时，原始 K3 估计器会给这些 token 分配过大权重以最大化其似然，导致梯度噪声大、训练不稳定。
>
> **修正方案的巧妙之处**：将 $\frac{\pi_\theta}{\pi_{\text{old}}}$（当前vs旧策略）作为重要性权重乘进去，使得 KL 梯度变为无偏。这样当 off-policy 程度较高时（旧数据被多次 reuse），梯度不会异常放大。
>
> **实践中的发现**：论文指出不同领域对 KL 正则化强度需求不同——数学领域施加弱 KL 甚至完全去掉 KL 反而能提升性能，与 ORZ 论文的结论一致。这对你们的 binary compile reward 场景有启示：**编译成功/失败是非常稀疏但清晰的信号，过强的 KL 约束会压制策略探索**。

#### Off-Policy 序列掩码

为提升 RL 系统效率，通常生成大批次 rollout 数据后分多个 mini-batch 做多步梯度更新，这会引入 off-policy 行为。此外推理框架与训练框架之间的实现差异会加剧 off-policy 程度。为稳定训练、提升对 off-policy 更新的容忍度，对引入显著策略散度的负样本序列进行掩码——以 $\pi_{\text{old}}$ 与 $\pi_\theta$ 之间的 KL 散度衡量，在 GRPO 损失中引入二值掩码 $M$：

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\!\left[\frac{1}{G}\sum_{i=1}^G \frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \min(r_{i,t}(\theta)\hat{A}_{i,t},\ \text{clip}(r_{i,t}(\theta), 1\!-\!\varepsilon, 1\!+\!\varepsilon)\hat{A}_{i,t})\ M_{i,t} - \beta\mathbb{D}_{\mathrm{KL}}\right] \tag{8}$$

其中掩码定义为：

$$M_{i,t} = \begin{cases} 0 & \hat{A}_{i,t} < 0,\ \frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \log\frac{\pi_{\text{old}}(o_{i,t}|q, o_{i,<t})}{\pi_\theta(o_{i,t}|q,o_{i,<t})} > \delta \\ 1 & \text{otherwise} \end{cases} \tag{9}$$

$\delta$ 控制策略散度阈值。模型从自身错误中学习收益最大，而高度 off-policy 的负样本会误导甚至破坏优化过程。经验表明，此操作在某些否则会出现不稳定的训练场景中显著提升稳定性。

> 🔍 **深入理解：Off-Policy 序列掩码的工程意义**
>
> **核心问题**：假设在 step 1 用 $\pi_{\text{old}}$ 采样了一批数据，做了 4 个 mini-batch 更新后，$\pi_\theta$ 已经偏离 $\pi_{\text{old}}$ 很远。第 4 个 mini-batch 里，某个负样本（answer 错了）的序列在新策略 $\pi_\theta$ 下概率极低——这意味着新策略已经学会"不走这条路"了，但 GRPO 的梯度还在强迫它往负方向更新，产生无效甚至有害的更新。
>
> **掩码条件解读**：`$\hat{A}_{i,t} < 0$（负样本）AND KL > $\delta$（高度 off-policy）`才掩掉。正样本不管 off-policy 程度都不掩，因为好样本总是值得学习。
>
> **对 verl 实现的借鉴**：verl 的 rollout-update 循环中，如果你们用多个 update epoch（如 epoch=4），第 3-4 epoch 的负样本可能已经高度 off-policy。实现类似的序列级掩码可以稳定训练，实现成本低（只需在计算 loss 前加一个 binary mask）。

#### Keep Routing

MoE（Mixture-of-Experts）模型在推理和训练框架之间存在路由不一致问题：相同输入在推理框架（优化用于吞吐量）和训练框架中可能激活不同专家，导致活跃参数子空间的突变，破坏优化稳定性并加剧 off-policy 问题。解决方案是**保留采样阶段推理框架使用的专家路由路径，在训练中强制使用相同路由路径**，确保优化相同的专家参数。这一操作对 MoE 模型的 RL 训练稳定性至关重要，已从 DeepSeek-V3-0324 开始在训练流水线中采用。

#### Keep Sampling Mask

Top-p 和 top-k 采样广泛用于提升 LLM 响应质量，在 RL 训练中同样有益（避免采样到极低概率 token 作为优化目标）。但截断操作在 $\pi_{\text{old}}$ 和 $\pi_\theta$ 之间引入了动作空间不匹配，违反重要性采样原则，破坏训练稳定性。解决方案是**保留从 $\pi_{\text{old}}$ 采样时的截断掩码，并在训练 $\pi_\theta$ 时应用同样的掩码**，确保两个策略共享相同的动作子空间。经验表明，结合 top-p 采样的 Keep Sampling Mask 有效维护了 RL 训练中的语言一致性。

> 🔍 **深入理解：三个稳定化技巧的整体设计哲学**
>
> 这三个技巧（Off-Policy Sequence Masking + Keep Routing + Keep Sampling Mask）共同解决了同一个根本问题：**推理框架与训练框架之间的不一致性（training-inference inconsistency）**。
>
> | 问题来源 | 技巧 | 机制 |
> |---------|------|------|
> | 多轮 mini-batch 更新导致 off-policy | 序列掩码 | 掩掉高散度负样本 |
> | MoE 路由在推理/训练间不一致 | Keep Routing | 固定路由路径 |
> | top-p/k 截断在推理/训练间不一致 | Keep Sampling Mask | 固定截断掩码 |
>
> **对 verl 用户的实用建议**：verl 的 FSDP 训练和 vLLM rollout 天然存在这种不一致（不同实现、不同精度、不同 batch 逻辑）。Keep Routing 在 Qwen3-4B 这种密集模型上不适用，但 Off-Policy Sequence Masking 和 Keep Sampling Mask 都可以低成本迁移到 verl。你们的 423 prompts 数据集，如果做多个 update epoch，这些稳定化技巧会很有价值。

### 3.2 工具使用中的思维（Thinking in Tool-Use）

#### 3.2.1 思维上下文管理

DeepSeek-R1 已证明引入思维过程能显著提升复杂问题的求解能力。将此能力整合进工具调用场景面临一个核心问题：直接复用 R1 的策略（第二轮对话到来时丢弃推理内容）导致严重的 token 低效——模型被迫对每次后续工具调用重复推理整个问题。

DeepSeek-V3.2 的解决方案是专门为工具调用场景设计的上下文管理策略（见图4）：

- 仅当**新用户消息**加入对话时才丢弃历史推理内容；如果只是工具输出被追加，推理内容在整个交互过程中**保留**；
- 移除推理追踪时，**工具调用及其结果的历史记录保留**在上下文中。

> 🔍 **深入理解：思维保留机制的工程价值**
>
> **具体场景**：搜索智能体在回答复杂问题时可能需要连续调用 10+ 次搜索工具。每次工具返回结果后，如果丢弃之前的推理，模型就要从头重新分析"我在找什么""目前发现了什么""下一步该搜什么"。这不仅浪费 token，更重要的是**破坏了跨步推理的连贯性**。
>
> **保留策略的代价与收益**：保留推理内容意味着 context window 增长更快（每个 `<think>` 块都留着）。但通过只在"用户切换话题（新用户消息）"时清理，最小化了重复推理的次数，在 token 消耗与推理连贯性之间取得平衡。
>
> **注意事项**：Roo Code 或 Terminus 等框架通过 user messages 模拟工具交互，无法充分受益于这种上下文保留策略，建议这类架构使用 non-thinking 模式。

#### 3.2.2 冷启动（Cold-Start）

给定推理数据（非智能体）和非推理智能体数据，整合两种能力的直接方案是通过精心设计的 prompting。关键假设：模型具备足够的指令遵从能力，能准确执行显式指令，从而将工具执行无缝整合进推理过程。

冷启动阶段对不同任务类型使用不同的系统 prompt：
- **推理数据**：系统 prompt 明确要求模型先推理再给最终答案，使用 `<think></think>` 标记推理路径
- **非推理智能体数据**：系统 prompt 提供工具调用指导
- **多工具调用推理数据**：系统 prompt 指导模型在推理过程中整合多次工具调用

尽管工具使用场景中的推理模式有时缺乏鲁棒性，模型偶尔能够生成所需轨迹，从而为后续 RL 阶段提供基础。

#### 3.2.3 大规模智能体任务合成

多样化的 RL 任务集对提升模型鲁棒性至关重要。DeepSeek-V3.2 使用了四类智能体任务（见表1）：

| 任务类型 | 任务数量 | 环境类型 | Prompt 来源 |
|---------|---------|---------|------------|
| Code Agent | 24,667 | 真实 | 提取自真实数据 |
| Search Agent | 50,275 | 真实 | 合成生成 |
| General Agent | 4,417 | **合成** | **合成生成** |
| Code Interpreter | 5,908 | 真实 | 提取自真实数据 |

**Search Agent 流水线**：

使用基于 DeepSeek-V3.2 的多智能体流水线生成多样、高质量的训练数据：
1. 从大规模网络语料库中采样跨多个领域的信息性长尾实体
2. 问题构建智能体使用可配置深度和广度参数的搜索工具探索每个实体，将发现的信息整合成问答对
3. 多个答案生成智能体（不同检查点、不同系统 prompt 等异构配置）为每个 QA 对生成多样候选响应
4. 验证智能体通过多轮搜索验证所有答案，只保留真实值正确且所有候选答案均可证明错误的样本
5. 数据跨多种语言、领域、难度级别；用生成式 reward 模型对多维度质量评估响应，结合事实可靠性与实用帮助性

**Code Agent 流水线**：

通过挖掘 GitHub 上的数百万 Issue-Pull Request（PR）对构建大规模可执行环境：
1. 用启发式规则和 LLM 判断过滤，要求每条记录包含：合理的问题描述、相关的黄金补丁、用于验证的测试补丁
2. 自动化环境搭建智能体（由 DeepSeek-V3.2 驱动）构建可执行环境，处理包安装、依赖解析和测试执行
3. 测试结果以标准 JUnit 格式输出，确保跨编程语言和测试框架的解析一致性
4. 环境构建成功标准：应用黄金补丁后 F2P（false-to-positive）测试用例非零，P2F（pass-to-fail）测试用例为零
5. 成功构建数万个跨 Python、Java、JavaScript、TypeScript、C、C++、Go、PHP 等语言的可复现问题解决环境

**Code Interpreter Agent**：使用 Jupyter Notebook 作为代码解释器处理复杂推理任务，策划跨数学、逻辑和数据科学的多样化问题集，每个问题需要模型利用代码执行能力求解。

**General Agent 合成流水线**（关键配方）：

使用自动化环境合成智能体合成 1,827 个任务导向环境，任务"难以解决但容易验证"。合成工作流主要包括环境与工具集构建、任务合成和解决方案生成，具体流程如下：

1. **数据获取**：给定任务类别（如规划旅行行程），配备 bash 和搜索工具的智能体从互联网获取或生成相关数据，存入沙箱数据库；
2. **工具集合成**：智能体合成一组特定于任务的工具，每个工具实现为函数；
3. **任务-解决方案-验证函数三元组迭代生成**：
   - 智能体基于当前数据库提出一个简单任务，附带 Python 实现的解决方案函数和验证函数
   - 解决方案函数仅限调用工具函数或执行逻辑计算，**不能调用其他函数或直接访问数据库**（确保只能通过工具接口求解）
   - 解决方案函数的结果必须通过验证函数验证；若未通过，智能体修改解决方案或验证函数直到通过
   - 智能体迭代提升任务难度并更新解决方案和验证函数
   - 若当前工具集不足以解决任务，智能体扩充工具集

按此工作流获得数千个 `<environment, tools, task, verifier>` 四元组。在此数据集上用 DeepSeek-V3.2 做 RL，只保留 pass@100 > 0 的实例，最终得到 1,827 个环境及对应任务（共 4,417 个）。

> 🔍 **深入理解：General Agent 合成流水线对 horizon-rl 的直接启示**
>
> 这是本论文最有工程价值的部分，与你们的 Shopify Horizon 问题高度相关。让我做一个类比：
>
> | DeepSeek General Agent | Shopify Horizon RL |
> |------------------------|-------------------|
> | 任务类别：旅行规划、信息检索 | 任务类别：Shopify 操作（创建商品、修改价格等）|
> | 工具：bash、搜索、自定义函数 | 工具：Shopify Admin GraphQL API |
> | 验证：Python verification function | 验证：binary compile reward（更强！）|
> | 环境：沙箱数据库 | 环境：Shopify Dev Store |
> | 数据规模：4,417 个任务 | 数据规模：423 个 prompt（15倍差距）|
>
> **可立即借鉴的配方**：
> 1. **三元组生成模式**：让 LLM（如 GPT-4o 或 DeepSeek-V3.2）自动生成 `<Shopify操作场景, 解决方案思路, 验证函数>` 三元组，验证函数检查 API 调用是否正确（比 compile reward 更细粒度）
> 2. **难度迭代**：从简单任务（创建一个商品）开始，逐步增加约束（创建商品 + 设置特定价格 + 添加至特定系列）
> 3. **pass@100 过滤**：生成大量候选任务，用当前最好的模型做 RL sampling，只保留"有一定成功率但非全成功"的任务（即 0 < pass@100 < 1）——这正是 RL 最有学习价值的难度甜区
> 4. **工具集扩充机制**：当合成的任务需要目前 agent 不具备的 Shopify API 操作时，将其加入工具集，而不是放弃这个任务
>
> **最紧迫的行动项**：用 LLM 自动将你们的 423 个 prompt 扩充至 2,000-5,000 个，遵循"难以解决但容易验证"原则。Shopify 操作天然满足"容易验证"（API 调用要么成功要么失败），重点是生成"足够多样且适当难度"的场景。

---

## 4. 评估

### 4.1 主要结果

在推理能力方面，DeepSeek-V3.2 在多个 benchmark 上与 GPT-5-High 持平（见表2），略低于 Gemini-3.0-Pro，与 K2-Thinking 相当但使用大幅更少的输出 token（见表3）。

**关键数据对比（表2，Thinking 模式）**：

| Benchmark | GPT-5 High | Gemini-3.0 Pro | DeepSeek-V3.2 Thinking |
|-----------|-----------|----------------|------------------------|
| MMLU-Pro | 87.5 | **90.1** | 85.0 |
| GPQA Diamond | 85.4 | **91.9** | 82.4 |
| HLE (text-only) | 26.3 | **37.7** | 25.1 |
| LiveCodeBench | 84.5 | **90.7** | 83.3 |
| Codeforces | 2537 | **2708** | 2386 |
| AIME 2025 | 94.6 | **95.0** | 93.1 |
| SWE-Verified | 74.9 | **76.2** | 73.1 |
| Terminal Bench 2.0 | 35.2 | **54.2** | 46.4 |
| BrowseComp | 54.9 | - | **51.4/67.6*** |
| Tool Decathlon | **50.9** | 43.1 | 38.0 |

*（67.6 为使用 context management 策略后的分数）

在智能体能力方面，DeepSeek-V3.2 显著领先开源同类模型，大幅缩小了与闭源前沿模型的差距，且成本大幅更低。

**token 效率对比（表3）**：

| Benchmark | GPT-5 High (output k) | Gemini-3.0 Pro (output k) | DeepSeek-V3.2 Thinking (output k) | V3.2 Speciale (output k) |
|-----------|----------------------|--------------------------|-----------------------------------|--------------------------|
| AIME 2025 | 94.6 (13k) | 95.0 (15k) | 93.1 (16k) | **96.0 (23k)** |
| HMMT Feb | 88.3 (16k) | 97.5 (16k) | 92.5 (19k) | **99.2 (27k)** |
| HLE | 26.3 (15k) | 37.7 (15k) | 25.1 (21k) | **30.6 (35k)** |
| Codeforces | 2537 (29k) | **2708 (22k)** | 2386 (42k) | 2701 (77k) |

> 🔍 **深入理解：token 效率是当前开源模型的核心短板**
>
> 对比表3 中 DeepSeek-V3.2-Thinking 和 DeepSeek-V3.2-Speciale：在 AIME 2025，V3.2-Speciale 比 V3.2-Thinking 多用约 44% 的 token（23k vs 16k），换来 3% 的精度提升（96.0 vs 93.1）。在 Codeforces，Speciale 用了 77k token 得到 2701 分，而 Gemini-3.0-Pro 只用 22k token 就得到 2708 分。
>
> 这揭示了一个重要规律：**当前开源模型提升性能的主要手段是"思考更长"，而非"思考更聪明"**。Gemini-3.0-Pro 以 3 倍更高的 token 效率取得相当甚至更好的性能，说明其推理链的信息密度更高。
>
> **对你们的 Qwen3-4B 训练**：小模型（4B）更容易陷入"冗长低效推理"的陷阱，尤其在 GiGPO + binary reward 场景下，如果不加长度惩罚，模型可能学会"多写废话来探索"。DeepSeek-V3.2 中使用的长度惩罚 reward 正是针对这个问题的，建议你们也在 reward 中加入适度的长度惩罚。

### 4.2 DeepSeek-V3.2-Speciale 结果

DeepSeek-V3.2-Speciale 在多个高难度 benchmark 上超越当前最先进的 Gemini-3.0-Pro。最引人瞩目的是，如表4 所示，**这个通用目的模型在没有针对性训练的情况下，在 IOI 2025 和 ICPC World Finals（ICPC WF）中实现了金牌级别的性能**。进一步通过 DeepSeekMath-V2 的技术增强数学证明能力后，在 IMO 2025 和 CMO 2025 中也达到金牌标准。

**竞赛成绩（表4）**：

| 竞赛 | P1 | P2 | P3 | P4 | P5 | P6 | 总分 | 奖项 |
|-----|----|----|----|----|----|----|------|------|
| IMO 2025 | 7 | 7 | 7 | 7 | 7 | 0 | 35/42 | **金牌** |
| CMO 2025 | 18 | 18 | 9 | 21 | 18 | 18 | 102/126 | **金牌** |
| IOI 2025 | 100 | 82 | 72 | 100 | 55 | 83 | 492/600 | **金牌** |
| ICPC WF 2025 | - | - | - | - | - | - | 10/12 | **金牌** |

（ICPC WF 2025 中 DeepSeek-V3.2-Speciale 排名第 2）

> 🔍 **深入理解：IMO/IOI 金牌意味着什么**
>
> **历史背景**：IMO（国际数学奥林匹克）和 IOI（国际信息学奥林匹克）是全球最顶级的中学生数学/算法竞赛，每年仅约 6-8% 的参赛者获金牌。历史上，机器在这些竞赛中取得金牌级别成绩是里程碑式的突破。
>
> **技术突破的含义**：IMO P6（最难题）得 0 分，说明 Speciale 并非完美——但在其他五道题上满分，总分达到金牌线。这表明模型具备了**数小时深度推理**和**跨步长逻辑链**的能力，而非简单的题型记忆。
>
> **与 RL 的关系**：Speciale 相比 V3.2-Thinking 的唯一区别是"放宽长度约束"——允许更长的推理链（最多数万 token）。这直接证明了 **RL 的 scaling law 在推理长度上是有效的**：给模型更多"思考时间"（更长的 CoT），它就能解决更难的问题。这与 OpenAI o3 的"test-time compute scaling"哲学完全一致。
>
> **对小模型（Qwen3-4B）的启示**：4B 参数的推理链长度上限更低，但同样的 scaling 规律成立——在容量范围内允许更长的推理链，配合合理的 RL 训练，可以在中等难度任务上获得超出参数量预期的性能。你们的 Shopify 任务相对 IMO 简单得多，4B 模型完全有能力通过 RL 习得正确的工具调用推理链。

### 4.3 合成智能体任务的消融实验

**合成任务是否足够有挑战性？**：从通用合成智能体任务中随机采样 50 个实例，在用于合成的模型和前沿闭源 LLM 上评估。如表5 所示，DeepSeek-V3.2-Exp 仅达到 12% 的准确率，而前沿闭源模型最高仅 62%。这证明合成数据包含对 DeepSeek-V3.2-Exp 和前沿闭源模型都具有挑战性的智能体任务。

**合成任务能否泛化到不同任务或真实环境？**：对 DeepSeek-V3.2 的 SFT 检查点（DeepSeek-V3.2-SFT）仅在合成智能体任务（non-thinking 模式）上做 RL，然后与 DeepSeek-V3.2-SFT 和 DeepSeek-V3.2-Exp 对比（后者仅在搜索和代码环境上做 RL）。如图5 所示，**在合成数据上的大规模 RL 在 Tau2Bench、MCP-Mark 和 MCP-Universe benchmark 上显著超过 DeepSeek-V3.2-SFT**，而仅在代码和搜索场景做 RL 对这些 benchmark 没有改进，进一步证明了合成数据的泛化价值。

> 🔍 **深入理解：12% vs 62% 的差距是什么意思**
>
> 合成任务的 pass@1 准确率：DeepSeek-V3.2-Exp（用于生成这些任务的模型）只有 12%，GPT-5-Thinking 有 62%。这乍看矛盾——自己生成的任务自己都只有 12%？
>
> **解释**：合成流水线的关键步骤是"pass@100 过滤"——只保留 pass@100 > 0 的任务。这意味着 100 次采样中至少有 1 次成功，但可能只有 1-5 次成功，即成功率 1-5%。pass@1 只有 12% 是正常的，说明任务确实很难（不是靠背答案），这正是 RL 训练所需的"适当困难"样本。
>
> **pass@100 过滤策略的 RL 价值**：在 RL 中，如果一个任务的 pass@1 = 0%（完全不可能解出），则 reward 全为 0，梯度信号消失，无法学习。如果 pass@1 = 100%（全部解出），则全为正样本，advantage 全为 0，同样无法学习。只有 pass@1 在 10-60% 的任务才能提供有效的学习信号——这与课程学习（curriculum learning）的原则完全吻合。
>
> **对你们的应用**：你们的 423 prompts 里，建议用类似方法过滤：跑 Qwen3-4B 做 100 次采样，只保留 pass@100 在 [5%, 80%] 范围内的 prompt 用于 RL。完全失败或完全成功的 prompt 对 RL 训练帮助有限。

### 4.4 搜索智能体的上下文管理

即使有 128K 的扩展上下文窗口，智能体工作流（尤其是搜索场景）也经常遇到上下文长度限制，过早截断推理过程，制约 test-time compute 的充分发挥。为此引入上下文管理策略，当 token 使用量超过上下文窗口的 80% 时触发：

- **Summary**：总结溢出轨迹并重新初始化 rollout
- **Discard-75%**：丢弃前 75% 的工具调用历史以释放空间
- **Discard-all**：丢弃所有历史工具调用（类似 Anthropic 的新上下文工具）
- **Parallel-fewest-step（基线）**：采样 N 条独立轨迹，选择步数最少的

在 BrowseComp 上评估结果（图6）：在不同计算预算下，上下文管理带来显著性能提升。Summary 将平均步数扩展至 364，达到 60.2 的性能，但整体效率偏低。Discard-all 在效率和可扩展性上均表现出色，达到 67.6，与并行扩展相当，同时使用大幅更少的步数。

---

## 5. 结论、局限与未来工作

DeepSeek-V3.2 有效弥合了计算效率与高级推理能力之间的鸿沟：DSA 在不牺牲长上下文性能的前提下解决了关键计算复杂度问题；通过增加计算预算，在推理 benchmark 上达到 GPT-5 的可比性能；大规模智能体任务合成流水线的整合显著提升了工具使用熟练度，解锁了鲁棒、可泛化 AI 智能体的新可能。

**已知局限**：
1. 由于总训练 FLOP 较少，DeepSeek-V3.2 的世界知识广度仍落后于领先专有模型；
2. **token 效率仍是挑战**——通常需要比 Gemini-3.0-Pro 更长的生成轨迹（更多 token）才能达到相当的输出质量；
3. 在复杂任务上仍劣于前沿模型，需要进一步完善基础模型和后训练配方。

**未来工作方向**：扩大预训练计算规模以填补世界知识差距；优化推理链的信息密度以提升 token 效率；寻找最优的串行（上下文管理）与并行（多轨迹采样）test-time compute 扩展组合。

---

## 译者关键洞察（horizon-rl 视角）

> 以下是结合 DeepSeek-V3.2 的核心发现，专门针对你们在 Shopify Horizon 上训练 Qwen3-4B（GiGPO + binary compile reward，423 prompts）所做的工程洞察总结。

### 洞察 1：数据规模是首要瓶颈，合成是唯一出路

DeepSeek-V3.2 用 85,000+ 个合成 prompt 训练智能体 RL，你们只有 423 个。这不是量的差距，而是数量级的差距。RL 需要多样性来避免过拟合——如果 model 在 423 个 prompt 上的 pass@1 已经接近饱和，它就没有更多可以探索的空间。

**行动建议**：立即启动 General Agent 合成流水线的简化版本：
```
1. 定义 Shopify 操作的任务类别（商品管理、订单处理、顾客操作、Analytics等）
2. 用 DeepSeek-V3.2 API 为每个类别生成 <任务描述, 验证逻辑> 对
3. 用现有模型做 pass@100 过滤，保留 pass@100 在 [3%, 80%] 范围的 prompt
4. 目标：从 423 扩充至 2,000-5,000 个高质量 prompt
```

### 洞察 2：三个 GRPO 稳定化技巧可低成本迁移到 verl

Off-Policy Sequence Masking、Keep Routing（密集模型不适用）、Keep Sampling Mask 中，前者和后者均可在 verl 的 GRPO/GiGPO 实现中低成本加入：

- **Off-Policy Sequence Masking**：在计算 loss 前，对满足"负样本 AND KL > δ"条件的 token position 将 loss mask 置 0。实现约 10 行代码，对多 epoch 更新的稳定性改善显著。
- **Keep Sampling Mask**：在 rollout 时记录 top-p 截断掩码并随数据保存，训练时将同样的掩码应用于 $\pi_\theta$。

### 洞察 3：KL 正则化强度应视任务稀疏性而定

DeepSeek-V3.2 发现数学领域弱 KL 甚至无 KL 效果更好（与 ORZ 结论一致）。你们的 binary compile reward 是"结果高度稀疏但信号极清晰"的场景，与数学推理高度类似。

**建议**：将 KL 系数 $\beta$ 设置为较小值（如 0.01 甚至 0.001），或做消融实验比较 $\beta \in \{0, 0.001, 0.01, 0.1\}$ 的效果。过强的 KL 约束会压制 Qwen3-4B 在 Shopify API 调用上的探索行为。

### 洞察 4：pass@100 过滤是提升训练信号质量的关键

当前 423 个 prompt 中，可能有相当部分是"对当前模型完全不可解"或"对当前模型完全已解"的，这些 prompt 在 RL 中贡献接近零的有效梯度。

**建议**：定期（每 100-200 训练步）用当前策略对所有 prompt 做 32-100 次采样，重新评估各 prompt 的 pass@K，动态调整 prompt 权重，对处于学习甜区（pass@1 在 10-70%）的 prompt 给予更高采样概率。这正是 curriculum learning 在 RL 中的自然实现。

### 洞察 5：Thinking Context Management 对多步 Shopify Agent 有直接参考价值

如果你们的 Shopify agent 需要多步工具调用（如"搜索商品 → 获取详情 → 修改价格 → 验证结果"），DeepSeek-V3.2 的思维保留机制直接适用：在工具调用返回结果时保留推理历史，只在用户发送新指令时清理。这可以避免每步重新推理整个任务背景，显著提升多步任务的成功率。

---

*arXiv: 2512.02556 | DeepSeek-AI | 2025-12-02 | 译者：horizon-rl 工程师 | 翻译日期：2026-05-09*
