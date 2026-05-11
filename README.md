# 2025 推理 / RL 模型论文中文精读

29 篇 2025 年顶会 / 工业界 RL / 推理模型论文的**完整中文翻译 + 公式逐条解释 + 关键概念深入分析**,适合中文 RL 工程师快速消化前沿工作。

每篇 MD 都包含:
- 📖 **章节级中文翻译**(保留 LaTeX 公式)
- 📐 **公式解释**(变量含义 + 直觉 + 边界情况 + 与其他公式的关联)
- 🔍 **深入理解**(为什么重要 + 数值例子 + 反直觉处 + actionable takeaway)
- 💡 **译者关键洞察**(末尾,联系具体工程实践)

总字数 ~200K 中文字。

---

## 阅读顺序

### Tier 1 — 必读 ⭐⭐⭐(~6h)

理解当代 RL on LLMs 的最核心论点。

| 文件 | 一句话 |
|------|--------|
| [Open-Reasoner-Zero](./Open-Reasoner-Zero_2503.24290.md) | minimalist PPO + binary reward 用 1/10 步数复刻 R1-Zero |
| [GiGPO](./GiGPO_2505.10978.md) | Group-in-Group:episode + step 双层 group,multi-turn agent RL |
| [DAPO](./DAPO_2503.14476.md) | 4 个 GRPO 改造:Clip-Higher / Dynamic Sampling / Token-Level Loss / Overlong Shaping |
| [MiMo-7B](./MiMo-7B_2505.07608.md) | 完整 verl 上的 RL recipe + test-difficulty-driven reward |

### Tier 2 — 强烈推荐 ⭐⭐(~5h)

| 文件 | 一句话 |
|------|--------|
| [Phi-4-Reasoning](./Phi-4-Reasoning_2504.21318.md) | o3-mini 当教师生成 SFT data,14B 完整 recipe |
| [Composer-2](./Composer-2_cursor.md) | Cursor 的 agentic RL on real codebases,完整公开 tech report |
| [DeepSeek-R1](./DeepSeek-R1_2501.12948.md) | GRPO 原始 paper + Aha Moment + multi-stage cold-start |
| [MiniMax-M1](./MiniMax-M1_2506.13585.md) | CISPO 算法 + sandbox-based agentic env + Lightning Attention |
| [Kimi-K2](./Kimi-K2_2507.20534.md) | 1T MoE,MuonClip 优化器 + agentic data synthesis pipeline |
| [INTELLECT-2](./INTELLECT-2_2505.07291.md) | 全球分布式 RL + 双侧 GRPO 裁剪 + 离线 pass@8 过滤 |
| [Skywork-OR-1](./Skywork-OR-1_2505.22312.md) | entropy collapse 物理图像 + 监控方案 + MAGIC 框架 |

### Tier 3 — 选读 ⭐(~8h)

| 文件 | 一句话 |
|------|--------|
| [DeepSeek-V3.2](./DeepSeek-V3.2_2512.02556.md) | DSA(DeepSeek Sparse Attention)+ 可扩展 GRPO 框架 |
| [GLM-4.5](./GLM-4.5_2508.06471.md) | ARC(Agentic-Reasoning-Coding)三层框架 + Slime |
| [Kimi-k1.5](./Kimi-k1.5_2501.12599.md) | 拒绝 PRM 的哲学论证 + 镜像下降推导 |
| [Hunyuan-TurboS](./Hunyuan-TurboS_2505.15431.md) | Mamba-Transformer MoE + 自适应长短 CoT + Deliberation |
| [MiMo-V2-Flash](./MiMo-V2-Flash_2601.02780.md) | MOPD(Multi-Teacher On-Policy Distillation)完整公式 |
| [OpenThoughts](./OpenThoughts_2506.04178.md) | 1000+ controlled experiments,数据 curation 系统化 |
| [OLMo-3](./OLMo-3_2512.13961.md) | 完整开源 Model Flow,RL-Zero 对比 ORZ |

### Tier 4 — 略读 ⭕(~3h)

看 abstract + 译者关键洞察即可,paper 引用时按需查阅。

| 文件 | |
|------|--|
| [Qwen3](./Qwen3_2505.09388.md) | 通用 base model |
| [K2-Think](./K2-Think_2509.07604.md) | RLVR + agentic planning |
| [LongCat-Flash-Thinking](./LongCat-Flash-Thinking_2509.18883.md) | 域并行 + DORA 异步 |
| [Ring-1T](./Ring-1T_2510.18855.md) | IcePop + C3PO++ |
| [K2-V2](./K2-V2_2512.06201.md) | 70B Dense + TxT360-Midas 中训练 |
| [Llama-Nemotron](./Llama-Nemotron_2505.00949.md) | 动态 reasoning toggle |
| [Seed1.5-Thinking](./Seed1.5-Thinking_2504.13914.md) | 字节 Seed,解耦 GAE |
| [Magistral](./Magistral_2506.10910.md) | Mistral 纯 RL |
| [Nemotron-Nano-2](./Nemotron-Nano-2_2508.14444.md) | hybrid Mamba-Transformer + FP8 |
| [Nemotron-3-Nano](./Nemotron-3-Nano_2512.20848.md) | 30B-A3B + RLVR 8 类环境 |
| [MiMo-VL](./MiMo-VL_2506.03569.md) | 多模态 MORL(Mixed On-policy RL) |

---

## 5 天阅读计划

| 天 | 内容 | 时长 |
|----|------|------|
| Day 1 | Open-Reasoner-Zero + GiGPO 重读 | 4h |
| Day 2 | MiMo-7B + DAPO | 4h |
| Day 3 | Phi-4 + Composer 2 + DeepSeek-R1 | 5h |
| Day 4 | MiniMax-M1 + Kimi-K2 + INTELLECT-2 + Skywork-OR-1 | 5h |
| Day 5 | Tier 3 + Tier 4 略读 | 4h |

Day 1-3 13h 即可动 v4 实验;Day 4-5 是写 paper 时引用储备。

---

## 涵盖时间线

```
2025-01  DeepSeek-R1, Kimi-k1.5
2025-03  Open-Reasoner-Zero, DAPO
2025-04  Seed1.5-Thinking, Phi-4-Reasoning
2025-05  Llama-Nemotron, INTELLECT-2, MiMo-7B, Qwen3, Hunyuan-TurboS,
         Skywork-OR-1, GiGPO
2025-06  MiMo-VL, OpenThoughts, Magistral, MiniMax-M1
2025-07  Kimi-K2
2025-08  GLM-4.5, Nemotron-Nano-2
2025-09  K2-Think, LongCat-Flash-Thinking
2025-10  Ring-1T
2025-12  DeepSeek-V3.2, K2-V2, OLMo-3, Nemotron-3-Nano
2026-01  MiMo-V2-Flash
+ Cursor Composer-2(技术报告)
```

---

## 制作流程

每篇 MD 由 Claude(Sonnet 4.6 / Opus 4.7)按统一模板:
1. 阅读 PDF
2. 逐节翻译保留公式
3. 每个公式插入 📐 解释块
4. 每个关键概念插入 🔍 深入理解
5. 末尾加针对具体工程实践的"译者关键洞察"

参考模板:[Open-Reasoner-Zero](./Open-Reasoner-Zero_2503.24290.md)
