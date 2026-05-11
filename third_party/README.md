# third\_party（对照/借鉴代码仓）

本目录用于存放对照复现实验与“技巧借鉴”的外部仓库，**不直接修改其源码**；我们只在本项目的 `scripts/` / `src/` 里做适配实现，保证可控与可复现。

## 已拉取仓库

### 1) Graph WaveNet（强 STGNN 基线，含自适应图）
- **仓库**：`third_party/Graph-WaveNet`
- **用途（对 B/C 提升最关键）**
  - 作为阶段 B 的强基线：dilated TCN + residual/skip
  - **adaptive adjacency（学图）** 是“一个比一个好”的核心台阶
- **我们要模仿/迁移到本项目的点**
  - learnable node embedding $\rightarrow$ adaptive graph
  - skip connection + receptive field 扩大（更适合长依赖）

### 2) MTGNN（KDD'20，学图 + 时序卷积）
- **仓库**：`third_party/MTGNN`
- **用途**
  - 作为另一个强对照（与 Graph WaveNet 不同的学图方式）
  - 很适合做消融：有/无学图模块、不同 Top-k

### 3) AirFormer（AAAI'23，空气质量 Transformer）
- **仓库**：`third_party/AirFormer`
- **用途**
  - 作为“空气质量领域 Transformer”的正统参考
  - 可对照我们自研的 `AirFormerLite`：缺什么模块、差距在哪里（例如不确定性建模/两阶段结构）

### 4) UrbanDiT（NeurIPS 2025，时空 foundation model：Diffusion Transformer + Prompt）
- **仓库**：`third_party/UrbanDiT`
- **用途（对应你说的“2026 LLM 技巧”）**
  - 它的核心不是传统 STGNN，而是 **foundation model** 的训练范式：
    - **prompt learning**：用任务/数据驱动 prompt 统一多任务
    - **open-world**：零样本/少样本泛化的思路
  - 我们不会在本项目直接跑完整 diffusion 训练（成本太高），但会模仿其中的可落地技巧：
    - **prompt tokens（可学习前缀）**
    - **missing-as-token / missing mask 作为输入**
    - **memory retrieval / exemplar pooling（轻量检索式记忆）**

## 与“C > B”的关系（我们怎么用这些仓库把 C 做到最强）

- **B 的目标**：实现 GraphWaveNet/MTGNN 级别的强 STGNN（先把 B 推到“强基线”水平）。
- **C 的目标**：在 B 的强基线上进一步引入“foundation/LLM 风格技巧”，例如：
  - Prompted spatiotemporal transformer（prompt tokens + station embedding + missing mask）
  - 结构化/稀疏空间注意力（Top-k attention）替代全连接注意力，保证大 N 可扩展
  - 轻量 memory retrieval（训练集 exemplar 原型）提升泛化与稳定性

## 许可与引用
- 这些仓库各自有 license；论文中请按原论文引用（AAAI'23 / IJCAI'19 / KDD'20 / NeurIPS'25 等）。

