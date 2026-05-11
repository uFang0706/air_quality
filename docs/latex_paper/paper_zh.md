---
title: 印度多站点空气质量预测——方法主线与实验设计（课程报告 · LaTeX 稿）
---

# 印度多站点空气质量预测：从单城时序到时空深度模型的方法主线与实验设计

> 本报告围绕「印度多站点 PM2.5 前瞻预测」这一任务，说明数据如何组织、模型如何由浅入深递进、损失与评估如何设计，并给出在**固定评估协议**下得到的一组实验结果与图表。**若重新训练或更换数据**，表中的数值会随之变化，结论应以**当时实验记录**为准；正文重在方法链条与读图方式，而非某一版数字的绝对大小。

---

## 论文成稿建议目录（与正文章节对应）

正式写作时可按下表组织，**不必沿用**本报告 §0 置于 §1 之前的**技术说明式**排版；**相关工作**与贡献边界建议放在任务设定之后。

| 论文章节 | 建议对应章节 | 说明 |
| --- | --- | --- |
| 摘要 / 关键词 | 文首摘要 + **关键词** + §9 末句 | 贡献写「平台与实证」，结论绑定 `summary`/`eval` 路径 |
| 引言与问题 | §1 + §2.0 | 任务、切分、缺失与弱图动机 |
| 相关工作 | §0.2--§0.3 + **参考文献** | 表格式文献对照，区分「假设不匹配」与「方法缺陷」 |
| 数据与预处理 | §2 | 面板、特征、弱图、标准化 |
| 方法 | §3--§4 | 损失与训练细节可并入「训练设置」小节 |
| 实验 | §5--§6 | **主表** §5.4；**多 seed** §5.4.1；**按步** §5.5；**bootstrap / 分层** §5.8；**指标定义** §6 |
| 局限与展望 | §8 | 含重训后须更新数字的提醒 |
| 结论 | §9（含创新点归纳） | |
| 致谢 / 参考文献 | 致谢 + **参考文献**（GB/T 7714） | |

---

## 导读：全文逻辑与推荐阅读顺序

正文若按「实现落点」分节，读起来容易跳跃。下面用**一条因果链**把各节串起来；**节号仍保留**「第 0 节在摘要后」的技术文档顺序，但按论文叙事阅读时，建议按 **右栏顺序** 跳读。

| 叙事步骤 | 建议阅读 | 这一节回答什么 |
| --- | --- | --- |
| ① 全景 | **摘要** | 做什么任务、主线分几段、与代码/协议如何对齐 |
| ② 出处与边界 | **第 0 节** | 方法来自哪些代表性工作、本文**不**否定谁、在弱图/缺失下改什么；**§0.6** 为课程/工硕/技术报告用的**贡献表述模板**（平台与实证，非 SOTA） |
| ③ 数学与切分 | **第 1 节** | 输入输出形状、日/小时粒度、**时间顺序切分**（防泄漏） |
| ④ 从 CSV 到张量 | **第 2 节** | 多站面板如何对齐、特征、**弱图** \(A\) 怎么构造 |
| ⑤ 优化在优化什么 | **第 3 节** | 掩码 MSE、残差头、AMP/种子、训练曲线**为何双子图** |
| ⑥ 模型怎么逐级加 | **第 4 节** | A→B→C→C+→GraphPrompt；**§4.0.1** 阶段递进示意图 |
| ⑦ 跟谁比才算数 | **第 5 节** | 持久性/日周周期与深度模型见 **§5.4--§5.5**；**多 seed 均值±std** 见 **§5.4.1**；bootstrap 与分层见 **§5.8** |
| ⑧ 比什么指标 | **第 6 节** | RMSE/MAE、按步 RMSE、标准化 MSE 各用在哪 |
| ⑨ 怎么复现 | **第 7 节** | 程序入口与实验产物索引 |
| ⑩ 诚实收尾 | **第 8--9 节 + 致谢 + 参考文献 + 可选附录** | 局限、结论与创新点、致谢、GB/T 7714 文献表；插图已内嵌 §5 |

下图把上表「因果链」压成**自上而下**的阅读顺序示意（与正文节号对应，便于答辩时一页讲清结构）。

```{=latex}
\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.72\linewidth]{picture/fig_mindmap_reading_guide.png}
  \caption{导读：建议阅读顺序与各节所答问题（思维导图式总览）。}
  \label{fig:mindmap-reading-guide}
\end{figure}
```

**写作提示**：若改写成正式论文，常见顺序是「任务与设定（≈摘要+§1）→ 相关工作与贡献边界（≈§0）→ 数据（≈§2）→ 方法（≈§4，损失§3可并入训练细节）→ 实验（≈§5--§6）→ 结论（≈§9）」。本报告将 **§0 置于 §1 前**，意在先交代文献脉络与写作边界；**亦可先读 §1 再回头读 §0**。

---

## 摘要

**问题与方法**：面向 PM2.5 **前瞻预测**，在统一时间切分、按站标准化与掩码损失下，构建阶段化模型链：单城 **LSTM/Transformer**（A）→ 多站 **GCN+GRU** 与弱图（B）→ **AirFormerLite**（C）→ **Prompt+Memory**（C+）→ **GraphPromptFormer**（弱图与自适应图、MixProp、残差与步嵌入）。统计基线与深度模型由 **`paper_protocol_run.py`** 同源评估。

**结果与复现（协议 v1，时间顺序切分）**：在「小时数据、50 站、回溯 48 步、预测 24 步、同一划分与同一评估脚本」的设置下，**GraphPromptFormer 与阶段 B 的测试 RMSE 均优于**持久性与 24h 日周期基线，GraphPrompt 的 **MAE 亦为表中最优**。**§5.4.1** 给出五个随机初始化（种子 42--46）上的 **均值±样本标准差**，用于观察波动是否远小于模型间差距。**§5.5--§5.8** 配合**按步曲线、bootstrap 区间与分层摘要**，从「整体一个数」走到「误差随步长与抽样如何变化」。若课题结束后再次训练，请**同步更新** §5.4 的表、图与文字表述，使三者一致。

**重要说明（写作立场）**：各阶段模型**并非凭空发明**，而是对已有文献中成熟模块的**有出处组合**与**面向本数据特点的工程化改造**。后文将依次说明：**方法自哪些工作继承、在本文设定下经典做法可能卡在哪里、做了哪些取舍与改进、实现上为何如此编码**；**不**把「经典方法不行」当作结论。更稳妥的表述是：**在缺失严重、图先验弱、可复现与可诊断优先的前提下，哪些假设需要放松、哪些模块需要简化或补强**。

**关键词**：PM2.5 前瞻预测；时空图神经网络；Transformer；弱图与缺失；统一评估协议；多步预测基线

---

## 0. 方法来源、与文献关系、以及本文的改进逻辑（建议作为论文中「相关工作—方法」衔接段）

### 0.1 本文到底“新”在哪里？

- **不是**：提出一个与所有既有工作无关的全新网络族，并在理论上证明其优越性。
- **是**：把**可追溯**的时空预测组件（RNN/Transformer/GCN/自适应图/多阶传播等）放进**同一套数据与评估协议**里，用**阶段化对照**回答工程与论文都关心的问题：在“印度多站点 + 缺失 + 弱图”的现实约束下，**哪些归纳偏置有效、哪些需要学习图来补、多步预测时如何不被持久性基线误导**。

### 0.2 代表性论文与本文模块的对应关系（方法从哪来）

下表给出**主要思想的代表性文献出处**；详细著录见文末 **参考文献**（GB/T 7714—2015，顺序编码制）。表中模块与文献的对应关系可在正文引用为 **[1]--[8]**（与参考文献表一致）。

| 本文模块 / 代码名 | 主要继承自哪类工作 | 代表性论文（示例） | 本文在代码中的落点 |
| --- | --- | --- | --- |
| 单序列 LSTM | 序列建模经典 | Hochreiter & Schmidhuber, *LSTM*, Neural Computation, 1997 | `stage_a_train.py` → `LSTMForecaster` |
| 单序列 Transformer | 自注意力序列模型 | Vaswani et al., *Attention Is All You Need*, NeurIPS, 2017 | `stage_a_train.py` → `TinyTransformerForecaster` |
| 图卷积消息传递 | 空域 GCN / 谱方法脉络 | Kipf & Welling, *Semi-Supervised Classification with GCNs*, ICLR, 2017 | `stage_b_train.py` → `GCNLayer` |
| 时空图 + RNN | 扩散卷积 + RNN 的 STGNN | Li et al., *DCRNN*, ICLR, 2018 | 阶段 B 的“图聚合 + 时间 GRU”**思想对齐**（实现为 GCN+GRU 的简化组合） |
| 时空图卷积块 | 时空分离卷积堆叠 | Yu et al., *STGCN*, IJCAI, 2018 | 阶段 B 属于**同一家族**的简化实现（非逐层复刻 STGCN 结构） |
| 自适应邻接 + 时空 | 学习图结构 | Wu et al., *Graph WaveNet*, IJCAI, 2019；Wu et al., *MTGNN*, KDD, 2020 | `stage_c_graphprompt_train.py` → `AdaptiveGraph`、与弱图融合 |
| 多阶图混合 | 多跳/多尺度邻域 | 与 Graph WaveNet 中“堆叠扩张卷积/多尺度混合”的**动机相近**（本文用 `MixProp` 的 K 步显式传播作为工程化近似） | `MixProp` |
| 时间 Transformer | 用注意力替代固定 RNN | Vaswani et al., 2017；以及大量“Transformer for forecasting”后续工作 | `AirFormerLite` / `GraphPromptFormer` 的时间编码器 |
| Prompt / Memory | 可学习前缀 / 外部记忆类思想 | 例如 Prefix-Tuning：Li & Liang, *Prefix-Tuning*, ACL, 2021（概念类比，非逐字复刻） | `stage_c_plus_train.py`；GraphPrompt 的 `prompt` 参数 |

### 0.3 为什么不说“人家方法不行”？经典方法在本文设定下**可能卡在哪**

这里的关键是：**把“方法缺陷”与“任务/数据假设不匹配”区分开**。

1. **DCRNN / STGCN 等**通常依赖**相对可靠、相对静态**的传感器邻接（道路网、距离阈值等）。本文只有 `stations.csv` 的 City/State，**物理图不可得**，只能用弱先验图。此时若只复刻“固定图 STGNN”，容易遇到：**图不对就上限受限**——这不是原论文“方法错”，而是**本文图信息弱**。
2. **Graph WaveNet / MTGNN**通过自适应邻接缓解“图不可得/图噪声”，但原设定仍常假设标签相对完整。本文站点目标**大量缺失**，若不做掩码与稳健标准化，训练会不稳定——这属于**数据工程必须与模型配套**，不是否定自适应图思想。
3. **Transformer**表达力强，但跨站点全局自注意力在 \(N\) 很大时成本高且更易过拟合；因此本文先用阶段 B/C 做**可控复杂度**的对照，再在 GraphPrompt 中用 **Top-\(k\) 稀疏自适应图 + 弱图凸组合** 把“学习到的空间结构”约束在可训练范围内。
4. **多步预测**在空气质量里常被“持久性/日周期”压制；因此本文在 B 与 GraphPrompt 采用**残差头（相对最后一拍目标做修正）**，这是对**优化难度**的工程处理，对应思想与“在强基线附近建模残差”一脉相承，而不是声称持久性基线“错误”。

### 0.4 本文相对“论文原版方法链”做了哪些**明确改进/取舍**（为什么这样搞）

这些条目可直接写入正文「贡献」或「系统设计方案」小节：

1. **统一的按时间切分 + 可复现脚本协议**（`time_split_index`、`paper_protocol_run.py`）：避免随机切分泄漏；让不同模型**只在模型上不同**。
2. **按站标准化 + 掩码 MSE**（`masked_mse`）：显式处理多站异质与缺失标签，这是许多交通预测论文默认不强调、但在空气质量面板里**必须写清**的部分。
3. **弱图（City/State）+（可选）自适应图**（GraphPrompt）：对应“图不可得时先验与学习并存”的路线，来源上分别贴近 **STGNN** 与 **Graph WaveNet/MTGNN**。
4. **残差头 + 步嵌入**（多步）：降低被持久性支配的优化难度，并对不同 horizon 步引入不同偏置；这是对**多步任务**的工程补强。
5. **统计基线写入同一评估脚本**：把“深度模型是否值得”变成可回答的问题，而不是只报一个 RMSE 数字。
6. **训练曲线双子图**：避免把标准化 MSE 与物理 RMSE 画在同一 y 轴造成误读（这是写作/可视化规范，不是模型创新，但对论文可信度很重要）。

### 0.5 可写给导师或评审的一句话

**本文贡献偏“可复现的研究工程与对照框架 + 面向缺失/弱图的时空模块组合”，不是单一 SOTA 模型的理论突破；因此相关工作部分应强调：我们站在哪些论文的肩膀上、为哪些数据现实改了哪些假设与实现。**

### 0.6 课程大作业 / 工程硕士论文 / 工作坊与技术报告：如何把贡献写成「平台与实证」

若评审场景是**课程、专业学位、校内答辩或技术报告**，而非「主会预测论文」，建议在摘要与贡献段**主动收窄承诺**，避免标题或摘要出现「SOTA」「首次提出」「全面超越」等易被追问的措辞；可改强调下面三类贡献（可按需删减、改写成正式中文）。

**（1）可复现的对照平台（工程贡献）**

- 在统一时间切分、按站标准化、掩码损失与统计基线（持久性 / 日 / 周周期）下，实现从单城时序到多站 GCN+GRU、Transformer 时空、Prompt/Memory、GraphPrompt 的**阶段化流水线**，并约定**统一的评估与产物格式**，便于他人在同一协议上替换模块或调参。

**（2）与数据现实绑定的实证（含不确定性刻画）**

- 在固定协议下报告整体 RMSE/MAE、按步 RMSE 及相对基线的差距；必要时辅以 **bootstrap 与分层**，说明误差结构与区间估计。**无论当前快照优于或劣于强基线**，均完整呈现并解释原因（周期主导、容量、外生变量缺失等），不选择性报告。

**（3）方法来源清楚、改进边界清楚（写作规范）**

- 各模块与 DCRNN/STGCN/Graph WaveNet/MTGNN、Transformer、Prefix 类工作的**对应关系**在 §0.2 表中可追溯；本文**不主张**否定经典方法，而主张在缺失与弱图设定下做了哪些**工程化取舍**（§0.4），便于导师判断「文献读懂了没有、实现是否自洽」。

**可写入正文「贡献」的三条示例（请按学校格式调整人称与编号）**：

1. 构建面向印度多站点 PM2.5 预测、含缺失与弱先验图的数据处理与评估协议，并与开源脚本对齐以保证可复现。  
2. 实现并对比多种时空深度结构在同一协议下的表现，给出整体与分步误差及与统计基线的对照图表。  
3. 在协议设定下报告单 seed 主表、多 seed 汇总、分步误差、bootstrap 区间与分层摘要，并讨论局限与后续改进；**数值以所附 JSON 为准**。

### 0.7 参考 Notebook 样本：方法主题与依赖库（与 `docs/总分析.md` 同口径）

为说明**可公开获取的复现材料**里，常见技术路线与本文主线的位置关系，这里对 `前人方法/` 下 16 个 `.ipynb` 做与 `docs/总分析.md` 一致的扫描汇总，并以两张条形图分别概括**方法/任务主题**与**第三方库**的出现次数。**不**用该统计替代对单份 Notebook 的细读，也**不**从任意笔记直接截取原始配图；若正文中要引用某条作者曲线，仍应回到源 `ipynb` 并对齐数据定义与复现环境。条形图由 `docs/latex_paper/render_prior_nb_figures.py` 生成，输出在 `picture/`，与正文其他插图同目录；亦由 `build_latex.ps1` 在构建流程中调用，无需手抄路径。

```{=latex}
\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.95\linewidth]{picture/fig_prior_nb_themes.png}
  \caption{参考 Notebook 样本中，各方法/任务主题在 16 份 \texttt{ipynb} 扫描里出现的次数。缺失值处理、EDA/可视化与 AQI 数值回归几乎全出现；树模型有较高覆盖；传统时序与深度学习在样本中\textbf{出现次数}较少------这在\textbf{叙事上}可与本文以阶段 A--B--C+ 做时空深度主线的选择相对照，\textbf{不是}对某一公开实现的优劣裁决。}
  \label{fig:prior-methods-themes}
\end{figure}
```

```{=latex}
\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.95\linewidth]{picture/fig_prior_nb_libs.png}
  \caption{同批 16 份 \texttt{ipynb} 中，第三方库出现次数。\texttt{pandas}、\texttt{matplotlib}、\texttt{numpy}、\texttt{seaborn} 与 \texttt{scikit-learn} 与``面板整理 + 可视化 + 传统机器学习/经典时序''的写法相吻合；专用 boosting 与深度学习栈在样本中出现相对更少，与图 \ref{fig:prior-methods-themes} 中的主题分布一致。}
  \label{fig:prior-methods-libs}
\end{figure}
```

以下 **第 1 节** 从预测任务的数学形式与时间切分写起，与代码中的张量形状、索引函数一一对应；若更习惯「先任务后文献」，可先读 §1，再回头对照 §0 中的文献表。

---

## 1. 问题形式化

### 1.1 预测任务

- **输入**：过去 \(L\) 个时间步、\(N\) 个站点上的多变量观测（污染物、气象衍生特征、时间编码及自回归通道等），记为张量形状 \([B, L, N, F]\)。
- **输出**：未来 \(H\) 个时间步上各站目标变量（默认 PM2.5），形状 \([B, H, N]\)。\(H=1\) 时为单步，\(H>1\) 时为多步预测。

### 1.2 时间粒度

由 `StageBConfig.granularity` 控制（`scripts/stage_b_train.py`）：

| 取值 | 数据源 | 时间轴一步的含义 |
| --- | --- | --- |
| `day` | `datasets/station_day.csv`，列 `Date` | 1 天 |
| `hour` | `datasets/station_hour.csv`，列 `Datetime` | 1 小时 |

滑动窗口在对应时间轴上平移：`make_windows` 中输入为 \(X[t-L:t]\)，标签为 \(y[t:t+H]\)，与常见「用过去预测未来」一致。

### 1.3 数据划分

课题程序中统一采用**按时间顺序**的切分（`aq.utils.time_split_index`）：

- 前 `train_ratio` 比例的**窗口**用于训练；
- 随后 `val_ratio` 用于验证与早停/选优；
- 剩余为测试集。

避免随机打乱导致的**信息泄漏**。默认 `train_ratio=0.7`，`val_ratio=0.1`，测试约占 20% 窗口。

评估协议 v1 采用 **`split=time`**：在原始时间轴 \(T\) 上按「预测落点」划分训练/验证/测试，再构造滑窗（`time_split_index_for_windows`），与「先滑窗再按比例切分」的 `split=windows` 在边界上略有差异；**主表与 `paper_protocol` 一致以 time 切分为准**。

任务与切分确定后，**第 2 节**说明如何把 `station_*.csv` 与 `stations.csv` 变成各阶段共用的 \([T,N,F]\) 面板与弱图 `A_norm`；这是后面所有多站模型的共同前提。

---

## 2. 多站点数据管道（阶段 B 及以后共用）

实现位于 `build_station_panel`（`scripts/stage_b_train.py`），是阶段 B、C、C+、GraphPrompt 的**共同数据基础**。

### 2.0 设计原则（为什么这么做）

本课题的数据管道并非为“堆叠模型”，而是围绕多站点空气质量数据的三个事实展开：

1. **缺失是常态**：站点/污染物缺测会随城市、季节、站点维护而变化；若强行取所有站点的交集，时间长度 \(T\) 会迅速坍塌。因此采用「至少一定比例站点有标签」的时间索引，并用掩码损失吸收缺失。
2. **站点既有关联也有异质性**：City/State 是一个便宜可得的先验（弱图），但不足以刻画真实传输；因此在 GraphPrompt 中进一步引入自适应图学习作为补充。
3. **周期性强且多步预测更难**：小时级 PM2.5 往往具有明显日周期，且 \(H\) 越大越容易退化到“复制上一时刻”。因此管道内置时间 sin/cos 编码，并在协议中显式加入日/周周期基线，避免“深度模型看似进步其实输给简单周期”的结论陷阱。

### 2.1 站点与时间对齐

1. 从 `stations.csv` 合并 City/State 等元数据。
2. 按目标变量有效样本数选取 Top-\(N\) 站点（`n_stations`）。
3. **不强制**所有站点同时有观测：保留「至少一定比例站点在该时刻有目标」的日期/时刻（`min_target_ratio_for_date`），缺失标签在损失中掩码处理。

### 2.2 特征工程

- **污染物与气象**（`FEATURES`）：如 PM2.5、PM10、NO\(_x\)、CO 等，按站 pivot 为 \([T,N]\) 再堆叠为 \([T,N,F]\)。
- **时间编码**：周内 sin/cos、年内 sin/cos；**小时数据**额外加入一天内时刻的 sin/cos（对多步预测与周期基线尤为重要）。
- **特征缺失**：训练段上 `SimpleImputer(median)` + `StandardScaler`，再应用到全时段。
- **目标标准化**：按**站点**在训练段估计 `y_mean[j]`、`y_std[j]`，得到 \(y_{\text{scaled}}=(y-\mu)/\sigma\)。评估指标在**反标准化后的物理单位**上计算（µg/m³）。

### 2.3 自回归通道与弱图

- 将**历史目标**（前向填充后的标准化序列）及**缺失指示**拼入 \(X\)，使模型可利用「上一时刻浓度」并与 **§3.2** 所述**残差头**配合。
- **空间图** \(A\)：按 City/State 构造稀疏邻接（同城权重 1、同州 0.5、自环），再 **对称归一化** \(D^{-1/2} A D^{-1/2}\)，得到 `A_norm`，作为 GCN 与 GraphPrompt 中的弱先验。

数据与图已定，**第 3 节**固定**优化目标与训练工程**（掩码、残差、随机性、可视化），保证不同网络结构之间的差异主要来自模型本身，而不是 NaN 处理或坐标轴误读。

---

## 3. 损失函数与训练稳定性

### 3.1 掩码 MSE（`aq.torch_metrics.masked_mse`）

多站、多时刻存在 NaN 时，**不能**直接对 \((\hat y-y)^2\) 求均值（NaN 会污染反传）。实现上在无效标签处用预测值占位，使差分有限，再仅在标签有限处对平方误差取平均（见 `aq.torch_metrics.masked_mse` 中 `safe_true` 逻辑）。

### 3.2 残差学习（阶段 B 与 GraphPrompt）

`STGCN_GRU` 与 `GraphPromptFormer` 的头部预测**增量** \(\Delta\)，再与输入窗口**最后一时刻的目标通道（已标准化）**相加得到 \(\hat y\)，等价于在「持久性」附近的**残差建模**，减轻尺度与偏置负担，利于优化。

### 3.3 混合精度与随机种子

- CUDA 上阶段 B / GraphPrompt 默认 **AMP**（可通过 `--no_amp` 关闭）。
- `seed_everything` 固定 Python/NumPy/Torch（及 `cudnn.deterministic`）以利复现。

### 3.4 训练曲线可视化

训练日志记录**训练集 batch 平均 masked MSE**（标准化空间）与**验证集 RMSE**（物理单位）。二者量纲不同，实现中采用**双子图**（`aq.plotting.save_training_curve_mse_and_rmse`），并在验证侧补充与训练目标一致的 **验证集 masked MSE**（`dataset_masked_mse_from_numpy`），避免单坐标轴误导。

**第 4 节**在「同一数据、同一损失、同一切分」前提下，按阶段只增加一类结构（图 → 注意力 → Prompt/Memory → 自适应图与多阶），便于论文里做消融与归因。

---

## 4. 方法主线：分阶段设计与优化动机

整体逻辑：**先验证单城深度基线 → 引入多站空间结构与真实图卷积 → 再升级到 Transformer 式时空交互 → 再叠 Prompt/Memory/自适应图**。

### 4.0 阶段总览（结构主线图 + 文献交叉引用）

本节用一张**阶段递进图**总览模型路线；各子模块的代表性论文与写作边界已集中在 **§0**，此处只写**实现级**结构与动机，避免与相关工作小节重复。

**与第 0 节的关系**：文献—模块对照、写作边界与「相对经典链路做了哪些工程化改进」集中在 **第 0 节（§0.2--§0.4）**；本节不再展开 STGNN / Transformer / Prompt 三条文献线，只保留**阶段递进关系图**与各 `stage_*` 的实现说明，避免同一内容重复叙述。

#### 4.0.1 模型融合示意图（配图：结构主线）

正文 PDF 中需为矢量/位图插图；原 Markdown 中的 Mermaid 流程图在导出 LaTeX 时无法直接渲染，故由仓库脚本 `docs/latex_paper/render_mindmaps.py` 生成同结构的示意图（与 `build_latex.ps1` 一并刷新）。

```{=latex}
\begin{figure}[htbp]
  \centering
  \includegraphics[width=\linewidth]{picture/fig_mindmap_stage_pipeline.png}
  \caption{阶段递进关系：单城时序基线（A）→ 多站 GCN+GRU（B）→ AirFormerLite（C）→ Prompt+Memory（C+）；B 同时接出 GraphPromptFormer（弱图与自适应图、MixProp、多步残差头）。}
  \label{fig:mindmap-stage-pipeline}
\end{figure}
```

### 4.1 阶段 A：单城市、日序列、多变量（`scripts/stage_a_train.py`）

- **数据**：`city_day.csv`，指定城市（默认 Delhi），特征含多种污染物与日期派生特征。
- **模型**：**LSTM** 与 **TinyTransformer** 二选一对比，均为 `[B,L,F] → [B,H]`。
- **作用**：在**不涉及空间图**的前提下，建立「多变量时序 + 时间切分」基线，便于与文献常见设置对照。
- **注意**：与多站点 `station_*` 管道**不是同一数据域**；论文中若统一对比，需说明任务差异或单独制表。

### 4.2 阶段 B：多站点 ST-GNN（`scripts/stage_b_train.py`）

> **命名说明**：实现为 **GCN+GRU**；`metrics.model` 与部分图例仍写 **`STGCN+GRU`**，仅作文档/历史字段兼容，**非**逐层复刻 STGCN 论文块。

- **结构**：两层 **GCN**（在 `A_norm` 上做空间聚合）+ **GRU** 沿时间维处理每个站点序列，线性头输出 \(\Delta\)，再加最后一拍目标得到预测。
- **优化动机**：在阶段 A 之上显式引入**站间依赖**（弱地理/行政图），适合区域协同污染传输的归纳偏置。
- **输出**：`stage_b_metrics.json`、`stage_b_loss.png`、`stage_b_pred_curve_station0.png`、`best_model.pt`（验证 RMSE 最优轮）。

#### 4.2.1 关键 idea 的“来源—融合—选择”三段式说明

- **来源（为什么是 GCN / GRU）**：GCN 可解释为“在邻接图上做邻居加权聚合”，对应空气污染在空间上的联动；GRU 是门控 RNN，适合在较短历史（如 48h）内学习趋势与回归到均值的动力学，且比 LSTM 更轻。
- **融合（为什么要先做一个最小 STGNN）**：阶段 B 的目标是先验证“加入空间结构是否真能超过统计基线”。因此选择 GCN+GRU 的最小结构以提升可诊断性：当效果不佳时，可以明确是弱图、缺失、标准化还是时序模块的问题，而不是“Transformer 太大训不动”。
- **选择（为什么弱图是 City/State）**：当前 `stations.csv` 默认可用信息是行政层级，先验图可以立刻构造并用于实验对照。后续如果补充经纬度或风场数据，可将弱图升级为距离图/动力学图（见“局限与扩展”）。

### 4.3 阶段 C：AirFormerLite（`scripts/stage_c_train.py`）

- **结构**：特征与节点嵌入后，**时间维 TransformerEncoder（按站点）** + **空间 TransformerEncoder（同一时间步跨站点）** + 预测头。
- **优化动机**：用注意力替代固定图卷积的局部假设，捕获更灵活的时空依赖；仍使用同一 `build_station_panel` 数据。
- **注意**：默认配置中 `StageCConfig` 与 `StageBConfig` 在站点数、粒度等需**人工对齐**才能与 B 公平对比（见 metrics 中 `config`）。

### 4.4 阶段 C+：Prompt + Memory（`scripts/stage_c_plus_train.py`）

- **数据**：在 `build_station_panel` 输出上增加 **缺失指示通道**（`_add_missingness_feature`），使模型显式看见「哪些位置曾缺失」。
- **结构**：时间维前接 **可学习 Prompt**；空间维将 **Memory token** 与站点表征拼接后过 Transformer。
- **优化动机**：模仿大模型中前缀提示与外部记忆的思想，增强长程与跨站表征；参数量与训练成本高于 C。

### 4.5 GraphPromptFormer（`scripts/stage_c_graphprompt_train.py`）

- **时间**：每站点序列经 **TransformerEncoder**，可选 **prompt 前缀** 与位置编码。
- **空间**：**自适应邻接**（`AdaptiveGraph`，类似可学习 \(E_1E_2^\top\) + Top-\(k\) 稀疏）与 **弱图** 凸组合：\(A = \alpha A_{\text{weak}} + (1-\alpha)A_{\text{adp}}\)。
- **传播**：`MixProp` 做 \(K\) 步图上的多阶混合，再残差融合。
- **多步**：`step_emb` 为每个预测步注入不同嵌入，**delta 头**输出加在 **base**（最后一拍目标）上。
- **优化动机**：在 C 的 Transformer 时空建模之上，显式区分**可学习空间结构**与**先验图**，并服务长 horizon 的步相关偏差；通常作为论文中与阶段 B 对照的「强时空模型」。

#### 4.5.1 关键 idea 来源与融合逻辑（写清“为什么这样拼起来”）

1. **弱图 \(A_{weak}\)**（来源：传统 STGNN 的“已知传感器图/道路图”假设）
   空气质量站点并非道路传感器那样天然有物理拓扑；因此用 City/State 构造一个弱图作为“保守先验”，提供最基本的跨站传播路径，避免训练初期自适应图不稳定。
2. **自适应图 \(A_{adp}\)**（来源：Graph WaveNet / MTGNN 的 learnable adjacency）
   仅靠弱图可能表达能力不足；自适应图通过可学习嵌入 \(E_1E_2^\top\) 产生节点间相似度，再经 softmax 得到行归一化邻接。为适配大 \(N\)，加入 **Top-\(k\)** 稀疏化降低噪声与计算量（代码中对每行取 topk 后再 softmax）。
3. **凸融合 \(A=\\alpha A_{weak}+(1-\\alpha)A_{adp}\)**（选择理由）
   这是“稳健性 vs 表达力”的折中：\\(\\alpha\\) 大 → 更依赖先验图、训练稳定但可能欠拟合；\\(\\alpha\\) 小 → 更依赖学习到的结构、可能更强但更不稳定。
4. **MixProp 多阶传播**（来源：多阶邻域聚合/扩散思想）
   将 \(K\) 次传播得到的 \(H_0..H_K\) 级联再线性变换，可同时捕捉“近邻影响”和“远邻间接影响”。在空气污染传输里，这对应不同尺度的空间关联。
5. **残差头 + 步嵌入**（选择理由）
   多步预测里，复制上一时刻是强基线。残差头让模型只需学习“偏离持久性的修正”。步嵌入则允许不同预测步拥有不同偏置（例如第 24 小时的误差结构与第 1 小时不同）。

### 4.6 「从弱到强」的优化步骤清单（每一步在解决什么）

本课题的优化不是简单「堆模块」，而是按可诊断性逐步增强：

1. **统一时间切分**：先固定 `time_split_index`，保证任何提升不来自泄漏。
2. **加入统计基线**：持久性、日周期（24h）、周周期（168h），建立可解释的下限与强基线。
3. **按站标准化 + 掩码损失**：解决跨站尺度不同与缺失 NaN 的优化不稳定。
4. **残差学习（B/GraphPrompt）**：把学习目标从“绝对值”改为“相对持久性修正”。
5. **弱图空间聚合（阶段 B）**：把站点元数据注入结构先验，验证空间归纳偏置是否有用。
6. **注意力空间交互（阶段 C）**：当弱图不足时，用注意力学习跨站交互模式。
7. **缺失显式特征（C+）**：把“缺失本身”变成可学习信号，避免插补掩盖不确定性。
8. **自适应图 + Top-\(k\)（GraphPrompt）**：让空间结构可学习且可控稀疏，减少噪声边。
9. **多阶传播（MixProp）**：将空间关联从一跳扩展到多跳，提高对间接影响的表达。

其中第 1--3 步与 **§0.4** 的改进清单一致；第 4--9 步从**对照实验应先固定什么、再逐步放开什么**的角度叙述，便于撰写消融或附录实验步骤。

---

## 5. 统计基线与评估协议

结构（§4）与训练目标（§3）都清楚之后，**第 5 节**把**统计基线**拉进同一数据与同一测试索引，回答「深度模型是否比复制上一时刻/周期模板更值」；没有这一步，RMSE 数字缺少解释力。

### 5.1 测试集基线（`scripts/paper_protocol_run.py`）

在与阶段 B/C **相同的** `build_station_panel` + `make_windows` +（`split=time` 时为 `time_split_index_for_windows`，否则为 `time_split_index`）下，仅使用测试集 \(X_{\text{te}}\)、\(y_{\text{te}}\) 计算：

- **持久性（persistence）**：各步预测为窗口末时刻目标（复制到 \(H\) 步）。
- **日周期（seasonal_24h）**：第 \(k\) 步使用输入窗口内「24 小时前同刻」的观测（若索引合法）。
- **周周期（seasonal_168h）**：同理 168 小时；若 `lookback < 168`，多数步退化为持久性（代码中注明）。

用于与深度模型 **RMSE/MAE** 对照；协议常量见 `PAPER_PROTOCOL_V1`（如 hour、50 站、lookback 48、horizon 24、max_time 8000 等）。

### 5.2 结果如何汇总与成图

协议脚本在跑完基线与深度模型后，会写出一份**汇总表**（整体 RMSE/MAE、按步 RMSE 等），再由作图程序生成柱状图、按步曲线和单窗口曲线。若要做**补充评估**（例如参数量对比、按测试窗口重抽样的误差区间、按城市或缺测程度分层），则在同一套划分与权重上再跑一轮分析即可。多随机种子实验则是在完全相同的协议下**换初始化重复训练**，观察曲线是否整体平移还是偶然变好。

### 5.3 单窗口、多方法对比：从曲线读回「预测长什么样」

把表里的 RMSE 还原成曲线，最容易看出模型相对基线**多学了哪一段、少学了哪一段**。下图取**同一测试窗口、同一站点**，叠画真实 PM2.5 与各方法的 24 步预测：持久性、周周期往往呈「沿末值拖尾」的形态；日周期能跟上昼夜起伏，但在锋面式突变处可能滞后；GraphPrompt 在若干尖峰上更贴近真值，说明在周期模板之外仍有**残差型修正**的空间。若某段在缺测附近异常外推，应优先检查掩码与标准化是否一致，而不是先归咎于网络容量。

```{=latex}
\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.92\linewidth]{picture/fig_methods_one_window.png}
  \caption{单窗口、单站点：真实值与多方法多步预测对比。}
  \label{fig:methods-one-window}
\end{figure}
```

### 5.4 协议 v1 主结果：整体 RMSE 与 MAE

下表给出**一次代表性训练**在协议 v1 下的测试集整体误差（µg/m³）。设置要点：**小时粒度**，取 **50** 个站点，回溯 **48** 步、预测 **24** 步，按时间顺序 **0.7 / 0.1 / 0.2** 划分训练、验证与测试，随机种子 **42**；在「预测落点」上对齐滑窗后再切分，以避免信息泄漏。约 **89%** 的标签位置参与聚合，测试侧约 **1600** 个窗口。表中「阶段 B」在实现上为 **GCN+GRU**（历史字段名或图例中或写作 STGCN+GRU）；与 **GraphPromptFormer** 对照的应是本协议下训练的时空模型，**不宜**与别的数据域、别的站数或单步实验混排对比。

**测试集整体误差（µg/m³；有效标签比例约 0.89；测试窗口约 1601）**：

| 方法 | MAE | RMSE | 相对日周期 24h 的 RMSE 差值 |
| --- | ---: | ---: | ---: |
| 持久性 | 21.02 | 44.60 | +0.92 |
| **日周期（24h 前同刻）** | **19.82** | **43.68** | **0（参照）** |
| 周周期（168h；`lookback<168` 时大量退回持久性） | 21.02 | 44.60 | +0.92 |
| 阶段 B（GCN+GRU，30 epoch） | 20.47 | 41.73 | **−1.95** |
| GraphPromptFormer（35 epoch） | 16.02 | 32.73 | **−10.95** |

柱状图把上表「压」成一眼可比的形状：**RMSE** 上，两深度模型均落在日周期左侧（数值更小）；**MAE** 上，日周期仍略优于阶段 B，但 GraphPrompt 两项同时最优，说明其优势不只靠少数大误差拉动。读图时可对照表中「相对日周期 RMSE 差」一列：负得越多，表示相对该强基线省下的误差越大。

```{=latex}
\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.88\linewidth]{picture/fig01_rmse_bar.png}
  \caption{协议 v1：测试集整体 RMSE（持久性、日/周周期与深度模型）。}
  \label{fig:protocol-rmse-bar}
\end{figure}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.88\linewidth]{picture/fig02_mae_bar.png}
  \caption{协议 v1：测试集整体 MAE。}
  \label{fig:protocol-mae-bar}
\end{figure}
```

**写作提示**：

1. **与旧版叙述的差异**：若曾引用「深度模型整体不如日周期」的早期结果，通常来自**另一组权重、划分或训练轮数**；本表与上图对应的是**当前协议快照**。定稿时请以**自己实验记录**中的表为准，并注明训练日期或版本。
2. **MAE 与 RMSE 的读法**：日周期（MAE 19.82）仍优于阶段 B（20.47），但弱于 GraphPrompt（16.02）；说明 **B 仍在「模板化周期」与「学习残差」之间折中**，而 GraphPrompt 在两项指标上均为本表最优。可结合 §5.8 的 **median_ae、|误差| 分位与分层**，讨论长尾误差是否集中于少数站或高缺失暴露时段。
3. **周周期与持久性重合**：`lookback<168` 时 summary 中带 `note`，属预期，不是实现错误。

#### 5.4.1 多随机种子重复（不确定性 / 显著性叙事入口）

在**与 §5.4 完全相同的数据与协议**下，将随机种子依次取 **42--46**，各训练一遍阶段 B 与 GraphPrompt，可得到五组测试 RMSE/MAE。下表报告其**均值、样本标准差及最小—最大范围**：若标准差远小于「B 与 GraphPrompt 的均值之差」，则说明**初始化带来的波动**不足以解释二者差距；若审稿方要求正式显著性检验，尚须在更多种子或配对 bootstrap 上扩展，**不宜**在 \(n=5\) 时过度宣称统计显著。

**多随机种子汇总（µg/m³）**：

| 模型 | RMSE mean ± std_sample | RMSE min–max | MAE mean ± std_sample | MAE min–max |
| --- | ---: | ---: | ---: | ---: |
| 阶段 B（GCN+GRU，30 epoch） | **41.36 ± 0.58** | 40.80–42.15 | **20.24 ± 0.63** | 19.41–21.03 |
| GraphPromptFormer（35 epoch；训练命令含协议 `stage_c.extra_args` 中的 `--no_cosine`） | **32.89 ± 0.24** | 32.69–33.26 | **16.29 ± 0.15** | 16.16–16.51 |

与 §5.4 单种子（42）主表相比：B 的 RMSE 在 41.73 附近、GraphPrompt 在 32.73 附近，**均落在上述区间之内**，可叙述为：主表展示一次代表性运行，本小节补充**跨初始化的波动范围**。

### 5.5 按预测步长的误差（多步结构）

`rmse_by_step` 为第 \(k=1,\ldots,24\) 步在全体有限标签上的 RMSE（与 summary 内数组一致）。**当前快照的定性读法**：

- **第 1 步**：阶段 B 约 **22.9**，GraphPrompt 约 **22.5**，已与强基线同一量级；GraphPrompt 在第一步略优。
- **中段**：阶段 B 在约第 12–15 步升至 **45** 左右再略回落；GraphPrompt 全程大致维持在 **33–34** 平台，**未出现**「越往后误差爆炸」的形态。
- **末步（第 24 步）**：阶段 B 约 **41.8**，GraphPrompt 约 **34.1**。

按步曲线回答的是另一个问题：**误差是均匀摊在 24 步上，还是集中在某几步？** 左图给出各前瞻步的 RMSE：阶段 B 在中段抬升更明显，GraphPrompt 大致形成「平台」，没有出现越往后误差爆炸的形态。右图给出相对日周期模板的逐步 RMSE 差，**低于零**表示该步优于日周期。可见 GraphPrompt 在全部 24 步上**整体压在零线以下或贴近零**；阶段 B 在多数步也优于日周期，与 §5.4 的整体表一致。后续若要写消融，可对照这两张图讨论「哪几步收益最大」「残差头与自适应图各自贡献多少」。

```{=latex}
\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.95\linewidth]{picture/fig03_rmse_by_step.png}
  \caption{协议 v1：按预测步长的 RMSE。}
  \label{fig:protocol-rmse-by-step}
\end{figure}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.95\linewidth]{picture/fig04_rmse_gap_vs_seasonal24h.png}
  \caption{协议 v1：各步相对日周期（24\,h）基线的 RMSE 差。}
  \label{fig:protocol-rmse-gap-seasonal}
\end{figure}
```

### 5.6 其它历史配置下的数值（**不宜**与 §5.4 直接横比）

开发过程中曾在**不同站数、粒度、预测步长、训练轮数**下记录过多组指标。下表仅作**背景参照**，帮助理解「为何不能拿任意两行 RMSE 做总排名」：例如阶段 B 若只训 1 个 epoch，数值会接近随机水平；阶段 C 与 GraphPrompt 若站数、粒度不同，也不可与协议 v1 主表混排。**正文结论一律以 §5.4--§5.5 的协议设置为准**。

| 记录场景 | 模型 | 关键配置摘录 | 测试 RMSE / MAE（µg/m³） |
| --- | --- | --- | --- |
| 单城 Delhi 日序列 | LSTM / Transformer | `lookback=30`，`horizon=1` | LSTM RMSE **45.91**；Transformer RMSE **42.73**（同任务下 Transformer 更优） |
| 多站小时（调试） | STGCN+GRU（字段名） | 50 站，`horizon=24`，**1 epoch** | RMSE **43.35**，MAE **21.24** |
| 多站（另一配置） | AirFormerLite | 25 站，`horizon=1` | RMSE **30.66**，MAE **17.68** |
| 多站（另一配置） | PromptMemoryAirFormer | 100 站，`horizon=1` | RMSE **38.44**，MAE **23.48** |
| 多日序列（另一配置） | GraphPromptFormer | 日粒度，100 站，`horizon=1` | RMSE **31.40**，MAE **17.63** |

**解读提示**：上表各行**互不承接**；与 §5.4 中 **30 epoch、协议 v1** 的正式 B 与 GraphPrompt **不是同一实验**。写作时**不宜**把不同配置下的 RMSE 拉成一张「总排名」。

### 5.7 训练曲线：优化空间与过拟合线索

训练时优化的目标在**标准化空间**（masked MSE），而选优与写报告用的是**物理单位的 RMSE**；若把两条曲线硬叠在同一纵轴上，容易误读「MSE 降了 RMSE 就一定同步降」。因此损失曲线画成**双子图**：左看训练是否稳定收敛，右看验证 RMSE 是否随 epoch 改善或早停点是否合理。下面两幅分别对应阶段 B 与 GraphPrompt 的一次训练：若左线持续下探而右线横盘甚至抬头，多半要从学习率、权重衰减、早停或弱图与自适应图配比上排查，而不是一味加深网络。

```{=latex}
\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.92\linewidth]{picture/stage_b_loss.png}
  \caption{阶段 B（GCN+GRU）：训练 masked MSE 与验证 RMSE（双子图）。}
  \label{fig:stage-b-loss}
\end{figure}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.92\linewidth]{picture/stage_c_graphprompt_loss.png}
  \caption{GraphPromptFormer：训练 masked MSE 与验证 RMSE（双子图）。}
  \label{fig:graphprompt-loss}
\end{figure}
```

**阅读方式（实验现象）**：

- 若 **train MSE 持续下降而 val RMSE 横盘或回升**，优先怀疑 **学习率 / 权重衰减 / 早停** 或 **弱图与自适应图混合比例** 未调优，而不是简单加层。
- 阶段 A（单城日序列、Delhi 日数据）在单独实验里可得：LSTM 测试 RMSE **45.91**，TinyTransformer **42.73**，说明在同一任务上注意力结构略优；与多站协议主表**不可直接横比**。

### 5.8 不确定性：测试窗口 bootstrap 与分层思路

主表里的 RMSE/MAE 是**整段测试集一次算出来的标量**。若想知道「换一批测试窗口会不会结论翻盘」，可以对**窗口编号**做有放回重抽样，每次重算 RMSE/MAE，得到一条经验分布：均值是否仍明显优于基线、2.5% 与 97.5% 分位是否跨过基线等。与此同时，还可以按**站点、城市、小时、缺测暴露**等维度做分层，看误差是不是集中在少数站或高缺测时段——这比只看一个总数更接近「审稿人会追问什么」。下图给出 RMSE 与 MAE 的 bootstrap 示意（与 §5.4 主表同一协议、同一权重）。

```{=latex}
\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.88\linewidth]{picture/fig05_eval_bootstrap_rmse.png}
  \caption{测试窗口有放回 bootstrap：RMSE 分布（2.5\%--97.5\% 分位）。}
  \label{fig:eval-bootstrap-rmse}
\end{figure}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.88\linewidth]{picture/fig06_eval_bootstrap_mae.png}
  \caption{测试窗口有放回 bootstrap：MAE 分布。}
  \label{fig:eval-bootstrap-mae}
\end{figure}
```

**说明**：bootstrap 与分层属于**补充分析**，不改变主表定义；解读时须写明重抽样次数与前向 batch 设置，避免与单次测试指标混为一谈。具体实现与可调参数见 **§7** 中的脚本索引。

---

**第 6 节**把各指标拆成「算什么、在什么空间、沿哪些维聚合、和训练曲线哪条纵轴对应」，与 §3、§5 的协议表与图对齐。

---

## 6. 评估指标与实现位置

多站、有缺失时，**训练优化的标量**与**报告中写的 RMSE** 往往不在同一空间；若不写清，读者易将「训练曲线上的 MSE」与「测试集 RMSE」误作可比较的两个数。

### 6.1 两条轨道：标准化空间 vs 物理单位（µg/m³）

| 轨道 | 数据是什么 | 用来做什么 |
| --- | --- | --- |
| **标准化轨道** | 目标 \(y\) 按各训练站点的 \(\mu,\sigma\) 线性变换为 \(y_{\text{scaled}}\)（见 §2.2） | **反向传播**：`masked_mse(pred, y_scaled, mask)`，只在 `y` 有限的位置累计 |
| **物理轨道** | 将预测 \(\hat y_{\text{scaled}}\) 用同一组 \(\mu,\sigma\) **反标准化**得到 \(\hat y\)（µg/m³） | **验证选优、测试报告、基线对比**：与持久性、日周期等在同一单位上比 |

因此：**训练日志里的 MSE 数值变小，不自动等价于「µg/m³ 的 RMSE 同步变好」**；必须用双子图（§3.4、§5.7）或分别报告两条曲线。

### 6.2 各指标在算什么（定义 + 聚合 + 代码）

下表中的 MAE/RMSE 均指 **反标准化之后**、在 **标签有限** 的位置上与真值 \(y\) 比较（与 `masked_mse` 的「忽略 NaN 标签」一致）；具体是「全测试集一次平均」还是「按 batch 再平均」，以各脚本里调用为准，但**口径都是物理单位的逐点误差**。

| 名称 | 公式直觉 | 聚合维度（本实现常见） | 读数时注意 |
| --- | --- | --- | --- |
| **MAE** | \(\text{mean}(|\hat y - y|)\) 在有效点上 | 可对所有测试样本、时间步、站点一起平均（协议 summary 为**整体一个数**） | 对大误差不敏感；若 RMSE 很差而 MAE 一般，说明存在**少量大偏差** |
| **RMSE** | \(\sqrt{\text{mean}((\hat y - y)^2)}\) 在有效点上 | 同上，**整体一个数** | 与基线、表格直接对比时若优先报告 RMSE，需说明是否与 MAE 使用同一块有效点 |
| **`rmse_by_step`** | 对每个前瞻步 \(k=1,\ldots,H\)，**只在第 \(k\) 步**上算 RMSE | 在「步 \(k\)」上，对所有样本、站点、该步有真值的点平均再开方 | 得到长度为 \(H\) 的曲线（见 `fig03`）；**不可**把某一步的 RMSE 与整体 RMSE 混为同一指标 |
| **训练 MSE**（日志） | 标准化空间上的 \((\hat y_{\text{scaled}}-y_{\text{scaled}})^2\) 带掩码平均 | **按训练 batch** 平均后再随 epoch 记录（曲线是「batch 均值」轨迹） | 这是 **scaled MSE**，单位不是 µg/m³；**数值不能与 RMSE 并排比大小** |
| **验证 RMSE**（日志 / 选优） | 当前模型在 **验证集** 上、反标准化后的 RMSE | 每个 epoch 在整段验证窗口上算**一个标量** | 用于 `best_state` / 早停；**验证集与测试集不同**，最终主结果应以 **测试集** 或 `paper_protocol` 的 summary 为准 |
| **median_ae / abs_err_q90/q95** | 绝对误差的中位数与高分位 | µg/m³，在有效点上 | 由 `aq.stratified_regression.overall_metrics` 计算；写入 `eval_*.json` 的 `overall` 与分层块 | 描述**长尾**比单独 RMSE 更直观 |
| **bootstrap RMSE/MAE**（窗口重抽样） | 对测试窗口索引有放回抽样，每次合并窗口内所有 (步,站) 聚合 | µg/m³；mean、std、p025、p975 | `paper_eval_suite.py` → `bootstrap_test_windows`；图 **`fig05`/`fig06`** | 与 summary 中**单次**测试指标**含义不同**，并列时需加脚注 |

**实现位置速查**：无掩码的 `mae` / `rmse` 一般在 `aq.utils`；带缺失的训练目标在 `aq.torch_metrics.masked_mse`；各 `stage_*_train.py` 在验证/测试阶段把预测与 `y_mean`/`y_std` 乘回去后再调上述函数。

---

## 7. 配套脚本与实验产物索引

| 脚本 | 作用 | 主要产物 |
| --- | --- | --- |
| `scripts/stage_a_train.py` | 单城 LSTM vs Transformer | `results/stage_a/` |
| `scripts/stage_b_train.py` | 多站 GCN+GRU（STGNN 最小实现） | `results/stage_b/`，含 `best_model.pt` |
| `scripts/stage_c_train.py` | AirFormerLite | `results/stage_c/` |
| `scripts/stage_c_plus_train.py` | Prompt+Memory | `results/stage_c_plus/` |
| `scripts/stage_c_graphprompt_train.py` | GraphPromptFormer | `results/stage_c_graphprompt/` |
| `scripts/paper_protocol_run.py` | 基线 + 可选串联 B 与 GraphPrompt | `results/paper_protocol/summary_*.json` |
| `scripts/paper_multiseed_run.py` | 多 seed 重复训 B+GraphPrompt 并写汇总 JSON | `results/paper_protocol/multiseed_*.json` |
| `scripts/plot_protocol_figures.py` | 协议柱状图与按步曲线 | `results/paper_protocol/figures/` |
| `scripts/plot_all_methods_forecast.py` | 单窗口多模型曲线 | 默认 `fig_methods_one_window.png` |
| `scripts/paper_eval_suite.py` | 测试集重算、参数量、bootstrap、分层指标 | `results/paper_protocol/eval_<artifact>.json` |
| `scripts/plot_paper_eval_figures.py` | 由 `eval_*.json` 绘制 bootstrap RMSE/MAE | `fig05_eval_bootstrap_rmse.png`、`fig06_eval_bootstrap_mae.png` |

**包级初始化**：`import aq` 时会执行 `setup_matplotlib_chinese()`（`src/aq/__init__.py`），减少图中文字体缺失。

指标与脚本路径清楚之后，**第 8--9 节**交代本报告刻意保留的局限与结论，避免将工程原型误读为已解决全部现实问题。

---

## 8. 局限与可扩展方向（与实现一致）

1. **弱图** 基于行政关系，非物理距离；注释中已说明可换距离图或学习图。
2. **阶段 A 与 B/C** 数据域不同，不宜无说明地混为一张「公平」排名表。
3. **周周期基线** 在短 `lookback` 下大量退化，解读需谨慎（summary 中带 `note`）。
4. 当前以 **RMSE 选优** 为主；若业务更关心峰值污染，可增加分位数损失或分级指标。
5. **结果随重训而变**：汇总表、补充评估与所用权重、划分方式一一对应；若升级数据或超参，**务必重跑**主协议与作图流程，并更新 §5.4 的表、图与文字，避免叙述与实验记录不一致。

---

## 9. 结论（主线 + 与当前结果对齐）

本文以 **时间顺序划分下的多站点面板** 为主线，串联 **标准化、掩码损失、弱先验图、时空 Transformer、提示与记忆、自适应图与多阶传播** 等环节，把单城时序基线推进到 GraphPrompt 式时空预测；**统计基线与深度模型在同一评估协议下对照**，使结论可对照图表逐项核对。方法来源及与 DCRNN/STGCN/Graph WaveNet/MTGNN 等工作的关系，已集中在 **第 0 节**。

在 **§5.4--§5.8** 所示的实验快照中，**GraphPromptFormer 与阶段 B 的测试整体 RMSE 均优于**持久性与 24h 日周期基线；**§5.4.1** 表明在五个不同随机种子上，性能波动**明显小于**两模型之间的差距，可谨慎表述为「结论对初始化不过度敏感」。按步曲线与 bootstrap 图进一步说明：**误差随预测步长的结构**，以及**在测试窗口重抽样意义下**结论是否稳健。整体贡献宜定位为 **「平台、协议与可复核实证」**（§0.6），避免写成单一、不可复核的 SOTA 宣称；若日后更新实验，应**同步更新**表、图与文字，并注明**训练日期或版本**。

**本文工作的创新点（课程报告表述）**：在**不宣称全新网络族或单一 SOTA** 的前提下，归纳为三点。（1）**评估与方法学**：将时间顺序切分、按站标准化、掩码损失与**持久性 / 日周期 / 周周期**等强基线纳入**同一评估协议**，使「深度模型是否值得」成为可检验命题，并配套多随机种子、bootstrap 与分层，形成较完整的实验追问链条。（2）**问题与数据现实对齐**：在**标签缺失**与**仅有行政弱图**的约束下，将「弱图 + 自适应图 + 残差多步头」等文献模块**组合为可训练、可诊断的流水线**（§0.4、§4），并明确与经典时空图工作的**继承关系**，而非笼统否定既有方法。（3）**可复现交付**：指标、图表与实验记录一一对应，便于在同一协议上替换模块或复核数字；在课程语境下可表述为**可验证的研究工程创新**。

---

## 致谢

感谢《研究方法与前沿（智能）》课程提供的研究方法训练与文献阅读框架。本报告使用公开的印度多站点空气质量数据并完成本地实验，深度学习框架为 PyTorch。对时空预测与图神经网络方向上的代表性工作（见参考文献）致以谢意。文责由作者自负；**数值与图表以本报告所呈现的实验记录为准**。

---

*说明：正文结构、公式与符号与课题配套实现一致；若实现有更新，请同步核对文字、表与图。*

---

## 附录：可选流程图（非正文必需）

若答辩或附件需要**方法主线、评估流水线、多随机种子汇总**等一页式示意图，可自行绘制或运行课题中的流程图脚本生成。正文 **§5.3--§5.8** 已嵌入与表、数直接对应的曲线与柱状图，**不必依赖本附录**即可完成阅读。Windows 下若图中中文显示异常，可在运行环境中配置中文字体支持。

---

## 参考文献

> 著录格式依据 **GB/T 7714—2015**，采用**顺序编码制**（[1]、[2]…）。正文中在相应句末标注引用序号即可，与下表一一对应。网络文献引用日期以本报告整理日为准，定稿时请按实际检索日期更新。本文实现为多篇文献方法的**工程化组合**，非对任一文献算法的逐行复刻。

[1] HOCHREITER S, SCHMIDHUBER J. Long short-term memory[J]. Neural Computation, 1997, 9(8): 1735-1780.

[2] VASWANI A, SHAZEER N, PARMAR N, et al. Attention is all you need[C]//Proceedings of the 31st International Conference on Neural Information Processing Systems. Long Beach, CA: Curran Associates Inc., 2017: 5998-6008.

[3] KIPF T N, WELLING M. Semi-supervised classification with graph convolutional networks[C]//International Conference on Learning Representations. 2017.

[4] LI Y, YU R, SHAHABI C, et al. Diffusion convolutional recurrent neural network: data-driven traffic forecasting[C]//International Conference on Learning Representations. 2018.

[5] YU B, YIN H, ZHU Z. Spatio-temporal graph convolutional networks: a deep learning framework for traffic forecasting[C]//Proceedings of the 27th International Joint Conference on Artificial Intelligence. California: AAAI Press, 2018: 3634-3640.

[6] WU Z, PAN S, LONG G, et al. Graph waveNet for deep spatial-temporal graph modeling[C]//Proceedings of the 28th International Joint Conference on Artificial Intelligence. California: AAAI Press, 2019: 1907-1913.

[7] WU Z, PAN S, LONG G, et al. Connecting the dots: multivariate time series forecasting with graph neural networks[C]//Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining. New York: ACM, 2020: 753-763.

[8] LI X L, LIANG P. Prefix-tuning: optimizing continuous prompts for generation[C]//Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers). Stroudsburg, PA: Association for Computational Linguistics, 2021: 4582-4597.

**与正文模块的对应（便于写作时引用）**：[1] 阶段 A LSTM；[2] Transformer 编码器（阶段 A/C/C+/GraphPrompt）；[3] 阶段 B GCN；[4][5] 阶段 B 与 STGNN 家族的思想对齐说明；[6][7] GraphPrompt 中自适应图与多阶传播动机；[8] 阶段 C+ / GraphPrompt 中 Prompt 的**概念类比**。Graph WaveNet、MTGNN 等开源参考实现可自行检索官方仓库以对照模块细节。
