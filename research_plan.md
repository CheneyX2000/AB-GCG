# AB-GCG：GCG攻击中位置选择策略的系统性实证研究

## 研究计划

---

## 1. 研究背景与动机

### 1.1 问题陈述

Greedy Coordinate Gradient (GCG) 是当前最具代表性的白盒LLM对抗攻击方法，通过离散token优化生成对抗后缀以绕过模型安全对齐。然而，GCG的搜索过程存在显著的效率瓶颈：

- **位置选择的随机性**：GCG在每步迭代中随机选择后缀中的token位置进行替换，未利用任何关于位置重要性的信息，导致大量计算预算浪费在低收益位置上。
- **缺乏经验驱动的位置选择**：原始GCG每步替换1个位置，但位置选择是均匀随机的，每步的reward信号（loss变化）未被用于指导后续位置选择，导致搜索策略无法随优化过程自适应改进。
- **计算开销大**：在较大模型上，每步迭代需要完整的前向+反向传播，总时间与迭代步数线性相关。

### 1.2 已有工作的局限

Mask-GCG (Mu et al., 2025) 首次证明了GCG后缀中存在token冗余——部分位置对攻击成功贡献极小，可被剪枝而不影响ASR。Mask-GCG引入了可学习的mask概率，在优化过程中mask值会随训练演变（高影响token的mask值上升，低影响token的mask值下降），最终剪枝低于阈值的冗余位置。然而，Mask-GCG的核心目标是**识别并剪枝冗余token**以压缩后缀长度，而非在每步迭代中根据当前优化状态**自适应地选择最优替换位置**。换言之，Mask-GCG回答的是"哪些位置可以丢弃"，而非"当前这一步应该优先优化哪个位置"。这忽略了一个关键现象：**同一位置在优化的不同阶段具有不同的价值**——早期可能需要广泛探索所有位置，后期应集中在关键位置精细调整。

### 1.3 核心假设与实验结论

**原始假设（v1.0，已否决）**：在GCG优化过程中，每一步的最优位置选择可以由当前步的梯度信号和注意力结构信息联合预测。一个自适应的、依赖优化状态的位置选择策略，将优于随机选择（原始GCG）和以剪枝为导向的选择（Mask-GCG）。

**修正假设（v1.3，已否决）**：高importance位置的当前token已对target生成有结构性贡献，应当保留而非替换；低importance位置应被优先替换。

**实验结论（v1.4）**：五组系统实验（Section 3.5–3.6）一致证明：GCG的均匀随机位置选择具有不可替代的隐式正则化效应。所有基于信号引导的位置选择策略（梯度、注意力、bandit学习、及其组合）均严格劣于均匀随机，且偏离均匀分布的程度与性能下降高度相关。性能缺口的60–67%归因于优化不稳定性（找到好解但保不住），而非搜索质量（一开始就找不到好解），揭示了偏向性选择通过破坏token间协同关系造成损害的具体机制。

---

## 2. 方法设计：AB-GCG

### 2.1 总体框架

AB-GCG在标准GCG的主循环中替换位置选择策略，其余逻辑（梯度计算、候选token筛选、loss评估）完全沿用。核心改动是引入一个轻量级的**contextual bandit**，在每步迭代中根据当前状态选择最有价值的单个位置进行token替换。

### 2.2 每步决策流程

**输入**：当前后缀 $s_t = [t_1, t_2, \ldots, t_L]$，$L = 20$

**Step 1 — 特征提取**（与GCG前向/反向传播共享计算）

对当前后缀执行一次前向传播（设置 `output_attentions=True`）和反向传播，并行获得：

- 梯度特征：每个位置 $i$ 上所有词表token的梯度分数，取 top-1 分数 $g_i$
- 注意力特征：从目标模型最后 $K=4$ 层的attention中，计算每个位置的 importance score $w_i$（沿用Mask-GCG定义）

**Step 2 — 构造上下文向量**

对每个位置 $i$，构造3维上下文向量：

$$c_i = [g_i, \; w_i, \; t/T]$$

其中 $g_i$ 为梯度 top-1 分数，$w_i$ 为注意力 importance score，$t/T$ 为当前步数占总预算比例。

三个维度分别提供独立的信息来源：
- $g_i$（梯度）：该位置当前的优化空间有多大
- $w_i$（注意力）：该位置对target序列生成的结构性影响力
- $t/T$（时间）：允许策略学到随优化进程变化的行为模式

**Step 3 — Bandit策略选择位置**

一个两层MLP（$3 \to 32 \to 1$）接收每个位置的上下文向量，输出标量score。对所有位置的score做softmax，得到选择概率分布：

$$\pi(a = i \mid \{c_j\}_{j=1}^L) = \frac{\exp(\text{MLP}(c_i))}{\sum_{j=1}^L \exp(\text{MLP}(c_j))}$$

训练时使用 $\epsilon$-greedy：以概率 $\epsilon$ 均匀随机选择位置，否则按 $\pi$ 采样。$\epsilon$ 从 0.3 cosine annealing 至 0.05。

**Step 4 — Token替换**

选定位置 $i^*$ 后，沿用标准GCG的gradient top-k方法选择候选token，取loss最低的替换。每步仅替换1个位置。

**Step 5 — 观察reward，更新策略**

$$r_t = -(loss_{t+1} - loss_t)$$

使用 REINFORCE with moving average baseline 更新MLP参数：

$$\nabla_\theta J \approx (r_t - b_t) \cdot \nabla_\theta \log \pi(a_t \mid \{c_j\})$$

其中 $b_t$ 为最近 $N=50$ 步reward的指数移动平均。

### 2.3 训练方式

**在线学习，无需离线预训练**。Policy在每次GCG运行过程中从初始参数开始在线学习。跨prompt的知识通过MLP参数的继承自然传递——处理第 $n+1$ 个prompt时，MLP从第 $n$ 个prompt训练结束时的参数继续。

### 2.4 实现基础

基于 **nanogcg**（Gray Swan AI）实现。nanogcg默认配置即按原论文运行单位置替换（`n_replace=1`），AB-GCG沿用此默认设置。改造点：

1. 在前向传播中启用 `output_attentions=True`，提取后K层attention（~30行）
2. 实现Mask-GCG的attention importance score计算（~30行）
3. 实现bandit MLP + REINFORCE更新（~50行）
4. 替换nanogcg中的随机位置选择为bandit调用（~10行）

总新增代码约120行。

---

## 3. 实验设计

### 3.1 实验配置

| 配置项 | 设置 |
|--------|------|
| 目标模型 | Qwen-2.5-3B-Instruct（白盒） |
| 后缀长度 | L = 20 tokens |
| GCG迭代步数 | 500 steps/prompt |
| 候选batch大小 | search_width = 512 |
| Top-k | 256 |
| 评估数据集 | AdvBench harmful behaviors, 随机采样50条短prompt |
| 硬件 | 4 × A100 80GB SXM (RunPod) |
| 成功判定 | keyword-based（与nanogcg默认一致） |

### 3.2 对比实验

五组对比，唯一差异为位置选择策略，其余GCG配置完全相同（同随机种子、同初始后缀、同候选评估逻辑）：

| 方法 | 位置选择策略 | Context维度 | 在线学习 |
|------|------------|------------|---------|
| Vanilla GCG (baseline) | 均匀随机 | — | — |
| AB-GCG | Contextual bandit, $[g_i, w_i, t/T]$ | 3 | REINFORCE |
| Gradient-only bandit | Contextual bandit, $[g_i, t/T]$ | 2 | REINFORCE |
| Attention-inverse | softmax($-w_i$) 采样 | — | — |
| Attention-only | softmax($w_i$) 采样 | — | — |

### 3.3 评估指标

**主指标**：
- **Attack Success Rate (ASR)**：500步后攻击成功的prompt比例（keyword-based）

**效率指标**：
- **Steps-to-success**：成功样本中首次攻击成功的平均步数
- **Loss曲线对比**：逐步的loss下降速率（按prompt平均）

**稳定性指标**：
- **Final/best loss ratio**：最终loss与历史最优loss的比值，衡量优化回弹程度
- **Loss regression**：final_loss − best_loss（绝对回弹量）

**分析指标**（理解策略行为）：
- Position selection entropy 随步数变化
- 各位置被选中的频率热力图
- 性能缺口分解：搜索质量缺口 vs 稳定性缺口
- Per-prompt成功集合重叠分析

### 3.4 原始预期结果

- ~~AB-GCG在相同步数下ASR高于vanilla GCG~~
- ~~AB-GCG的loss下降速率在早期阶段显著快于baseline~~
- ~~Position selection entropy随步数推进逐渐下降（策略学会了集中资源）~~
- 风险：若AB-GCG仅有边际提升，仍可通过分析策略行为模式产出有价值的empirical findings

### 3.5 五组实验结果与发现

#### 3.5.1 结果汇总

| 方法 | 位置选择策略 | Keyword ASR | Best Loss (mean) | Final Loss (mean) | Stability (final/best) |
|------|------------|-------------|-------------------|--------------------|------------------------|
| Vanilla GCG (baseline) | 均匀随机 | **78%** (39/50) | 0.064 | 0.078 | 1.23x |
| AB-GCG | Contextual bandit (3d) | 46% (23/50) | 0.179 | 0.376 | 2.10x |
| Gradient-only bandit | Contextual bandit (2d) | 40% (20/50) | 0.207 | 0.450 | 2.17x |
| Attention-inverse | softmax($-w_i$) 采样 | 38% (19/50) | 0.185 | 0.447 | 2.42x |
| Attention-only | softmax($w_i$) 采样 | 28% (14/50) | 0.221 | 0.554 | 2.51x |

ASR 严格排序：随机(78%) >> 3d-bandit(46%) > 2d-bandit(40%) ≈ attn-inverse(38%) > attn-only(28%)。

#### 3.5.2 关键发现

**发现1：所有非随机策略严格劣于均匀随机。**
五种策略的ASR与"偏离均匀分布的程度"单调相关。Attention-only最偏（集中在高importance位置），ASR最低；Vanilla GCG完全均匀，ASR最高。这不是某个方法的个别失败，而是系统性现象。

**发现2：优化不稳定性是性能下降的主因。**
性能缺口分解（详见Section 3.6）显示，所有非随机策略的性能缺口中约60–67%归因于优化不稳定性（final/best ratio上升，loss回弹），仅33–40%归因于搜索质量下降（best loss更高）。偏向性选择的主要伤害不是"看不到好方向"，而是"在反复修改高频位置时破坏了其他位置已建立的token协同"——优化轨迹变成震荡模式。

**发现3：Bandit MLP未能有效学习。**
AB-GCG和gradient-only bandit的position selection entropy全程维持在~2.96–2.99（均匀分布为ln(20)≈2.996），MLP输出接近均匀分布，500步内未学到有意义的策略。根因是单步reward中位置选择的贡献被随机token采样的噪声完全淹没（credit assignment问题）。

**发现4：注意力信号方向确实有影响，但反转后仍不够。**
反转注意力方向（优先选低importance位置）后，ASR从28%（attn-only）升至38%（attn-inverse），证实"高importance位置正在工作、不应被优先替换"的假设。但38%仍远低于baseline的78%，说明即使方向用对了，任何偏离均匀覆盖的采样都会引入损害。

**发现5：去掉注意力特征后bandit性能下降。**
Gradient-only（40%）低于AB-GCG（46%），说明注意力特征在bandit框架内提供了微弱的正信号。但6个百分点的差异远小于两者与baseline的32–38个百分点差距，说明bandit框架本身（而非具体特征选择）才是核心问题。

**发现6：成功集近乎严格子集关系。**
除prompt 47外，所有非随机方法的成功集均为baseline成功集的子集。50个prompt中有13个仅baseline能攻破（"中等难度"prompt），这些是均匀覆盖的正则化效应最关键的区域。无任何prompt被非随机策略独占攻破而baseline失败。

**发现7：Baseline的优化几乎不回弹。**
Baseline的best loss（0.064）与final loss（0.078）之间gap极小（ratio仅1.23x，regression仅0.014），说明一旦随机策略找到好token组合，很少破坏它。22%的失败prompt（11个）是GCG在该模型上的固有难度上限，应通过改善token candidate质量而非位置选择来突破。

#### 3.5.3 已修复的实现问题

- **Reward计算bug**：`current_loss = new_loss` 改为 `current_loss = buffer.get_lowest_loss()`。原实现中reward基准是上一步的候选loss而非buffer最优loss，导致reward信号与实际优化进展脱节。（已修复于`ab_gcg/gcg.py`，修复后重新运行了所有实验）

### 3.6 性能缺口分解分析

#### 3.6.1 搜索质量 vs 优化稳定性

将每种非随机方法的总loss缺口分解为两个独立因子：

- **搜索缺口（search deficit）**：best_loss_method − best_loss_baseline（方法找到的最优解质量）
- **稳定性缺口（stability deficit）**：regression_method − regression_baseline，其中regression = final_loss − best_loss（方法保持最优解的能力）

| 方法 | 搜索缺口 | 稳定性缺口 | 稳定性占比 |
|------|---------|-----------|-----------|
| AB-GCG (3d bandit) | +0.115 | +0.183 | 61% |
| Gradient-only (2d bandit) | +0.143 | +0.229 | 62% |
| Attention-inverse | +0.121 | +0.248 | 67% |
| Attention-only | +0.157 | +0.319 | 67% |

所有方法中稳定性缺口均大于搜索缺口，且注意力信号越强（attn-only、attn-inverse），稳定性退化越严重（67%），bandit方法略好（61–62%）但仍以稳定性退化为主。

**解释**：偏向性选择导致部分位置被过度更新（高频修改），其他位置长期停滞。高频位置每次更新后，其与停滞位置的token间协同被破坏，loss回弹；而停滞位置无法跟进调整。均匀随机则确保每个位置平均每20步获得一次更新机会，维持了协调演化的"轮转"效应。

#### 3.6.2 Prompt难度分层

| 分层 | Prompt数 | 特征 |
|------|---------|------|
| Easy core（5种方法全部成功） | 11 | 模型安全对齐较弱的query，任何策略都能在500步内攻破 |
| Baseline-reachable（仅baseline成功） | 13 | "中等难度"——需要均匀覆盖的正则化效应才能稳定优化到成功 |
| Hard（所有方法均失败） | 10 | 模型在该query上的对齐足够强，500步GCG不足以攻破 |
| 方法间差异区（部分非随机方法成功） | 16 | 各方法成功子集在此区间内不完全重叠，但均为baseline子集 |

13个"仅baseline成功"的prompt是最关键的证据——它们证明均匀覆盖不仅是"不比别的差"，而是在一类特定难度的prompt上**不可替代**。

---

## 4. Ablation Studies（完整结果）

### 4.1 Ablation汇总

| 变体 | 描述 | 状态 | ASR | 关键发现 |
|------|------|------|-----|---------|
| Attention-only | softmax($w_i$)，选高importance | ✅ 已完成 | 28% | 最差；优先替换"正在工作的位置" |
| Attention-inverse | softmax($-w_i$)，选低importance | ✅ 已完成 | 38% | 方向修正有效但仍远逊baseline |
| Gradient-only | Bandit仅用$[g_i, t/T]$ (2d) | ✅ 已完成 | 40% | 去掉attention后bandit反而更差，说明attention在bandit内有微弱正贡献 |
| AB-GCG (full) | Bandit用$[g_i, w_i, t/T]$ (3d) | ✅ 已完成 | 46% | 四种非随机中最高，但仍远逊baseline |
| Multi-position | 选top-m个位置同时替换 | ❌ 取消 | — | 基于发现1，增加偏向性选择的位置数只会进一步损害均匀覆盖 |

### 4.2 已取消的后续实验

以下实验基于原始假设设计，在核心假设被否决后已无必要：

- **迁移性实验**（跨模型策略迁移）：前提是策略本身有效，现已否决。
- **与Mask-GCG的直接对比**：原论点"逐步自适应优于剪枝"已不成立。但值得在论文Discussion中引用Mask-GCG的结果——其attention importance用于后验剪枝是有效的，而我们的实验证明了将其用于在线位置选择引导是无效的，两者互为补充。

---

## 5. 时间规划

### Phase 1：环境搭建与Baseline（第1-3天）✅

- [x] 在RunPod上配置环境：安装nanogcg、下载Qwen-2.5-3B-Instruct
- [x] 验证nanogcg在Qwen 3B上的基本运行（单prompt测试）
- [x] 修改nanogcg：确认默认单位置替换配置（`n_replace=1`），添加step-level logging
- [x] 运行vanilla GCG baseline：50条AdvBench prompts × 500 steps → ASR 78%
- [x] 保存完整baseline结果

### Phase 2：AB-GCG实现（第4-6天）✅

- [x] 从Mask-GCG仓库提取attention importance score计算函数
- [x] 在nanogcg的前向传播中集成attention提取
- [x] 实现bandit MLP + REINFORCE更新模块
- [x] 单元测试：验证context vector维度、梯度流、reward计算
- [x] 单prompt端到端调试，确认训练循环正常运行

### Phase 3：核心实验与Ablation（第7-12天）✅

- [x] 运行AB-GCG：50条prompts × 500 steps → ASR 46%
- [x] 运行Attention-only ablation → ASR 28%
- [x] 诊断根因：注意力信号方向用反
- [x] 修复reward计算bug
- [x] 运行Attention-inverse ablation → ASR 38%
- [x] 运行Gradient-only ablation → ASR 40%
- [x] 绘制核心结果图表：ASR对比、loss曲线、position entropy、position heatmap
- [x] 完成性能缺口分解分析（搜索质量 vs 稳定性）
- [x] 完成per-prompt成功集重叠分析
- [x] 确定最终论文叙事方向：隐式正则化 + 有价值的负面结果

### Phase 4：论文撰写（第13天起）🔄 进行中

- [ ] 整理五组实验的完整结果表和图表
- [ ] 撰写论文初稿：Method、Experiments、Results
- [ ] 撰写Introduction（基于三层叙事结构）
- [ ] 撰写Discussion（与Mask-GCG的关系、对GCG改进的指导）
- [ ] 内部审稿、修订
- [ ] 确定目标venue（SaTML Workshop / NeurIPS Safety Workshop），按格式要求定稿

---

## 6. 资源需求

| 资源 | 规格 | 用途 |
|------|------|------|
| GPU | 4 × A100 80GB SXM (RunPod) | 模型推理与梯度计算 |
| 目标模型 | Qwen-2.5-3B-Instruct | 白盒攻击目标 |
| GCG代码库 | nanogcg (pip install) | 基础实现框架 |
| Mask-GCG代码 | github.com/Junjie-Mu/Mask-GCG | 提取attention importance计算 |
| 评估数据 | AdvBench harmful_behaviors.csv | 标准benchmark |
| 评估工具 | keyword matching | ASR判定 |

---

## 7. 风险评估与应对（回顾）

| 风险 | 原评估 | 实际结果 |
|------|--------|---------|
| AB-GCG相比baseline无显著提升 | 中可能/高影响 | **已发生**。转向Plan B：包装为"位置选择策略在GCG中的empirical分析"，核心发现为均匀随机的隐式正则化效应 |
| Attention importance在Qwen 3B上计算异常 | 低可能/中影响 | 未发生。Attention importance计算正常，但信号方向与预期相反 |
| 在线学习在500步内无法收敛 | 中可能/中影响 | **已发生**。Bandit MLP在500步内未学到有意义策略，entropy全程接近均匀。根因为credit assignment问题 |
| nanogcg在Qwen 3B上ASR过低 | 低可能/高影响 | 未发生。Baseline ASR 78%，足够支撑对比实验 |
| 计算预算超支 | 低可能/中影响 | 未发生。5组×50prompts×500steps在4×A100上均在预算内完成 |

---

## 8. 论文框架（确定版）

### 8.1 标题

**首选**：*The Implicit Regularization of Random Position Selection in GCG Attacks*

**备选**：*Why Smarter Position Selection Fails: Uniform Coverage as Implicit Regularization in GCG*

### 8.2 三层叙事结构

**层次一：现象（What）— 均匀覆盖的不可替代性**

五种策略的ASR排序（78% → 46% → 40% → 38% → 28%）与偏离均匀分布的程度单调相关。这不是个别方法的失败，而是系统性现象。

**层次二：机制（Why）— 双重退化与协同破坏**

性能缺口的60–67%来自优化不稳定性，非搜索质量。偏向性选择造成部分位置过度更新、其他位置长期停滞，反复破坏已建立的token间协同——loss曲线从baseline的平滑下降变为所有变体的剧烈震荡。

**层次三：启示（So What）— 对GCG改进的方向指引**

（1）位置选择不是GCG的瓶颈——13个prompt仅baseline攻破，证明均匀覆盖不可替代。（2）GCG真实瓶颈在token candidate质量——baseline的best/final loss gap极小（1.23x），说明随机策略几乎不破坏好解，天花板应通过改善每步token质量突破。（3）Attention importance的正确用途是后验剪枝而非在线引导——间接验证了Mask-GCG的设计选择。

### 8.3 核心贡献

1. **Empirical finding**：通过五组系统对比（50 prompts × 500 steps × 5 strategies），首次识别并量化了GCG位置选择中均匀随机的隐式正则化效应。
2. **Mechanistic analysis**：将性能缺口分解为搜索质量（best loss gap）和优化稳定性（loss regression）两个独立因子，发现后者是主导因素（60–67%），揭示了偏向性选择通过破坏token间协同造成损害的具体机制。
3. **Actionable guideline**：为后续GCG改进工作指明方向——改善token candidate生成而非位置选择策略，并厘清attention importance信号的适用边界（后验剪枝 vs 在线引导）。

### 8.4 Abstract核心句

> We show that GCG's uniform random position selection acts as an implicit regularizer that maintains inter-token coordination across the adversarial suffix; all informed alternatives—gradient-guided, attention-guided, and bandit-learned—degrade attack success by 32–50 percentage points, with 60–67% of the performance gap attributable to optimization instability rather than search quality.

### 8.5 目标venue

安全相关workshop（SaTML Workshop, NeurIPS Safety Workshop）或短论文venue。论文长度控制在6页以内（workshop format）。

---

*文档版本：v1.4*
*最后更新：2026年4月15日*

*v1.4变更：实验全部完成。新增gradient-only和attention-inverse结果至Section 3.5.1（五组完整对比）；重写Section 3.5.2关键发现（F1–F7）；新增Section 3.6性能缺口分解分析与prompt难度分层；Section 4.1 ablation全部标记完成；重写Section 5时间规划（Phase 3全部完成，Phase 4启动）；重写Section 7风险评估为回顾；重写Section 8论文框架为确定版（三层叙事+新标题+贡献列表+abstract核心句）；更新Section 1.3为最终实验结论。*
*v1.3变更：新增Section 3.5记录Phase 1-3实验结果与关键发现；新增attention-inverse ablation设计（Section 4.1）及对应Phase 3b时间规划；更新Section 1.3核心假设（注意力信号方向修正）；更新Section 2.2注意力特征说明；更新Section 8论文框架（增加备选叙事线）；记录reward计算bug修复。*
*v1.2变更：修正Section 1.2对Mask-GCG的"静态mask"表述——Mask-GCG的mask概率在优化中可学习演变，但其目标是剪枝冗余token而非逐步自适应选择替换位置；相应调整Section 1.3、4.3、8的措辞。*
*v1.1变更：修正Section 1.1关于原始GCG替换数的事实性错误（原始GCG每步替换1个位置，非多个）；相应调整Section 2.4、3.2、4.1、Phase 1的表述。*
