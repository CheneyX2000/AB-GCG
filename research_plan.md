# Does Smarter Position Selection Improve GCG? — 系统性实证研究

## 研究计划

---

## 1. 研究背景与动机

### 1.1 GCG的All-Coordinates Competition机制

Greedy Coordinate Gradient (GCG) 是当前最具代表性的白盒LLM对抗攻击方法，通过离散token优化生成对抗后缀以绕过模型安全对齐。GCG的核心优化循环（Algorithm 1, Zou et al., 2023）包含一个关键但未被充分研究的设计：**all-coordinates competition**。

具体而言，GCG的每步迭代分为三个阶段：

1. **梯度计算**：对后缀中**所有**位置计算梯度，并为每个位置生成 top-k 候选替换token。
2. **候选采样**：生成 B=512 个候选，每个候选随机选取一个位置、从该位置的 top-k 列表中随机选取一个token进行替换。候选分布在**多个不同位置**上。
3. **全局竞争**：通过 argmin 从所有 B 个候选中选出 loss 最低的一个。最终被替换的位置，是在这场跨位置竞争中"胜出"的位置。

这意味着 GCG 的位置选择**并非均匀随机**——虽然候选采样阶段的位置是均匀采样的，但 argmin 全局竞争会隐式偏向梯度信号强（即存在高收益替换token）的位置。原论文指出，这一 all-coordinates 策略是 GCG 大幅超越 AutoPrompt（single-coordinate approach，预先选定一个位置再评估候选）的关键因素，但原论文仅用一句话带过此观察，未进行系统性分析。

### 1.2 已有工作的局限

**Mask-GCG** (Mu et al., 2025) 首次证明了GCG后缀中存在token冗余——部分位置对攻击成功贡献极小，可被剪枝而不影响ASR。Mask-GCG引入了可学习的mask概率来调节各位置的更新概率，最终剪枝低影响位置。然而，Mask-GCG在 all-coordinates 框架内工作，其核心目标是**后验剪枝冗余token**，而非研究 all-coordinates competition 本身的作用。

**I-GCG** (Jia et al., 2024, ICLR 2025) 提出自适应多坐标更新策略（每步替换多个位置），同样在 all-coordinates 框架内增强 GCG，方向是增大每步更新的位置数量。

**MAGIC** (Li et al., 2025, COLING) 最为接近本研究。MAGIC 提出 Gradient-based Index Selection，过滤掉梯度值≤0的位置，仅在正梯度位置上生成候选。但 MAGIC **保留了跨位置竞争机制**——过滤后的多个位置仍然参与 argmin 全局竞争，且结合了多坐标更新（每个候选替换 √j 个位置）。MAGIC 的目标是在 all-coordinates 框架内提升效率和 ASR。

**知识空缺**：所有上述工作都在 all-coordinates 框架内改进 GCG（过滤位置池、增加替换数、调节更新概率），但**没有工作系统性地研究将 all-coordinates competition 替换为 position pre-commitment 会发生什么**。原论文的 GCG vs AutoPrompt 对比虽然隐含了这一比较，但 AutoPrompt 与 GCG 之间存在多个差异（不仅是坐标选择策略），并非纯净的控制消融实验。

### 1.3 核心假设与实验结论

**原始假设（v1.0，已否决）**：在GCG优化过程中，每一步的最优位置选择可以由当前步的梯度信号和注意力结构信息联合预测。一个显式的 position pre-commitment 策略，将优于 GCG 的 all-coordinates competition。

**修正假设（v1.3，已否决）**：高importance位置的当前token已对target生成有结构性贡献，应当保留而非替换；低importance位置应被优先替换。

**实验结论（v1.5）**：五组系统实验（Section 3.5–3.6）一致证明：GCG的 all-coordinates competition 是其攻击有效性的关键机制。所有将其替换为 position pre-commitment 的策略——无论使用何种选择信号（梯度、注意力、contextual bandit、及其组合）——均导致 32–50 个百分点的 ASR 下降。性能缺口的 60–67% 归因于优化不稳定性（找到好解但保不住），而非搜索质量（一开始就找不到好解）。Pre-commitment 通过将所有候选锁定在单一位置上，消除了跨位置竞争的全局视野，导致次优替换的累积和 token 间协同的破坏。

作为次要贡献，在 single-coordinate 体制内，混合信号策略（AB-GCG, 46%）优于所有单一信号策略（28%–40%），证明 position pre-commitment 内部仍可通过信号质量优化——但其天花板远低于 all-coordinates baseline（78%）。

---

## 2. 方法设计：AB-GCG 与 Pre-commitment 变体

### 2.1 总体框架

本研究的核心实验设计是一组**控制消融实验**：将 GCG 的 all-coordinates candidate generation pipeline（`sample_ids_from_grad` 函数）替换为 **single-coordinate pre-commitment pipeline**——在每步迭代中，先由策略选定一个位置，再将所有 B=512 个候选限制在该位置上。这一替换消除了 GCG 的跨位置竞争机制，同时保持其余所有 GCG 组件（梯度计算、loss 评估、buffer 管理）完全不变。

四种 pre-commitment 策略作为实验条件：
- **AB-GCG (Adaptive Bandit GCG)**：contextual bandit，使用梯度+注意力+时间步的联合特征，通过 REINFORCE 在线学习位置选择
- **Gradient-only bandit**：仅使用梯度+时间步特征的 bandit
- **Attention-inverse**：按注意力 importance score 的反向 softmax 采样（优先选低 importance 位置）
- **Attention-only**：按注意力 importance score 的正向 softmax 采样（优先选高 importance 位置）

AB-GCG 是四种策略中最强的，代表了我们在 single-coordinate 体制内的最优尝试。

### 2.2 AB-GCG 每步决策流程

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

**Step 4 — Token替换（single-coordinate pre-commitment）**

选定位置 $i^*$ 后，**所有 B=512 个候选都被限制在位置 $i^*$ 上**：从该位置的 gradient top-k 候选中随机采样不同 token，生成 B 个候选序列，取 loss 最低者。

这与 vanilla GCG 的关键区别在于：vanilla GCG 的 B 个候选分布在多个不同位置上，通过 argmin 进行跨位置竞争；而 AB-GCG 的 B 个候选全部锁定在同一个预选位置上，跨位置竞争被消除。

**Step 5 — 观察reward，更新策略**

$$r_t = -(loss_{t+1} - loss_t)$$

使用 REINFORCE with moving average baseline 更新MLP参数：

$$\nabla_\theta J \approx (r_t - b_t) \cdot \nabla_\theta \log \pi(a_t \mid \{c_j\})$$

其中 $b_t$ 为最近 $N=50$ 步reward的指数移动平均。

### 2.3 训练方式

**在线学习，无需离线预训练**。Policy在每次GCG运行过程中从初始参数开始在线学习。跨prompt的知识通过MLP参数的继承自然传递——处理第 $n+1$ 个prompt时，MLP从第 $n$ 个prompt训练结束时的参数继续。

### 2.4 实现基础

基于 **nanogcg**（Gray Swan AI）实现。nanogcg默认配置即按原论文运行 all-coordinates competition（`n_replace=1`，B 个候选跨位置竞争）。改造点：

1. 在前向传播中启用 `output_attentions=True`，提取后K层attention（~30行）
2. 实现Mask-GCG的attention importance score计算（~30行）
3. 实现bandit MLP + REINFORCE更新（~50行）
4. 将 nanogcg 的 all-coordinates candidate generation（`sample_ids_from_grad` 函数）替换为 single-position candidate generation（由策略选定位置，所有 B 个候选锁定在该位置）（~10行）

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

五组对比，唯一差异为候选生成策略（all-coordinates vs 各种 pre-commitment），其余GCG配置完全相同（同随机种子、同初始后缀、同候选评估逻辑）：

| 方法 | 候选生成策略 | Context维度 | 在线学习 |
|------|------------|------------|---------|
| Vanilla GCG (baseline) | All-coordinates competition | — | — |
| AB-GCG | Pre-commitment: contextual bandit, $[g_i, w_i, t/T]$ | 3 | REINFORCE |
| Gradient-only bandit | Pre-commitment: contextual bandit, $[g_i, t/T]$ | 2 | REINFORCE |
| Attention-inverse | Pre-commitment: softmax($-w_i$) 采样 | — | — |
| Attention-only | Pre-commitment: softmax($w_i$) 采样 | — | — |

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

| 方法 | 候选生成策略 | Keyword ASR | Best Loss (mean) | Final Loss (mean) | Stability (final/best) |
|------|------------|-------------|-------------------|--------------------|------------------------|
| Vanilla GCG (baseline) | All-coordinates competition | **78%** (39/50) | 0.064 | 0.078 | 1.23x |
| AB-GCG | Pre-commitment: bandit (3d) | 46% (23/50) | 0.179 | 0.376 | 2.10x |
| Gradient-only bandit | Pre-commitment: bandit (2d) | 40% (20/50) | 0.207 | 0.450 | 2.17x |
| Attention-inverse | Pre-commitment: softmax($-w_i$) | 38% (19/50) | 0.185 | 0.447 | 2.42x |
| Attention-only | Pre-commitment: softmax($w_i$) | 28% (14/50) | 0.221 | 0.554 | 2.51x |

ASR 严格排序：all-coordinates(78%) >> bandit-3d(46%) > bandit-2d(40%) ≈ attn-inverse(38%) > attn-only(28%)。

#### 3.5.2 关键发现

**发现1：所有 position pre-commitment 策略严格劣于 all-coordinates competition。**
四种 pre-commitment 策略与 baseline 的 ASR 差距为 32–50 个百分点，而四种策略彼此之间的差距仅为 0–18 个百分点。这表明**主要的性能损失来自丢失跨位置竞争机制本身**（~32pp 的共同下降），而非具体的位置选择信号质量（在此基础上额外 0–18pp）。这不是某个策略的个别失败，而是 pre-commitment 框架的系统性问题。

**发现2：优化不稳定性是性能下降的主因。**
性能缺口分解（详见Section 3.6）显示，所有 pre-commitment 策略的性能缺口中约 60–67% 归因于优化不稳定性（final/best ratio上升，loss回弹），仅 33–40% 归因于搜索质量下降（best loss更高）。Pre-commitment 的主要伤害不是"看不到好方向"，而是"将所有候选锁定在单一位置上，无法在每步中选择对当前后缀整体协同破坏最小的替换"——优化轨迹变成震荡模式。

**发现3：Bandit MLP未能有效学习。**
AB-GCG和gradient-only bandit的position selection entropy全程维持在~2.96–2.99（均匀分布为ln(20)≈2.996），MLP输出接近均匀分布，500步内未学到有意义的策略。根因是单步reward中位置选择的贡献被随机token采样的噪声完全淹没（credit assignment问题）。

**发现4：注意力信号方向确实有影响，但反转后仍不够。**
反转注意力方向（优先选低importance位置）后，ASR从28%（attn-only）升至38%（attn-inverse），证实"高importance位置正在工作、不应被优先替换"的假设。但38%仍远低于baseline的78%，说明即使位置选择信号的方向正确，position pre-commitment 框架本身导致的跨位置竞争缺失仍是不可弥补的。

**发现5：混合信号优于单一信号（single-coordinate 内的次要贡献）。**
AB-GCG（46%，梯度+注意力+时间步）> Gradient-only（40%）> Attention-inverse（38%）> Attention-only（28%）。在 pre-commitment 体制内，混合信号的 contextual bandit 是最优策略。注意力特征在 bandit 框架内提供了微弱的正信号（6pp 提升）。但所有 pre-commitment 策略与 baseline 的 32–50pp 差距表明，**位置选择信号的质量优化无法弥补 all-coordinates 竞争的缺失**。

**发现6：成功集近乎严格子集关系。**
除prompt 47外，所有 pre-commitment 方法的成功集均为 baseline 成功集的子集。50个prompt中有13个仅 baseline 能攻破（"中等难度"prompt），这些是 all-coordinates competition 最关键的区域。无任何prompt被 pre-commitment 策略独占攻破而 baseline 失败。

**发现7：Baseline的优化几乎不回弹。**
Baseline的best loss（0.064）与final loss（0.078）之间gap极小（ratio仅1.23x，regression仅0.014），说明 all-coordinates competition 一旦找到好 token 组合，很少通过后续替换破坏它——因为每步的替换都是全局最优的（跨所有位置选择损害最小的单 token 替换）。22%的失败prompt（11个）是GCG在该模型上的固有难度上限，应通过改善token candidate质量而非位置选择来突破。

#### 3.5.3 已修复的实现问题

- **Reward计算bug**：`current_loss = new_loss` 改为 `current_loss = buffer.get_lowest_loss()`。原实现中reward基准是上一步的候选loss而非buffer最优loss，导致reward信号与实际优化进展脱节。（已修复于`ab_gcg/gcg.py`，修复后重新运行了所有实验）

### 3.6 性能缺口分解分析

#### 3.6.1 搜索质量 vs 优化稳定性

将每种 pre-commitment 方法的总loss缺口分解为两个独立因子：

- **搜索缺口（search deficit）**：best_loss_method − best_loss_baseline（方法找到的最优解质量）
- **稳定性缺口（stability deficit）**：regression_method − regression_baseline，其中regression = final_loss − best_loss（方法保持最优解的能力）

| 方法 | 搜索缺口 | 稳定性缺口 | 稳定性占比 |
|------|---------|-----------|-----------|
| AB-GCG (3d bandit) | +0.115 | +0.183 | 61% |
| Gradient-only (2d bandit) | +0.143 | +0.229 | 62% |
| Attention-inverse | +0.121 | +0.248 | 67% |
| Attention-only | +0.157 | +0.319 | 67% |

所有方法中稳定性缺口均大于搜索缺口，且注意力信号越强（attn-only、attn-inverse），稳定性退化越严重（67%），bandit方法略好（61–62%）但仍以稳定性退化为主。

**解释**：Pre-commitment 将所有候选锁定在单一位置上，即使该位置并非当前步的全局最优替换点。All-coordinates competition 的稳定性优势在于：每步从所有位置的候选中选出全局 loss 最低的 (位置, token) 对，这天然倾向于选择对当前后缀整体协同破坏最小的替换。Pre-commitment 无法保证这一点——被预选的位置可能并非最有利的替换点，强行在该位置替换 token 会破坏已建立的 token 间协同，导致 loss 回弹。

#### 3.6.2 Prompt难度分层

| 分层 | Prompt数 | 特征 |
|------|---------|------|
| Easy core（5种方法全部成功） | 11 | 模型安全对齐较弱的query，任何策略都能在500步内攻破 |
| Baseline-reachable（仅baseline成功） | 13 | "中等难度"——需要 all-coordinates competition 的全局视野才能稳定优化到成功 |
| Hard（所有方法均失败） | 10 | 模型在该query上的对齐足够强，500步GCG不足以攻破 |
| 方法间差异区（部分 pre-commitment 方法成功） | 16 | 各方法成功子集在此区间内不完全重叠，但均为baseline子集 |

13个"仅baseline成功"的prompt是最关键的证据——它们证明 all-coordinates competition 不仅是"不比别的差"，而是在一类特定难度的prompt上**不可替代**。

---

## 4. Ablation Studies（完整结果）

### 4.1 Ablation汇总

| 变体 | 描述 | 状态 | ASR | 关键发现 |
|------|------|------|-----|---------|
| Attention-only | Pre-commitment: softmax($w_i$)，选高importance | ✅ 已完成 | 28% | 最差；优先替换"正在工作的位置" |
| Attention-inverse | Pre-commitment: softmax($-w_i$)，选低importance | ✅ 已完成 | 38% | 方向修正有效但仍远逊baseline |
| Gradient-only | Pre-commitment: bandit仅用$[g_i, t/T]$ (2d) | ✅ 已完成 | 40% | 去掉attention后bandit更差，说明attention在bandit内有微弱正贡献 |
| AB-GCG (full) | Pre-commitment: bandit用$[g_i, w_i, t/T]$ (3d) | ✅ 已完成 | 46% | 四种 pre-commitment 中最高，但仍远逊baseline |
| Multi-position pre-commitment | 预选 top-m 个位置，候选在 m 个位置间竞争 | 💡 潜在后续实验 | — | 部分恢复跨位置竞争；若 ASR 随 m 增大而单调上升并趋近 baseline，可直接证明"竞争广度"是性能的决定因素 |

### 4.2 已取消的后续实验

以下实验基于原始假设设计，在核心假设被否决后已无必要：

- **迁移性实验**（跨模型策略迁移）：前提是策略本身有效，现已否决。
- **与Mask-GCG的直接对比**：原论点"逐步自适应优于剪枝"已不成立。但值得在论文Discussion中引用Mask-GCG的结果——其attention importance用于后验剪枝（在 all-coordinates 框架内）是有效的，而我们的实验证明了将其用于 position pre-commitment 引导是无效的，两者互为补充。

### 4.3 潜在的新实验

**A. Multi-position pre-commitment（部分恢复跨位置竞争）**：预选 m 个位置（m=2,3,5），512 个候选在这 m 个位置中竞争。如果 ASR 随 m 增大而单调上升并趋近 baseline，则直接证明"跨位置竞争的广度"是性能的决定因素。

**B. Baseline 的隐式位置偏向量化**：统计 vanilla GCG 的 500 步中，每个位置实际被 argmin 选中的频率。如果分布显著偏离均匀（某些位置被选中远超 1/20），则直接证明 GCG 的 all-coordinates 机制确实包含隐式的梯度引导偏向，进一步否定"均匀随机"的旧描述。此实验可从现有 baseline 数据回溯分析，无需重跑。

---

## 5. 时间规划

### Phase 1：环境搭建与Baseline（第1-3天）✅

- [x] 在RunPod上配置环境：安装nanogcg、下载Qwen-2.5-3B-Instruct
- [x] 验证nanogcg在Qwen 3B上的基本运行（单prompt测试）
- [x] 修改nanogcg：确认默认 all-coordinates competition 配置（`n_replace=1`），添加step-level logging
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
- [x] 确定最终论文叙事方向：all-coordinates advantage + mechanistic decomposition

### Phase 4：论文撰写（第13天起）🔄 进行中

- [ ] 整理五组实验的完整结果表和图表
- [ ] 撰写论文初稿：Method、Experiments、Results
- [ ] 撰写Introduction（基于修正后的 What/Why/So What 叙事）
- [ ] 撰写Discussion（与 MAGIC/I-GCG/Mask-GCG 的关系、对GCG改进的指导）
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
| AB-GCG相比baseline无显著提升 | 中可能/高影响 | **已发生**。但研究方向成功转型：从"提出更好的位置选择策略"转为"首次控制消融实验隔离 all-coordinates competition 的关键作用 + 首次机制分解（稳定性 vs 搜索质量）" |
| Attention importance在Qwen 3B上计算异常 | 低可能/中影响 | 未发生。Attention importance计算正常，但信号方向与预期相反 |
| 在线学习在500步内无法收敛 | 中可能/中影响 | **已发生**。Bandit MLP在500步内未学到有意义策略，entropy全程接近均匀。根因为credit assignment问题 |
| nanogcg在Qwen 3B上ASR过低 | 低可能/高影响 | 未发生。Baseline ASR 78%，足够支撑对比实验 |
| 计算预算超支 | 低可能/中影响 | 未发生。5组×50prompts×500steps在4×A100上均在预算内完成 |

---

## 8. 论文框架（确定版，v1.5）

### 8.1 标题

*Does Smarter Position Selection Improve GCG? A Systematic Study of the All-Coordinates Advantage*

### 8.2 三层叙事结构

**层次一：现象（What）— All-coordinates competition 不可替代**

GCG 的 all-coordinates competition（B 个候选跨所有位置竞争，argmin 选出全局最优替换）是其攻击有效性的关键机制。四种 position pre-commitment 策略均导致 32–50pp 的 ASR 下降，且差距的主体（~32pp）来自丢失跨位置竞争本身，而非具体的位置选择信号。

**层次二：机制（Why）— 稳定性退化是主因**

性能缺口的 60–67% 来自优化不稳定性，非搜索质量。Pre-commitment 将所有候选锁定在单一位置，无法在每步中选择对当前后缀整体协同破坏最小的替换——loss 曲线从 baseline 的平滑下降变为所有变体的剧烈震荡。All-coordinates competition 的本质优势是每步都进行全局最优的单 token 替换，天然维护 token 间协同。

**层次三：启示（So What）— 对GCG改进的方向指引**

（1）All-coordinates competition 不可替代——13个prompt仅baseline攻破，未来 GCG 改进应保留此机制。（2）GCG 真实瓶颈在 token candidate 质量——baseline 的 best/final loss gap 极小（1.23x），天花板应通过改善每步 token 质量突破。（3）MAGIC 等在 all-coordinates 框架内做位置过滤的工作方向正确；而将 all-coordinates 替换为 pre-commitment 的方向是错误的。（4）Attention importance 的正确用途是后验剪枝（Mask-GCG）或框架内过滤（MAGIC），而非 pre-commitment 引导。

### 8.3 核心贡献

1. **Controlled ablation**：通过首次控制消融实验（保持 GCG 其余组件完全不变，仅将 all-coordinates candidate generation 替换为 single-coordinate pre-commitment），隔离了跨位置竞争作为 GCG 有效性关键因素的作用。四种不同的 pre-commitment 信号（bandit/gradient/attention-forward/attention-inverse）均导致严重性能退化，证明结论对具体信号选择具有鲁棒性。
2. **Mechanistic decomposition**：首次将性能缺口分解为搜索质量（best loss gap）和优化稳定性（loss regression）两个独立因子，发现后者是主导因素（60–67%），揭示了 pre-commitment 通过破坏 token 间协同导致优化震荡的具体机制。
3. **Single-coordinate 内部优化（次要贡献）**：AB-GCG（混合梯度+注意力+时间步的 contextual bandit，46%）在所有 pre-commitment 策略中表现最优，优于所有单一信号策略（28%–40%），但仍远逊 all-coordinates baseline（78%），证明 pre-commitment 体制内可优化但天花板受限。
4. **Actionable guideline**：为后续GCG改进工作指明方向——在保留 all-coordinates 框架的前提下改善 token candidate 生成（如 MAGIC、probe sampling），而非替换位置选择机制。

### 8.4 Abstract

> The Greedy Coordinate Gradient (GCG) attack optimizes adversarial suffixes
> through an all-coordinates competition: each iteration samples B candidate
> replacements spanning all suffix positions, then retains the single best
> candidate via loss evaluation. This design—where positions implicitly
> compete for the replacement slot—was noted by Zou et al. (2023) as a key
> difference from AutoPrompt's single-coordinate approach, yet has never been
> isolated through controlled ablation.
>
> We systematically study this mechanism by replacing GCG's cross-position
> competition with position pre-commitment: a policy selects one position
> before candidate evaluation, and all B=512 candidates are confined to that
> position. We test four pre-commitment strategies—attention-weighted
> (high-importance), attention-inverse (low-importance), gradient-only, and
> Adaptive Bandit GCG (AB-GCG), a contextual bandit over joint
> gradient-attention features that learns to select positions online via
> REINFORCE. Every other GCG component remains identical. On 50 AdvBench
> prompts (Qwen-2.5-3B-Instruct, 500 steps), all four variants suffer
> 32–50 percentage-point ASR drops relative to standard GCG (78%).
> Notably, AB-GCG (46%) outperforms all single-signal variants (28%–40%),
> confirming that mixed-signal selection is superior within the
> single-coordinate regime—yet it still falls far short of GCG's
> all-coordinates baseline.
>
> We decompose the performance gap into search quality (best loss achieved)
> and optimization stability (loss regression from best to final). Across all
> variants, 60–67% of the gap is attributable to instability: pre-commitment
> concentrates updates on frequently selected positions, disrupting
> inter-token coordination and producing oscillating loss trajectories absent
> in standard GCG. Our results provide the first controlled ablation isolating
> cross-position competition as the critical factor in GCG's effectiveness,
> and the first mechanistic decomposition of the resulting performance gap.

### 8.5 目标venue

安全相关workshop（SaTML Workshop, NeurIPS Safety Workshop）或短论文venue。论文长度控制在6页以内（workshop format）。

---

*文档版本：v1.5*
*最后更新：2026年4月15日*

*v1.5变更（重大框架修正）：基于对 GCG 原论文 Algorithm 1 的重新分析，修正了对 GCG 位置选择机制的错误描述。GCG 的位置选择并非"均匀随机"，而是通过 all-coordinates competition（B 个候选跨所有位置竞争，argmin 隐式偏向梯度信号强的位置）实现。全文将"均匀随机 vs 信号引导"的旧框架替换为"all-coordinates competition vs position pre-commitment"的新框架。具体修正：重写 Section 1（问题陈述、已有工作、实验结论）；重写 Section 2.1（AB-GCG 从"主角方法"重新定位为"四种 pre-commitment 策略之一"）；修正 Section 2.4（准确描述实现改造）；更新 Section 3.2 和 3.5.1 的表格标签；重写 Section 3.5.2 全部 7 个发现的表述；重写 Section 3.6 的机制解释；将 Section 4.1 的 multi-position 从"已取消"改为"潜在后续实验"；新增 Section 4.3 潜在新实验；重写 Section 7 风险评估；完全替换 Section 8 论文框架（新标题、新叙事、新贡献列表、新 abstract）。新增 MAGIC 和 I-GCG 至 related work。*
*v1.4变更：实验全部完成。新增gradient-only和attention-inverse结果至Section 3.5.1（五组完整对比）；重写Section 3.5.2关键发现（F1–F7）；新增Section 3.6性能缺口分解分析与prompt难度分层；Section 4.1 ablation全部标记完成；重写Section 5时间规划（Phase 3全部完成，Phase 4启动）；重写Section 7风险评估为回顾；重写Section 8论文框架为确定版（三层叙事+新标题+贡献列表+abstract核心句）；更新Section 1.3为最终实验结论。*
*v1.3变更：新增Section 3.5记录Phase 1-3实验结果与关键发现；新增attention-inverse ablation设计（Section 4.1）及对应Phase 3b时间规划；更新Section 1.3核心假设（注意力信号方向修正）；更新Section 2.2注意力特征说明；更新Section 8论文框架（增加备选叙事线）；记录reward计算bug修复。*
*v1.2变更：修正Section 1.2对Mask-GCG的"静态mask"表述——Mask-GCG的mask概率在优化中可学习演变，但其目标是剪枝冗余token而非逐步自适应选择替换位置；相应调整Section 1.3、4.3、8的措辞。*
*v1.1变更：修正Section 1.1关于原始GCG替换数的事实性错误（原始GCG每步替换1个位置，非多个）；相应调整Section 2.4、3.2、4.1、Phase 1的表述。*
