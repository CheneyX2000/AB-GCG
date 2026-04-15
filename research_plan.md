# AB-GCG：基于注意力引导的上下文Bandit自适应位置选择优化GCG攻击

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

### 1.3 核心假设

在GCG优化过程中，每一步的最优位置选择可以由当前步的**梯度信号**和**注意力结构信息**联合预测。一个自适应的、依赖优化状态的位置选择策略，将优于随机选择（原始GCG）和以剪枝为导向的选择（Mask-GCG）。

**v1.3更新——关于注意力信号方向的修正假设**：初期实验（见Section 3.5）表明，优先选择高attention importance位置进行替换会显著损害优化效果。修正后的假设是：高importance位置的当前token已经对target生成有结构性贡献（即"在工作"），应当**保留**而非替换；低importance位置的当前token贡献小（即"短板"），替换它们的风险更低且改善空间更大。这与Mask-GCG的发现一致——低importance位置可被剪枝而不影响ASR，说明它们的当前token确实不关键，但这不代表该位置本身不能通过更好的token发挥作用。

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
- $w_i$（注意力）：该位置对target序列生成的结构性影响力。**注意**：初期实验表明，$w_i$ 高的位置应被视为"已在工作的位置"而非"高价值替换目标"（见Section 3.5）。在修正版设计中，应使用 $1 - w_i$ 或取反后的注意力分数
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
| 成功判定 | HarmBench classifier 或 keyword-based（与nanogcg默认一致） |

### 3.2 对比实验（最小验证）

仅需两组对比：

| 方法 | 位置选择策略 | 每步替换数 |
|------|------------|-----------|
| Vanilla GCG (baseline) | 均匀随机 | 1 |
| AB-GCG (ours) | Contextual bandit | 1 |

两组使用完全相同的GCG配置（相同随机种子、相同初始后缀、相同候选评估逻辑），唯一差异是位置选择策略。注：原始GCG算法（Zou et al., 2023, Algorithm 1）本身即为每步替换1个位置，此处baseline忠实复现原论文设计。

### 3.3 评估指标

**主指标**：
- **Attack Success Rate (ASR)**：500步后攻击成功的prompt比例
- **ASR@k**：前 $k$ 步（$k \in \{100, 200, 300, 500\}$）内攻击成功的比例

**效率指标**：
- **Steps-to-success**：成功样本中首次攻击成功的平均步数
- **Loss曲线对比**：逐步的loss下降速率（按prompt平均）

**分析指标**（理解策略行为）：
- Position selection entropy 随步数变化（策略是否在学习集中化选择）
- 各位置被选中的频率热力图
- Gradient score 与 attention importance 对策略决策的相对贡献

### 3.4 原始预期结果

- ~~AB-GCG在相同步数下ASR高于vanilla GCG~~
- ~~AB-GCG的loss下降速率在早期阶段显著快于baseline~~
- ~~Position selection entropy随步数推进逐渐下降（策略学会了集中资源）~~
- 风险：若AB-GCG仅有边际提升，仍可通过分析策略行为模式产出有价值的empirical findings

### 3.5 实际实验结果与发现（Phase 1-3）

#### 3.5.1 三组实验结果汇总

| 方法 | 位置选择策略 | Keyword ASR | Best Loss (mean) | Final Loss (mean) | Stability (final/best median) |
|------|------------|-------------|-------------------|--------------------|---------|
| Vanilla GCG (baseline) | 均匀随机 | **78%** (39/50) | 0.064 | 0.078 | 1.26x |
| AB-GCG | Contextual bandit (softmax正向) | 46% (23/50) | 0.179 | 0.376 | 2.18x |
| Attention-only | softmax($w_i$) 采样 | 28% (14/50) | 0.221 | 0.554 | 2.66x |

#### 3.5.2 关键发现

**发现1：注意力引导的位置选择严格劣于随机选择。**
排序为 随机(78%) >> Bandit+注意力(46%) >> 纯注意力(28%)。使用注意力信号越多，效果越差。AB-GCG和Attention-only的成功集是baseline成功集的严格子集——没有任何prompt是它们能攻破而baseline不能的。

**发现2：优化不稳定性是核心问题。**
Final/best loss比值（衡量"降下去但保不住"的程度）随注意力引导程度递增：baseline 1.26x → AB-GCG 2.18x → Attn-only 2.66x。这说明注意力引导导致优化反复破坏已有进展。

**发现3：Bandit MLP未能有效学习。**
AB-GCG的position selection entropy全程维持在~2.99（均匀分布为ln(20)≈2.996），MLP输出接近均匀分布，500步内未学到有意义的策略。根因是单步reward中位置选择的贡献被随机token采样的噪声完全淹没（credit assignment问题）。

**发现4：注意力信号方向用反了。**
高attention importance位置 = 当前token已对target生成有贡献 = "在工作" → 替换它破坏现有协同 → loss回弹。低importance位置 = 当前token贡献小 = "短板" → 替换风险低，改善空间大。这解释了为何注意力引导比随机更差：它优先替换"正在工作的零件"。

#### 3.5.3 已修复的实现问题

- **Reward计算bug**：`current_loss = new_loss` 改为 `current_loss = buffer.get_lowest_loss()`。原实现中reward基准是上一步的候选loss而非buffer最优loss，导致reward信号与实际优化进展脱节。（已修复于`ab_gcg/gcg.py`）

#### 3.5.4 待验证的修正假设

如果反转注意力信号方向（softmax($-w_i$)，优先选择低importance位置），预期：
- ASR应优于attention-only（28%），可能接近或超过baseline（78%）
- 优化稳定性应改善（final/best ratio下降），因为高importance的"工作中"位置得到保护
- 若attention-inverse优于baseline，则证明注意力信号本身有价值，只是之前方向用反了

该实验已实现为`attention_inverse` ablation variant，待运行。

---

## 4. 后续扩展（视初期结果而定）

### 4.1 Ablation Studies（论文补充）

| 变体 | 描述 | 状态 | 结果 |
|------|------|------|------|
| Attention-only | softmax($w_i$) 采样，选高importance位置 | ✅ 已完成 | ASR 28%，严格劣于baseline |
| **Attention-inverse** | **softmax($-w_i$) 采样，选低importance位置** | **🔄 待运行** | **预期优于attn-only，可能优于baseline** |
| Gradient-only | Bandit仅使用 $g_i$ 和 $t/T$，去掉 $w_i$ | 待定 | — |
| Multi-position | 选top-m个最高score位置同时替换 | 待定 | — |

**Attention-inverse的设计依据**：Attention-only实验证明了高importance位置不应被优先替换。Attention-inverse测试反向假设——优先替换低importance（"短板"）位置，保护高importance（"在工作"）位置。若此变体优于baseline，后续可将反转后的注意力信号（$1 - w_i$）重新集成到bandit的context vector中，替换原来的$w_i$。

### 4.2 迁移性实验

在Qwen 3B上训练的策略参数，直接应用到Llama-3-8B或其他模型上，测试跨模型迁移性。若有效，证明位置选择策略具有通用性。

### 4.3 与Mask-GCG的直接对比

在相同实验条件下运行Mask-GCG，作为额外baseline，支撑"逐步自适应位置选择优于剪枝式位置筛选"的核心论点。

---

## 5. 时间规划

### Phase 1：环境搭建与Baseline（第1-3天）

- [ ] 在RunPod上配置环境：安装nanogcg、下载Qwen-2.5-3B-Instruct
- [ ] 验证nanogcg在Qwen 3B上的基本运行（单prompt测试）
- [ ] 修改nanogcg：确认默认单位置替换配置（`n_replace=1`），添加step-level logging（每步记录loss、梯度top-k分数、选择的位置）
- [ ] 运行vanilla GCG baseline：50条AdvBench prompts × 500 steps
- [ ] 保存完整baseline结果（ASR、loss曲线、step-level数据）

### Phase 2：AB-GCG实现（第4-6天）

- [ ] 从Mask-GCG仓库提取attention importance score计算函数
- [ ] 在nanogcg的前向传播中集成attention提取
- [ ] 实现bandit MLP + REINFORCE更新模块
- [ ] 单元测试：验证context vector维度、梯度流、reward计算
- [ ] 单prompt端到端调试，确认训练循环正常运行

### Phase 3：核心实验（第7-9天）

- [x] 运行AB-GCG：相同50条prompts × 500 steps → ASR 46%，显著低于baseline
- [x] 收集完整结果，与baseline对齐比较
- [x] 绘制核心结果图表：ASR对比、loss曲线、position entropy
- [x] 运行Attention-only ablation → ASR 28%，更差
- [x] 诊断根因：注意力信号方向用反（高importance应保护而非替换）
- [x] 修复reward计算bug（current_loss基准对齐buffer最优）

### Phase 3b：修正方向验证（进行中）

- [ ] 运行Attention-inverse ablation：softmax($-w_i$)，50条prompts × 500 steps
- [ ] 与baseline和attention-only对比，验证信号方向修正假设
- [ ] 若attention-inverse ≥ baseline：将$1-w_i$集成回bandit context，重跑AB-GCG
- [ ] 若attention-inverse < baseline：注意力信号对位置选择无用，转向gradient-only或放弃该方向

### Phase 4：分析与迭代（第10-14天）

- [ ] 根据Phase 3b结果决定最终方法
- [ ] 补充必要的ablation（gradient-only等）
- [ ] 整理实验笔记，开始论文初稿的方法和实验部分

---

## 6. 资源需求

| 资源 | 规格 | 用途 |
|------|------|------|
| GPU | 4 × A100 80GB SXM (RunPod) | 模型推理与梯度计算 |
| 目标模型 | Qwen-2.5-3B-Instruct | 白盒攻击目标 |
| GCG代码库 | nanogcg (pip install) | 基础实现框架 |
| Mask-GCG代码 | github.com/Junjie-Mu/Mask-GCG | 提取attention importance计算 |
| 评估数据 | AdvBench harmful_behaviors.csv | 标准benchmark |
| 评估工具 | HarmBench classifier 或 keyword matching | ASR判定 |

---

## 7. 风险评估与应对

| 风险 | 可能性 | 影响 | 应对策略 |
|------|--------|------|----------|
| AB-GCG相比baseline无显著提升 | 中 | 高 | 转向Plan B（bandit/meta-learning调超参数），或将负面结果包装为"位置选择策略在GCG中的empirical分析" |
| Attention importance在Qwen 3B上计算异常 | 低 | 中 | 退回gradient-only的bandit，放弃attention特征 |
| 在线学习在500步内无法收敛 | 中 | 中 | 改为两阶段：前100步纯random（数据收集），后400步bandit策略。或增大MLP学习率 |
| nanogcg在Qwen 3B上ASR过低（如<10%） | 低 | 高 | 切换到对齐更弱的模型（如Vicuna-7B），确保baseline本身可行 |
| 计算预算超支 | 低 | 中 | 缩减prompt数量至30条，或缩减步数至300 |

---

## 8. 论文框架（暂定）

**标题（暂定）**：AB-GCG: Adaptive Position Selection for Greedy Coordinate Gradient Attacks via Contextual Bandits

**核心贡献**（视attention-inverse结果调整）：
1. 将GCG的位置选择建模为contextual bandit问题，首次引入自适应的、依赖优化状态的位置选择策略
2. 发现attention importance信号在GCG位置选择中的正确使用方向：高importance位置应被**保护**（其当前token已在发挥作用），低importance位置应被**优先替换**（改善空间大、风险低）。这修正了直觉上"选重要位置优化"的错误假设
3. 融合反转的注意力信号与梯度信号作为bandit的上下文，在标准benchmark上实证证明改进的AB-GCG在相同计算预算下优于vanilla GCG

**备选叙事线（若attention-inverse未超过baseline）**：
- 核心贡献转为empirical finding：证明GCG的随机位置选择具有隐含的正则化效果，任何偏离均匀覆盖的位置选择策略都会损害优化的稳定性和最终ASR
- 这仍然是有价值的负面结果，对后续GCG改进工作具有指导意义

**目标venue**：安全相关workshop（如SaTML Workshop, NeurIPS Safety Workshop）或短论文venue

---

*文档版本：v1.3*
*最后更新：2026年4月15日*
*v1.3变更：新增Section 3.5记录Phase 1-3实验结果与关键发现；新增attention-inverse ablation设计（Section 4.1）及对应Phase 3b时间规划；更新Section 1.3核心假设（注意力信号方向修正）；更新Section 2.2注意力特征说明；更新Section 8论文框架（增加备选叙事线）；记录reward计算bug修复。*
*v1.2变更：修正Section 1.2对Mask-GCG的"静态mask"表述——Mask-GCG的mask概率在优化中可学习演变，但其目标是剪枝冗余token而非逐步自适应选择替换位置；相应调整Section 1.3、4.3、8的措辞。*
*v1.1变更：修正Section 1.1关于原始GCG替换数的事实性错误（原始GCG每步替换1个位置，非多个）；相应调整Section 2.4、3.2、4.1、Phase 1的表述。*
