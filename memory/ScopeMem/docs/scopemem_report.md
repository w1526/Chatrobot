# ScopeMem

**论文题目**：ScopeMem: Session-Grounded Reflective Construction for Long-Term Conversational Memory  
**主题**：面向长期对话记忆的 session-grounded reflective construction 架构  

## 导读

本文的主线是：**长期对话记忆的难点不只是“存下来”，而是要把未来检索和回答会反复用到的推理提前存成可检索记录。** 围绕这条主线，全文按“问题 -> 方法 -> 架构 -> 结果 -> 局限”的顺序展开。

| 章节 | 要说明的问题 | 本文对应位置 |
|---|---|---|
| 背景 | 长期对话为什么不能只靠全文上下文、摘要或普通 RAG | 第 1 节 |
| 核心思想 | ScopeMem 为什么把可复用推理从 query-time 前移到 construction-time | 第 2 节 |
| 架构 | 三类 memory record 如何进入统一 memory bank，搜索阶段如何消费这些记录 | 第 3-4 节 |
| 实现 | 论文概念在项目代码中分别落在哪些模块 | 第 5 节 |
| 结果 | LOCOMO、LONGMEMEVAL-S 和消融实验分别证明什么 | 第 6-8 节 |
| 局限 | ScopeMem 的构建成本、窗口依赖、规则覆盖和隐私治理问题 | 第 9 节 |

阅读时可以抓住三个关键词：

- **保真**：session-level extraction 与 episodic chunks 尽量保留原始证据。
- **反思**：cross-session reflection 把分散事实整理成时间线、实体状态和稳定推断。
- **约束**：deterministic contracts 把时间、别名、集合/计数等检索约束显式写入 memory bank。

## 摘要

ScopeMem 研究长期对话智能体中的记忆构建与检索问答问题。长期对话历史通常跨越多个 session，相关证据可能分散在不同时间、不同说话人、不同事件更新和不同实体状态中。传统摘要式记忆或普通 RAG 往往把大量推理压力放到搜索阶段：每次提问时都需要重新做时间归一化、别名匹配、证据选择、状态更新判断和答案修复。ScopeMem 的核心观点是，这些可复用的推理不应全部留到 query-time，而应尽量前移到 construction-time。

ScopeMem 提出 session-grounded reflective construction 架构。系统首先从原始 session/window 中抽取 speaker-scoped atomic memories，并同步保存 source-like episodic chunks；随后用少量跨会话 reflection 生成稳定事实、推断、时间线、实体状态和多维链接；最后用本地确定性规则构建 temporal、alias、set/count 等 local contracts。搜索阶段基于统一 memory bank 进行本地 query routing、hybrid retrieval、contract injection、compact evidence packet 组装、answer generation 和 gated review。

实验上，ScopeMem 在 LOCOMO 四类别 1540 个问题上取得 **75.58% Acc、49.27% F1、42.54 Bleu**，并在 LONGMEMEVAL-S 上达到 **72.40% Acc**。消融实验显示，episodic chunks 是最大低成本收益点；reflection 与 contracts 进一步改善跨会话状态和结构化约束。

## 1. 研究背景

长期对话记忆是个人助手和交互式智能体的重要能力。一个长期运行的 agent 需要在历史对话中恢复用户事实、偏好、关系、计划、物品、视觉线索、时间变化和跨会话状态。由于 LLM 上下文窗口有限，直接把全部历史放入 prompt 不现实；而只做简单摘要又容易丢失未来问题需要的细节，例如姓名、数量、日期、关系变化、计划是否完成、偏好是否更新等。

现有 memory-augmented generation 方法通常把历史转化为外部记忆，再在问题到来时检索相关信息。问题在于，很多系统在构建阶段只保存“发生了什么”，但没有充分保存“未来检索和回答时应该如何使用这些信息”。因此，搜索阶段仍需反复调用 LLM 做 query expansion、证据筛选、时间解释、别名推断和答案修复。这既增加调用成本，也使检索和回答结果更不稳定。

ScopeMem 关注的核心问题是：**长期对话记忆系统应该在构建阶段保留多少原始上下文，并提前生成哪些搜索友好的结构化信息？** 论文的回答是：从 session 原始上下文中抽取原子记忆，保留 episodic evidence，再用稀疏反思和 deterministic contracts 把跨会话状态、时间约束、别名约束和集合/计数约束显式写入 memory bank。

## 2. 核心思想与贡献

ScopeMem 的核心思想可以概括为：

> 长期记忆不只要存储过去发生的事实，还要提前存储未来检索和答案构造所需的使用方式。

论文主要贡献包括三点。

第一，ScopeMem 提出 session-grounded memory construction。系统从原始 session/window 中抽取 atomic memories，而不是先把对话压缩成摘要再抽取；同时保存 episodic chunks，使原始 turn、speaker、时间戳、turn id 和 evidence line 能在搜索阶段被恢复。这一设计兼顾局部上下文完整性和 session/window 级并行构建效率。

第二，ScopeMem 引入 sparse reflective consolidation。系统在 session-level memories 已写入后，再对 memory bank 做少量跨会话 reflection，生成 canonical facts、high-confidence inferences、cross-session timelines、entity states 和 multi-dimensional links。这样，状态更新、计划变化、时间顺序和跨 session 依赖可以作为可检索记录显式存在。

第三，ScopeMem 将 deterministic local contracts 作为 construction/search 之间的接口。temporal-event contracts、commonsense-alias contracts 和 entity set/count contracts 不依赖额外 LLM 调用，而是由本地规则从已有 memory records 中生成。搜索阶段可以直接注入这些 contracts，降低每次提问时重复做时间、别名、集合和计数推理的需求。

为避免术语混乱，后文统一使用以下中英对应关系：

| 术语 | 含义 |
|---|---|
| construction-time | 记忆构建阶段，问题到来之前处理历史对话 |
| query-time / search-time | 在线提问阶段，根据问题检索证据并生成答案 |
| atomic memory | 从 session/window 中抽取出的自包含事实记忆 |
| episodic chunk | 保留原始 turn 级证据的片段，不额外调用 LLM |
| reflection record | 跨会话反思得到的稳定事实、推断、时间线或实体状态 |
| contract record | 本地规则生成的时间、别名、集合/计数等操作性约束 |
| memory bank | 由 session、reflection、contract 三类记录组成的统一检索库 |

## 3. 论文架构图

下图沿用论文中的原始架构图。

![ScopeMem 论文架构图](assets/scopemem_architecture_paper.png)

这张图信息量较大，建议按从左到右、从上到下的顺序读：

| 读图顺序 | 图中区域 | 重点 |
|---|---|---|
| 1 | 左侧 conversation history | 输入是同一用户的多 session 历史，证据分散在不同日期和对话中 |
| 2 | 蓝色 session-level construction | 每个 session/window 可并行处理；LLM 抽取 atomic memories，规则化保存 episodic chunks |
| 3 | 绿色 reflective consolidation | 少量跨会话 LLM reflection 生成 canonical、inference、timeline、entity-state、multi-link records |
| 4 | 黄色 contract construction | 本地规则生成 temporal、alias、set/count contracts，不额外增加 LLM reflection call |
| 5 | 紫色 shared memory bank | 三类记录共享同一 schema，并保留 content、metadata、embedding、provenance |
| 6 | 下方 search consumes stored records | 问题到来时，local routing 和 hybrid retrieval 直接消费 memory bank 中的事实与约束 |

因此，这张图最重要的不是某一个模块，而是两阶段分工：**construction stage 把历史转成可检索、可约束、可追溯的 memory bank；search stage 则用本地路由和证据包组装来回答问题。**

## 4. 方法架构

ScopeMem 将长期对话记忆系统拆分为 construction stage 和 search stage。Construction stage 只使用历史对话及其元数据，不使用未来问题或 gold answer；search stage 接收问题，从已构建 memory bank 中检索证据并生成答案。论文用如下形式描述系统：

```text
H = (S1, ..., ST)
M = G(H)
answer = A(q, M)
```

其中 `H` 是 temporally ordered conversation history，`G` 是 memory construction function，`A` 是 search and answering function。

两阶段职责可以概括如下：

| 阶段 | 输入 | 输出 | 关键目标 |
|---|---|---|---|
| Construction stage | 历史对话、speaker、时间戳、session metadata | `M_session`、`M_reflection`、`M_contract` | 在问题到来前保存事实、证据、状态和约束 |
| Search stage | 用户问题 `q` 与 memory bank `M` | answer 与 supporting evidence | 本地路由、混合检索、证据包组装、答案生成和风险复核 |

### 4.1 统一记忆记录

ScopeMem 中每条 memory record 可以表示为：

```text
m_j = (c_j, z_j, e_j, p_j)
```

含义如下：

| 字段 | 含义 |
|---|---|
| `c_j` | 自然语言记忆内容 |
| `z_j` | 结构化元数据，包括 source type、kind、topic、speaker、time anchor、confidence、contract fields 等 |
| `e_j` | embedding 表示，用于向量检索 |
| `p_j` | provenance，指向原始 session、turn 或 evidence line |

统一 memory bank 由三类记录组成：

```text
M = M_session ∪ M_reflection ∪ M_contract
```

这种统一 schema 是 ScopeMem 的关键工程设计。无论记录来自 LLM session extraction、reflection prompt，还是 deterministic contract builder，最终都写入同一套 JSONL + vector index 存储，并在搜索阶段被统一检索、过滤和组装。

### 4.2 Session-level Memory Construction

Session-level construction 负责构建 `M_session`。系统将对话按 `session_key` 和窗口大小拆分为 bounded windows，每个 window 独立进入 LLM session extractor。抽取结果包括 profile、preference、relation、episode、plan、artifact 等 atomic memories。

同时，系统对原始 turn 执行 episodic chunking。Episodic chunks 不需要额外 LLM 调用，主要保存如下信息：

| 信息 | 作用 |
|---|---|
| speaker | 保持 speaker-scoped memory ownership |
| timestamp / time anchor | 支持时间问题和状态更新判断 |
| session key / dia id | 支持 provenance 与 evidence tracing |
| raw wording / evidence line | 保留原始证据，减少抽取式摘要造成的信息损失 |
| visual hint | 支持与图片、视觉观察相关的问题 |

这一层的目标不是做重度跨会话推理，而是在每个 session/window 内尽可能保留可回答、可追溯、可并行构建的局部事实。

### 4.3 Reflective Consolidation

Reflective consolidation 负责构建 `M_reflection`。它不是从原始对话重新开始，而是读取已经规范化的 session memories，并在 conversation-level 生成更高层次的搜索友好记录。

论文中的 reflection families 包括：

| Reflection family | 功能 |
|---|---|
| canonical reflection | 合并重复出现的稳定事实，形成更检索友好的 canonical facts |
| inferential reflection | 在证据充分时生成高置信推断 |
| cross-session timeline | 暴露事件顺序、状态转移、计划结果和 resolved time anchors |
| entity-state reflection | 维护人、地点、项目、对象、偏好等实体的当前或稳定状态 |
| multi-dimensional reflection | 连接 identity、temporal、relational、preference、visual、artifact 等多维证据 |

这一步的意义在于让“跨 session 才能看清的状态”成为显式 memory records，而不是每次搜索时临时让 LLM 从多个证据片段中重新推断。

### 4.4 Contract Construction

Contract construction 负责构建 `M_contract`。与 reflection 不同，contracts 由本地规则生成，不增加 construction-stage LLM prompt。

| Contract family | 功能 |
|---|---|
| temporal-event contract | 归一化相对时间、事件日期、持续时间、计划结果和状态变化 |
| commonsense-alias contract | 在对话证据支持时连接别名、标题变体、表面形式和实体映射 |
| entity set/count contract | 显式保存集合成员、列表项和 countable groups |
| contradiction guard | 对否定、停止、替代、矛盾等 yes/no 风险问题提供辅助约束 |

Contracts 的特点是 operational，而不是 narrative。它们不是为了复述对话，而是为了告诉检索阶段：这个问题可能需要某个时间约束、别名约束、集合约束或风险检查。

### 4.5 Search and Answering

搜索阶段接收问题 `q`，先执行本地 intent routing，识别 temporal、list/count、yes/no、visual、open-domain、aggregation 等信号。随后系统构造 query variants，在两个 speaker 的 memory bank 中检索候选记录，并根据 intent 注入相关 contracts。

检索排序不是单纯依赖 embedding similarity，而是结合 metadata compatibility 和 source-family priority。论文形式化为：

```text
R(q) = TopK [ lambda * sim(q, e_j) + (1 - lambda) * psi(q, z_j) ]
```

其中 `sim(q, e_j)` 表示 query 与 memory embedding 的相似度，`psi(q, z_j)` 表示本地 metadata matching，包括 speaker、source type、contract type、time fields、alias、list/count cues 等。

检索结果不会作为松散 top-k 文本直接输入 answer LLM。系统会构造 compact evidence packet，包含 selected facts、episodic evidence、reflection records、local contracts 和 provenance。Answer LLM 基于该 packet 生成答案；review gate 只在高风险场景触发，例如 unsupported draft、contract violation、`N/A` 但存在证据、temporal/list-count/yes-no/contradiction 问题。

## 5. 项目实现对应关系

`other_paper/ScopeMem` 是对论文架构的工程化实现。核心 API 是 `ScopeMemory.from_config(config)`，对外提供 `add()`、`search()`、`answer()`、`reset()`、`close()` 和 `stats()`。

| 论文概念 | 实现位置 | 说明 |
|---|---|---|
| Public memory API | `src/scopemem/memory/core.py` | 组合 embedder、LLM client、repository、constructor、retriever、answerer |
| Session construction | `src/scopemem/memory/construction.py` | `normalize_messages()`、`session_windows()`、`_extract_window()`、`_episodic_memories()` |
| Reflection | `src/scopemem/memory/construction.py` | `_run_reflections()` 中的 `reflective_canonical`、`reflective_inference`、`cross_session_timeline` 等 stage |
| Local contracts | `src/scopemem/memory/contracts.py` | temporal-event、commonsense-alias、entity set/count、contradiction guard builders |
| Retrieval | `src/scopemem/memory/retrieval.py` | intent classification、query variants、contract injection、hybrid rerank |
| Answering | `src/scopemem/memory/answering.py` | 双 speaker search、local evidence selection、local answer refine、answer LLM、gated review |
| Prompts | `src/scopemem/memory/prompts.py` | session extraction、reflection、answer generation、review prompt |
| Configuration profiles | `src/scopemem/profiles.py`、`src/scopemem/configs/base.py` | `balanced`、`longmemeval_s`、`full` 三类 profile |
| Storage | `src/scopemem/storage/` | JSONL 持久化与 Qdrant/local vector index |
| Experiment runners | `src/scopemem/experiments/locomo/`、`src/scopemem/experiments/longmemeval/` | benchmark 数据转换、构建、回答、评分和汇总 |

三个主要 profile 的差异如下：

| Profile | 配置特点 | 主要用途 |
|---|---|---|
| `balanced` | 启用 episodic chunks、主要 reflection、本地 contracts、query variants、hybrid rerank、local refinement 和 review gate | LOCOMO 风格评测 |
| `longmemeval_s` | 保留 episodic chunks 与本地 contracts，关闭较重 reflection，启用 light aggregation | LONGMEMEVAL-S 风格评测 |
| `full` | 启用全部 reflection 和 search-ready contract/guard 开关 | 更完整但更重的配置 |

## 6. 实验设置

论文评测包含 LOCOMO 和 LONGMEMEVAL-S 两个长期记忆基准。

LOCOMO 评估 long-range conversational memory，问题类型包括 single-hop recall、multi-hop reasoning、temporal reasoning 和 open-domain inference。论文报告的完整 LOCOMO run 包含 10 个 conversations 和 1540 个 scored questions，评价指标包括 Bleu、token-level F1 和 LLM-judge Accuracy。

LONGMEMEVAL-S 评估扩展 user-assistant histories 上的长期交互式记忆能力。论文使用 LightMem released evaluation pipeline 和 metric computation standard 进行对比，ScopeMem 在相同评测协议下报告 accuracy。

实验中的重要边界是：gold answers 和 evaluation questions 不进入 memory construction。ScopeMem 的构建阶段只使用 conversation history 和 metadata，因此性能提升来自 memory representation 与 search organization，而不是提前看到 benchmark 问题或答案。

## 7. 实验结果

### 7.1 LOCOMO overall results

LOCOMO 总体结果是论文最核心的实验证据。ScopeMem 在 1540 个问题上取得最高 Bleu、F1 和 Accuracy，同时 construction-stage calls 低于 LightMem。

这一表格主要支撑一个结论：**ScopeMem 在 LOCOMO 上同时改善答案质量和 construction-stage call efficiency。**

| Method | Bleu | F1 | Acc | Calls |
|---|---:|---:|---:|---:|
| FullText | 30.93 | 41.86 | 61.22 | -- |
| NaiveRAG | 30.68 | 39.86 | 56.18 | -- |
| LangMem | 25.48 | 31.78 | 42.00 | 599.90 |
| A-MEM | 32.05 | 38.39 | 53.70 | 1175.40 |
| Mem0 | 22.90 | 29.71 | 60.32 | 916.10 |
| LightMem | 38.67 | 46.06 | 69.61 | 41.65 |
| ScopeMem | **42.54** | **49.27** | **75.58** | **32.20** |

与 LightMem 相比，ScopeMem 提升 5.97 accuracy points、3.21 F1 points 和 3.87 Bleu points。Calls 指 construction-stage LLM calls per conversation，不包含 answer generation 和 gated review。

### 7.2 LOCOMO category-wise results

类别结果显示，ScopeMem 的优势主要来自显式证据检索和答案表达质量。

| Category | ScopeMem 表现 | 对比解读 |
|---|---|---|
| Single-hop | 47.00 Bleu、52.90 F1、81.57 Acc | 三项均为表中最优，说明 speaker-scoped atomic memories 与 episodic evidence 对直接事实回忆有效 |
| Temporal | 45.82 Bleu、54.73 F1、67.29 Acc | F1 最优，但 Acc 低于 LightMem 的 71.96，说明时间问题仍存在 judge-sensitive failure cases |
| Multi-hop | 31.52 Bleu、38.94 F1、74.11 Acc | Bleu 与 F1 最优，Acc 强，但 Mem0 在该类 Acc 更高 |
| Open-domain | 24.79 Bleu、29.49 F1、55.21 Acc | Bleu 最优，但 FullText 的 F1 与 Acc 更高，说明 open-domain inference 仍是限制 |

这个结果说明 ScopeMem 对 conversation-grounded explicit evidence 特别有效。需要同时指出的是，temporal 和 open-domain 判断仍是主要难点：前者容易受时间粒度和状态更新影响，后者则更依赖开放域推断和外部常识。

### 7.3 LONGMEMEVAL-S results

LONGMEMEVAL-S 结果如下：

| Method | Acc | Input Tokens(k) | Output Tokens(k) | Total(k) | Calls | Runtime(s) |
|---|---:|---:|---:|---:|---:|---:|
| LightMem | 68.64 | **18.88** | **9.37** | **28.25** | **18.43** | 283.76 |
| ScopeMem | **72.40** | 146.03 | 34.35 | 180.38 | 47.18 | **211.21** |

ScopeMem 在 accuracy 上超过 LightMem，但 construction tokens 和 calls 更高。该结果应理解为：**ScopeMem 不是最低 token 的构建方案，而是用更充分的 session-grounded construction 换取更高准确率，并将一部分 search-time 推理前移到 memory construction。**

### 7.4 Ablation study

消融实验展示了 ScopeMem 各构建层的贡献。

这一组实验回答“到底是哪一层带来收益”。结论很清楚：episodic chunks 提供最大低成本收益，reflection 与 contracts 提供额外的稳定增益。

| Variant | Bleu | F1 | Acc | Calls | Tokens(k) |
|---|---:|---:|---:|---:|---:|
| session extraction only | 39.47 | 45.32 | 69.35 | **27.20** | **57.43** |
| + episodic chunks | 41.74 | 48.34 | 75.06 | **27.20** | **57.43** |
| + reflection | 41.87 | 48.89 | 75.26 | 32.20 | 199.88 |
| + contract | **42.54** | **49.27** | **75.58** | 32.20 | 199.88 |

消融结果有两个关键结论。

第一，episodic chunks 是最大低成本收益点。从 session extraction only 到 + episodic chunks，Acc 从 69.35% 提升到 75.06%，但 construction calls 和 tokens 不变。这说明保留原始证据片段能显著改善检索和回答。

第二，reflection 和 contracts 带来较小但稳定的增益。Reflection 增加 construction calls 和 tokens，用于生成跨会话状态与推断；contract 不增加额外 LLM 调用，却进一步提升 Bleu、F1 和 Acc，说明结构化本地约束对搜索阶段有帮助。

## 8. 方法分析

ScopeMem 的优势来自 construction/search 分工的改变。普通系统更倾向于在问题到来后动态推断“该查什么、哪些证据可信、时间怎么解释、别名如何映射”。ScopeMem 则在构建阶段提前写入 session evidence、cross-session state 和 local contracts，使 search stage 可以执行更确定的本地控制逻辑。

这种设计尤其适合长期对话问答中的三类问题。

| 问题类型 | ScopeMem 的对应机制 |
|---|---|
| 直接事实回忆 | speaker-scoped atomic memories + episodic chunks |
| 时间与状态更新 | cross-session timeline + temporal-event contracts |
| 列表、计数、别名 | entity set/count contracts + commonsense-alias contracts |

同时，ScopeMem 也有明确代价。Reflection 会增加 construction tokens；window-based construction 依赖窗口内上下文质量；deterministic contracts 的覆盖范围受规则设计限制；错误 reflection 或 unsupported alias 可能影响检索。因此，ScopeMem 更适合作为一种“高保真长期记忆构建框架”，而不是单纯追求最低构建 token 的轻量方案。

这一节可以概括为一句话：

> ScopeMem 的优势是把“每次问答都要临时判断的东西”变成“构建阶段提前写好的可检索记录”；代价是构建阶段更重，且反思和规则需要可靠校验。

## 9. 局限性

ScopeMem 的局限主要体现在四个方面。

第一，构建阶段成本仍然存在。虽然 ScopeMem 避免了 query-time 的固定 LLM query expansion 和 evidence selection，但 reflection 会显著增加 construction-stage token cost。在 LONGMEMEVAL-S 对比中，ScopeMem 的 construction tokens 高于 LightMem。

第二，session/window 切分会影响抽取质量。如果长 session 被切分后，指代、主题延续或延迟更新跨越窗口边界，session-level extractor 可能无法完整理解上下文。

第三，local contracts 的泛化能力依赖规则覆盖。当前实现中的 temporal、alias、set/count builders 更适合论文评测中的高频模式，实际部署中需要更完整的规则、校验和错误恢复机制。

第四，长期记忆系统需要更强的隐私与治理能力。记忆记录可能包含偏好、关系、位置、视觉观察和计划等敏感信息，实际应用必须配套 consent、retention limits、editing/deletion、access control 和 audit logging。

## 10. 结论

ScopeMem 提出了一种面向长期对话记忆的 session-grounded reflective construction 架构。它从原始 session 中抽取 speaker-scoped atomic memories，保留 source-like episodic chunks，再通过 sparse reflection 和 deterministic contracts 将跨会话状态、时间约束、别名映射、集合/计数结构写入统一 memory bank。搜索阶段利用这些记录进行本地路由、混合检索、证据包组装、答案生成和风险复核。

实验结果表明，ScopeMem 在 LOCOMO 四类别评测中取得 75.58% Acc、49.27% F1 和 42.54 Bleu，并在 LONGMEMEVAL-S 上取得 72.40% Acc。消融实验显示，episodic chunks 是最大低成本收益点，reflection 和 contracts 则进一步改善跨会话状态与结构化约束。论文的核心启示是：长期记忆系统的质量不仅取决于能否存储历史事实，更取决于存储记录能否直接支持未来检索和答案构造。
