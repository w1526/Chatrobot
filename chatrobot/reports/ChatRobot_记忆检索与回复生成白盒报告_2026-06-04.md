# ChatRobot 记忆检索与回复生成白盒报告

报告日期：2026-06-04  
代码范围：当前工作区 `/mnt/data4/wca/chatrobot_rebuild_workspace`  
重点文件：

- `chatrobot/cognitive_module/main.py`
- `chatrobot/cognitive_module/orchestration/chat_graph.py`
- `chatrobot/memory/memory_manager.py`
- `chatrobot/memory/scopemem_memory.py`
- `chatrobot/memory/memory_extractor.py`

## 1. 结论摘要

当前系统采用 `final_react` 图编排。记忆不是每轮强制检索，而是由决策中心按意图和文本特征判断是否进入 `memory_retriever`。

如果用户意图是 `memory_query`，回复生成前会优先尝试一条规则型“记忆快捷回答”；如果快捷回答没有产出，再把 `memory_retrieved` 压入 prompt，由 LLM 生成最终回复。

本次截图问题的根因是：

- 偏好类快捷回答把“喜欢什么”类问题当作宽泛偏好检索处理，之前检索 query 里还混入固定的音乐相关词。
- ScopeMem 服务层原本只按向量结果返回 preference，没有按“水果/食物/音乐/游戏”等问题领域过滤。
- 因此用户问“喜欢吃什么水果”，系统可能召回“喜欢听音乐”“喜欢玩游戏”，并被快捷回答直接拼进回复。

当前已补上两层约束：

- 服务层：`ScopeMemMemoryService.search_memory()` 对窄领域偏好问题做领域过滤。
- 回复层：`_answer_from_memory_if_possible()` 根据用户原问题生成领域化 query，并在拼答案前再次过滤领域。

## 2. 什么是“快捷回答”

这里的“快捷回答”指 `chatrobot/cognitive_module/orchestration/chat_graph.py` 中的：

```python
_answer_from_memory_if_possible()
```

它不是 LLM 生成，而是一段规则逻辑：

- 用户问“我是谁 / 我叫什么”时，检索姓名记忆，直接拼固定回复。
- 用户问“你知道我喜欢什么吗 / 我喜欢什么音乐 / 我喜欢吃什么”时，检索偏好记忆。
- 检索后用正则解析 `用户喜欢...`、`用户不喜欢...`，然后拼接固定回复。

调用点在 `_response_generator_node()`：

```python
if not state.get('response_draft') and state.get('intent') == 'memory_query':
    memory_answer = self._answer_from_memory_if_possible(...)
```

如果快捷回答返回了文本，系统会把它写入 `response_draft`，后面不会再走普通 LLM prompt 生成。

所以“快捷回答”的准确含义是：面向部分 `memory_query` 的规则型、模板化、非 LLM 回答路径。

## 3. 运行时入口与主链路

`main.py` 启动时通过 `bind_runtime` 把运行时依赖注入 `orchestration/chat_graph.py`，然后实例化：

```python
ChatGraph = _bind_chat_graph_runtime(_sys.modules[__name__])
chat_graph = ChatGraph()
```

因此当前真正运行的是：

```text
chatrobot/cognitive_module/orchestration/chat_graph.py
```

不是旧的：

```text
chatrobot/cognitive_module/graph.py
```

主链路如下：

| 环节 | 位置 | 行为 |
|---|---|---|
| 运行时绑定 | `main.py` | 导入 `bind_runtime`，实例化 `ChatGraph` |
| 初始化状态 | `orchestration/chat_graph.py::_init_run_state()` | 初始化 `memory_retrieved`、`memory_results`、`need_memory`、`memory_query`、`response_draft`、`final_response` |
| 决策中心 | `_llm_decision_center_node()` | 判断下一步是澄清、检索记忆、调用工具、高风险干预还是回复 |
| 记忆检索 | `_memory_retriever_node()` | 调后端 `search_memory()` 或 `retrieve_memory()` |
| 结果注入 | `_memory_result_injection_node()` | 将检索结果写入 `memory_results` |
| 回复生成 | `_response_generator_node()` | 先尝试快捷回答，再处理工具/高风险/失败草稿，最后才调用 LLM |

## 4. 记忆后端选择

兼容门面在：

```text
chatrobot/memory/memory_manager.py
```

核心逻辑：

```python
backend = os.getenv("MEMORY_BACKEND", "scopemem")
```

选择规则：

- `MEMORY_BACKEND=mem0`：使用旧的 `Mem0MemoryService`
- `MEMORY_BACKEND=scopemem`：使用 `ScopeMemMemoryService`
- 其他值或未设置：默认回落到 `scopemem`

当前 ScopeMem 适配器是：

```text
chatrobot/memory/scopemem_memory.py::ScopeMemMemoryService
```

它对外保留 Mem0 风格接口：

- `write_memory()`
- `search_memory()`
- `retrieve_memory()`
- `list_memories()`
- `delete_memory()`
- `health_check()`

## 5. 记忆写入链路

写入入口：

```python
ScopeMemMemoryService.write_memory(user_id, user_text, assistant_text, context)
```

写入前会先执行拒写判断：

```python
_reject_reason()
```

主要拒写规则：

- `intent == memory_query` 不写
- 问句不写
- 低价值文本不写
- 助手复述类文本不写
- ASR 错误不写
- 近期重复用户文本不写
- 天气、提醒、播放、新闻等短期动作不写
- 没有稳定记忆抽取结果不写

稳定记忆抽取由：

```python
MemoryExtractor.extract()
```

负责。其 LLM 抽取提示明确要求：

- 只保存身份、住址、家庭、健康、长期偏好、习惯、提醒偏好、沟通风格、长期目标等稳定事实。
- 不保存问题、命令、临时请求、天气、新闻、播放、讲故事、查询类任务。
- 不保存助手回复内容，除非用户原话明确表达。

如果通过过滤，最终写入 ScopeMem：

```python
self._scope.add(messages, user_id=uid, metadata=metadata, parallel=False)
```

## 6. 什么时候触发记忆检索

决策中心在 `_llm_decision_center_node()` 中判断：

```python
memory_requested = bool(
    state.get('intent') == 'memory_query'
    or self._should_retrieve_memory(text)
)
```

只有同时满足以下条件时，才会进入记忆检索：

- 非高风险干预
- 槽位完整，不需要澄清
- 是 `memory_query` 或 `_should_retrieve_memory(text)` 命中
- 当前还没有注入过记忆结果
- 未超过 `REACT_MAX_MEMORY_ROUNDS`

然后设置：

```python
next_action = 'retrieve_memory'
state['need_memory'] = True
state['memory_query'] = text
```

## 7. 普通记忆检索节点

检索节点：

```python
_memory_retriever_node()
```

它会再次确认是否需要记忆：

- `state['need_memory']`
- `intent == memory_query`
- `_looks_like_self_memory_lookup(query)`
- 包含“你还记得”“你记得”“我之前说过”“上次”“我的药”“我的习惯”等关键词

如果包含高风险词，如：

- 救命
- 胸口剧痛
- 胸口闷
- 呼吸困难
- 不想活了
- 想自杀

则跳过记忆检索，优先高风险干预。

检索调用逻辑：

```python
if hasattr(self._mem0, 'search_memory'):
    long_term = self._mem0.search_memory(query, limit=self._memory_top_k, user_id=session_id)
else:
    long_term = self._mem0.retrieve_memory(session_id, query, top_k=self._memory_top_k)
```

检索结果被包装成：

```python
memory_retrieved = {
    'long_term': long_term,
    'short_term': short_term,
    'memory_context': memory_context,
    'conflicts': conflicts,
    'summary': summary,
}
```

同时写入：

- `state['memory_retrieved']`
- `state['memory_context']`
- `state['memory_conflicts']`
- `state['memory_results']`
- `state['memory']`

## 8. ScopeMem 检索实现

ScopeMem 服务层检索入口：

```python
ScopeMemMemoryService.search_memory(query, limit, user_id)
```

当前流程：

1. 取 query。
2. 计算 `final_limit`。
3. 扩大候选数：

```python
search_limit = max(final_limit, min(50, final_limit * 3), 12)
```

4. 调用 ScopeMem 原生检索：

```python
self._scope.search(q, user_id=uid, top_k=search_limit)
```

5. 将 ScopeMem record 转成统一结构：

```python
_convert_record()
```

输出字段包括：

- `id`
- `memory_id`
- `user_id`
- `content`
- `memory_type`
- `score`
- `metadata`
- `created_at`
- `updated_at`
- `importance`

6. 执行偏好领域过滤：

```python
_preference_matches_query_domain(q, row)
```

7. 执行冲突标记：

```python
_mark_conflicts()
```

8. 截断到 `final_limit`。

## 9. 偏好领域过滤

当前规则会把偏好问题分成以下领域：

| 领域 | 触发词示例 |
|---|---|
| fruit | 水果、苹果、香蕉、梨、橘子、橙子、葡萄、西瓜、草莓、芒果等 |
| food | 吃、爱吃、口味、饭、菜、火锅、面、粥、肉、鱼、甜食、清淡等 |
| drink | 喝、饮料、茶、咖啡、牛奶、豆浆、水、酒 |
| music | 音乐、歌、歌曲、唱歌、听歌、听音乐、川剧、京剧、戏曲 |
| game | 游戏、玩游戏、手游、棋牌、麻将、象棋 |

如果用户问：

```text
那你知道我喜欢吃什么水果吗
```

query domain 会识别为：

```text
fruit
```

那么以下记忆会被过滤掉：

```text
用户喜欢听音乐
用户喜欢玩游戏
```

只有同属 fruit 或 food 的偏好记忆才会保留，例如：

```text
用户喜欢苹果
用户喜欢吃香蕉
```

## 10. 回复生成机制

回复生成入口：

```python
_response_generator_node()
```

优先级如下：

1. `memory_query`：先尝试 `_answer_from_memory_if_possible()`。
2. 如果有提醒工具结果，直接用提醒提示。
3. 如果是高风险干预，使用高风险文案。
4. 如果工具结果有 `fact_answer`，直接使用事实答案。
5. 如果工具失败或不可答，生成“不乱说”的失败提示。
6. 如果记忆检索失败或空结果，生成对应记忆提示。
7. 如果以上都没有，构造 prompt 调 LLM。

普通 LLM prompt 构造函数：

```python
_build_prompt()
```

它会将 `memory_retrieved` 压缩成：

```text
记忆检索 (E): ...
```

并在 prompt 中加入硬性规则：

- 只能使用记忆检索中明确存在的信息。
- 记忆为空时自然说明目前还没记住这方面信息。
- 若记忆标记冲突，需请用户确认，不要输出互相矛盾的结论。
- 健康状态记忆只用于关怀提醒，不能作医疗诊断。

## 11. 快捷回答的具体规则

快捷回答函数：

```python
_answer_from_memory_if_possible(session_id, user_text)
```

### 11.1 身份问题

命中示例：

- 你知道我是谁
- 我是谁
- 我叫什么
- 你记得我的名字

检索 query：

```text
姓名 名字 我是谁
```

解析规则：

```python
用户(?:姓名是|叫)(...)
```

返回示例：

```text
我记得，你是王大爷。
```

### 11.2 偏好问题

命中示例：

- 我喜欢什么
- 我喜欢做什么
- 我喜欢吃什么
- 我喜欢什么音乐
- 你知道我喜欢什么
- 你知道我喜欢做什么
- 你记得我的爱好

当前会先识别用户问题领域：

- fruit
- food
- drink
- music
- game
- 空领域，即宽泛偏好

然后生成领域化 query，例如：

```text
那你知道我喜欢吃什么水果吗 喜欢 不喜欢 讨厌 水果 苹果 香蕉 橙子 葡萄 西瓜
```

检索后还会在拼答案前再次过滤：

```python
if domain and domain not in _content_domains(line):
    continue
```

如果是水果问题但没有水果记忆，返回：

```text
我现在还没有记住你喜欢吃哪种水果，你可以告诉我，我会记下来。
```

## 12. 本次问题复盘

用户问题：

```text
那你知道我喜欢吃什么水果吗
```

错误回答：

```text
我记得你喜欢听音乐，也喜欢玩游戏。
```

白盒原因：

1. 系统将“喜欢吃什么水果”归入偏好查询。
2. 偏好快捷回答检索范围过宽，曾混入固定音乐检索词。
3. 服务层只返回向量召回结果，没有按水果领域过滤 preference。
4. 快捷回答将召回到的“用户喜欢听音乐”“用户喜欢玩游戏”解析成 likes。
5. 因为快捷回答优先级高，所以直接写入 `response_draft`，绕过 LLM prompt 的进一步约束。

## 13. 当前修复点

### 13.1 服务层修复

文件：

```text
chatrobot/memory/scopemem_memory.py
```

新增：

- `_preference_query_domain()`
- `_preference_content_domains()`
- `_preference_matches_query_domain()`

效果：

- 窄领域偏好问题只保留同领域记忆。
- “水果”问题不会再返回“音乐/游戏”偏好。

### 13.2 回复层修复

文件：

```text
chatrobot/cognitive_module/orchestration/chat_graph.py
```

修改：

- `_answer_from_memory_if_possible()` 不再对偏好问题使用固定宽泛 query。
- 根据用户原问题生成领域化 query。
- 拼答案前再次做领域过滤。
- 水果问题没有命中时，返回明确的“还没有记住你喜欢吃哪种水果”。

## 14. 验证记录

已通过：

```bash
python3 -m pytest chatrobot/tests/test_scopemem_integration.py
```

结果：

```text
7 passed
```

已通过：

```bash
python3 -m pytest chatrobot/tests/test_memory.py -k "memory_query or preference or scopemem or memory_manager"
```

结果：

```text
15 passed, 63 deselected
```

已通过：

```bash
python3 -m py_compile chatrobot/memory/scopemem_memory.py chatrobot/cognitive_module/orchestration/chat_graph.py
```

完整 `test_memory.py` 结果：

```text
74 passed, 4 failed
```

4 个失败集中在 Tavily、天气、健康搜索相关路径，和本次记忆检索/偏好快捷回答改动没有直接代码交集。

## 15. 当前风险

### 15.1 领域词表覆盖有限

当前领域识别是规则词表，不是完整语义分类。比如“榴莲”“山竹”“车厘子”等词如果未加入词表，可能无法识别为水果。

建议：把领域词表抽成共享配置，并持续补充同义词和口语说法。

### 15.2 规则重复

目前服务层 `scopemem_memory.py` 和回复层 `chat_graph.py` 各自维护了一套领域判断。

建议：抽出统一模块，例如：

```text
memory/query_classifier.py
```

由服务层和回复层共同调用，避免规则漂移。

### 15.3 Prompt 约束不是根治手段

普通 LLM 路线虽然要求“只能使用检索中明确存在的信息”，但如果检索结果本身混入不相关记忆，LLM 仍可能误用。

建议：优先保证检索结果相关，再用 prompt 做最后约束。

### 15.4 快捷回答需要继续收敛

快捷回答优先级很高，一旦返回文本就绕过 LLM。因此它必须比普通 LLM 路线更保守。

建议：

- 对窄问题宁可回答“还没记住”，不要输出跨领域偏好。
- 对宽泛问题可以返回多种偏好，但需要保持冲突检测。
- 所有新增快捷回答都必须有回归测试。

## 16. 建议后续改造

1. 建立统一 `MemoryQueryClassifier`，输出：
   - `query_type`
   - `domain`
   - `polarity`
   - `target_memory_types`
   - `strictness`
2. 检索层支持结构化过滤，例如：
   - `memory_type=preference`
   - `domain=fruit`
   - `polarity=positive`
3. 写入时给 preference 增加结构化 metadata：
   - `preference_domain`
   - `preference_object`
   - `polarity`
4. 快捷回答只消费结构化字段，减少正则解析正文。
5. 对以下问题建立固定回归集：
   - 你知道我喜欢吃什么水果吗
   - 你知道我喜欢什么音乐吗
   - 你知道我喜欢玩什么吗
   - 你知道我不喜欢吃什么吗
   - 你知道我的爱好吗
   - 你知道我是谁吗

## 17. 最终判断

当前记忆系统已经具备：

- 写入前过滤短期任务和问句
- ScopeMem 后端检索
- 图状态中的记忆结果注入
- 记忆查询快捷回答
- LLM prompt 中的记忆使用规则
- 偏好冲突检测
- 窄领域偏好过滤

但系统仍处于“规则 + 向量检索 + prompt 约束”的混合阶段。最需要继续白盒化的是偏好类记忆的结构化表示和统一查询分类，否则未来还可能在“吃/喝/听/玩/看”等细分问题上出现跨领域召回。
