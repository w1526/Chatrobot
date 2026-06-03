# 小规模 LLM 意图识别 + 槽位提取修复报告

日期：2026-05-12

## 1. 修改文件

本次与 LLM prompt / 意图槽位合同相关的主要改动文件：

- `cognitive_module/intent_contract.py`
- `cognitive_module/main.py`
- `cognitive_module/intent.py`
- `cognitive_module/intent_slot/__init__.py`
- `cognitive_module/intent_slot/schemas.py`
- `cognitive_module/intent_slot/slot_rules.py`
- `tests/test_memory.py`

其中 `intent_contract.py` 是新的固定合同与校验中枢，`main.py` 负责接入路由与诊断接口，`intent_slot/*` 负责兼容旧导入。

## 2. 固定意图集合

LLM 只能从以下 9 个 intent 中选择一个：

`greeting`
`weather_query`
`reminder_create`
`health_consult`
`content_request`
`memory_update`
`memory_query`
`cancel`
`chat`

如果不确定，必须输出 `chat`。禁止生成其他 intent 名称。

## 3. 槽位 Schema

### greeting
- required_slots: `[]`
- optional_slots: `[]`

### weather_query
- required_slots: `["city"]`
- optional_slots: `["date"]`

### reminder_create
- required_slots: `["reminder_content", "time"]`
- optional_slots: `["date"]`

### health_consult
- required_slots: `["symptom"]`
- optional_slots: `["duration", "severity"]`

### content_request
- required_slots: `["content_type"]`
- optional_slots: `["mood", "topic", "style"]`

### memory_update
- required_slots: `[]`
- optional_slots: `["memory_type", "content"]`

### memory_query
- required_slots: `["query_type"]`
- optional_slots: `["target"]`

### cancel
- required_slots: `[]`
- optional_slots: `[]`

### chat
- required_slots: `[]`
- optional_slots: `[]`

## 4. LLM 输出 JSON 格式

系统 prompt 要求模型只输出严格 JSON，结构固定为：

```json
{
  "intent": "weather_query",
  "confidence": 0.92,
  "utterance_type": "request",
  "slots": {
    "city": "上海",
    "date": "today"
  },
  "missing_slots": [],
  "requires_clarification": false,
  "should_execute_action": true,
  "should_write_memory": false,
  "memory_candidates": [],
  "normalized_text": "查询上海今天的天气"
}
```

## 5. 校验方式

校验链路在 `cognitive_module/intent_contract.py` 中完成，核心步骤如下：

1. 先解析 JSON。
2. 校验 `intent` 是否在固定枚举内。
3. 校验 `utterance_type` 是否在固定枚举内。
4. 按 schema 重新计算 `missing_slots`。
5. 重新派生 `requires_clarification`、`should_execute_action`、`should_write_memory`。
6. 若 intent 非法，归一化为 `chat`。
7. 若字段缺失，补默认值。
8. 若 LLM 失败、JSON 失败、低置信度或边界冲突，走规则兜底。

另外，DashScope/Qwen3 的非流式结构化输出调用已显式设置：

```json
{
  "enable_thinking": false
}
```

## 6. utterance_type 与 request / statement 区分

系统 prompt 明确要求区分：

- `statement`：陈述事实、偏好、习惯、个人信息，通常进 `memory_update`
- `request`：请求机器人执行动作，通常进 action 路由
- `answer`：补全上一轮 pending clarification
- `cancel`：取消当前任务
- `greeting`：问候
- `unknown`：无法判断

重点边界已写入 prompt：

- `我喜欢舒缓的音乐` -> `statement + memory_update`
- `给我放一首舒缓的音乐` -> `request + content_request`
- `我住在上海` -> `statement + memory_update`
- `上海天气怎么样` -> `request + weather_query`

## 7. pending clarification 传入方式

当前轮如果有 pending clarification，会以结构化对象传给小模型，包含：

```json
{
  "intent": "weather_query",
  "missing_slots": ["city"],
  "filled_slots": {
    "date": "today"
  },
  "question": "你想查询哪个城市的天气？"
}
```

边界规则：

- 如果用户输入能补齐同一 intent 的缺槽，按 `answer` 处理。
- 如果用户改成了另一个明确意图，不强行补原槽。
- 例如 pending 是 `weather_query`，但用户说 `提醒我吃药`，应切到 `reminder_create`。
- 例如 pending 是 `content_request`，但用户说 `我比较喜欢舒缓的音乐`，应切到 `memory_update`。

相关逻辑在 `resolve_pending_clarification()`、`_pending_boundary_violation()` 和 `validate_intent_payload()` 中实现。

## 8. 规则兜底

规则兜底保留为备份，不替代 LLM。

触发条件：

- LLM API 失败
- JSON 解析失败
- 置信度过低
- intent 非法
- pending 边界冲突

兜底输出仍然是同一套 JSON 结构，并在 `schema_validation` 中标记：

- `used_rule_fallback`
- `fallback_reason`

## 9. 增强诊断接口

`/api/graph/diagnose` 已增强为输出这些字段：

- `raw_text`
- `pending_before`
- `llm_prompt_summary`
- `llm_raw_output`
- `intent_result_before_validation`
- `intent_result_after_validation`
- `schema_validation`
- `route`
- `final_response`

其中 `schema_validation` 至少包含：

- `intent_allowed`
- `missing_slots_recomputed`

## 10. 12 个样例的实际输出

以下结果来自本地可复现 extractor（`DashScopeStructuredIntentSlots(enable_remote=False)`）：

1. `你好`
```json
{"intent":"greeting","confidence":0.82,"utterance_type":"greeting","slots":{},"missing_slots":[],"requires_clarification":false,"should_execute_action":false,"should_write_memory":false,"memory_candidates":[],"normalized_text":"你好"}
```

2. `今天天气怎么样`
```json
{"intent":"weather_query","confidence":0.82,"utterance_type":"request","slots":{"date":"today"},"missing_slots":["city"],"requires_clarification":true,"should_execute_action":true,"should_write_memory":false,"memory_candidates":[],"normalized_text":"查询今天的天气"}
```

3. pending `weather_query` 缺 city 时输入 `上海`
```json
{"intent":"weather_query","confidence":0.86,"utterance_type":"answer","slots":{"date":"today","city":"上海"},"missing_slots":[],"requires_clarification":false,"should_execute_action":true,"should_write_memory":false,"memory_candidates":[],"normalized_text":"查询上海今天的天气"}
```

4. `上海天气怎么样`
```json
{"intent":"weather_query","confidence":0.82,"utterance_type":"request","slots":{"city":"上海"},"missing_slots":[],"requires_clarification":false,"should_execute_action":true,"should_write_memory":false,"memory_candidates":[],"normalized_text":"查询上海天气"}
```

5. `我住在上海`
```json
{"intent":"memory_update","confidence":0.82,"utterance_type":"statement","slots":{"memory_type":"profile","content":"用户现在住在上海"},"missing_slots":[],"requires_clarification":false,"should_execute_action":false,"should_write_memory":true,"memory_candidates":[{"memory_type":"profile","content":"用户现在住在上海","importance":0.8}],"normalized_text":"我住在上海"}
```

6. `我比较喜欢舒缓的音乐`
```json
{"intent":"memory_update","confidence":0.82,"utterance_type":"statement","slots":{"memory_type":"preference","content":"用户喜欢舒缓的音乐"},"missing_slots":[],"requires_clarification":false,"should_execute_action":false,"should_write_memory":true,"memory_candidates":[{"memory_type":"preference","content":"用户喜欢舒缓的音乐","importance":0.8}],"normalized_text":"我比较喜欢舒缓的音乐"}
```

7. `给我放一首舒缓的音乐`
```json
{"intent":"content_request","confidence":0.82,"utterance_type":"request","slots":{"content_type":"music","mood":"舒缓"},"missing_slots":[],"requires_clarification":false,"should_execute_action":true,"should_write_memory":false,"memory_candidates":[],"normalized_text":"播放一首舒缓的音乐"}
```

8. `提醒哈我吃药`
```json
{"intent":"reminder_create","confidence":0.82,"utterance_type":"request","slots":{"reminder_content":"吃药"},"missing_slots":["time"],"requires_clarification":true,"should_execute_action":true,"should_write_memory":false,"memory_candidates":[],"normalized_text":"提醒我吃药"}
```

9. `我脑壳有点昏`
```json
{"intent":"health_consult","confidence":0.82,"utterance_type":"statement","slots":{"symptom":"头晕","severity":"轻微"},"missing_slots":[],"requires_clarification":false,"should_execute_action":true,"should_write_memory":false,"memory_candidates":[],"normalized_text":"我有点头晕"}
```

10. `你知道我喜欢什么吗`
```json
{"intent":"memory_query","confidence":0.82,"utterance_type":"request","slots":{"query_type":"preference"},"missing_slots":[],"requires_clarification":false,"should_execute_action":false,"should_write_memory":false,"memory_candidates":[],"normalized_text":"查询用户偏好记忆"}
```

11. `算了`
```json
{"intent":"cancel","confidence":0.82,"utterance_type":"cancel","slots":{},"missing_slots":[],"requires_clarification":false,"should_execute_action":false,"should_write_memory":false,"memory_candidates":[],"normalized_text":"取消当前任务"}
```

12. `摆个故事给我听`
```json
{"intent":"content_request","confidence":0.82,"utterance_type":"request","slots":{"content_type":"story"},"missing_slots":[],"requires_clarification":false,"should_execute_action":true,"should_write_memory":false,"memory_candidates":[],"normalized_text":"讲一个故事"}
```

## 11. 仍然存在的问题

1. 本地离线 extractor 仍是规则+轻量推断，长尾口语仍可能漏抽。
2. `confidence` 现在主要是合同级稳定值，真实线上值仍取决于 DashScope 返回。
3. `severity` 只做了保守归一化，健康场景并未做医学分级。
4. `memory_query` 不走外部 action，但会触发记忆检索路由，这依赖后续图编排正确接收该标志。

