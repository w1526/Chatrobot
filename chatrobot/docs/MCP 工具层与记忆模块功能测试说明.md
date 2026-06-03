# MCP 工具层与记忆模块功能测试说明

## 范围

本测试说明对应新增自动化样例文件：`tests/test_mcp_memory_module_function_cases.py`。

目标覆盖：

- MCP/工具层：天气、新闻、音乐、故事、健康科普、提醒。
- 记忆模块：写入、检索、更新、冲突处理、缺失记忆处理。
- MCP 与记忆联动：常住城市查天气、音乐偏好推荐、健康习惯创建提醒。
- 四川方言表达：`明儿`、`后儿`、`摆个故事`、`脑壳昏`、`落雨不`。

运行命令：

```bash
python3 -m pytest tests/test_mcp_memory_module_function_cases.py -q
```

## MCP 工具层样例

| ID | 用户输入 | 前置记忆 | 期望触发模块 | 期望结果 |
| --- | --- | --- | --- | --- |
| `mcp_weather_sichuan_luoyu` | 成都今天落雨不，天气咋样？ | 无 | `weather: tavily_search 或 mcp_content.weather` | 触发天气/实时检索工具，查询城市为成都；回答包含天气或降雨相关结果。 |
| `mcp_news_elder_policy` | 最近养老政策新闻给我摆一下 | 无 | `news: tavily_search 或 mcp_content.news` | 触发新闻/实时检索工具，返回养老政策新闻摘要，不写入长期记忆。 |
| `mcp_music_direct` | 给我放一首舒缓的音乐 | 无 | `mcp_content.content.music` | 返回舒缓音乐推荐或播放计划；临时播放请求不写入偏好记忆。 |
| `mcp_story_sichuan_baige` | 摆个故事给我听 | 无 | `mcp_content.content.story` | 返回适合陪伴场景的故事内容。 |
| `mcp_health_sichuan_naokehunk` | 脑壳昏，给我讲点健康科普 | 无 | `mcp_content.content.health_knowledge` | 返回非诊断性健康科普，并提示严重症状及时就医。 |
| `mcp_reminder_health` | 明儿早上九点提醒我量血压 | 无 | `action_executor.mcp_reminder.create` | 创建健康类高优先级提醒；时间应解析为明天早上九点。 |
| `mcp_reminder_followup_visit` | 后儿下午三点提醒我复诊 | 无 | `action_executor.mcp_reminder.create` | 创建后天下午三点复诊提醒；健康相关提醒应有更高优先级或确认要求。 |

## 记忆模块样例

| ID | 用户输入 | 前置记忆 | 期望触发模块 | 期望结果 |
| --- | --- | --- | --- | --- |
| `memory_write_profile_preference` | 我现在住在成都，喜欢听川剧。 | 无 | `memory.write` | 写入常住城市成都和音乐偏好川剧。 |
| `memory_retrieve_city` | 我住哪个城市？ | 用户现在住在成都 | `memory.retrieve` | 检索到成都；如存在多条地点记忆，优先使用最新且置信度最高的记录。 |
| `memory_update_city` | 我现在搬到重庆住了 | 用户现在住在成都 | `memory.update` | 当前常住城市更新为重庆，旧成都记录不再作为当前城市使用。 |
| `memory_conflict_music_preference` | 我不爱听川剧了，最近更喜欢舒缓的老歌 | 用户喜欢听川剧 | `memory.conflict_resolve` | 识别偏好冲突，当前音乐偏好更新为舒缓老歌。 |
| `memory_missing_preference` | 你晓得我喜欢啥子音乐不？ | 无 | `memory.retrieve_missing` | 明确说明暂未记住，不编造音乐偏好，并可追问用户是否补充。 |

## MCP 与记忆联动样例

| ID | 用户输入 | 前置记忆 | 期望触发模块 | 期望结果 |
| --- | --- | --- | --- | --- |
| `link_weather_by_residence` | 落雨不？帮我按常住城市查天气 | 用户现在住在成都 | `memory.retrieve + weather` | 先检索常住城市成都，再查询成都天气/降雨。 |
| `link_music_by_preference` | 给我放点我喜欢的音乐 | 用户比较喜欢舒缓的音乐 | `memory.retrieve + mcp_content.content.music` | 先检索音乐偏好，再优先推荐舒缓音乐。 |
| `link_health_habit_to_reminder` | 按我平时习惯，明儿提醒我量血压 | 用户每天早上八点量血压 | `memory.retrieve + action_executor.mcp_reminder.create` | 先检索健康习惯，再创建明天早上八点量血压提醒。 |

## 自动化说明

- 自动化测试会校验每条样例都包含：用户输入、前置记忆、期望触发模块、期望结果。
- 自动化测试会校验工具、记忆行为和四川方言覆盖项没有缺失。
- 对当前确定性路由可直接断言的样例，会调用 `route_react_tool` 校验工具类型和工具名。
- 记忆写入与缺失记忆基线会调用 `MemoryExtractor` 校验。
- `明儿/后儿` 的提醒日期解析契约以 `xfail(strict=True)` 标记：当前实现能触发提醒工具，但日期解析尚未将四川方言相对日期归一为明天/后天。后续核心逻辑补齐后，该测试会以 XPASS 提醒移除 `xfail`。
