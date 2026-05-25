# MCP Reminder Tool Stage 3: Session State

## 本阶段实现内容

本阶段实现 Reminder 内部短时状态，用于两个场景：

- 多轮补全提醒创建，例如用户先说“明天提醒我吃药”，后续再说“早上九点”。
- 最近触发提醒的完成确认，例如提醒吃药后，用户说“吃过了”。

本阶段未接入 ReACT 主流程，未接入 MCP 工具层，未实现启动静默检查或定时检查，也未改造全局短时记忆系统。

## 新增文件

- `tools/reminder_session_state.py`
- `tests/test_reminder_session_state.py`
- `docs/reminder_stage3_session_state.md`

## Reminder 内部短时状态的作用

状态只服务于 Reminder 工具内部，不写入长期 memory，不影响全局对话记忆。当前使用内存存储，并通过 `user_id` 和 `session_id` 共同隔离，避免多用户或多会话串扰。

使用内存状态的限制是：服务重启后短时状态会丢失；但已经创建的 Reminder 任务仍由 Stage 1 SQLite Store 持久化，不会因此丢失。

## pending_clarification

用于记录正在补全的提醒创建任务。

示例：

```json
{
  "type": "create_reminder",
  "content": "吃药",
  "title": "吃药提醒",
  "raw_user_input": "明天提醒我吃药",
  "date_text": "明天",
  "time_text": null,
  "timezone": "Asia/Shanghai",
  "missing_field": "time",
  "created_at": "2026-05-25T10:00:00+08:00"
}
```

接口：

- `set_pending_clarification(user_id, session_id, payload)`
- `get_pending_clarification(user_id, session_id)`
- `clear_pending_clarification(user_id, session_id)`

## recent_triggered_reminder

用于记录最近触发、等待用户确认完成的提醒。

示例：

```json
{
  "reminder_id": "reminder_001",
  "content": "吃药",
  "triggered_at": "2026-05-25T09:00:00+08:00"
}
```

接口：

- `set_recent_triggered_reminder(user_id, session_id, reminder_id, content=None, triggered_at=None)`
- `get_recent_triggered_reminder(user_id, session_id)`
- `clear_recent_triggered_reminder(user_id, session_id)`
- `clear_session_state(user_id, session_id)`

可选对话窗口接口也已提供：

- `append_recent_turn(user_id, session_id, role, text, metadata=None)`
- `get_recent_turns(user_id, session_id, limit=10)`

## 多轮补全逻辑

接口：

```python
handle_reminder_clarification(user_id, session_id, user_text, now=None)
```

逻辑：

1. 读取 `pending_clarification`。
2. 如果没有 pending，返回 `handled=false`。
3. 如果缺失字段是 `time`，将 pending 中的 `date_text` 和用户新输入拼接。
4. 调用 Stage 2 的 `parse_chinese_reminder_time`。
5. 解析成功后调用 Stage 1 的 `create_reminder` 创建提醒。
6. 创建成功后清除 `pending_clarification`。
7. 解析失败时返回继续追问信息，并保留 pending，避免误删。

测试覆盖了“明天提醒我吃药”后补充“早上九点”，成功创建 `2026-05-26T09:00:00+08:00` 的提醒。

## 完成确认逻辑

接口：

```python
handle_reminder_completion_confirmation(user_id, session_id, user_text)
```

支持的确认表达包括：

- `吃过了`
- `已经吃过了`
- `我吃过药了`
- `量过了`
- `已经量过血压了`
- `做完了`
- `完成了`
- `好了`

逻辑：

1. 判断用户输入是否像完成确认。
2. 如果不是，返回 `handled=false`。
3. 如果是，读取 `recent_triggered_reminder`。
4. 如果没有最近触发提醒，返回 `handled=false`，不报错。
5. 如果存在，调用 Stage 1 的 `complete_reminder` 标记为 `done`。
6. 完成后清除 `recent_triggered_reminder`。

## 与前两阶段的关系

- Stage 1 Store：本阶段 helper 只调用 `create_reminder` 和 `complete_reminder`，不重复实现 Reminder 数据库。
- Stage 2 Time Parser：本阶段复用 `parse_chinese_reminder_time`，不重复写时间解析逻辑。
- 长期记忆：本阶段不写入长期 memory。

## 测试方式和结果

测试命令：

```bash
python3 -m pytest tests/test_reminder_session_state.py tests/test_reminder_time_parser.py tests/test_reminder_store.py
```

覆盖场景：

- pending 设置、读取、清除。
- pending 按 `user_id` 隔离。
- pending 按 `session_id` 隔离。
- 补全“早上九点”后创建明天 09:00 的吃药提醒，并清除 pending。
- 补充时间无法解析时不崩溃、不误删 pending。
- recent triggered 设置、读取、清除。
- recent triggered 按 `user_id` 和 `session_id` 隔离。
- 用户说“吃过了”后将最近提醒标记为 `done`，并清除 recent。
- 没有 recent 时确认完成不崩溃。
- 完成后再次确认不重复完成。

结果：`14 passed`。

## 当前限制

- 暂未接入 ReACT。
- 暂未接入 MCP 工具层。
- 暂未实现启动静默检查。
- 暂未实现定时检查。
- 短时状态使用内存存储，重启后会丢失。
- 完成确认表达目前是规则匹配，后续接入工具层时可结合 LLM/意图识别增强。
