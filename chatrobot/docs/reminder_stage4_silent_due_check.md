# MCP Reminder Tool Stage 4: Silent And Due Checks

## 本阶段实现内容

本阶段实现 Reminder 的静默检查、启动检查、到期检查和防重复提醒逻辑。所有能力都以函数形式提供，供后续 ReACT/MCP 阶段调用。

本阶段未接入 ReACT，未注册 MCP 工具，未实现后台定时器，也未修改 ASR、TTS、数字人、MCP 内容服务、长期记忆、情绪识别或 UniTS。

## 新增或修改文件

- 新增 `tools/reminder_checker.py`
- 新增 `tests/test_reminder_checker.py`
- 新增 `docs/reminder_stage4_silent_due_check.md`
- 小幅更新 `tools/reminder_store.py`，补充：
  - `mark_reminder_triggered(user_id, reminder_id, triggered_at, startup_notified_at=None)`
  - `update_reminder_fields(user_id, reminder_id, updates)`

Store 的原有 create/query/cancel/complete 行为保持不变。

## get_startup_reminder_status

接口：

```python
get_startup_reminder_status(user_id, session_id, now=None)
```

行为：

- 无提醒任务：返回 `action=none`、`should_speak=false`。
- 只有未来提醒且当前无需提醒：返回 `action=silent`、`should_speak=false`。
- 存在 `remind_at <= now` 且 `status=pending`：更新为 `triggered`，写入 `last_triggered_at` 和 `startup_notified_at`，返回 `should_speak=true`。
- 存在 `triggered + confirm_required=true` 且超过 30 分钟未确认：可再次提醒。
- 存在未来 30 分钟内的 `high` 优先级 pending 提醒：返回 `should_speak=true`，只写 `startup_notified_at`，不提前改为 `triggered`。

## check_due_reminders

接口：

```python
check_due_reminders(user_id, session_id, now=None)
```

行为：

- 只处理当前 `user_id` 下的提醒。
- `pending` 且 `remind_at <= now` 的提醒会更新为 `triggered` 并写 `last_triggered_at`。
- `triggered + confirm_required=true` 且超过 30 分钟未确认，可再次提醒并刷新 `last_triggered_at`。
- `done` 和 `cancelled` 永远不触发。
- 没有当前需要提醒的内容时静默返回。

## should_speak 判断规则

`should_speak=true` 仅在以下情况返回：

- 到期或逾期 pending 提醒。
- 超过防重复间隔的 triggered 且需确认提醒。
- 启动检查时未来 30 分钟内的高优先级提醒。

`should_speak=false` 用于：

- 没有提醒任务。
- 只有明天、后天或更远未来提醒。
- 今天较晚但距离当前超过预提醒窗口。
- 普通优先级未来提醒，即使在 30 分钟内也不主动启动提醒。
- 已完成或已取消提醒。
- 最近 30 分钟内已经提醒过的同一条提醒。

## 防重复提醒机制

常量：

```python
REMINDER_REPEAT_SUPPRESS_MINUTES = 30
```

规则：

- 同一 Reminder 在 30 分钟内最多提醒一次。
- `triggered` 且 `last_triggered_at` 距当前不足 30 分钟时静默。
- 启动检查还会参考 `startup_notified_at`，避免短时间重复启动反复提醒。
- `done` 和 `cancelled` 永不提醒。

## recent_triggered_reminder 写入策略

当提醒被真正触发，且 `confirm_required=true` 时，会写入 Stage 3 的 `recent_triggered_reminder`。

如果一次触发多条提醒，优先记录高优先级、时间更近的一条，供后续“吃过了”“完成了”等确认语关联。

未来 30 分钟内高优先级预提醒只写 `startup_notified_at`，不写 recent，也不提前标记为 triggered。

## 与前 3 个阶段的关系

- Stage 1 Store：本阶段复用 SQLite Store，并补充最小更新接口。
- Stage 2 Time Parser：本阶段不解析自然语言时间，但兼容 Store 中 ISO 时间。
- Stage 3 Session State：本阶段触发 `confirm_required=true` 提醒后写入 recent，供完成确认逻辑使用。

## 测试方式和结果

测试命令：

```bash
python3 -m pytest tests/test_reminder_checker.py tests/test_reminder_session_state.py tests/test_reminder_time_parser.py tests/test_reminder_store.py
```

覆盖场景：

- 空数据库启动检查静默。
- 只有明天提醒时启动检查静默。
- 到期 pending 启动检查触发并更新为 `triggered`。
- 到期 pending 到期检查触发并更新为 `triggered`。
- 30 分钟内重复检查静默。
- 超过 30 分钟且需确认的 triggered 提醒可再次提醒。
- `done` 和 `cancelled` 不触发。
- 未来 30 分钟内 high priority 启动预提醒。
- 未来 30 分钟外 high priority 静默。
- 30 分钟内 normal priority 未来提醒静默。
- confirm_required 触发后写入 recent。
- `user_id` 和 `session_id` 隔离。

结果：`25 passed`。

## 当前限制

- 暂未接入 ReACT。
- 暂未注册为 MCP 工具。
- 暂未实现后台定时器。
- 当前只提供可被后续阶段调用的检查函数。
- 非确认类提醒触发后保持 `triggered`，用于避免重复播报；后续可根据产品策略自动转为 `done`。
