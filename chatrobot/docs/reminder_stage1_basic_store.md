# MCP Reminder Tool Stage 1: Basic Store

## 新增文件

- `tools/reminder_models.py`
- `tools/reminder_store.py`
- `tests/test_reminder_store.py`
- `docs/reminder_stage1_basic_store.md`

同时更新 `.gitignore`，忽略 `runtime/*.db` 和 SQLite 旁路文件，避免提交真实用户提醒数据。

## 存储方案

本阶段使用 SQLite，默认数据库路径为：

`runtime/reminders.db`

也可以通过环境变量 `CHATROBOT_REMINDER_DB_PATH` 指定其它路径。数据库不存在时会自动初始化；如果初始化时发现 SQLite 文件损坏，会先隔离为 `.corrupt.<timestamp>` 文件，再创建新的空库，避免模块启动失败。

## Reminder 数据结构

`Reminder` 数据模型字段：

- `id`
- `user_id`
- `title`
- `content`
- `raw_user_input`
- `remind_at`
- `timezone`
- `priority`
- `status`
- `created_at`
- `updated_at`
- `last_triggered_at`
- `completed_at`
- `startup_notified_at`
- `source`
- `confirm_required`

状态支持：`pending`、`triggered`、`done`、`cancelled`。

优先级支持：`low`、`normal`、`high`。

## 已实现接口

`tools.reminder_store.ReminderStore` 提供：

- `create_reminder(user_id, title, content, raw_user_input, remind_at, timezone="Asia/Shanghai", priority="normal", confirm_required=False, source="text")`
- `query_reminders(user_id, status=None, start_time=None, end_time=None)`
- `cancel_reminder(user_id, reminder_id)`
- `complete_reminder(user_id, reminder_id)`
- `get_reminder(user_id, reminder_id)`

模块也提供同名顶层函数，使用默认 `runtime/reminders.db`。

## 测试方式和结果

测试命令：

```bash
python3 -m pytest tests/test_reminder_store.py
```

覆盖场景：

- 创建提醒后可以查询到。
- 不同 `user_id` 的提醒互相隔离。
- 取消提醒后 `status=cancelled`。
- 完成提醒后 `status=done`，并写入 `completed_at`。
- 使用同一个 SQLite 文件重新初始化 Store 后，仍能读取之前创建的提醒。
- `done` 和 `cancelled` 记录仍保留在数据库中，不会被误删。

## 当前未实现内容

本阶段只实现基础模块和持久化存储，未实现：

- 中文时间解析。
- 启动静默检查。
- 定时检查。
- 到期提醒触发与防重复提醒。
- Reminder 内部短时状态。
- ReACT 主流程接入。
- MCP 工具层注册。
