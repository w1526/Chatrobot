# MCP Reminder Tool MVP Report

## 总体实现情况

Reminder MVP 已完成基础存储、中文时间解析、内部短时状态、静默/到期检查、防重复提醒，以及外部工具层接入。Reminder 的定位是 ReACT 外部工具层能力，不是主流程核心节点。

## 阶段完成情况

- Stage 1：实现 Reminder 数据模型和 SQLite Store，支持创建、查询、取消、完成，按 `user_id` 隔离。
- Stage 2：实现中文时间解析，支持今天/明天/后天、半小时后、几分钟/几小时后、早上/上午/中午/下午/晚上、月日和年月日。
- Stage 3：实现 Reminder 内部短时状态，支持 pending clarification 和 recent triggered reminder。
- Stage 4：实现启动静默检查、到期检查、防重复提醒，30 分钟内不重复播报。
- Stage 5：实现 `ReminderTool` facade，接入 `ActionExecutor` 和 ReACT 工具路由，并补充实际服务入口 `cognitive_module/main.py`、后台定时器、提醒 API、前端“当前备忘录”面板。

## 数据结构

Reminder 字段：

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

状态：`pending`、`triggered`、`done`、`cancelled`。

优先级：`low`、`normal`、`high`。

## 时间解析

`parse_chinese_reminder_time(text, now=None, timezone="Asia/Shanghai")` 返回结构化结果。缺少具体时间时返回 `need_clarification=true` 和 `missing_field=time`，不擅自创建提醒。

默认时间：

- 早上/上午：09:00
- 中午：12:00
- 下午：15:00
- 晚上：20:00

## 内部短时状态

`pending_clarification` 用于“明天提醒我吃药”后的时间补全。

`recent_triggered_reminder` 用于“吃过了”“完成了”这类完成确认。

状态按 `user_id + session_id` 隔离，当前使用内存存储；重启后短时状态会丢失，但 Reminder 任务本身由 SQLite 持久化。

## 静默检查机制

`startup_check` 和 `check_due` 默认静默。只有到期、逾期、超过防重复间隔的待确认提醒，或启动时 30 分钟内高优先级提醒，才返回 `should_speak=true`。

未来提醒、已完成提醒、已取消提醒、30 分钟内重复提醒均返回 `should_speak=false`。

## 到期与防重复机制

到期 pending 会更新为 `triggered` 并写入 `last_triggered_at`。

`confirm_required=true` 的提醒会写入 `recent_triggered_reminder`，等待用户确认完成。

防重复间隔为 30 分钟。

## MCP / 外部工具接入

新增 `tools/reminder_tool.py`，提供统一 action：

- `create`
- `query`
- `cancel`
- `complete`
- `check_due`
- `startup_check`
- `handle_clarification`
- `dispatch_text`

`tools/react_tool_router.py` 识别明显 Reminder 表达后路由到 `action_executor`。

`tools/action_executor.py` 调用 `ReminderTool.dispatch_text`。

`cognitive_module/graph.py` 和实际运行的 `cognitive_module/main.py` 增加最小预检查：每个 session 首次交互做 startup check，每次交互做 due check。`should_speak=false` 时不打扰用户；`should_speak=true` 时将提醒上下文注入 `action_plan`。

`cognitive_module/main.py` 中旧 Reminder stub 已替换为 `ReminderTool.dispatch_text`，提醒类回复优先使用中文 `message_hint`，避免出现英文回复漂移。

新增 `ReminderBackgroundScheduler`，默认每 60 秒扫描已注册 session 的到期提醒；无到期提醒时静默，有到期提醒时写入内存通知队列。前端通过 `/api/reminders/poll` 每 15 秒轮询，并在右侧“当前备忘录”面板展示当前提醒。

## 端到端测试结果

Reminder 阶段与工具接入测试：

```bash
python3 -m pytest tests/test_reminder_background.py tests/test_reminder_tool_integration.py tests/test_reminder_checker.py tests/test_reminder_session_state.py tests/test_reminder_time_parser.py tests/test_reminder_store.py
```

结果：`33 passed`。

前端构建尝试：

```bash
npm run build
```

结果：已安装前端依赖后构建通过，生成 `frontend/dist` 生产产物。

ReACT 基础回归：

```bash
python3 -m pytest tests/test_final_react_flow.py tests/test_final_react_runtime_flow.py
```

结果：`22 passed`。

完整 memory 测试尝试：

```bash
python3 -m pytest tests/test_memory.py -q
```

结果：`50 passed, 14 failed`。失败集中在旧诊断 route/search 预期，本阶段未修改长期记忆存储结构。该项作为残余风险记录。

## 对原有系统的影响

- ASR、TTS、数字人、情绪识别、UniTS 未改。
- 普通 MCP 内容服务内部逻辑未改。
- 长期记忆存储结构未改。
- 普通聊天路由保持可用。
- 天气/内容工具路由通过现有 ReACT 测试回归。

## 当前限制

- 还不是独立 MCP Server，仅以当前项目外部工具 facade 接入。
- 已有后台定时器和前端轮询，但当前是单进程内存通知队列，多 worker/多机器部署需要外置队列。
- 前端当前只显示提醒和到期提示，不提供图形化编辑/取消按钮。
- 取消/查询匹配是轻量规则。
- 不支持复杂重复提醒、农历、每周提醒、图形化管理页面。
- 健康类提醒只做高优先级和完成确认，不做药品剂量管理。

## 后续建议

- 增加标准 MCP Server 注册和工具 schema。
- 将后台 scheduler 升级为 Redis/数据库通知队列，支持多进程/多机器部署。
- 增强取消/查询的语义匹配。
- 支持重复提醒、下周/每周/每月规则。
- 与家属通知、健康管理策略联动。
- 增加前端提醒管理页面。
