# MCP Reminder Tool Stage 5: External Tool Integration

## 本阶段实现内容

本阶段将前四阶段的 Reminder 能力包装为外部工具层能力，并接入现有 ReACT 工具调用链路。Reminder 仍不是主流程核心节点，而是通过 `ActionExecutor` 作为外部工具被调用。

本阶段已把 Reminder 接入实际运行入口 `cognitive_module/main.py`，同时补上后台定时检查、提醒查询 API 和前端“当前备忘录”面板。未改 ASR、TTS、数字人、情绪识别、UniTS、普通 MCP 内容服务或长期记忆存储结构。

## 修改文件

- 新增 `tools/reminder_tool.py`
- 新增 `tools/reminder_background.py`
- 新增 `tests/test_reminder_tool_integration.py`
- 新增 `tests/test_reminder_background.py`
- 新增 `docs/reminder_stage5_mcp_integration.md`
- 新增 `docs/reminder_mcp_tool_mvp_report.md`
- 更新 `tools/action_executor.py`
- 更新 `tools/react_tool_router.py`
- 更新 `tools/__init__.py`
- 小幅更新 `cognitive_module/graph.py`
- 更新 `cognitive_module/main.py`
- 更新 `frontend/src/services/api.ts`
- 更新 `frontend/src/hooks/useChatRobot.ts`
- 更新 `frontend/src/components/InsightPanels.tsx`
- 更新 `frontend/src/pages/ChatPage.tsx`
- 更新 `frontend/src/types.ts`
- 更新 `frontend/src/styles/app.css`

## 外部工具接入方式

新增 `ReminderTool`，统一包装以下 action：

- `create`
- `query`
- `cancel`
- `complete`
- `check_due`
- `startup_check`
- `handle_clarification`
- `dispatch_text`

统一返回字段包括：

- `success`
- `action`
- `should_speak`
- `message_hint`
- `reminders`
- `reason`
- `data`

`tools/action_executor.py` 和实际服务入口 `cognitive_module/main.py` 中原来的 Reminder stub 已替换为 `ReminderTool.dispatch_text(...)`，所以 ReACT 工具层选择 `action_executor` 后，会真正调用 Reminder Store、Time Parser、Session State 和 Silent/Due Checker。

## ReACT 如何识别 Reminder

`tools/react_tool_router.py` 增加了 Reminder 窄规则，明显的 Reminder 创建、查询、取消、完成确认、多轮时间补全会路由到 `action_executor`。

`cognitive_module/graph.py` 和实际运行的 `cognitive_module/main.py` 中只做最小兜底：

- 对 `reminder_create` 或明显 Reminder 工具表达，不再因为旧 intent schema 缺槽而提前进入全局澄清。
- 让 ReminderTool 自己处理缺时间、多轮 pending 和 message_hint。
- Reminder 工具结果由 `response_generator` 优先使用 `message_hint` 生成中文短回复，避免提醒类回复被 LLM 漂移成英文。

## 启动静默检查接入

在 `ChatGraph._init_run_state` 中调用 Reminder startup/due precheck。

每个 session 首次交互时会调用 `ReminderTool.startup_check`。如果 `should_speak=false`，不写用户可见提醒；如果 `should_speak=true`，会把提醒 message_hint 放入 `action_plan`，供后续 ReACT 回复生成参考。

## 每次交互前静默检查

每次创建 run state 时都会调用 `ReminderTool.check_due`。

- `should_speak=false`：正常处理用户输入，不输出 Reminder 内容。
- `should_speak=true`：将到期提醒写入 `action_plan`，不吞掉用户原始输入。

## 后台定时检查

新增 `ReminderBackgroundScheduler`。实际服务启动时会按 `REMINDER_BACKGROUND_INTERVAL_SECONDS` 定时扫描已注册 session，默认 60 秒。无到期提醒时不入队、不打扰用户；有到期提醒时写入轻量通知队列。

前端每 15 秒调用 `/api/reminders/poll`，该接口会先拉取后台队列，再执行一次即时 `check_due`，因此即使后台扫描间隔未到，也能在页面打开时较快看到到期提醒。`REMINDER_BACKGROUND_TIMER_ENABLED=0` 可关闭后台线程，保留 poll 时即时检查。

## 前端显示

新增 `/api/reminders/list` 与 `/api/reminders/poll`。前端右侧 Insight 区新增“当前备忘录”面板，展示当前 session 下 pending/triggered 提醒的内容、时间和优先级。轮询发现 `should_speak=true` 时，会向聊天窗口追加一条中文提醒消息，并刷新面板。

## should_speak=false 的静默保证

`startup_check` 和 `check_due` 返回 false 时，只保留结构化检查结果，不设置用户可见 message。未来提醒、已完成提醒、已取消提醒、30 分钟内重复提醒都不会主动播报。

## 与前四阶段关系

- Stage 1：复用 SQLite Store 创建、查询、取消、完成和状态更新。
- Stage 2：复用 `parse_chinese_reminder_time`。
- Stage 3：复用 pending clarification 和 recent triggered state。
- Stage 4：复用 startup/due silent checker 和 30 分钟防重复逻辑。

## 测试结果

通过：

```bash
python3 -m pytest tests/test_reminder_background.py tests/test_reminder_tool_integration.py tests/test_reminder_checker.py tests/test_reminder_session_state.py tests/test_reminder_time_parser.py tests/test_reminder_store.py
```

结果：`33 passed`。

前端构建尝试：

```bash
npm run build
```

结果：已安装前端依赖后构建通过，生成 `frontend/dist` 生产产物。

通过 ReACT 基础回归：

```bash
python3 -m pytest tests/test_final_react_flow.py tests/test_final_react_runtime_flow.py
```

结果：`22 passed`。

额外尝试完整 `tests/test_memory.py -q`：`50 passed, 14 failed`。失败集中在该测试文件对旧诊断 route 列表、搜索标志和高风险搜索策略的既有预期，且本阶段没有修改 `cognitive_module/main.py` 的长期记忆实现。该结果已记录为残余风险，不作为 Reminder 接入通过条件。

## 是否影响原有功能

Reminder 接入点只在工具路由、动作执行和 `cognitive_module/graph.py` 的轻量预检查/回复兜底处。普通聊天路由保持 `need_tool=false`；天气/内容服务仍会路由到原有 MCP/Tavily 分支；长期记忆结构未改。

为避免 Reminder 内部状态污染长期记忆，Reminder 工具回复在 `memory_writer` 中只写短期窗口，不写长期 memory。

## 当前限制

- 暂未注册标准独立 MCP Server，只作为当前项目外部工具层的 MCP Reminder Tool facade 接入。
- 已实现后台定时器和前端轮询，但当前是单进程内存通知队列，多 worker/多机器部署需要外置队列。
- 前端当前只显示提醒和到期提示，不提供图形化编辑/取消按钮。
- 查询和取消匹配使用轻量规则，复杂模糊匹配后续可增强。
- 暂不支持重复提醒、农历、下周一、每周提醒等复杂日历能力。

## 目标流程图

```mermaid
flowchart TD
    A([用户语音输入]) --> B[ASR 语音转文本]
    B --> C[短时上下文：当前会话状态 / 多轮对话信息]

    C --> D[ReACT 决策中枢：Reasoning + Acting，理解问题 / 判断是否调用工具 / 规划回复]
    D --> E{是否需要调用外部工具?}

    E -->|是| F[外部工具层：MCP 内容服务 / 长期记忆 / Reminder / 通知工具]
    F --> D

    E -->|否| I[生成最终回复]

    I --> J[TTS 语音合成]
    J --> K[数字人驱动与前端输出]

    L([系统启动 / 会话初始化]) --> M[静默检查 Reminder]
    M --> N{当前是否需要提醒?}
    N -->|是| O[提醒信息注入 ReACT 上下文]
    N -->|否| P[静默返回 / 正常启动]
    O --> D
    P --> D

    Q[定时检查 / 每次交互前检查] --> R[静默检查 Reminder]
    R --> S{是否存在到期提醒?}
    S -->|是| T[到期提醒注入 ReACT 上下文]
    S -->|否| U[静默返回]
    T --> D

    V[语音情绪识别] --> D
    W[边缘传感器数据] --> X[UniTS 异常检测]
    X --> D
```
