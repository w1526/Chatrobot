# 上线前端设备对接工程化整理报告

日期：2026-05-19

## 修改文件

- `cognitive_module/frontend_state.py`: 新增统一前端状态机、错误码、状态事件与敏感信息脱敏。
- `cognitive_module/main.py`: 增加 `/api/frontend/contract`、`/api/notifications/test`；流式链路推送 `state` 事件；ASR final 文本覆盖 partial 缓存；MCP/通知/传感器输出接入统一状态反馈。
- `frontend/index.html`: 消费后端 `state` 事件；发送按钮支持中断当前流式回答；中断时停止 TTS 和数字人队列。
- `tools/action_executor.py`: 普通聊天默认无外部副作用，只有明确动作请求才进入内容服务/动作执行。
- `tools/units.py`: 增加传感器数据质量检查，输出缺失通道、物理范围异常、时间戳异常和 UniTS fallback 解释。
- `memory/mem0_memory.py`: 增加 ASR 错误文本、问题、短期工具请求、重复文本的长期记忆写入保护；原始文本元数据脱敏截断。
- `cognitive_module/notification/gateway.py`: 通知 webhook 支持失败重试、退避、升级队列、ack/confirm 占位和审计脱敏。
- `docker-compose.yml`: 统一 cognitive 容器名，补全 cognitive/speech/llm/vision/frontend 健康检查。
- `.env.example`: 增加通知重试、ack、confirm、升级策略配置项。
- `.gitignore`: 增加 `.env`、日志、运行音频、数字人输出、语音克隆资料、缓存等隐私/产物忽略。
- `docs/frontend_device_integration_contract.md`: 新增前后端设备协议文档。
- `tests/test_frontend_device_contracts.py`: 新增状态、ASR final、MCP 守门、UniTS 质量、通知失败闭环测试。

## 模块检查结果与问题

- ASR: 已有 `/audio/chunk` partial 跳过 ASR 的设计是正确方向；问题是缓存合并仍允许 partial 参与拼接。已改为 final 文本优先覆盖。
- 方言归一化/口语修正: 已接入 `normalize_asr_text` 和四川词典；仍需真实设备采集更多方言样本扩词典。
- 意图+槽位: 已有结构化 schema、澄清状态和 fallback；风险是内容/天气/健康词触发工具过敏。已收紧普通聊天默认路径。
- 记忆检索/写入: 已有 Mem0/Redis、去重 fact key、检索日志和清理；已补 ASR 错误/短期工具/重复文本保护和元数据脱敏。
- 情绪识别: SenseVoice 与文本规则兜底存在；前端只看最终行为状态，不暴露内部情绪细节。
- UniTS: 已有规则+模型 fallback；已补数据质量检查和结构化解释。模型权重缺失时仍可用统计兜底。
- LLM 决策中枢: 已融合记忆、情绪、Units、MCP、action；仍依赖外部 LLM key/服务稳定性。
- action_executor/MCP: 已改为只有明确动作请求或天气查询才调用，普通聊天无外部副作用。
- 通知闭环: 已具备 mock/webhook、发送结果、失败重试、升级状态、审计日志和前端 alerting 状态。
- response_generator/TTS/数字人: 已有流式分句、首包指标、PCM chunk、数字人片段队列；前端已支持用户打断。
- Docker/运维: 已补健康检查和忽略运行产物；仍需生产机确认 GPU runtime、模型路径和真实端口。
- 隐私安全: 已避免 key/联系人/音频路径进入前端契约和审计明文；历史已存在日志/record 产物需人工按保留策略清理。

## 已完成整改

1. 统一前端状态机：`idle/listening/transcribing/thinking/tool_calling/speaking/interrupted/alerting/error`。
2. ASR final 文本作为业务主流程唯一可信文本，partial 只做 UI 反馈。
3. TTS/数字人流式事件与状态事件对齐，并支持前端中断。
4. 普通聊天默认不触发 MCP/action；内容服务必须具备明确动作或显式搜索信号。
5. Mem0 写入门槛、分类、去重、清理、检索日志和误记保护增强。
6. UniTS 数据质量、规则阈值、模型分数解释与高风险兜底增强。
7. 通知闭环支持 mock/webhook、重试、升级、审计和前端状态反馈。
8. Docker Compose 健康检查、容器名和环境变量补齐。
9. `.gitignore` 覆盖密钥、健康/语音/记忆运行产物。

## 需人工确认或外部配置

- `DASHSCOPE_API_KEY`、Tavily/天气真实服务 key、通知 webhook URL 和联系人目标。
- 生产 GPU runtime、FlashHead/SoulX、ASR/TTS/embedding/UniTS 模型路径是否与 `.env.example` 一致。
- 通知 ack/confirm 的真实回调地址和护理中心升级规则。
- 长期记忆中已存在的历史误记或敏感数据是否需要人工清理。
- 真实前端设备麦克风编码、采样率、浏览器 HTTPS 权限和局域网中断恢复策略。

## 端到端测试设计

覆盖：普通聊天、四川方言、天气查询、音乐推荐、提醒、长期记忆、健康风险、传感器异常、通知失败、TTS 失败、MCP 失败、网络中断、用户打断。

本次新增自动化测试聚焦可离线验证的工程契约：状态事件脱敏、ASR final 合并、MCP 误触发防护、UniTS 质量检查、通知失败升级审计。

## 上线前验收清单

- `/health`、`/api/frontend/contract`、四个核心容器 healthcheck 正常。
- 真实麦克风设备可完成 final ASR 后再触发意图。
- 普通聊天 `need_external_search=false`，不调用 MCP/action。
- 明确天气/提醒/高风险请求能进入对应链路。
- TTS 首包、分句、失败降级、用户打断均有前端反馈。
- 数字人有音频驱动或浏览器 2D fallback，打断后队列清空。
- 通知 webhook 失败时有 retry/escalation/audit。
- `.env`、联系人、健康数据、语音日志、长期记忆不进入 Git。
