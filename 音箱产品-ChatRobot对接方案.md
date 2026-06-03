# 音箱产品 · ChatRobot 对接方案

> 版本：2026-06-02 · 作者：灵心智伴 · 状态：待评审
> 关联：`CLAUDE.md`、`API接口说明.docx`（ChatRobot 认知服务）、`project_radar_perceptor`、`project_health_data_paths`
> 错误码新增段：`1-044-004-xxx`（ai 模块，004 当前空闲）

---

## 0. 结论（TL;DR）

ChatRobot 是一套**独立的认知服务**（默认 `http://<host>:8002`，NDJSON 流式），面向「前端/外部设备」直连，是音箱端的 AI 语音 + 数字人「大脑」。文档里的认证、聊天、音色、数字人照片、提醒等绝大多数接口由**音箱端 app 直连消费**，我们 Java 后端只对接其中几条。

核对现有代码后的关键判断：**产品/设备/多租户模型、音箱业务视图、声音/形象克隆、对话流水，骨架都已存在（均为 2026-04-29 stub），我们要做的不是从零起产品，而是把 stub 换成真的 ChatRobot 调用，并补上端侧 app 与体征转发。**

净增量五件：

1. 新建 `ai/vendor/chatrobot` 适配器（8002 强类型 client + 配置 + 错误码）
2. 克隆素材落地：`AiCloneAssetServiceImpl` 的假训练 → 真调音色/数字人照片上传
3. 对话回写：端侧聊天结果经 `AiConversationApi` 落 `ai_conversation_message`
4. 体征转发：雷达体征落 health 之后，多一路推送 ChatRobot `sensors/units/ingest`
5. 端侧身份 + 音箱 app：开机激活换 ChatRobot 凭证 + 端侧直连数据面

---

## 1. 现状核对（差距表）

| ChatRobot 文档 | 现状 | 关键文件 | 要做的 |
|---|---|---|---|
| 产品 / 设备 / 多租户 | ✅ 已具备 | `IotProductDO`（`@TenantIgnore`，`product_key` 全局唯一、`category` 枚举 **7=智能音箱**、`manufacturer`、`sn_prefix`、`product_secret`）；`IotDeviceDO`（per-tenant，激活/批次，已有扫码预检 `preCheckByProductKeyAndSn` + `activateDevice`） | 建 1 条产品 + 按租户发设备，**基本零开发** |
| §7 音色 / §8 数字人照片 | ⚠️ stub | `AiCloneAssetDO`（KIND_VOICE/PERSONA、apply 排他到老人）+ `AppAiCloneAssetController`；`AiCloneAssetServiceImpl.createAsset` 用 6 秒定时器假训练，`artifactUrl` 回填源文件 | 把 stub 换成真调 `tts/voice/upload` + `digital-human/face/upload` |
| 音箱 TTS 推送 | ⚠️ stub | `IotSpeakerDO`/`IotSpeakerCallDO` + `AppIotSpeakerController.send`；`IotSpeakerServiceImpl.sendCall` 3 秒定时器假装"已响应" | 接真推送（端侧或 ChatRobot），按需 |
| §3 聊天 | ⚠️ 表已建、无人写 | `AiConversationMessageDO`（sessionId/intent/tokens/latency 字段齐全）+ `AiConversationApi` | 端侧直连 8002，`done` 事件回写流水 |
| §6 体征 | ✅ 已通到 health | `vendor/perceptor/webhook/handler/VitalSignsDataEventHandler` → `healthVitalSignApi.reportByDevice`，映射 `HeartRate/BreathRate/BodyShake/onBed`（`HealthMetricCodeEnum`），未绑老人即丢弃 | 落 health 后**加一路**转发 `sensors/units/ingest` |
| §2 认证 / 会话 + ChatRobot client | ❌ 全仓 0 引用 8002 | — | 新建 `ai/vendor/chatrobot` + 配置 + 1-044-004 错误码；`session_id` 命名空间 + 后端代换 token |

> 注：现有 `iot_device` **没有 per-device secret**（仅产品级 `product_secret` + 扫码 `product_key`+`device_sn` 预检），端侧 app 鉴权需补一环，见 §3.3。

---

## 2. 目标架构

### 2.1 三个平面

把交互拆成三条互不耦合的链路，是整套方案的核心：

```mermaid
flowchart LR
  subgraph Device[音箱端 app（我们开发）]
    A1[开机/激活]
    A2[聊天/语音/数字人]
  end
  subgraph Backend[我们后端]
    B1[iot: 设备激活/绑定/凭证下发]
    B2[ai: chatrobot 适配器 / 克隆 / 对话流水]
    B3[health: 体征落库]
  end
  CR[(ChatRobot 8002)]
  RADAR[(perceptor 雷达)]

  A1 -- 控制面：激活换凭证 --> B1
  B1 -- session_id + token + base-url --> A1
  A2 -- 数据面：直连聊天/音频/数字人 --> CR
  A2 -- done 回写 --> B2 --> CR
  RADAR -- webhook 体征 --> B3
  B3 -- 体征面：服务端转发 --> B2 -- sensors/ingest --> CR
```

| 平面 | 谁 ↔ 谁 | 走什么 | 为什么 |
|---|---|---|---|
| 控制面 | 音箱 app ↔ 后端 | 激活、绑定老人、领 ChatRobot 凭证、配置、提醒、心跳、OTA | 租户隔离/鉴权/审计收口在后端 |
| 数据面 | 音箱 app ↔ ChatRobot 8002 | 实时聊天/语音/数字人流（`chat/*` NDJSON） | 延迟敏感，直连不经后端 |
| 体征面 | 雷达 → 后端 → ChatRobot | 服务端转发 `sensors/units/ingest` | 体征是雷达采的，端侧不碰 |

### 2.2 身份与会话

ChatRobot 只认 `session_id` / `user_id`，**没有租户概念**。约定：

- **`session_id = "{tenantId}:{personUid}"`**（聊天/记忆/音色/照片全用同一个 key）。以老人（personUid）为锚，记忆/音色跟着人走，换设备不丢；`{tenantId}` 前缀做跨租户隔离，防记忆串号。
- ChatRobot 自带的 `register`/`login` **不下放到音箱**：开机时音箱向后端激活，**后端服务端**替它在 ChatRobot 注册/登录、换 token，再连同 `session_id`、`base-url` 下发。音箱只持有短期 token。
- 账号/老人身份照旧 `userId` + `personUid` 关联，**不做同步对齐**。

### 2.3 多租户

- **产品共享**：`iot_product` 平台级（`@TenantIgnore`），全租户一份产品目录，`product_key` 即产品编码。
- **设备隔离**：`iot_device` 带 `tenant_id`，每台音箱属于一个租户。
- **ChatRobot 隔离**：靠 `session_id` 命名空间；`base-url` 做成**可按租户覆盖**的配置，支持「共享一套实例」与「大租户独立部署」两种形态。

---

## 3. 产品与多租户落地

### 3.1 产品编码（product_key）

音箱就是一个新的 `iot_product` 行：

- `product_key`：**产品编码，我们定，全局唯一**（参考现有风格如 `YK-BP01`）。建议结构化 `LX-SPK-<型号>`，例：`LX-SPK-S1`（无屏）、`LX-SPK-S2`（带屏）。
- `category = 7`（智能音箱，枚举已留位）。
- `manufacturer = "selfmade"`（自研，`DeviceVendorAdapter` 已把 `selfmade` 列为合法 vendorCode）。
- `sn_prefix`：定一个音箱专用 SN 前缀（扫码自动注册匹配产品用），例 `LXSPK`。
- `product_secret`：产品级密钥，配合下面的 device_secret 做端侧鉴权。

### 3.2 卖给不同租户

产品定义不动，给目标租户**批量发 `iot_device`**（`tenant_id = 该租户`、`product_id` 指向音箱产品、`batch_no` 标生产批次）。绑定老人复用现有 `iot_device_binding`（一台音箱绑一位 `elder_id`，`is_primary`）。

> ⚠️ 批量灌设备若走脚本/原生 SQL（不过 MyBatis 租户拦截器），**必须显式写 `tenant_id`**，否则默认 0 会被登录租户过滤吞掉（CLAUDE.md §5.2）。

### 3.3 端侧鉴权（补一环）

现状只有「`product_key` + `device_sn` 扫码预检」，没有 per-device 凭证，音箱 app 开机要安全地向后端换 ChatRobot token，建议：

- `iot_device` 增列 **`device_secret`**（激活时下发/烧录，端侧用 `device_sn` + `device_secret` 调激活接口）。
- 后端校验通过后：标 `status=在线`、回填 `activate_time`，并返回 `{ session_id, chatrobot_token, chatrobot_base_url, elder 概要, 已应用音色/形象状态 }`。

---

## 4. 五件落地任务

### 4.1 ChatRobot 适配器（净新增）

落 `lingxin-server-resident` 的 ai 模块下（ai 已在 resident 内）：

```
cn.iocoder.yudao.module.ai.vendor.chatrobot
├── client        # ChatRobotClient：8002 接口的强类型封装（RestClient/WebClient）
├── config        # ChatRobotProperties (@ConfigurationProperties) + Bean 装配
├── dto           # 请求/响应 DTO（与文档字段对齐）
├── token         # 会话凭证：后端代 register/login，token 按 session 缓存 + 过期刷新
└── ChatRobotFacade # 对内门面：uploadVoice / uploadFace / ingestUnits / (可选) recordChat
```

- 封装接口：`auth/register·login`、`tts/voice/upload`、`digital-human/face/upload`、`sensors/units/ingest`、`memory/*`（后台管理用）。聊天 `chat/*` 由**端侧直连**，后端不封装。
- 异常统一抛 `ServiceException`，错误码用 §6 的 `1-044-004-xxx`。
- 配置见 §5，**禁用 infra_config**，走 `@ConfigurationProperties`。

### 4.2 克隆素材转真（音色 / 数字人照片）

改 `AiCloneAssetServiceImpl`，把 stub 定时器换成真链路：

- `createAsset`：拿 `sourceUrl` 的文件，按 `kind` 调 `tts/voice/upload`（KIND_VOICE）或 `digital-human/face/upload`（KIND_PERSONA）；把返回的 `voice_id` / `face_id` 存入 `artifactUrl`；`status` 由真实结果驱动（就绪→30 / 失败→40）。
- `apply` / `unapply`：把目标老人的 `session_id` 作为上传 session，并同步到 `iot_speaker.defaultVoiceAssetId` / `defaultPersonaAssetId`（经 iot 模块 `-api`，**跨服务**调用 —— ai 在 resident、iot 独立）。现状是「前端 apply 后刷新音箱列表」，改为后端联动更可靠。
- ⚠️ **per-session vs per-asset**：ChatRobot 音色/照片是按 `session_id`（=老人）维度，我们的 `ai_clone_asset` 是可复用素材（一条素材经 `appliedElderIds` 应用到多位老人）。映射规则：apply 到 N 位老人 = 向 N 个 session 各 upload 一次；unapply = 对该 session `voice/reset` 或 `face/reset`。

### 4.3 对话回写

端侧 app 直连 `chat/text/stream`（或 `audio/*`）跑对话，消费 `token` / `audio_chunk` / `digital_human_*` / `done`。**`done` 事件回写一次**：

- 端侧在 `done` 后调 `/app-api/ai/conversation/record`（或后端代理时直接落），写 `AiConversationMessageDO`：`sessionId`、`elderId`、`role`、`response → textContent`、`intent`、`modelName`、`promptTokens/completionTokens`、`latencyMs`。字段都已就位。
- 用途：家属端会话回看、健康分析报告取数（`AiHealthReport` 已依赖对话）。

### 4.4 体征转发

在 `VitalSignsDataEventHandler` 调 `healthVitalSignApi.reportByDevice(dto)` **之后**，加一路推送 ChatRobot：

- 映射：`HealthMetricCodeEnum.HEART_RATE → heart_rate`、`RESPIRATORY_RATE → respiration`。
- ⚠️ **体温**：perceptor 雷达只有心率/呼吸/体动/在床，**无体温**，`body_temp` 缺省不传（待确认是否有别的测温设备）。
- ⚠️ **0/null 不传**：`alert_level 0=正常 / null=未判定`，无效读数不当真实体征上报（CLAUDE.md 既有约定）。
- `session_id` = 该设备绑定老人的 `{tenantId}:{personUid}`；未绑老人沿用现有「丢弃」逻辑。
- 工程约束：iot（独立服务）→ ai（resident）**跨服务走 `-api`**；**不要用 MQ**（MQ 在废弃）；转发失败**不得阻塞** health 主链路（线程池异步 + 容错日志，或挂 xxl-job 批量补推）。

### 4.5 端侧身份 + 音箱 app

- **控制面**：开机激活（`device_sn`+`device_secret`）→ 后端返回 `session_id` / ChatRobot token / base-url / 绑定老人 / 音色照片状态；定时心跳上报在线状态。
- **数据面**：直连 8002 跑聊天/语音/数字人。
- **提醒**：从**我们后端**取（health 的用药/关怀提醒是真值源），**不使用 ChatRobot 自带 reminders**，避免两套来源。需要 AI 自然口播时，后端把提醒同步进 ChatRobot。
- **不做**：不采体征、不持账号密码、不存业务数据。
- **硬件假设**：⚠️ 暂按 **Android 定制**（做 launcher app，原生 Android 或 Flutter）规划；若为嵌入式 Linux / Web 壳，端侧技术栈需另议。**待你确认硬件系统后定稿这一节。**

---

## 5. 配置（yml / Nacos）

```yaml
lingxin:
  ai:
    chatrobot:
      base-url: http://127.0.0.1:8002      # 默认实例
      auth-enabled: true                   # 对应 /api/auth/config
      token-ttl-seconds: 3600              # 后端代签 token 缓存时长
      connect-timeout: 2s
      read-timeout: 10s
      # 大租户独立部署时按租户覆盖 base-url（key=tenantId）
      tenant-overrides:
        # 10086: http://chatrobot-bigcorp.internal:8002
```

强类型绑定 `@ConfigurationProperties(prefix = "lingxin.ai.chatrobot")`，**不新增 `ConfigApi`/`infra_config`**（CLAUDE.md §7）。

---

## 6. 错误码（1-044-004-xxx）

ai 模块 `ErrorCodeConstants` 现有段：001 对话、002 报告、003 克隆。新增 004：

```java
// ========== ChatRobot 对接 1-044-004-xxx ==========
ErrorCode CHATROBOT_UNAVAILABLE      = new ErrorCode(1_044_004_000, "认知服务暂不可用");
ErrorCode CHATROBOT_AUTH_FAILED      = new ErrorCode(1_044_004_001, "认知服务鉴权失败");
ErrorCode CHATROBOT_SESSION_REQUIRED = new ErrorCode(1_044_004_002, "缺少会话标识 session_id");
ErrorCode CHATROBOT_VOICE_UPLOAD_FAIL = new ErrorCode(1_044_004_003, "音色上传失败：{}");
ErrorCode CHATROBOT_FACE_UPLOAD_FAIL  = new ErrorCode(1_044_004_004, "数字人形象上传失败：{}");
ErrorCode CHATROBOT_SENSOR_PUSH_FAIL  = new ErrorCode(1_044_004_005, "体征推送失败：{}");
ErrorCode DEVICE_ACTIVATE_SECRET_INVALID = new ErrorCode(1_044_004_006, "设备激活密钥无效");
```

---

## 7. SQL 变更清单

命名遵循 `YYYYMMDD_NN_动词_对象.sql`（CLAUDE.md §9），放 `script/sql/lingxin/`，幂等。

**① `20260602_01_seed_speaker_product.sql`** —— 灌音箱产品（平台级、不带 tenant_id、DELETE+INSERT 幂等）

```sql
-- =====================================================================
-- 文件：20260602_01_seed_speaker_product.sql
-- 模块：lingxin-server-iot
-- 日期：2026-06-02
-- 目的：新增智能音箱产品定义（iot_product，平台级共享，category=7）
-- 幂等：DELETE by product_key + INSERT
-- 关联：音箱产品-ChatRobot对接方案.md §3
-- =====================================================================
DELETE FROM iot_product WHERE product_key IN ('LX-SPK-S1', 'LX-SPK-S2');
INSERT INTO iot_product
  (product_key, product_secret, name, category, protocol, sn_prefix, manufacturer, model, status, creator, updater)
VALUES
  ('LX-SPK-S1', '', '灵心智伴 AI 音箱 S1', 7, 1, 'LXSPK', 'selfmade', 'Lingxin-S1',        0, 'system', 'system'),
  ('LX-SPK-S2', '', '灵心智伴 AI 音箱 S2（带屏）', 7, 1, 'LXSPK', 'selfmade', 'Lingxin-Screen-S2', 0, 'system', 'system');
-- 注：iot_product 为 @TenantIgnore 平台级表，不写 tenant_id；product_secret 上线前由运维灌真实值
```

**② `20260602_02_alter_iot_device_add_secret.sql`** —— 设备加端侧鉴权密钥（`INFORMATION_SCHEMA` 判空再 ALTER）

```sql
-- =====================================================================
-- 文件：20260602_02_alter_iot_device_add_secret.sql
-- 模块：lingxin-server-iot
-- 日期：2026-06-02
-- 目的：iot_device 增 device_secret，用于音箱端 app 开机激活鉴权
-- 幂等：INFORMATION_SCHEMA.COLUMNS 判存在再 ALTER
-- =====================================================================
SET @col := (SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS
             WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'iot_device' AND COLUMN_NAME = 'device_secret');
SET @ddl := IF(@col = 0,
  'ALTER TABLE `iot_device` ADD COLUMN `device_secret` VARCHAR(128) NOT NULL DEFAULT '''' COMMENT ''设备密钥（端侧激活鉴权）'' AFTER `device_sn`',
  'SELECT 1');
PREPARE s FROM @ddl; EXECUTE s; DEALLOCATE PREPARE s;
```

> `ai_clone_asset` / `ai_conversation_message` / `iot_speaker*` 表结构**无需变更**，复用现有列（`artifactUrl` 存 ChatRobot voice_id/face_id 即可）。

---

## 8. 落地顺序

| 阶段 | 内容 | 验证点 |
|---|---|---|
| 1. 基础设施 | chatrobot 适配器 + 配置 + 产品 seed + device_secret + 激活接口 | 后端能 register/换 token；音箱能激活拿到凭证 |
| 2. 个性化 | 克隆 stub 转真（音色/照片）+ 同步音箱默认资产 | 家属上传声音/照片 → 老人 session 生效 |
| 3. 健康感知 | 体征转发 `sensors/units/ingest` | 雷达上报后 ChatRobot 拿到风险，无体温不报错 |
| 4. 对话闭环 | 端侧 app 联调 + `done` 回写流水 | 对话可回看、报告可取数 |

---

## 9. 风险与待决

1. **体温无来源** —— 雷达不测温，`body_temp` 风险用不上；确认是否有测温设备，否则文档该字段忽略。
2. **音色/照片 per-session vs per-asset** —— 映射策略（apply 到 N 老人 = upload N 次）需联调确认 ChatRobot 是否支持，及 `voice_id` 复用性。
3. **ChatRobot 部署形态** —— 共享一套（靠 session 命名空间隔离）还是大租户独立部署；隔离是**安全评审点**（它不分租户）。
4. **鉴权模型** —— 默认「后端代签 token」；若内网可信也可 ChatRobot 匿名 + 网关。
5. **硬件系统未定** —— 决定 §4.5 端侧 app 技术栈，待确认后定稿。
6. **提醒真值源** —— 统一用 health，不用 ChatRobot reminders。

---

## 附：提交自检（对照 CLAUDE.md §11）

- [ ] 跨模块只依赖 `-api`（iot↔ai 跨服务走 `-api`，不直连表）
- [ ] 错误码取自 `1-044-004` 段，无字符串字面量
- [ ] `iot_device` 带 `tenant_id`；`iot_product` 维持 `@TenantIgnore`；批量灌设备显式写 `tenant_id`
- [ ] 配置走 yml + `@ConfigurationProperties`，未新增 `infra_config`
- [ ] 新增 SQL 用 `YYYYMMDD_NN_动词_对象.sql` + 头注释 + 幂等
- [ ] 体征转发不走 MQ；不阻塞 health 主链路
- [ ] webhook/外呼等第三方回调仍回 `code=200`（沿用 perceptor 约定）
