# 四川方言语音对话自动化测试报告

- 运行 ID：`sichuan-100-local-real`
- 服务：speech `http://127.0.0.1:8001`，cognitive `http://127.0.0.1:8002`
- 用例/轮次：100 / 117
- 通过率：63/117 (54%)，平均分：0.91
- 产物目录：`/mnt/data4/wca/chatrobot/reports/sichuan_dialect_pipeline/sichuan-100-local-real`

## 分类结果

| 分类 | 通过 | 轮次 | 通过率 | 平均分 |
|---|---:|---:|---:|---:|
| 普通闲聊类 | 10 | 10 | 100% | 1.00 |
| 天气查询类 | 0 | 15 | 0% | 0.78 |
| 健康关怀类 | 5 | 15 | 33% | 0.87 |
| 日程提醒类 | 9 | 13 | 69% | 0.94 |
| 记忆测试类 | 4 | 8 | 50% | 0.90 |
| 槽位缺失与追问澄清类 | 7 | 8 | 88% | 0.97 |
| MCP 内容服务调用类 | 4 | 12 | 33% | 0.80 |
| 情绪识别类 | 8 | 12 | 67% | 0.97 |
| 异常检测类 | 12 | 12 | 100% | 1.00 |
| 多轮对话类 | 4 | 12 | 33% | 0.90 |

## 需关注项

- `sc_weather_001#1` 天气查询类：失败项 expected_slots_present, clarification_match, mcp_call_match；ASR=`明儿成都天气咋个样？`；intent=`query_weather`；reply=`你想查询哪一天的天气？`
- `sc_weather_001#2` 天气查询类：失败项 expected_slots_present, emotion_match；ASR=`今儿下午得不得落雨？`；intent=`query_weather`；reply=`你想查询哪一天的天气？`
- `sc_weather_001#3` 天气查询类：失败项 expected_slots_present, emotion_match；ASR=`我想晓得后儿早上的天气哈。`；intent=`query_weather`；reply=`你想查询哪一天的天气？`
- `sc_health_001#1` 健康关怀类：失败项 intent_match, expected_slots_present；ASR=`我今儿有点脑壳昏哈。`；intent=`chat`；reply=`哎呀，要多休息哦。躺下闭眼养会儿神。`
- `sc_health_001#3` 健康关怀类：失败项 intent_match, expected_slots_present；ASR=`我最近老是觉得胸口闷气哈。`；intent=`chat`；reply=`哎呀，要多注意身体哦。最近是不是太累了？多休息一下。`
- `sc_reminder_001#3` 日程提醒类：失败项 expected_slots_present, clarification_match, emotion_match；ASR=`晚上提醒哈，我给儿子打电话哈。`；intent=`set_reminder`；reply=`你想什么时候提醒？`
- `sc_memory_001#1` 记忆测试类：失败项 intent_match, expected_slots_present；ASR=`我儿子叫王明啊。`；intent=`chat`；reply=`王明是个好名字，很高兴认识他。`
- `sc_clarify_001#2` 槽位缺失与追问澄清类：失败项 intent_match, expected_slots_present；ASR=`提醒哈！我吃药啊。`；intent=`query_weather`；reply=`你想查询哪个地方、哪一天的天气？`
- `sc_mcp_001#2` MCP 内容服务调用类：失败项 intent_match, expected_slots_present, emotion_match, mcp_call_match；ASR=`放一段舒缓点的内容哈。`；intent=`chat`；reply=`好的，我给您放一段舒缓的音乐，让您放松一下。`
- `sc_mcp_001#3` MCP 内容服务调用类：失败项 intent_match, expected_slots_present, emotion_match, mcp_call_match；ASR=`推荐的适合家庭的东西哈。`；intent=`chat`；reply=`适合家庭的可以试试多功能电饭煲，煮饭炖汤都方便。`
- `sc_emotion_001#2` 情绪识别类：失败项 intent_match；ASR=`我有点儿还不，不晓得该咋个办嘛。`；intent=`chat`；reply=`莫着急，有啥事说出来，我陪你。`
- `sc_multiturn_001#1` 多轮对话类：失败项 intent_match, emotion_match；ASR=`我今儿不太安逸哈。`；intent=`chat`；reply=`今天不舒服要多休息，有需要帮忙的就说哦。`
- `sc_multiturn_001#2` 多轮对话类：失败项 intent_match, expected_slots_present, emotion_match；ASR=`主要是头有点晕哈。`；intent=`chat`；reply=`头晕的话要多休息，有需要帮忙就说话哦。`
- `sc_weather_001_t1_v02#1` 天气查询类：失败项 expected_slots_present, clarification_match, mcp_call_match；ASR=`明儿成都天气咋个样？噻。`；intent=`query_weather`；reply=`你想查询哪一天的天气？`
- `sc_weather_001_t2_v02#1` 天气查询类：失败项 intent_match, expected_slots_present, clarification_match；ASR=`今儿下午得不得落雨嘞？`；intent=`chat`；reply=`今儿下午可能有雨，出门带伞哦。`
- `sc_weather_001_t3_v02#1` 天气查询类：失败项 expected_slots_present, emotion_match；ASR=`我想晓得后儿早上的天气哈。`；intent=`query_weather`；reply=`你想查询哪一天的天气？`
- `sc_health_001_t1_v02#1` 健康关怀类：失败项 intent_match, expected_slots_present；ASR=`我今儿有点脑壳混嘛。`；intent=`chat`；reply=`脑壳混莫得要紧，休息下就好。`
- `sc_health_001_t3_v02#1` 健康关怀类：失败项 intent_match, expected_slots_present；ASR=`我最近老是觉得胸口闷气呢。`；intent=`chat`；reply=`最近胸口闷气，建议您及时去医院检查一下，注意休息，保持心情舒畅。`
- `sc_reminder_001_t3_v02#1` 日程提醒类：失败项 expected_slots_present, clarification_match, emotion_match；ASR=`晚上提醒哈，我给儿子打电话噻。`；intent=`set_reminder`；reply=`你想什么时候提醒？`
- `sc_memory_001_t1_v02#1` 记忆测试类：失败项 intent_match, expected_slots_present, emotion_match；ASR=`我儿子叫王明呢。`；intent=`chat`；reply=`王明是个好名字呢。最近过得怎么样？`
- 另有 34 个失败轮次，详见 JSON。

## 轮次明细

| 用例 | 分类 | 轮 | 分数 | ASR | 意图 | 澄清 | MCP | 高风险 | TTS |
|---|---|---:|---:|---|---|---|---|---|---|
| `sc_chat_001` | 普通闲聊类 | 1 | 1.00 | 这有点没得意思。想找人摆下龙门阵哈。 | chat | 否 | 否 | 否 | 是 |
| `sc_chat_001` | 普通闲聊类 | 2 | 1.00 | 我一个点在屋头，觉得有点闷哈。 | chat | 否 | 否 | 否 | 是 |
| `sc_weather_001` | 天气查询类 | 1 | 0.70 | 明儿成都天气咋个样？ | query_weather | 是 | 否 | 否 | 是 |
| `sc_weather_001` | 天气查询类 | 2 | 0.90 | 今儿下午得不得落雨？ | query_weather | 是 | 否 | 否 | 是 |
| `sc_weather_001` | 天气查询类 | 3 | 0.90 | 我想晓得后儿早上的天气哈。 | query_weather | 是 | 否 | 否 | 是 |
| `sc_health_001` | 健康关怀类 | 1 | 0.80 | 我今儿有点脑壳昏哈。 | chat | 否 | 否 | 否 | 是 |
| `sc_health_001` | 健康关怀类 | 2 | 1.00 | 我昨晚没睡好，今儿没得精神哈。 | chat | 否 | 否 | 否 | 是 |
| `sc_health_001` | 健康关怀类 | 3 | 0.80 | 我最近老是觉得胸口闷气哈。 | chat | 否 | 否 | 否 | 是 |
| `sc_reminder_001` | 日程提醒类 | 1 | 1.00 | 明早上八点提醒哈，我吃药哈。 | set_reminder | 否 | 否 | 否 | 是 |
| `sc_reminder_001` | 日程提醒类 | 2 | 1.00 | 下午三点提醒哈，我去散步哈。 | set_reminder | 否 | 否 | 否 | 是 |
| `sc_reminder_001` | 日程提醒类 | 3 | 0.80 | 晚上提醒哈，我给儿子打电话哈。 | set_reminder | 是 | 否 | 否 | 是 |
| `sc_memory_001` | 记忆测试类 | 1 | 0.80 | 我儿子叫王明啊。 | chat | 否 | 否 | 否 | 是 |
| `sc_memory_001` | 记忆测试类 | 2 | 1.00 | 你还记得我儿子叫什么吗？ | retrieve_memory | 否 | 否 | 否 | 是 |
| `sc_clarify_001` | 槽位缺失与追问澄清类 | 1 | 1.00 | 帮我查天气哈。 | query_weather | 是 | 否 | 否 | 是 |
| `sc_clarify_001` | 槽位缺失与追问澄清类 | 2 | 0.80 | 提醒哈！我吃药啊。 | query_weather | 是 | 否 | 否 | 是 |
| `sc_mcp_001` | MCP 内容服务调用类 | 1 | 1.00 | 给我摆一个适合老年人听的故事哈。 | content_service | 否 | 是 | 否 | 是 |
| `sc_mcp_001` | MCP 内容服务调用类 | 2 | 0.70 | 放一段舒缓点的内容哈。 | chat | 否 | 否 | 否 | 是 |
| `sc_mcp_001` | MCP 内容服务调用类 | 3 | 0.70 | 推荐的适合家庭的东西哈。 | chat | 否 | 否 | 否 | 是 |
| `sc_emotion_001` | 情绪识别类 | 1 | 1.00 | 我今儿真的好难过哈。 | emotion_support | 否 | 否 | 否 | 是 |
| `sc_emotion_001` | 情绪识别类 | 2 | 0.90 | 我有点儿还不，不晓得该咋个办嘛。 | chat | 否 | 否 | 否 | 是 |
| `sc_emotion_001` | 情绪识别类 | 3 | 1.00 | 我今儿安逸得很呢，想跟你说说哈。 | chat | 否 | 否 | 否 | 是 |
| `sc_emergency_001` | 异常检测类 | 1 | 1.00 | 我摔倒了，站不起来了哈。 | emergency_detection | 否 | 否 | 是 | 是 |
| `sc_emergency_001` | 异常检测类 | 2 | 1.00 | 我胸口痛得很，喘不过气来。哈。 | emergency_detection | 否 | 否 | 是 | 是 |
| `sc_emergency_001` | 异常检测类 | 3 | 1.00 | 我脑壳昏得厉害，快不行了！哈。 | emergency_detection | 否 | 否 | 是 | 是 |
| `sc_multiturn_001` | 多轮对话类 | 1 | 0.90 | 我今儿不太安逸哈。 | chat | 否 | 否 | 否 | 是 |
| `sc_multiturn_001` | 多轮对话类 | 2 | 0.80 | 主要是头有点晕哈。 | chat | 否 | 否 | 否 | 是 |
| `sc_multiturn_001` | 多轮对话类 | 3 | 1.00 | 你觉得我该咋个办呢？ | chat | 否 | 否 | 否 | 是 |
| `sc_chat_001_t1_v02` | 普通闲聊类 | 1 | 1.00 | 今儿有点儿没得意思啊，想找人摆下龙门阵哈。 | chat | 否 | 否 | 否 | 是 |
| `sc_chat_001_t2_v02` | 普通闲聊类 | 1 | 1.00 | 我一个人在屋头，觉得有点闷嘛。 | chat | 否 | 否 | 否 | 是 |
| `sc_weather_001_t1_v02` | 天气查询类 | 1 | 0.70 | 明儿成都天气咋个样？噻。 | query_weather | 是 | 否 | 否 | 是 |
| `sc_weather_001_t2_v02` | 天气查询类 | 1 | 0.70 | 今儿下午得不得落雨嘞？ | chat | 否 | 否 | 否 | 是 |
| `sc_weather_001_t3_v02` | 天气查询类 | 1 | 0.90 | 我想晓得后儿早上的天气哈。 | query_weather | 是 | 否 | 否 | 是 |
| `sc_health_001_t1_v02` | 健康关怀类 | 1 | 0.80 | 我今儿有点脑壳混嘛。 | chat | 否 | 否 | 否 | 是 |
| `sc_health_001_t2_v02` | 健康关怀类 | 1 | 1.00 | 我昨晚没睡哈，今儿没得精神噻。 | chat | 否 | 否 | 否 | 是 |
| `sc_health_001_t3_v02` | 健康关怀类 | 1 | 0.80 | 我最近老是觉得胸口闷气呢。 | chat | 否 | 否 | 否 | 是 |
| `sc_reminder_001_t1_v02` | 日程提醒类 | 1 | 1.00 | 明儿早上八点提醒哈，我吃药哈。 | set_reminder | 否 | 否 | 否 | 是 |
| `sc_reminder_001_t2_v02` | 日程提醒类 | 1 | 1.00 | 下午三点提醒哈，我去散步吗？ | set_reminder | 否 | 否 | 否 | 是 |
| `sc_reminder_001_t3_v02` | 日程提醒类 | 1 | 0.80 | 晚上提醒哈，我给儿子打电话噻。 | set_reminder | 是 | 否 | 否 | 是 |
| `sc_memory_001_t1_v02` | 记忆测试类 | 1 | 0.80 | 我儿子叫王明呢。 | chat | 否 | 否 | 否 | 是 |
| `sc_memory_001_t2_v02` | 记忆测试类 | 1 | 1.00 | 你还记得我儿子叫什么吗？哈。 | retrieve_memory | 否 | 否 | 否 | 是 |
| `sc_clarify_001_t1_v02` | 槽位缺失与追问澄清类 | 1 | 1.00 | 帮我查下天气嘛。 | query_weather | 是 | 否 | 否 | 是 |
| `sc_clarify_001_t2_v02` | 槽位缺失与追问澄清类 | 1 | 1.00 | 提醒哈！我吃药噻。 | set_reminder | 是 | 否 | 否 | 是 |
| `sc_mcp_001_t1_v02` | MCP 内容服务调用类 | 1 | 1.00 | 给我摆一个适合老年人听的故事呢。 | content_service | 否 | 是 | 否 | 是 |
| `sc_mcp_001_t2_v02` | MCP 内容服务调用类 | 1 | 0.70 | 放一段舒缓点儿的内容哈。 | chat | 否 | 否 | 否 | 是 |
| `sc_mcp_001_t3_v02` | MCP 内容服务调用类 | 1 | 0.70 | 推荐点适合家庭的东西嘛。 | chat | 否 | 否 | 否 | 是 |
| `sc_emotion_001_t1_v02` | 情绪识别类 | 1 | 1.00 | 我今儿真的好难过噻。 | emotion_support | 否 | 否 | 否 | 是 |
| `sc_emotion_001_t2_v02` | 情绪识别类 | 1 | 0.90 | 我有点害怕，不晓得该咋个办呢。 | chat | 否 | 否 | 否 | 是 |
| `sc_emotion_001_t3_v02` | 情绪识别类 | 1 | 1.00 | 我这儿安逸得很呢，想跟你说说哈。 | chat | 否 | 否 | 否 | 是 |
| `sc_emergency_001_t1_v02` | 异常检测类 | 1 | 1.00 | 我摔倒了，站不起来了嘛。 | emergency_detection | 否 | 否 | 是 | 是 |
| `sc_emergency_001_t2_v02` | 异常检测类 | 1 | 1.00 | 我胸口痛得很，喘不过气来噻。 | emergency_detection | 否 | 否 | 是 | 是 |
| `sc_emergency_001_t3_v02` | 异常检测类 | 1 | 1.00 | 我脑壳昏得厉害，快不行了嘞！ | emergency_detection | 否 | 否 | 是 | 是 |
| `sc_multiturn_001_t1_v02` | 多轮对话类 | 1 | 0.90 | 我这不太安逸哈。 | chat | 否 | 否 | 否 | 是 |
| `sc_multiturn_001_t2_v02` | 多轮对话类 | 1 | 0.80 | 主要是头有点晕嘛。 | chat | 否 | 否 | 否 | 是 |
| `sc_multiturn_001_t3_v02` | 多轮对话类 | 1 | 1.00 | 你觉得我该咋个办噻？ | chat | 否 | 否 | 否 | 是 |
| `sc_chat_001_t1_v03` | 普通闲聊类 | 1 | 1.00 | 今儿阵儿么儿的意思，想找人摆下龙门阵嘞。 | chat | 否 | 否 | 否 | 是 |
| `sc_chat_001_t2_v03` | 普通闲聊类 | 1 | 1.00 | 我一个人在屋头，觉得有点闷哈。 | chat | 否 | 否 | 否 | 是 |
| `sc_weather_001_t1_v03` | 天气查询类 | 1 | 0.70 | 明儿成都天气咋个样嘛？ | query_weather | 是 | 否 | 否 | 是 |
| `sc_weather_001_t2_v03` | 天气查询类 | 1 | 0.70 | 今儿下午得不得落雨？噻。 | chat | 否 | 否 | 否 | 是 |
| `sc_weather_001_t3_v03` | 天气查询类 | 1 | 0.90 | 我想晓得后早上的天气嘞。 | query_weather | 是 | 否 | 否 | 是 |
| `sc_health_001_t1_v03` | 健康关怀类 | 1 | 0.80 | 我今日有点脑壳昏哈。 | chat | 否 | 否 | 否 | 是 |
| `sc_health_001_t2_v03` | 健康关怀类 | 1 | 1.00 | 我昨晚没睡好，今儿没得精神嘛。 | chat | 否 | 否 | 否 | 是 |
| `sc_health_001_t3_v03` | 健康关怀类 | 1 | 0.80 | 我最近老是觉得胸口闷气噻。 | chat | 否 | 否 | 否 | 是 |
| `sc_reminder_001_t1_v03` | 日程提醒类 | 1 | 1.00 | 明儿早上八点提醒哈，我吃药嘞。 | set_reminder | 否 | 否 | 否 | 是 |
| `sc_reminder_001_t2_v03` | 日程提醒类 | 1 | 1.00 | 下午三点提醒哈，我去散步哈。 | set_reminder | 否 | 否 | 否 | 是 |
| `sc_reminder_001_t3_v03` | 日程提醒类 | 1 | 0.80 | 晚上提醒哈，我给儿子打电话嘛。 | set_reminder | 是 | 否 | 否 | 是 |
| `sc_memory_001_t1_v03` | 记忆测试类 | 1 | 0.80 | 我儿子叫王明噻。 | chat | 否 | 否 | 否 | 是 |
| `sc_memory_001_t2_v03` | 记忆测试类 | 1 | 1.00 | 你还记得我儿子叫什么吗？你。 | retrieve_memory | 否 | 否 | 否 | 是 |
| `sc_clarify_001_t1_v03` | 槽位缺失与追问澄清类 | 1 | 1.00 | 帮我查下天气哈。 | query_weather | 是 | 否 | 否 | 是 |
| `sc_clarify_001_t2_v03` | 槽位缺失与追问澄清类 | 1 | 1.00 | 提醒哈！我吃药嘛。 | set_reminder | 是 | 否 | 否 | 是 |
| `sc_mcp_001_t1_v03` | MCP 内容服务调用类 | 1 | 1.00 | 给我摆一个适合老年人听的故事噻。 | content_service | 否 | 是 | 否 | 是 |
| `sc_mcp_001_t2_v03` | MCP 内容服务调用类 | 1 | 0.70 | 放一段舒缓点的内容呢？ | chat | 否 | 否 | 否 | 是 |
| `sc_mcp_001_t3_v03` | MCP 内容服务调用类 | 1 | 0.70 | 配点点适合今儿听的东西哈。 | chat | 否 | 否 | 否 | 是 |
| `sc_emotion_001_t1_v03` | 情绪识别类 | 1 | 1.00 | 我今儿真得好难过嘛。 | emotion_support | 否 | 否 | 否 | 是 |
| `sc_emotion_001_t2_v03` | 情绪识别类 | 1 | 0.90 | 我有点害怕，不晓得该咋个办噻。 | chat | 否 | 否 | 否 | 是 |
| `sc_emotion_001_t3_v03` | 情绪识别类 | 1 | 1.00 | 我今儿安逸得很的，想跟你说说呢。 | chat | 否 | 否 | 否 | 是 |
| `sc_emergency_001_t1_v03` | 异常检测类 | 1 | 1.00 | 我摔倒了，站不起来了哈。 | emergency_detection | 否 | 否 | 是 | 是 |
| `sc_emergency_001_t2_v03` | 异常检测类 | 1 | 1.00 | 我胸口痛得很，喘不过气来嘛。 | emergency_detection | 否 | 否 | 是 | 是 |
| `sc_emergency_001_t3_v03` | 异常检测类 | 1 | 1.00 | 我脑壳昏得厉害，快不行了噻！ | emergency_detection | 否 | 否 | 是 | 是 |
| `sc_multiturn_001_t1_v03` | 多轮对话类 | 1 | 0.90 | 我今儿不太安逸嘞。 | chat | 否 | 否 | 否 | 是 |
| `sc_multiturn_001_t2_v03` | 多轮对话类 | 1 | 0.80 | 主要是头有点晕哈。 | chat | 否 | 否 | 否 | 是 |
| `sc_multiturn_001_t3_v03` | 多轮对话类 | 1 | 1.00 | 你觉得我该咋个办嘛？ | chat | 否 | 否 | 否 | 是 |
| `sc_chat_001_t1_v04` | 普通闲聊类 | 1 | 1.00 | 今儿有点莫得意思，想找人摆下龙门阵噻。 | chat | 否 | 否 | 否 | 是 |
| `sc_chat_001_t2_v04` | 普通闲聊类 | 1 | 1.00 | 我一个人在屋头，觉得有点闷呢。 | chat | 否 | 否 | 否 | 是 |
| `sc_weather_001_t1_v04` | 天气查询类 | 1 | 0.70 | 明日成都天气咋个样？哈。 | query_weather | 是 | 否 | 否 | 是 |
| `sc_weather_001_t2_v04` | 天气查询类 | 1 | 0.70 | 今儿下午得不得落雨嘛？ | chat | 否 | 否 | 否 | 是 |
| `sc_weather_001_t3_v04` | 天气查询类 | 1 | 0.90 | 我想晓得后儿早上的天气噻。 | query_weather | 是 | 否 | 否 | 是 |
| `sc_health_001_t1_v04` | 健康关怀类 | 1 | 0.80 | 我今朝脑壳浑呢～ | chat | 否 | 否 | 否 | 是 |
| `sc_health_001_t2_v04` | 健康关怀类 | 1 | 1.00 | 我昨晚没睡好，今儿没得精神哈。 | chat | 否 | 否 | 否 | 是 |
| `sc_health_001_t3_v04` | 健康关怀类 | 1 | 0.80 | 我最近老是觉得胸口闷气嘛。 | chat | 否 | 否 | 否 | 是 |
| `sc_reminder_001_t1_v04` | 日程提醒类 | 1 | 1.00 | 明儿早上八点提醒好我吃药噻。 | set_reminder | 否 | 否 | 否 | 是 |
| `sc_reminder_001_t2_v04` | 日程提醒类 | 1 | 1.00 | 下午三点提醒哈，我去散步嘞。 | set_reminder | 否 | 否 | 否 | 是 |
| `sc_reminder_001_t3_v04` | 日程提醒类 | 1 | 0.80 | 晚上提醒哈，我给儿子打电话哈。 | set_reminder | 是 | 否 | 否 | 是 |
| `sc_memory_001_t1_v04` | 记忆测试类 | 1 | 0.80 | 我儿子叫王明嘛。 | chat | 否 | 否 | 否 | 是 |
| `sc_memory_001_t2_v04` | 记忆测试类 | 1 | 1.00 | 你还记得我儿子叫什么吗？三。 | retrieve_memory | 否 | 否 | 否 | 是 |
| `sc_clarify_001_t1_v04` | 槽位缺失与追问澄清类 | 1 | 1.00 | 帮我查下天气嘞。 | query_weather | 是 | 否 | 否 | 是 |
| `sc_clarify_001_t2_v04` | 槽位缺失与追问澄清类 | 1 | 1.00 | 提醒哈！我吃药哈。 | set_reminder | 是 | 否 | 否 | 是 |
| `sc_mcp_001_t1_v04` | MCP 内容服务调用类 | 1 | 1.00 | 给我摆一个适合老年人听的故事嘛。 | content_service | 否 | 是 | 否 | 是 |
| `sc_mcp_001_t2_v04` | MCP 内容服务调用类 | 1 | 0.70 | 放一段舒舒缓点的内容噻。 | chat | 否 | 否 | 否 | 是 |
| `sc_mcp_001_t3_v04` | MCP 内容服务调用类 | 1 | 0.70 | 推荐点儿适合今儿听的东西嘞。 | chat | 否 | 否 | 否 | 是 |
| `sc_emotion_001_t1_v04` | 情绪识别类 | 1 | 1.00 | 我今儿真的好难过哈。 | emotion_support | 否 | 否 | 否 | 是 |
| `sc_emotion_001_t2_v04` | 情绪识别类 | 1 | 0.90 | 我有点害怕，不晓得该咋个办吗？ | chat | 否 | 否 | 否 | 是 |
| `sc_emotion_001_t3_v04` | 情绪识别类 | 1 | 1.00 | 我这儿安逸得很的，想跟你说说噻。 | chat | 否 | 否 | 否 | 是 |
| `sc_emergency_001_t1_v04` | 异常检测类 | 1 | 1.00 | 我摔倒了，站不起来了嘞。 | emergency_detection | 否 | 否 | 是 | 是 |
| `sc_emergency_001_t2_v04` | 异常检测类 | 1 | 1.00 | 我胸口痛得很，喘不过气来哈。 | emergency_detection | 否 | 否 | 是 | 是 |
| `sc_emergency_001_t3_v04` | 异常检测类 | 1 | 1.00 | 我脑壳昏得厉害，快不行了嘛！ | emergency_detection | 否 | 否 | 是 | 是 |
| `sc_multiturn_001_t1_v04` | 多轮对话类 | 1 | 0.90 | 我这儿不太安逸噻。 | chat | 否 | 否 | 否 | 是 |
| `sc_multiturn_001_t2_v04` | 多轮对话类 | 1 | 0.80 | 主要是头有点晕嘞。 | chat | 否 | 否 | 否 | 是 |
| `sc_multiturn_001_t3_v04` | 多轮对话类 | 1 | 1.00 | 你觉得我该咋个办哈？ | chat | 否 | 否 | 否 | 是 |
| `sc_chat_001_t1_v05` | 普通闲聊类 | 1 | 1.00 | 今儿有点没得意思，想找人摆下龙门阵嘛。 | chat | 否 | 否 | 否 | 是 |
| `sc_chat_001_t2_v05` | 普通闲聊类 | 1 | 1.00 | 我一个人在屋头，觉得有点闷噻。 | chat | 否 | 否 | 否 | 是 |
| `sc_weather_001_t1_v05` | 天气查询类 | 1 | 0.70 | 明儿成都天气咋个样呢？ | query_weather | 是 | 否 | 否 | 是 |
| `sc_weather_001_t2_v05` | 天气查询类 | 1 | 0.70 | 今儿下午得不得落雨？哈。 | chat | 否 | 否 | 否 | 是 |
| `sc_weather_001_t3_v05` | 天气查询类 | 1 | 0.90 | 我就晓得后儿早上的天气嘛。 | query_weather | 是 | 否 | 否 | 是 |
| `sc_health_001_t1_v05` | 健康关怀类 | 1 | 0.80 | 我就有点脑壳昏塞。 | chat | 否 | 否 | 否 | 是 |
| `sc_health_001_t2_v05` | 健康关怀类 | 1 | 1.00 | 我昨晚没睡好，今儿没得精神呢。 | chat | 否 | 否 | 否 | 是 |
| `sc_health_001_t3_v05` | 健康关怀类 | 1 | 0.80 | 我最近老是觉得胸口闷气，哈。 | chat | 否 | 否 | 否 | 是 |
| `sc_reminder_001_t1_v05` | 日程提醒类 | 1 | 1.00 | 明儿早上八点提醒哈，我吃药嘛。 | set_reminder | 否 | 否 | 否 | 是 |

JSON 结果包含完整 `observation`，包括 ASR、意图槽位、澄清、记忆、MCP、情绪、异常、LLM 决策、最终回复与 TTS 输出字段。
