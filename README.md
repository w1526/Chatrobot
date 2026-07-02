# ChatRobot

当前主流程以 `final_ReACT.png` 为最新基准。历史 `Langgraph流程图.png` 仅作为旧版流程参考。

最终版 ReACT 实现说明见：

- `docs/final_react_flow_implementation.md`

快速验证：

```bash
TTS_ENABLED=0 CHATROBOT_TTS_ENABLED=0 LLM_CLIENT_REAL_HTTP_ENABLED=0 python3 -m pytest tests/test_final_react_flow.py
```
