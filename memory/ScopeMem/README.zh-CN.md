# ScopeMem 中文说明

ScopeMem 是一个独立的长期对话记忆系统。项目核心只暴露统一记忆接口，实验代码只负责把数据集样本转换成统一的 `messages` 和 `question` 格式，然后调用同一套 `add/search/answer` 流程。

所有命令默认以 `ScopeMem/` 为当前目录。也就是说，当前目录应包含：

```text
pyproject.toml
src/
tests/
README.md
README.zh-CN.md
```

## 安装

推荐使用 conda 环境：

```bash
conda env create -f environment.yml
conda activate scopemem-ollama
```

也可以使用普通 Python 虚拟环境：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## 模型配置

ScopeMem 通过通用的 `SCOPEMEM_*` 环境变量读取模型配置。默认使用 Ollama 作为 LLM 和 embedding provider。

```bash
export SCOPEMEM_LLM_PROVIDER=ollama
export SCOPEMEM_MODEL=gemma4:latest
export SCOPEMEM_EMBEDDING_PROVIDER=ollama
export SCOPEMEM_EMBEDDING_MODEL=nomic-embed-text:latest
export SCOPEMEM_EMBEDDING_DIMS=768
export SCOPEMEM_TIMEOUT=180
export OLLAMA_BASE_URL=http://localhost:11434
```

使用 OpenAI 兼容接口时：

```bash
export SCOPEMEM_LLM_PROVIDER=openai
export SCOPEMEM_MODEL=gpt-4o-mini
export OPENAI_API_KEY=...
```

如果要使用 sentence-transformers 做 embedding：

```bash
pip install -e ".[sentence-transformers]"
export SCOPEMEM_EMBEDDING_PROVIDER=sentence-transformer
export SCOPEMEM_EMBEDDING_MODEL=sentence-transformers/all-mpnet-base-v2
export SCOPEMEM_EMBEDDING_DIMS=768
```

## 核心 API

核心入口是：

```python
from scopemem import ScopeMemConfig, ScopeMemory

config = ScopeMemConfig.for_sample(
    "demo",
    run_dir="runs/demo_api",
    sample_index=0,
    profile="balanced",
    top_k=30,
)

memory = ScopeMemory.from_config(config)

try:
    memory.add(
        [
            {
                "speaker": "Alice",
                "text": "I moved to Seattle last March.",
                "timestamp": "2025-03-12",
                "session_key": "session_1",
                "dia_id": "s1_m1",
            },
            {
                "speaker": "Bob",
                "text": "I remember you said you wanted rainy weather.",
                "timestamp": "2025-03-12",
                "session_key": "session_1",
                "dia_id": "s1_m2",
            },
        ],
        metadata={"speaker_a": "Alice", "speaker_b": "Bob"},
        parallel=True,
    )

    search_result = memory.search(
        "Where did Alice move?",
        user_id="Alice_0",
        top_k=5,
    )

    answer_result = memory.answer(
        {"question": "Where did Alice move?", "answer": "Seattle"},
        speaker_1_user_id="Alice_0",
        speaker_2_user_id="Bob_0",
    )

    print(answer_result["response"])
finally:
    memory.close()
```

公开方法包括：

- `ScopeMemory.from_config(config)`
- `memory.add(messages, *, user_id=None, metadata=None, parallel=True) -> dict`
- `memory.search(query, *, user_id, top_k=None, filters=None) -> {"results": [...]}`
- `memory.answer(question, *, speaker_1_user_id, speaker_2_user_id) -> dict`
- `memory.reset()`
- `memory.close()`
- `memory.stats()`

`answer()` 会返回评测需要的字段，包括 `response`、检索到的 memories、selected memory ids、耗时、LLM 调用次数、token 统计和 `retrieval_debug`。

## 消息格式

`add()` 接受字符串、单个 message dict，或 message dict 列表。推荐字段如下：

- `speaker`：说话人显示名，例如 `Alice`、`Bob`、`User`、`Assistant`
- `text`：消息内容
- `timestamp`：绝对时间，能提供时建议提供
- `session_key`：稳定 session id，例如 `session_1`
- `dia_id`：稳定 turn/message id
- `role`：可选，`user` 或 `assistant`
- `user_id`：可选，显式指定记忆归属
- `has_visual_hint`：可选，表示该轮是否包含视觉线索

如果不传 `user_id`，实验 runner 会默认使用 `{speaker}_{sample_index}`。

## 配置 Profile

ScopeMem 内置三个 profile：

- `balanced`：适合 LoCoMo 风格评测。启用 episodic chunks、主要 reflection、本地 contracts、query variants、hybrid rerank、local answer refine 和 review gate。
- `longmemeval_s`：适合 LongMemEval-small 风格评测。保留 episodic chunks 和本地 contracts，开启 light aggregation，关闭较重 reflection。
- `full`：打开全部 reflection 和 contract 相关开关，能力更完整，但构建成本更高。

使用方式：

```python
ScopeMemConfig.for_sample("demo", run_dir="runs/demo", profile="balanced")
```

或在实验命令中传：

```bash
--profile balanced
```

## 记忆聊天机器人

ScopeMem 提供一个基于同一记忆系统的聊天机器人入口：

```bash
scopemem-chat \
  --run-dir runs/chatbot_demo \
  --sample-id demo_user \
  --user-name Alice \
  --assistant-name ScopeBot \
  --batch-turns 8
```

单轮调用：

```bash
scopemem-chat \
  --run-dir runs/chatbot_demo \
  --sample-id demo_user \
  --user-name Alice \
  --assistant-name ScopeBot \
  --batch-turns 8 \
  --once "Remember that I like hiking."
```

也可以运行脚本 demo：

```bash
python scripts/chatbot_demo.py --reset
```

聊天机器人默认流程如下：

1. 用户输入一条消息。
2. 系统从长期记忆中检索相关 memories。
3. 把检索结果和短期 history 一起放入 LLM prompt。
4. LLM 生成自然、简短、口语化回复。
5. 当前 user/assistant 原始文本进入 pending session batch。
6. 每满 `--batch-turns N` 轮，调用一次 `ScopeMemory.add()`。
7. 退出时默认自动 flush 未满 N 轮的尾部 batch。

交互命令：

- `/stats`：查看记忆库和 LLM 统计。
- `/memories <query>`：检索并显示相关 memories。
- `/flush`：立即写入当前未满 N 轮的 batch。
- `/reset`：清空当前聊天记忆库。
- `/exit`：退出。

聊天模式默认开启：

- `store_episodic_chunks=True`：保留原始 session 上下文。
- `replace_similar_on_add=True`：如果写入时发现同 owner、同 source、同 kind 下已有非常相似的 memory，则替换旧记录，避免近重复堆积。
- `batch_turns=8`：每 8 轮批量写入一次长期记忆。

## 数据集位置

发布代码不包含 benchmark 数据。推荐把数据放在项目根目录下：

```text
ScopeMem/
  datasets/
    locomo10_no_category5.json
    longmemeval_s_cleaned.json
```

如果命令中不传 `--dataset`，runner 会先查找本地 `datasets/...` 文件。如果不存在，会自动下载公开 fallback 到 `~/.cache/scopemem/datasets`，并直接使用缓存文件运行。

数据集路径行为需要注意：

- 不传 `--dataset`：启用“本地默认路径优先，缺失则自动下载”的逻辑。
- 显式传 `--dataset`：表示“就使用这个文件”。如果这个路径不存在，runner 会直接抛出 `FileNotFoundError`，不会再自动 fallback 下载。
- LoCoMo 的 fallback 下载文件是公开的 `locomo10.json`。默认评测时 runner 会在运行时过滤 category 5，所以功能上等价于使用 `locomo10_no_category5.json`，但不会在 `datasets/` 下生成新的 `locomo10_no_category5.json` 文件。
- LongMemEval 的 fallback URL 指向 `longmemeval_s_cleaned.json`。runner 会在执行时把每条记录转换成 ScopeMem 统一的 message/question 格式。

## 运行 LoCoMo

快速 smoke run：

如果本地没有数据集文件，可以不传 `--dataset`，让 runner 自动下载公开 fallback 到 `~/.cache/scopemem/datasets`：

```bash
scopemem-locomo \
  --output-dir runs \
  --run-name locomo_smoke \
  --limit 1 \
  --workers 1 \
  --session-workers 1 \
  --profile balanced \
  --no-judge
```

如果已经准备好了本地数据集文件，可以显式传入路径：

```bash
scopemem-locomo \
  --dataset datasets/locomo10_no_category5.json \
  --output-dir runs \
  --run-name locomo_smoke \
  --limit 1 \
  --workers 1 \
  --session-workers 1 \
  --profile balanced \
  --no-judge
```

等价 module 形式：

```bash
python -m scopemem.experiments.locomo.run_pipeline \
  --dataset datasets/locomo10_no_category5.json \
  --output-dir runs \
  --run-name locomo_smoke \
  --limit 1 \
  --workers 1 \
  --session-workers 1 \
  --profile balanced \
  --no-judge
```

常用参数：

- `--stage add|search|full`：只构建、只检索回答，或完整运行。
- `--top-k`：记忆检索深度。
- `--limit`、`--start-index`：只跑部分样本。
- `--workers`：样本级进程并行。
- `--session-workers`：单样本内部 construction 并行。
- `--no-judge`：跳过 LLM judge。
- `--no-skip-existing`：重新计算已有结果。

输出目录：

```text
runs/<run-name>/
  results/sample_<sample_id>.json
  results/locomo_results.json
  results/locomo_scores_summary.json
  results/performance_summary.json
  run_meta.json
```

## 运行 LongMemEval

快速 smoke run：

如果本地没有数据集文件，可以不传 `--dataset`，让 runner 自动下载公开 fallback 到 `~/.cache/scopemem/datasets`：

```bash
scopemem-longmemeval \
  --output-dir runs \
  --run-name longmemeval_smoke \
  --limit 1 \
  --workers 1 \
  --session-workers 1 \
  --add-granularity session \
  --profile longmemeval_s \
  --no-judge
```

如果已经准备好了本地数据集文件，可以显式传入路径：

```bash
scopemem-longmemeval \
  --dataset datasets/longmemeval_s_cleaned.json \
  --output-dir runs \
  --run-name longmemeval_smoke \
  --limit 1 \
  --workers 1 \
  --session-workers 1 \
  --add-granularity session \
  --profile longmemeval_s \
  --no-judge
```

等价 module 形式：

```bash
python -m scopemem.experiments.longmemeval.run_pipeline \
  --dataset datasets/longmemeval_s_cleaned.json \
  --output-dir runs \
  --run-name longmemeval_smoke \
  --limit 1 \
  --workers 1 \
  --session-workers 1 \
  --add-granularity session \
  --profile longmemeval_s \
  --no-judge
```

常用参数：

- `--add-granularity session|turn`：按 session 写入，或按 user/assistant turn 拆分写入。
- `--top-k`：记忆检索深度。
- `--limit`、`--start-index`：只跑部分问题。
- `--workers`：问题级进程并行。
- `--session-workers`：单问题内部 construction 并行。
- `--no-judge`：跳过 LLM judge。
- `--no-skip-existing`：重新计算已有结果。

输出目录：

```text
runs/<run-name>/
  results/result_<question_id>.json
  results/longmemeval_results.json
  results/worker_statuses.json
  results/longmemeval_scores_summary.json
  results/performance_summary.json
  run_meta.json
```

## 运行消融实验

查看可用消融配置：

```bash
scopemem-ablation locomo --list-variants
scopemem-ablation longmemeval --ablation-group retrieval --list-variants
```

在一个 LoCoMo 样本上运行 construction 消融：

```bash
scopemem-ablation locomo \
  --dataset datasets/locomo10_no_category5.json \
  --output-dir runs \
  --run-name locomo_construction_ablation \
  --ablation-group construction \
  --limit 1 \
  --workers 1 \
  --session-workers 1 \
  --top-k 30 \
  --no-judge
```

运行部分 LongMemEval 消融：

```bash
scopemem-ablation longmemeval \
  --dataset datasets/longmemeval_s_cleaned.json \
  --output-dir runs \
  --run-name longmemeval_selected_ablation \
  --variant-names joint_session_only,reflection_contracts,retrieval_full \
  --limit 1 \
  --workers 1 \
  --session-workers 1 \
  --add-granularity session \
  --no-judge
```

消融组：

- `construction`：session extraction、episodic chunks、reflection、search-ready reflection、本地 contracts。
- `retrieval`：query variants、contract injection、rerank、evidence selection、local answer refine、review。
- `all`：全部 construction 和 retrieval variants。

## Ollama Smoke Test

用于检查本地 Ollama、embedding、ScopeMem add/search/answer 是否能端到端跑通：

```bash
ollama list
python scripts/ollama_smoke.py \
  --llm-model gemma4:latest \
  --embedding-model nomic-embed-text:latest \
  --run-dir runs/ollama_smoke
```

脚本会写出：

```text
runs/ollama_smoke/ollama_smoke_result.json
```

如果检索不到 memory 或回答为 `N/A`，脚本会以非零状态退出。

## 开发与发布检查

运行测试：

```bash
PYTHONDONTWRITEBYTECODE=1 pytest -q
```

发布前检查：

```bash
python scripts/release_check.py
```

`release_check.py` 会检查是否残留：

- `runs/`、`build/`、`dist/`、`.pytest_cache/`
- editable install metadata
- Python cache
- 本机路径或主机信息
- 旧兼容类、旧接口或旧环境变量命名

## 发布建议

发布 GitHub 前建议确认：

```bash
PYTHONDONTWRITEBYTECODE=1 pytest -q
python scripts/release_check.py
```

不要提交本地数据集、运行结果、`.env`、模型缓存或任何包含 API key 的文件。
