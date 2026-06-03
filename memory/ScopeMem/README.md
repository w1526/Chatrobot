# ScopeMem

[中文说明](README.zh-CN.md)

ScopeMem is a standalone memory system with a small public API and thin experiment
runners. The core package owns memory construction, retrieval, answering,
review, storage, and statistics. Dataset-specific code only converts benchmark
records into the shared message and question formats.

All commands in this README assume `ScopeMem/` is the project root: the current
directory should contain `pyproject.toml`, `src/`, `tests/`, and this `README.md`.

## Installation

From the ScopeMem project root:

```bash
conda env create -f environment.yml
conda activate scopemem-ollama
```

Or install with pip:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## LLM Configuration

ScopeMem reads generic configuration from `SCOPEMEM_*` environment variables.
The default LLM and embedding providers are Ollama.

```bash
export SCOPEMEM_LLM_PROVIDER=ollama
export SCOPEMEM_MODEL=gemma4:latest
export SCOPEMEM_EMBEDDING_PROVIDER=ollama
export SCOPEMEM_EMBEDDING_MODEL=nomic-embed-text:latest
export SCOPEMEM_EMBEDDING_DIMS=768
export SCOPEMEM_TIMEOUT=180
export OLLAMA_BASE_URL=http://localhost:11434
```

For OpenAI-compatible chat completions:

```bash
export SCOPEMEM_LLM_PROVIDER=openai
export SCOPEMEM_MODEL=gpt-4o-mini
export OPENAI_API_KEY=...
```

`OPENAI_BASE_URL` can be set when using an OpenAI-compatible endpoint.

To use sentence-transformers embeddings instead of Ollama embeddings, install
the optional extra and set the embedding provider:

```bash
pip install -e ".[sentence-transformers]"
export SCOPEMEM_EMBEDDING_PROVIDER=sentence-transformer
export SCOPEMEM_EMBEDDING_MODEL=sentence-transformers/all-mpnet-base-v2
export SCOPEMEM_EMBEDDING_DIMS=768
```

## Core Usage

The public entry point is `ScopeMemory.from_config(config)`.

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
    add_result = memory.add(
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

Available core methods:

- `memory.add(messages, *, user_id=None, metadata=None, parallel=True) -> dict`
- `memory.search(query, *, user_id, top_k=None, filters=None) -> {"results": [...]}`
- `memory.answer(question, *, speaker_1_user_id, speaker_2_user_id) -> dict`
- `memory.reset()`
- `memory.close()`
- `memory.stats()`

`answer()` returns benchmark-ready fields such as `response`, retrieved
memories, selected memory ids, timing fields, LLM call counts, token counts, and
`retrieval_debug`.

## Memory Chatbot

ScopeMem also includes a small CLI chatbot that uses the same memory system. The
chatbot retrieves relevant memories for each user message, calls the configured
LLM, then queues the raw user/assistant turn into a session batch. Every
`--batch-turns N` turns, the chatbot calls `ScopeMemory.add()` once with the
whole raw session fragment. The final incomplete batch is flushed on exit by
default.

Single-turn use:

```bash
scopemem-chat \
  --run-dir runs/chatbot_demo \
  --sample-id demo_user \
  --user-name Alice \
  --assistant-name ScopeBot \
  --batch-turns 8 \
  --once "Remember that I like hiking."
```

Interactive use:

```bash
scopemem-chat \
  --run-dir runs/chatbot_demo \
  --sample-id demo_user \
  --user-name Alice \
  --assistant-name ScopeBot \
  --batch-turns 8
```

Scripted demo with local Ollama:

```bash
python scripts/chatbot_demo.py --reset
```

The demo uses Ollama by default and reads `SCOPEMEM_MODEL`,
`SCOPEMEM_EMBEDDING_MODEL`, and `SCOPEMEM_EMBEDDING_DIMS` from the environment.
If those variables are unset, it falls back to `gemma4:latest`,
`nomic-embed-text:latest`, and `768`.

Useful interactive commands:

- `/stats`: print memory store and LLM statistics.
- `/memories <query>`: show retrieved memories for a query.
- `/flush`: write the current incomplete session batch immediately.
- `/reset`: clear this chatbot memory store.
- `/exit`: quit.

The chatbot defaults to the lightweight `longmemeval_s` profile so interactive
turns avoid the heavier cross-session reflection pipeline. Use
`--config-overrides-json` to change any `ScopeMemConfig` field.

By default, the chatbot stores raw session context: both user messages and
assistant replies are included, ordinary question/answer turns are retained, and
episodic chunk storage is enabled so the original dialogue can be retrieved
later. Chatbot construction also enables `replace_similar_on_add`, so a new
memory replaces an existing same-owner, same-source memory when their vector
similarity is at least `replace_similarity_threshold` instead of appending a
near duplicate. Use `--durable-only` to queue only turns that look like durable
user facts, `--no-remember-assistant` to exclude assistant replies, or
`--no-flush-on-close` to leave an incomplete final batch unwritten.

## Message Format

`add()` accepts a string, one message dict, or a list of message dicts. The
recommended normalized message fields are:

- `speaker`: display name, such as `Alice`, `Bob`, `User`, or `Assistant`
- `text`: message content
- `timestamp`: absolute session time when available
- `session_key`: stable session id, such as `session_1`
- `dia_id`: stable turn/message id
- `role`: optional `user` or `assistant`
- `user_id`: optional explicit memory owner id
- `has_visual_hint`: optional boolean for visual evidence hints

If `user_id` is not provided, experiment runners use
`{speaker}_{sample_index}`.

## Profiles

Use profiles to choose construction and retrieval behavior without changing
experiment code.

- `balanced`: default profile for LoCoMo-style runs. It stores episodic chunks,
  enables the main reflection stages, local contracts, query variants, hybrid
  reranking, local answer refinement, and review gate.
- `longmemeval_s`: default profile for LongMemEval-small style runs. It keeps
  episodic chunks and local contracts, enables light aggregation, and skips the
  heavier reflection stages.
- `full`: enables all reflection and contract switches.

Profiles are selected through `ScopeMemConfig.for_sample(..., profile="...")`
or experiment runner `--profile`.

## Dataset Files

For released code, keep benchmark files under the ScopeMem root or pass an
absolute path through `--dataset`.

Recommended local layout:

```text
ScopeMem/
  datasets/
    locomo10_no_category5.json
    longmemeval_s_cleaned.json
```

If `--dataset` is omitted, the runners first look for these `datasets/...` files
relative to the ScopeMem root. If the local file is missing, they download the
public fallback into `~/.cache/scopemem/datasets` and use the cached file for
the run.

Important dataset behavior:

- Omitting `--dataset` enables the local-default-or-download behavior.
- Passing `--dataset` means "use exactly this file"; if that explicit path does
  not exist, the runner raises `FileNotFoundError` instead of falling back.
- For LoCoMo, the fallback download is the public `locomo10.json`; the runner
  filters category 5 at runtime, so it is functionally equivalent to
  `locomo10_no_category5.json` for the default evaluation setting, but it does
  not create a new `datasets/locomo10_no_category5.json` file.
- For LongMemEval, the fallback URL points to `longmemeval_s_cleaned.json`, and
  the runner converts each record into ScopeMem's unified message/question
  format during execution.

## Run LoCoMo

After installing the package:

Without a local dataset file, omit `--dataset` and let the runner download the
public fallback into `~/.cache/scopemem/datasets`:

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

With an explicit local dataset path:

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

Equivalent module form:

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

Useful LoCoMo options:

- `--stage add|search|full`: build memories only, answer only from existing
  stores, or run both stages.
- `--top-k`: retrieval depth used by the memory system.
- `--limit` and `--start-index`: run a subset for debugging.
- `--workers`: process-level parallelism across samples.
- `--session-workers`: construction parallelism within a sample.
- `--no-judge`: skip LLM judging and only write ScopeMem outputs.
- `--no-skip-existing`: recompute result files that already exist.

LoCoMo outputs are written under `runs/<run-name>/`:

- `results/sample_<sample_id>.json`
- `results/locomo_results.json`
- `results/locomo_scores_summary.json`
- `results/performance_summary.json`
- `run_meta.json`

## Run LongMemEval

After installing the package:

Without a local dataset file, omit `--dataset` and let the runner download the
public fallback into `~/.cache/scopemem/datasets`:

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

With an explicit local dataset path:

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

Equivalent module form:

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

Useful LongMemEval options:

- `--add-granularity session|turn`: add each haystack session as one session, or
  split each user/assistant turn into its own add window.
- `--top-k`: retrieval depth used by the memory system.
- `--limit` and `--start-index`: run a subset for debugging.
- `--workers`: process-level parallelism across questions.
- `--session-workers`: construction parallelism within a question.
- `--no-judge`: skip LLM judging and only write ScopeMem outputs.
- `--no-skip-existing`: recompute result files that already exist.

LongMemEval outputs are written under `runs/<run-name>/`:

- `results/result_<question_id>.json`
- `results/longmemeval_results.json`
- `results/worker_statuses.json`
- `results/longmemeval_scores_summary.json`
- `results/performance_summary.json`
- `run_meta.json`

## Run Ablations

ScopeMem includes a unified ablation runner that reuses the same LoCoMo and
LongMemEval pipelines. Ablation variants are defined as `ScopeMemConfig`
overrides, so the benchmark code still calls the same `add/search/answer`
interface.

List available ablation configurations:

```bash
scopemem-ablation locomo --list-variants
scopemem-ablation longmemeval --ablation-group retrieval --list-variants
```

Run the construction ablation set on one LoCoMo sample:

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

Run selected LongMemEval variants:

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

Available ablation groups:

- `construction`: session extraction, episodic chunks, reflection, search-ready
  reflection, and local contract variants.
- `retrieval`: query variants, contract injection, reranking, evidence
  selection, local answer refinement, and review variants.
- `all`: every construction and retrieval variant.

Ablation outputs are written under `runs/<run-name>/`:

- `run_meta.json`
- `variants/<variant-name>/ablation_config.json`
- `variants/<variant-name>/run_meta.json`
- `variants/<variant-name>/results/...`
- `results/ablation_summary.json`

For one-off experiments, the dataset runners also accept direct configuration
overrides:

```bash
scopemem-locomo \
  --dataset datasets/locomo10_no_category5.json \
  --run-name locomo_no_review \
  --limit 1 \
  --no-judge \
  --config-overrides-json '{"enable_answer_review": false}'
```

## Ollama Smoke Test

Use this after creating the conda environment and starting Ollama. The script
runs a tiny end-to-end `add -> search -> answer` flow through `ScopeMemory` with
Ollama chat and Ollama embeddings.

```bash
ollama list
python scripts/ollama_smoke.py \
  --llm-model gemma4:latest \
  --embedding-model nomic-embed-text:latest \
  --run-dir runs/ollama_smoke
```

The script writes `runs/ollama_smoke/ollama_smoke_result.json` and exits nonzero
if retrieval returns no memories or answering returns `N/A`.

## Development Checks

Run the test suite from the project root:

```bash
PYTHONDONTWRITEBYTECODE=1 pytest -q
```

Run the release hygiene check before publishing a GitHub snapshot:

```bash
python scripts/release_check.py
```

The release check fails if generated outputs, editable-install metadata,
cache directories, local machine paths, or legacy compatibility names are found
inside the project tree.
