# Agent Factory

A study project: a small multi-agent research harness built from scratch on local
models, to learn how agent systems work inside. You give it a question; a **foreman**
agent plans sub-questions and assigns **researcher** agents, who search the web, read
pages and record findings with exact quotes; code checks every quote against the page;
a **writer** answers with a citation on every sentence. Everything is traced and scored.

The shape is borrowed from Warp Factories ("software factories"): a foreman, configured
workers, human checkpoints, the factory defined in a file, and every run scored. It runs
on an Apple M4 Mac mini with 16 GB RAM using `qwen3:4b` through Ollama.

- Design: [docs/superpowers/specs/2026-12-04-agent-factory-design.md](docs/superpowers/specs/2026-12-04-agent-factory-design.md)
- **Concepts, explained one by one: [docs/concepts.md](docs/concepts.md)**

## Setup

Requires [Ollama](https://ollama.com) and [uv](https://docs.astral.sh/uv/).

```bash
ollama pull qwen3:4b
uv sync
```

## Use

```bash
uv run factory run "What is AWS Verified Access?"          # asks you to approve the plan
uv run factory run "What is AWS Verified Access?" --yes    # no checkpoint
uv run factory trace runs/<run-folder>                      # timeline of a past run
uv run factory eval questions.yaml                          # scored run → reports/
uv run factory eval questions.yaml --refresh                # same, re-fetching the web
uv run pytest                                               # tests (no Ollama or internet needed)
```

Change agents, prompts, models, budgets and checkpoints in [factory.yaml](factory.yaml).
Set `OLLAMA_URL` if Ollama isn't on `localhost:11434`.

## Harness ideas, and where they live

| Idea | Where |
|---|---|
| One loop for every agent | `run_agent` in [factory/agent.py](factory/agent.py) |
| Structured actions: constrained decoding + validation + one retry | schemas and `ask` in [factory/agent.py](factory/agent.py) |
| Forced turns and context compaction | `ToolResult.force` / `compact_to` in `run_agent`; `_read` in [factory/factory.py](factory/factory.py) |
| Grounding in code, not trust | `quote_on_page`, `check_answer` in [factory/grounding.py](factory/grounding.py); `_record` in [factory/factory.py](factory/factory.py) |
| Foreman and workers | `FOREMAN_TOOLS`, `_assign`, `research` in [factory/factory.py](factory/factory.py) |
| Budgets and stopping | `budgets` in [factory.yaml](factory.yaml); `run_agent`; `Run.budget_line` |
| Human checkpoint | `_checkpoint`, `_ask_human` in [factory/factory.py](factory/factory.py) |
| Tools as a trust boundary (SSRF, prompt injection) | `is_public_url`, `_SafeRedirect`, `fetch_text` in [factory/web.py](factory/web.py); fenced page text in `_read` |
| Tracing | [factory/trace.py](factory/trace.py) → `runs/<run>/trace.json` |
| Evals with a reproducible web | [factory/evaluate.py](factory/evaluate.py), [questions.yaml](questions.yaml), web cache in `Web` |
| The factory as config | [factory.yaml](factory.yaml), [factory/config.py](factory/config.py) |

## Baseline

2026-12-05 · `qwen3:4b` for every role · M4 Mac mini 16 GB · web replayed from cache ·
report `reports/20261205-131837.md`

| Status ok | Findings accepted | Answer check pass | Key-fact recall | Model calls / question | Seconds / question |
|---|---|---|---|---|---|
| 3/5 | 88% | 60% | 0.50 | 13.2 | 88 |

What the failing traces show — the starting points for improving the factory:

- **Foreman finishes without assigning anyone** (TLS certificates question): after
  planning, its first action is `finish`, so there are no findings. A guardrail ("no
  finish before the first assignment") or a prompt change would fix it.
- **Researcher stops after searching, without reading** (PostgreSQL port): findings only
  come from pages read, so it returns nothing even though the search snippets had the
  answer.
- **Stale ground truth**: the first eval expected "15 minutes" for the Lambda timeout;
  the agent correctly found 1,800 seconds (30 minutes) in current AWS docs. The grader was
  wrong, not the agent — see `questions.yaml`.
- **Runs aren't perfectly reproducible** even at temperature 0 with a cached web; see
  concept 13 in [docs/concepts.md](docs/concepts.md) for why.
