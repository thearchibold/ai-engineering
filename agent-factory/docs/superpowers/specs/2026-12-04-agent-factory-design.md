# Agent Factory — Design

Date: 2026-12-04

## Intent

A study project: build a small multi-agent harness from scratch, so the user
learns how one works inside. The user hands it a task; a **foreman** agent plans
the work and hands pieces to **worker** agents; the result comes back with its
sources. Everything runs on local models (Ollama) on an Apple M4 Mac mini with
16 GB RAM.

The shape is borrowed from Warp Factories ("software factories"): a foreman that
coordinates, configured workers, human checkpoints, the factory defined in a
version-controlled file, and every run scored. Warp's factories write code; this
one does **web research** first, because small models are much better at
reading and summarising than at writing working code, and a research mistake
can't break anything. The foreman/worker/checkpoint/scoring core is the same
either way, so other worker types (coding, AWS infrastructure via the Agent
Toolkit for AWS skills) can be added later.

The point is understanding, not state-of-the-art answers. When the user later
has bigger hardware or a real job (their example: setting up a locked-down
internal tool on AWS), they should know exactly which part of the factory to
change. Answers are allowed to be mediocre; they are not allowed to be
dishonest (uncited or made up).

## Goals

1. `factory run "<question>"` → a short answer (2–4 paragraphs) where every
   claim cites a web page, plus a full trace of how it got there.
2. The foreman is a real agent loop: a model reading the state and choosing
   the next action, not a fixed script.
3. Guardrails live in code, around the models: budgets, schema-checked
   decisions with one retry, required checkpoints, untrusted web content
   handled safely.
4. Agents are defined in `factory.yaml` (role, model, prompt, tools, budgets).
   Changing the line-up means editing that file, not the code.
5. Every model call, tool call and decision is in a trace the user can read to
   see *why* the foreman did what it did.
6. Every run is scored; `factory eval` runs a fixed question set and writes a
   report, so changes to prompts, models or budgets can be measured.
7. Code small and plain enough to read end to end.

## Non-goals (for this design)

- Any real-world side effects beyond reading public web pages. No AWS access,
  no credentials, no file writes outside the run folder.
- Coding workers or AWS workers (later worker types).
- A GUI. CLI only; the OCR harness's Electron app pattern can be reused later.
- Running models in parallel. With 16 GB, workers take turns on one loaded
  model. (The design must not depend on this: on bigger hardware, running
  workers concurrently should be a change to the scheduler only.)
- Storylines b (comparison table) and c (multi-round deep dive) beyond what
  falls out of the core. See "Growth path".
- Any agent framework (LangGraph, Strands, OpenAI Agents SDK, LangChain).

## Anti-goals (failure even if it "works")

- **Hidden control flow.** If the user can't read the trace and see why the
  foreman chose an action, the project failed its purpose.
- **Uncited or invented claims in the answer.** A claim whose quote isn't
  actually on the cited page must never reach the final answer silently.
- **Unbounded runs.** No infinite loops, runaway searches or page fetches.
- **Framework-shaped code.** No plugin registries or abstraction layers beyond
  what the four tool types and three roles need.

## Constraints

- **Memory:** 16 GB unified memory; the GPU can use roughly 10–12 GB.
  Default model for every role: `qwen3:4b` (~3.8 GB loaded at 8k context), so
  only one model is resident. The model is configurable per agent in
  `factory.yaml`.
- **Context:** ~8k tokens per call. One web page can fill most of it. This is
  why the factory is split into agents: workers read pages and keep only short
  extracted findings; the foreman only ever sees findings, never pages.
- **Search:** the `ddgs` Python package (DuckDuckGo, no account or key). It is
  rate-limited and occasionally fails; failures are reported to the agent as a
  tool error, not a crash. Swapping in a self-hosted SearXNG later should be a
  change to one function.
- **Web cache (design call):** `search` and `read` go through a cache in
  `cache/web/`, keyed by query and by URL. `factory run` uses the live web
  (and writes the cache); `factory eval` replays from the cache when an entry
  exists and only goes live for misses, with `--refresh` to re-fetch
  everything. Without this, eval scores would measure web noise and rate
  limits as much as the change being tested.
- **Stack:** Python with `uv`, like the OCR harness. Copy (don't import)
  `harness/ollama.py` from `../ocr-harness` — the stdlib Ollama client.
  Dependencies limited to: `ddgs`, `trafilatura` (HTML → main text),
  `pydantic`, `pyyaml`, `pytest`.
- **Runs offline from Ollama's point of view:** no cloud models.

## Approaches

1. **Fixed pipeline in code** (plan → research → write; models only fill each
   step). Most reliable with a 4B model, but the "foreman" is a script, so the
   user never sees an agent decide anything. Rejected: misses the lesson.
2. **Model-driven foreman with guardrails in code.** The foreman is an agent
   loop that picks its next action as a tool call; the code around it enforces
   budgets, validates every decision, runs checkpoints and records everything.
   **Chosen by the user.** It's the real thing — a model steering models — and
   shows exactly where a small model goes wrong and how guardrails catch it.
3. **An agent framework** (LangGraph, Strands, OpenAI Agents SDK on Ollama).
   Fastest to run, but hides the loop the user wants to learn. Rejected.

## Design

### One agent loop, three roles

There is one function that runs any agent: given an agent definition from
`factory.yaml` and a task, it loops — build the prompt from the agent's
instructions and history, call the model, parse the chosen action, run the
tool, append the result to the history — until the agent calls its "done"
tool or hits its budget. The three roles differ only in prompt, tools and
budget.

| Role | Tools | Returns |
|---|---|---|
| **Foreman** | `assign(worker, instruction)`, `ask_human(question)`, `finish(reason)` | triggers the writer |
| **Researcher** (worker) | `search(query)`, `read(url)`, `done()` | its accepted findings |
| **Writer** (worker) | none — a single call | the cited answer |

**How actions are chosen (builder may revisit):** every model reply is
constrained to a JSON schema with Ollama's `format` parameter — the same
constrained decoding the OCR harness uses — describing "one of these tools
with these arguments". This is more reliable with a 4B model than Ollama's
native tool calling. The reply is then validated with pydantic; an invalid
reply (unknown tool, bad arguments, unknown worker name) is fed back as an
error and retried once, then the step fails. A good later experiment is to
compare this against native tool calling and record the difference.

### Run flow

1. **Plan.** The foreman's first turn is constrained to a plan: 1–5
   sub-questions.
2. **Checkpoint: approve plan.** The CLI prints the plan; the user approves,
   edits (types replacement sub-questions) or aborts. Skipped with `--yes`.
3. **Foreman loop.** Each turn the foreman sees: the task, the approved plan,
   a compact list of findings so far (claim + source, no page text), what each
   assignment returned, and the remaining budget. It picks one action:
   - `assign("researcher", instruction)` — runs a researcher to completion and
     appends its findings;
   - `ask_human(question)` — CLI prompts the user, answer goes into history
     (with `--yes`, the reply is "no human available, decide yourself");
   - `finish(reason)` — ends the loop.
   Workers run one at a time.
4. **Write.** On `finish` (or when the foreman's budget runs out), the code —
   not the foreman — runs the writer with all accepted findings. Calling the
   writer from code rather than leaving it to the foreman removes one way for a
   small model to go wrong.
5. **Check and retry.** The answer is checked (see Grounding); on failure the
   writer gets one retry with the failures listed, like the OCR harness.
6. **Result.** Print the answer with a numbered source list, the run's scores,
   and the path of the trace.

### Researcher and context compaction

A researcher gets one instruction (a sub-question). It chooses between
`search` (returns titles, URLs and snippets), `read` a URL, and `done()`
(no arguments — its accepted findings are already recorded). `read` fetches
the page, extracts the main text with `trafilatura`, stores the full text in
the run folder, and shows the agent the first ~6,000 characters.

**The turn after a `read` is forced by the code** (design call): instead of
the usual "pick a tool" schema, the model's reply is constrained to "findings
for this page" — a list (possibly empty) of `{claim, quote}`, where `quote`
is copied verbatim from the page; the code adds the `url`. The code checks
them (see Grounding), tells the agent which were rejected and why, then
**removes the page text from the researcher's history** and keeps only the
accepted findings. So the single agent loop needs one hook: "after tool X,
force schema Y for the next turn". The trace marks forced turns so the user
can tell what the model chose from what the code imposed. This "compaction" is how a small context window can read
many pages, and is one of the core lessons; the trace shows the history
before and after.

`# ponytail:` the first-6,000-characters cut misses facts deep in long pages.
Upgrade path: split the page into chunks and pick the chunks most similar to
the sub-question.

### Grounding (the factory's equivalent of the OCR checks)

Code, not models, decides what is trustworthy:

- **Findings:** a finding is accepted only if its `quote` appears in the stored
  text of the page at its `url` (case- and whitespace-insensitive match).
  Rejected findings are logged in the trace with the reason and never reach the
  foreman or writer. The researcher is told which findings were rejected.
- **Answer:** the writer cites findings as `[n]`, numbered as in the list of
  accepted findings it was given; the printed source list maps `[n]` to the
  finding's URL. **Every sentence** must contain at least one citation
  (design call: a per-paragraph rule would let invented sentences ride along
  with one true one), and every `[n]` must refer to an accepted finding.
  Failures → one retry with the list of failures → still failing → the answer
  is returned marked `needs_review` with the failures, never silently. Expect
  more `needs_review` from a 4B writer because of this; that is the honest
  result.
  `# ponytail:` this checks that a sentence *cites* something, not that the
  cited finding *supports* it. Upgrade path: a word-overlap check between the
  sentence and the finding's claim/quote, then a model-as-judge.
- **No findings at all:** skip the writer; status `needs_review` with
  "no grounded findings".

### Guardrails

- **Budgets (in `factory.yaml`):** foreman turns, assignments, total searches,
  total pages read, per-worker turns, and a wall-clock limit for the whole run.
  When the foreman's budget is exhausted, the code goes straight to the write
  step and says so in the result.
- **Fetching is a trust boundary.** Only `http`/`https`; resolve the host and
  refuse loopback, private, link-local and other non-public addresses (a model
  choosing URLs must not be able to reach Ollama on localhost or devices on
  the home network), re-checking every redirect hop; timeout; response size
  cap; text content types only.
- **Every action carries a short `reason` field** so the trace shows why the
  agent chose it.
- **Status precedence:** `budget_exhausted` is reported alongside the answer
  check result (e.g. budget exhausted, answer `ok`), not instead of it.
- **Web pages are untrusted input.** Page text can contain instructions
  ("ignore previous instructions…"). It is shown to the model clearly fenced
  as page content, and the worst it can do is produce bad findings — workers
  have only read-only tools, and grounding rejects quotes that aren't on the
  page. The foreman never sees page text.
- **Search failures, fetch failures and timeouts** are returned to the agent as
  tool errors so it can choose another source; they never crash the run.

### `factory.yaml`

The factory's definition, versioned with the code. Roughly:

```yaml
model: qwen3:4b            # default for all agents
budgets:
  run_seconds: 900
  searches: 8
  pages: 10
checkpoints:
  approve_plan: true
agents:
  foreman:
    max_turns: 8
    max_assignments: 5
    prompt: |
      ...
  researcher:
    max_turns: 6
    prompt: |
      ...
  writer:
    prompt: |
      ...
```

Per-agent `model`, `think` (qwen3's thinking mode on/off) and `num_ctx` can
override the defaults. Exact keys are left to the builder; the rule is that
roles, prompts, models, budgets and checkpoints live here and nowhere else.

### Trace

Each run gets `runs/<timestamp>-<slug>/` with `trace.json` and `pages/`
(extracted text of every page read). The trace records, in order: every model
call (agent, turn, prompt, raw response, parsed action, seconds, prompt and
output token counts from Ollama), every tool call and result, every rejected
action or finding with the reason, checkpoints and the human's replies,
compaction events, and the final scores. The CLI also prints a live one-line
summary per step while running (e.g. `foreman → assign researcher: "…"`), so
the user can watch the factory work.

### Scoring and eval

Every run computes:

- **Grounding:** findings accepted / proposed; answer passes the citation
  check (yes/no).
- **Cost:** model calls, prompt and output tokens, searches, pages, seconds.
- **Status:** `ok`, `needs_review`, or `budget_exhausted`.

`factory eval questions.yaml` runs a fixed set of about five questions (with
`--yes`), each with a few **expected key facts** (short strings), and adds a
**key-fact recall** score (case-insensitive match in the answer). It writes a
markdown report to `reports/`, like the OCR harness. No model-as-judge in this
version; deterministic scores first.

### CLI

```
factory run "<question>" [--yes]       # one task
factory eval questions.yaml            # scored run over a question set
factory trace runs/<run>               # readable timeline of a past run
```

### Growth path (not built now, but nothing should block it)

- **b. Comparison report:** a worker that fills a fixed table schema; the
  foreman checks for empty cells and re-assigns.
- **c. Deep dive:** the foreman keeps a running "covered / still open" list and
  works in rounds; bigger budgets.
- **Bigger hardware:** run workers concurrently; give the foreman a stronger
  model than the workers.
- **New worker types:** a coding worker or an AWS worker loading Agent Toolkit
  for AWS skills as its instructions, behind a "show the exact change, human
  approves" checkpoint.

## Left to the builder

- Prompt wording for each role.
- Default budget numbers (start with the example above and tune by eval).
- Exact `factory.yaml` keys, trace JSON layout and CLI output format.
- The eval question set and its expected facts.
- Module layout (aim for a handful of files, as in the OCR harness).
