# Spill — Design

Date: 2026-12-11

## Intent

A fun way to "read" a book you haven't read: an AI friend spills the tea on it, chapter
by chapter, the way two friends gossip about a third. You react, gasp, ask questions;
the friend keeps going. Shared with a small circle of book-loving friends.

It builds on what `agent-sdk/` taught: a small fine-tuned model on Ollama for the
*voice*, the facts fed in at runtime (RAG + CAG), lasting memory in Redis. Same split
here: **the model learns how to gossip; the book supplies what happened.**

What makes or breaks it: the partner must never get the story wrong and never spoil
what's ahead. Both are enforced by code (what the model is given), not by hoping the
model behaves.

## Goals

1. A library of books chosen by the owner; friends pick one and gossip through it.
2. The partner opens like a friend calling with news ("hey, did you hear what happened?"),
   the friend bites ("what?!"), and the spill begins. Then it leads, chapter by chapter, in short bursts that stop at the juicy
   moments. Friends react, ask questions, or say "go on".
3. The partner knows nothing past the point reached: no spoilers, even when asked.
4. Every fact it states comes from the book (beat sheets, earlier chapters' text).
5. It remembers each friend's reactions and opinions ("you can't stand Collins") and
   brings them back.
6. Each friend's place in every book is saved; they resume where they left off.
7. Friends can request books; the owner sees the requests and adds them.
8. Invite-only, mobile-first web app.
9. A fine-tuned small model gives the gossip voice; the platform works with the
   untuned base model first, so fine-tuning is an improvement, not a blocker.

## Non-goals

- Friends uploading books. The owner curates; friends request.
- Public sign-up, passwords, email, payments.
- Friends chatting with each other. Each friend has their own partner.
- Audio, images, covers beyond a title card.
- A book summariser / study tool. Questions are answered in the gossip flow, not as notes.

## Anti-goals (would be a failure even if it works)

- The partner invents plot, characters or quotes.
- The partner reveals anything from a later chapter, or a later beat of this one.
- It reads like a dry summary instead of a friend who can't wait to tell you.
- Slow: more than ~5 s to the first words of a reply on the server.

## Constraints

- Everything local: Ollama serves the chat model and the embedder; no per-message cloud cost.
- Chat model: Qwen3-1.7B (same base as `agent-sdk`), 8k context (`num_ctx 8192`).
- Fine-tuning on the owner's Mac (Apple Silicon, mlx-lm LoRA), exported to GGUF for Ollama,
  as in `agent-sdk/fine-tuning.py`.
- Runs on its own new CPU droplet with Docker Compose, like `agent-sdk` (not shared with it).
- About 10 friends gossiping at the same time.
- First books are public domain (Project Gutenberg); the library stays invite-only.

## Approaches considered

| | How the book reaches the model | Trade-off |
|---|---|---|
| 1. Whole chapter in context (pure CAG) | Full chapter text (3–10k tokens) + chat in context; the model retells it | No prep step. But needs 16k+ context, a minute-plus first turn on CPU, and a 1.7B model loses its place in 10k tokens: skips, repeats, invents. |
| **2. Beat sheets + RAG (chosen)** | When a book is added, a bigger model turns each chapter into ordered "beats". Code tracks the current beat and hands the model the next burst. RAG over earlier chapters' raw text answers questions. | One prep step per book; beats are only as good as the model that writes them. Small context (~6k), fast, facts fixed before the conversation. |
| 3. Big cloud model at runtime | Cloud model reads chapters live, no fine-tune | Best prose, but per-message cost, book text leaves the machine, drops the fine-tune goal. |

Chosen: **2**, because it turns "don't invent, don't spoil" into what the model is
given, which code controls, and keeps a 1.7B model on a CPU fast.

## Decided by the owner

- Partner leads, chapter by chapter (not whole-book Q&A).
- Shared library, curated by the owner, with book requests from friends.
- Beat sheets + RAG.
- New folder `spill/` next to `agent-sdk/`, with clear `backend/` and `frontend/` folders.
- Backend: FastAPI for routes and sessions, with the agent engine inside it.
- Frontend: Vite + a lightweight modern framework.

## Calls made by the designer (correct any of these)

- **Frontend: Vite + Svelte.** Lightest of the modern frameworks; little setup.
- **Engine calls Ollama directly with httpx**, not the Claude Agent SDK. `agent-sdk` gave
  the model no tools, so the SDK added nothing, and it cost a CLI subprocess per
  conversation. Direct calls also make the backend stateless (history lives in Redis),
  so no sticky routing is needed.
- **Storage:** Redis for progress, chat history, memory, requests. Qdrant for passages,
  one collection `books` with `book` and `chapter` in each point's payload. Book content
  (chapters, beats, summaries) as one JSON file per book on disk, so the owner can read
  and hand-fix beats.
- **Identity is the name.** Join with the invite code + a name; the same name later, on any
  device, is the same person. No passwords: it's a trusted circle. Session in a signed cookie.
- **Server: a new droplet, 8 vCPU / 16 GB (CPU-optimised), `OLLAMA_NUM_PARALLEL=4`.**
  For ~10 friends at once: the model (~2 GB at q8) plus 4 cached 8k contexts (~1 GB
  each) fit with room for Qdrant and Redis; 4 replies generate at once, the rest queue
  for seconds. With 10 friends and 4 slots, a friend's cache can be pushed out between
  messages: the opener warm-up and short prompts keep that to a ~10 s pause, not a
  minute. Revisit with real usage (`ponytail:` more slots or a GPU if queues grow).
- **Admins** are the names listed in `ADMINS` (env); they see the request list in the UI.
- **Training code lives in `backend/training/`**, keeping to the two top-level folders.
- **Teacher model for beats and training data** is a setting, default a local `qwen3:8b`
  through Ollama; a cloud model through Ollama works by changing the name.
- **Books are prepared on the Mac, indexed on the server.** `engine.books prepare` runs
  on the owner's Mac (the teacher needs the RAM), writing `book.json` *with the chapter
  text*. The owner copies the folder to the server, where `docker compose run --rm backend
  python -m engine.books index <id>` embeds it into Qdrant, live, like `agent-sdk/vector.py`.
- **Qwen3 thinking mode off** (`think: false`) for every chat and extraction request.
- **"Go on" is a button** (plus quick-reaction chips that also continue). Typed messages
  are answered without advancing. Code, not the model, decides when the story moves.

## How it works

### 1. Adding a book (owner, CLI)

```
# on the Mac
uv run python -m engine.books prepare books/pride-and-prejudice.epub \
    --title "Pride and Prejudice" --author "Jane Austen"      # steps 1, 2, 4
# copy data/books/pride-and-prejudice/ to the server, then there:
docker compose run --rm backend python -m engine.books index pride-and-prejudice  # step 3
```

1. **Split into chapters.** EPUB: the table of contents (PyMuPDF `get_toc()` /
   spine). TXT: Gutenberg header/footer stripped, chapters split on `CHAPTER`/`Chapter N`
   / roman-numeral headings. PDF: best effort with the same heading rule; refuse with a
   clear message if fewer than 3 chapters are found.
2. **Beat sheet per chapter.** The teacher, constrained by a JSON schema (Ollama
   `format`), writes:
   ```json
   {"summary": "2–3 sentences",
    "beats": [{"what": "Darcy refuses to dance and calls Elizabeth 'tolerable'",
               "who": ["Darcy", "Elizabeth", "Bingley"],
               "quote": "She is tolerable, but not handsome enough to tempt me",
               "juicy": true}]}
   ```
   6–12 beats, in story order. Plus `openers`: 3 short "did you hear..." lines that
   tease the chapter without giving away any beat ("Okay, so there was a ball. And
   someone was RUDE."), checked the same way (names must be introduced by this chapter).
   Each opener comes with 3 **quick actions**: short replies the friend can tap, each
   one a question the opener makes them want to ask ("Rude HOW?", "Who was rude?").
   **Book opener**, written once all chapters have beats: 3 variants of a suspenseful
   "sit down, you need to hear this" summary of the set-up, the way a back cover
   would tell it: who, where, what's wrong, and one big unanswered hook. Drawn only from
   the first 3 chapters' beats (names checked against them), never a later twist.
   Each also with 3 quick actions. Checks in code, run on every beat sheet:
   - every `quote` must appear in the chapter text (whitespace/punctuation-insensitive);
     otherwise the quote is dropped, the beat kept;
   - every name in `who` must appear in the chapter text; otherwise the beat sheet is
     regenerated (up to 3 tries), then flagged in the output for the owner to fix.
   Long chapters that don't fit the teacher's context are beat-sheeted in parts and joined.
3. **Index raw text** into Qdrant: ~120-word chunks with overlap (as `agent-sdk/vector.py`),
   payload `{book, chapter, text}`, embedded with `nomic-embed-text`.
4. **Write `data/books/<id>/book.json`**: title, author, chapters `[{n, title, text,
   summary, beats}]`, plus `introduced`: the chapter where each character first appears
   (from the beats' `who`). The book appears in the library once it is indexed.

Re-running `prepare`/`index` for an existing id replaces the book (its Qdrant points first
deleted). Friends' saved places are clamped to the new chapter/beat counts.

### 2. The gossip engine (`backend/engine/`)

State per friend per book, in Redis: `progress:<user>:<book>` = `{chapter, beat}` (next
beat to tell).

**What the model sees** (laid out so the prefix stays the same within a chapter and
Ollama's KV cache reuses it, which is the CAG part):

```
system:   persona + rules (same text as in training)
          + book card: title, author
          + story so far: summaries of chapters before this one
          (memory is NOT here: a new memory would change the prefix and lose the cache;
           it is attached to each friend turn instead, see Memory)
--- chapter history (Redis), every message since this chapter started ---
user:     [spill] beats 1–2 of chapter 3:  <beat JSON>          ← "go on"
assistant: "Okay so chapter 3. The ball. ..."
user:     [friend] "NO. is she going to say something??"
          [passages from earlier chapters, if any match]        ← RAG
assistant: ...
```

- **Book opener**: the first time a friend opens a book, the partner starts with one of
  the book openers and its quick actions. Whatever they answer (a tap or their own
  words) is a "go on" into chapter 1, sent with their words so the first burst picks up
  their angle ("oh we'll GET to the giant, but first...").
- **Opener**: when a friend opens a chapter with nothing told yet (after chapter 1), the partner's first
  message is one of the chapter's pre-written `openers`, shown instantly (no model call),
  with its quick actions as chips (or they type their own). Their reply
  counts as "go on": it starts the first burst. When they come back mid-chapter after a
  break (no message for 30 min), the partner opens with a fixed "okay where were we..."
  line and the next "go on" starts with a one-line recap of the last beat told.
  While the opener is on screen, the backend warms the model: one request with the
  chapter's prefix and `num_predict: 1`, so the cache is ready when they answer. This
  hides the slow first read of the chapter's prompt.
- **Go on** (button/chip): the engine takes the next burst: the following beats up to and
  including the first `juicy` one, max 3. Sends them as a `[spill]` turn; the model tells
  them in the voice and ends on a hook. Cursor advances once the reply finishes.
- **Typed message**: answered from what's been told (it's in history) plus RAG over
  chapters **strictly before** the current one (Qdrant filter `chapter < current`), with
  `agent-sdk`'s CAG rule: passages already sent this chapter are referred to, not resent.
  The cursor does not move. Asked about the future, the partner teases instead of telling
  (trained behaviour; it has nothing to leak anyway).
- **End of chapter**: when no beats are left, the reply wraps up and the UI shows
  "Next chapter ▸". Starting a chapter clears the chapter history (the next one's story
  so far now includes this chapter's summary).
- **Jump to chapter n**: allowed in either direction; progress set to `{n, 0}`.
- **Story so far** for late chapters: the last 15 chapter summaries.
  `ponytail:` older chapters drop out of context; add a rolling book-so-far summary if
  long books lose the thread.
- **Context budget** (8k): system + memory + story so far ≤ ~2k, chapter history ≤ ~4k,
  RAG ≤ ~700. If history would overflow, the oldest exchanges are dropped from the prompt
  (not from Redis). The `[spill]` turns (beats already told) are always kept; only
  chatter is dropped.
- **Memory**: after each typed message, a separate small JSON-schema request (as
  `agent-sdk/agent.py remember_facts`) copies out `{character, feeling}` if the friend
  states an opinion about a character, with the same "must share a word with the message"
  grounding check. Stored at `memory:<user>:<book>` tagged with the chapter it was said
  in, deduplicated. The current list (only memories from chapters ≤ current, so a jump
  back doesn't leak) rides on each friend turn as a short "You remember: ..." line.
- **Name guard** (owner's decision: the base model already knows famous plots, so code
  checks what it says, not only what it's given). `book.json` lists every character and
  the chapter they're introduced in. Replies are streamed **a sentence at a time**: each
  sentence is held until it ends, then checked for any book character not introduced by
  the current point (characters in beats already told or in earlier chapters).
  On a hit, the reply is regenerated once from that point with "don't mention <name>
  yet" added; if it hits again, the sentence is dropped. Catches named leaks ("wait till
  Wickham shows up"); vague hints ("this ends well for her") are left to fine-tuning and
  the check set. The same guard runs on openers when a book is prepared.
- **Streaming**: Ollama streams tokens; the engine releases whole sentences through the
  name guard; FastAPI forwards them as Server-Sent Events.

### 3. The voice (`backend/training/`)

Adapted from `agent-sdk/fine-tuning.py`: data → LoRA train (mlx-lm) → export GGUF →
Ollama model `spill`. Same rule as there: **training never teaches facts.** Every
training conversation is built from a beat sheet in exactly the runtime prompt format, so
the model learns to perform what it's handed.

- Source beats: beat sheets of public-domain books **not** in the library, plus invented
  stories from the teacher (to avoid memorising any one plot).
- The teacher writes conversations covering: spill bursts ending on hooks, reactions,
  questions answered from history, spoiler requests teased away, memory recalled
  ("your least favourite person is back"), "go on" at end of chapter.
- Filters (code): every capitalised name in a reply must appear in the beats/story so far
  given (the `names()` check in `agent-sdk`); no quotes that aren't in the beats.
- Light touch, as learned in `agent-sdk`: few LoRA layers, low learning rate.
- `check` step: fixed prompts compared against the base `qwen3:1.7b` for invented names,
  spoilers and length.

Until the fine-tuned model exists, `MODEL=qwen3:1.7b` runs everything.

### 4. Backend API (FastAPI)

| Route | |
|---|---|
| `POST /api/join` `{code, name}` | checks `INVITE_CODE`, sets the session cookie |
| `GET /api/me` | name, admin or not |
| `GET /api/books` | library + this friend's chapter in each |
| `GET /api/books/{id}` | chapter list, current chapter, its chat history |
| `POST /api/books/{id}/go` | next burst, SSE |
| `POST /api/books/{id}/message` `{text}` | reply, SSE |
| `POST /api/books/{id}/chapter` `{n}` | jump |
| `POST /api/requests` `{title, note}` | request a book |
| `GET /api/requests` | admins only |

Inputs validated at the edge: names 1–30 chars, book ids from the library only,
message length capped. One message at a time per friend per book (Redis lock).

### 5. Frontend (`frontend/`, Vite + Svelte)

Three screens, phone-first:

```
Join              Library                   Chat
┌───────────┐  ┌─────────────────────┐   ┌─────────────────────┐
│ invite    │  │ 📚 The Library      │   │ ◂ Pride & Prejudice │
│ code      │  │ [P&P]  Ch 3 ▸       │   │   Ch 3 of 61 ▓░░░░  │
│ your name │  │ [Jane Eyre] new     │   │  chat bubbles...    │
│ [Join]    │  │ + Request a book    │   │ 💬 "Did you hear    │
│           │  │                     │   │  about the ball?!"  │
│           │  │                     │   │ [What?!] [tell me👀]│
└───────────┘  └─────────────────────┘   │ [ type...       ]   │
                                         └─────────────────────┘
```

Chapter picker from the progress bar. Admins see "Requests" in the library. Streams
replies token by token. Dev: Vite proxies `/api` to FastAPI.

### 6. Running it

`spill/docker-compose.yml`, the same shape as `agent-sdk`'s: Caddy (serves the built
frontend, proxies `/api`), backend, Ollama + one-off model import, Qdrant, Redis
(append-only). Settings in `backend/engine/constants.py`, env-overridable.

## Folder layout

```
spill/
  README.md
  docker-compose.yml  Caddyfile
  backend/
    pyproject.toml  Dockerfile
    app.py                  FastAPI: routes, sessions, SSE
    engine/
      constants.py          every setting
      books.py              add a book: split, beat sheets, index (CLI)
      gossip.py             the conversation: prompt, bursts, RAG, memory
    training/
      finetune.py           data | train | export | check
    data/books/<id>/book.json
  frontend/
    package.json  vite.config.js  index.html
    src/  App.svelte  Join.svelte  Library.svelte  Chat.svelte
```

## Success

- A friend gossips through a chapter and can then tell you what happened, correctly.
- Over a fixed check set: 0 names in replies that aren't in the given beats/story so far,
  0 facts from later beats or chapters.
- First words in ≤ 5 s on the server for a "go on".
- The owner adds a Gutenberg book with one command.

## Checks to keep (smallest that catch breakage)

- Chapter splitter on a Gutenberg TXT and EPUB: expected chapter count.
- Beat quote/name check rejects an invented quote and name.
- RAG never returns a chunk with `chapter >= current`.
- Name guard: a sentence naming a not-yet-introduced character is caught; one naming an
  introduced one passes.
- Burst selection: stops at the first juicy beat, max 3, cursor advances.
- Engine check set (as `fine-tuning.py check`): invented names, spoilers.

## Left to the builder

Prompt wording, persona tone, chip labels, styling, Svelte component structure, chunk
sizes, the exact teacher prompts, Dockerfile details.
