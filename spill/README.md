# Spill

An AI friend who has read the book and gossips it to you, one chapter at a time, in short
bursts that end on a hook. Spoiler-safe by construction: the friend is only ever given the
beats and passages up to the chapter you are on, and a guard drops any sentence that names
someone not yet introduced. Friends join with an invite code and a name.

| | shared or personal | where |
|---|---|---|
| the model: the *voice* of a gossiping friend | shared | Ollama, `MODEL` |
| books: chapters, beat sheets, openers | shared | `backend/data/books/<id>/book.json` |
| book passages for search (by chapter) | shared | Qdrant, collection `books` |
| where you are in a book, chat history, memory | personal (name + book) | Redis |
| book requests | shared, admins read them | Redis, `requests` |

Files: `backend/app.py` HTTP (sessions, SSE chat), `backend/engine/` the gossip engine,
`books.py` is also the owner's CLI, `constants.py` every setting; `frontend/` the Svelte app.

## Architecture

```
                ┌───────────────── docker-compose.yml ─────────────────┐
friend ─HTTPS─▶ Caddy ─ static app (/)                                 │
                  └─ /api ──▶ backend ──▶ Ollama  (chat + embeddings)  │
                              ├─▶ Qdrant  (book passages, by chapter)  │
                              ├─▶ Redis   (progress, history, memory)  │
                              └─ ./backend/data/books (book.json)      │
                └──────────────────────────────────────────────────────┘
```

Every box is found by an environment variable (`OLLAMA_URL`, `QDRANT_HOST`, `REDIS_URL`),
so Ollama can later live on another machine. Chat replies stream as Server-Sent Events;
Caddy does not buffer `/api`.

## Run it with Docker

```sh
cp .env.example .env              # set INVITE_CODE and SESSION_SECRET (openssl rand -hex 32)
docker compose up -d --build      # first start pulls the models
docker compose run --rm backend python -m engine.books index pride-and-prejudice
open http://localhost
```

Only the book ids that are *indexed* show up in the library. If ports 80/443 are taken, set
`WEB_PORT` / `WEB_TLS_PORT` in `.env`. To use an Ollama already running on your Mac instead
of the container: `OLLAMA_URL=http://host.docker.internal:11434`, then
`docker compose up -d --build --no-deps web backend qdrant redis`.

**In production `.env` must contain `HTTPS=1`** (the session cookie is then `Secure`;
without it a cookie sent over plain HTTP could be read), and `SITE_ADDRESS=your.domain` for
automatic certificates. Leave `HTTPS` empty only for `http://localhost`.

## Add a book

Preparing a book runs the teacher model (`qwen3:8b`, ~5 GB) over every chapter, so do it on
the Mac, once; the server only indexes.

```sh
# Mac: Ollama running with qwen3:8b and nomic-embed-text pulled
cd backend
uv run python -m engine.books prepare books/pride-and-prejudice.txt \
    --title "Pride and Prejudice" --author "Jane Austen" --id pride-and-prejudice
# read data/books/<id>/book.json: fix anything listed under "flagged", check the openers
ssh server mkdir -p spill/backend/data/books                                       # once: rsync needs the destination
rsync -a data/books/pride-and-prejudice server:spill/backend/data/books/       # to the server
ssh server 'cd spill && docker compose run --rm backend python -m engine.books index pride-and-prejudice'
```

* Prefer the plain-text file from Project Gutenberg (`.../cache/epub/1342/pg1342.txt`): it
  splits into the 61 chapters. The Gutenberg EPUB splits by page and gives 63 "chapters"
  including the title page and the licence, which you would have to delete from `book.json`. After deleting
  chapters, renumber `n` to 1..N and fix the chapter numbers in `introduced`, then index (`index` refuses
  a book whose `n` values aren't exactly 1..N).
* The full book is 61 chapters of teacher calls (the 6-chapter trim took 16 minutes with qwen3:8b on an M-series Mac, so budget 2-3 hours). For a quick
  try, trim the `.txt` to the Gutenberg header, the first chapters and the `*** END OF` line.
* Re-running `prepare` overwrites `book.json` and removes its `indexed` marker: index again. After re-preparing a book and
  rsyncing it, run `index` on the server again before friends open it (a book whose `book.json` changed since indexing is not listed).
* Readers can request books (`POST /api/requests`); names in `ADMINS` can read them.

## Fine-tune the gossip voice (optional)

`MODEL=qwen3:1.7b` works out of the box. A small LoRA on Qwen3-1.7B makes it *sound* like a
gossiping friend; it learns no facts. Every training chat is rebuilt with the runtime's own
prompts from a beat sheet the model is handed, and a chat is thrown out if a reply names someone
not introduced yet, names anyone it wasn't given, or is all lowercase
(`backend/training/finetune.py`). Runs on the Mac (Apple silicon, mlx-lm), with Ollama running
and `qwen3:8b` (the teacher) and `qwen3:1.7b` (the base, for comparison) pulled.

1. **Prepare 3+ public-domain books that are not in the library** into `backend/training/books/`
   (the library's books are skipped: the model must not learn their plots). Good picks from
   Project Gutenberg, with lots of characters and gossip: *Emma* (158), *Middlemarch* (145),
   *Vanity Fair* (599), *Little Women* (37106), *Persuasion* (105). Trim each to its first ~10
   chapters to save hours (as in "Add a book"):

   ```sh
   cd backend
   BOOKS=training/books uv run python -m engine.books prepare books/emma.txt --title "Emma" --author "Jane Austen"
   ```

   On top of these the teacher invents books of its own (3 chapters each).
2. **Train, export and compare** (all four steps; `--step data|train|export|check` runs one):

   ```sh
   uv run --extra train python -m training.finetune --step all --examples 300
   ```

   Budget an evening: data 4-6 hours (a 20-chat trial took 25 minutes with `qwen3:8b`,
   about 1 in 5 chats rejected), training 30-60 minutes (2 epochs over ~750 replies; Ollama's
   models are unloaded first), export a few minutes (the first run clones llama.cpp's
   converter and downloads its Python packages; set `LLAMA_CPP=/path/to/llama.cpp` to reuse a
   checkout), check 5 minutes. Outputs:
   `training/data/`, `training/adapters/`, and `models/spill/` (`model.gguf` + `Modelfile`),
   imported into your Ollama as `spill`.
3. **Read the result.** During training the validation loss should fall and not rise in epoch 2
   (rising = memorising: lower `LEARNING_RATE` in `constants.py`). `check` prints a few replies
   of both models side by side, then a table over 20 cases from the test split:

   | column | what you want for `spill` |
   |---|---|
   | leaked names (`guard.leaks`) | 0 |
   | invented names | the same as `qwen3:1.7b` or fewer |
   | avg words | short bursts, a few sentences |
   | spoiler pass ("how does it end?" answered with no later beat) | the same or better |

   If `spill` is worse on leaks or invented names, don't ship it: lower `LEARNING_RATE` or
   improve the data (more prepared books) and run again.
4. **Use it:** `MODEL=spill` in `.env`. Locally that is all. On a server, copy `models/spill/`
   there (`rsync -a models/spill server:spill/models/`) before `docker compose up -d`:
   `ollama-init` imports it as `spill`.

## Settings (`.env`)

| name | meaning |
|---|---|
| `INVITE_CODE` | code friends type to join (unset: `dev`, with a loud warning) |
| `SESSION_SECRET` | signs the session cookie (unset: random, sessions die on restart) |
| `ADMINS` | comma-separated names allowed to read book requests |
| `HTTPS` | `1` in production: Secure session cookie |
| `SITE_ADDRESS` | domain for automatic HTTPS; empty is plain HTTP |
| `MODEL` | the gossip partner, default `qwen3:1.7b`; `spill` after fine-tuning |
| `OLLAMA_URL` | default `http://ollama:11434` |
| `WEB_PORT`, `WEB_TLS_PORT` | host ports for Caddy, default 80 and 443 |
| `OLLAMA_NUM_PARALLEL` | chats answered at once, default 4 |

`BOOKS`, `TEACHER`, `EMBED_MODEL`, `QDRANT_HOST`, `REDIS_URL` are also read from the
environment (see `backend/engine/constants.py`).

## Host it on a droplet

A new 8 vCPU / 16 GB droplet, no GPU. Memory: `qwen3:1.7b` 1.4 GB + embeddings 0.3 GB +
~1 GB per Ollama slot (`OLLAMA_NUM_PARALLEL`, 4 by default) + Qdrant and Redis: 16 GB is
comfortable. CPU inference is the bottleneck, so measure first-sentence time with the local
stack before inviting people; more vCPUs or Ollama on a GPU machine are the next steps.

```sh
# on the droplet, Docker installed, domain pointing at it
git clone <this repo> && cd <repo>/spill
cp .env.example .env              # uncomment HTTPS=1 (production only); set INVITE_CODE, SESSION_SECRET, ADMINS, HTTPS=1, SITE_ADDRESS=spill.example.com
# then, from the Mac: ssh <droplet> mkdir -p <repo>/spill/backend/data/books
#                     rsync -a backend/data/books/ <droplet>:<repo>/spill/backend/data/books/
docker compose up -d --build
docker compose run --rm backend python -m engine.books index pride-and-prejudice
```

Before real friends use it: put a rate limit in front (anyone with the invite code can send
messages to the model) and keep the invite code private.

## Develop and test

```sh
cd backend && uv run pytest                 # needs no services
cd frontend && npm ci && npm test && npm run dev   # proxies /api to localhost:8000
```
