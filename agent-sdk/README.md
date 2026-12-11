# Customer-service chatbot, multi-tenant

One fine-tuned small model (Qwen3-1.7B on Ollama) answers customers for many businesses
("tenants"). Each tenant has its own documents; each customer has their own conversation
and memory.

| | shared or per tenant | where |
|---|---|---|
| model: the *voice* of customer service in a field | shared | Ollama, `cs-<field>` |
| documents (RAG) | per tenant | Qdrant, an alias named after the tenant |
| passages already sent (CAG) | per conversation | the conversation's history, reused from Ollama's KV cache |
| conversation | per tenant + customer | one agent session each (`server.py`) |
| memory: lasting facts about a customer | per tenant + customer | Redis, `memory:<tenant>:<customer>` |

Files: `agent.py` the agent, `server.py` HTTP + chat page (`chat.html`) + website bubble (`widget.js`), `vector.py`
indexing and search, `fine-tuning.py` the model, `constants.py` every setting.

## Architecture

```
                     ┌──────────── docker-compose.yml ────────────┐
customer ── HTTPS ─▶ Caddy ──▶ agent ×N ──▶ Ollama   (the model)  │
                     │  same customer ─┘ ├─▶ Qdrant  (documents, per tenant)
                     │  -> same agent    └─▶ Redis   (memory, per customer)
                     └────────────────────────────────────────────┘
          you ── docker compose run agent python vector.py ──▶ Qdrant (live)
```

Every box is its own container, found by an environment variable (`OLLAMA_URL`,
`QDRANT_HOST`, `REDIS_URL`): any of them can later move to a managed service or another
machine without code changes.

* **Documents update live.** `vector.py` builds a new version of the tenant's collection
  next to the old one, then switches the tenant's alias to it in one atomic step. Agents
  keep answering throughout; nothing restarts. Unchanged passages keep their ids, so open
  conversations stay consistent.
* **Agents scale sideways.** A conversation lives in the agent that started it, so Caddy
  routes each customer (the `X-Customer` header) to the same agent every time. Memory is
  in Redis, shared by all agents.

## Run it with Docker

Needs the exported model in `models/<field>/` (`model.gguf` + `Modelfile`) and documents
in `documents/<tenant>/` (PDF, txt, md...).

```sh
docker compose up -d --build                                        # first start imports the model
docker compose run --rm agent python vector.py documents/nynkotab   # index a tenant
open http://localhost/nynkotab                                      # its chat page
```

* **Add or update a tenant:** put its files in `documents/<tenant>/` and run the
  `vector.py` line for it, while everything runs. The tenant id is the folder name
  (letters, digits, `-`, `_`).
* **More agents:** `docker compose up -d --scale agent=4` (default 2, or `AGENTS=4`).
* **API:** `POST /<tenant>/chat`, header `X-Customer: <random id you keep>`, body
  `{"message": "..."}` -> `{"reply", "customer"}`.

## Host it on a small server (e.g. a DigitalOcean droplet)

No GPU needed: Ollama runs the model on the CPU. Size it for memory first:

* RAM: model 1.8 GB + embeddings 0.3 GB + ~1 GB per Ollama slot (`OLLAMA_NUM_PARALLEL`,
  default 2) + ~0.15 GB per open conversation (`MAX_CONVERSATIONS` per agent), plus
  Qdrant and Redis. **8 GB** fits the defaults.
* Speed: CPU inference is slow, and it's the bottleneck: more agents don't make the model
  faster. Measure with the local Docker stack (also CPU-only) before choosing a size.
  Next steps when it's too slow: a 4-bit model, more vCPUs, or Ollama on a GPU machine
  (point `OLLAMA_URL` at it).

```sh
# on the server, with Docker installed and a domain pointing at it
git clone <this repo> && cd agent-sdk
rsync -av models/<field>/{model.gguf,Modelfile} server:agent-sdk/models/<field>/   # from your machine
rsync -av documents/ server:agent-sdk/documents/
SITE_ADDRESS=chat.example.com docker compose up -d --build                         # HTTPS via Caddy
```

Before real customers use it: add a rate limit (Caddy plugin or a proxy in front), as
anyone who can reach the page can send messages to the model.

## Put the chat on a website

One line before `</body>` on the business's site:

```html
<script src="https://chat.example.com/widget.js" data-tenant="<tenant>"
        data-title="Chat with us" data-color="#0b1b31" defer></script>
```

Then allow that site, or the browser blocks the replies:
`ALLOWED_ORIGINS=https://example.com,https://www.example.com docker compose up -d`.
The default, `*`, lets any website use your model.

## Run it without Docker

Needs Ollama, Qdrant on `localhost:6333` and Redis on `localhost:6379`
(`docker run -d -p 6379:6379 redis:7-alpine`).

```sh
uv run python vector.py                  # index documents/<KNOWLEDGE> from constants.py
uv run python agent.py                   # chat in the terminal
uv run python server.py                  # http://localhost:8000/<tenant>
```

## Fine-tune the model (Mac, Apple silicon)

```sh
uv run --extra train python fine-tuning.py "legal and management consultancy" \
    --conversations data/legal-and-management-consultancy/claude/rebuild/all.jsonl
```

Steps: `data` -> `train` (LoRA, mlx-lm) -> `export` (GGUF into Ollama) -> `check`. See the
docstring of `fine-tuning.py`.
