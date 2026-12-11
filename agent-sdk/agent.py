"""The customer-service agent: RAG over a tenant's documents, per-customer memory.

    uv run python agent.py                 # chat in the terminal, as tenant KNOWLEDGE
    uv run python agent.py --tenant acme   # ...as another tenant
    uv run python server.py                # the same agent over HTTP, for every tenant

Multi-tenant: one fine-tuned model serves every business. A `Chat` is one customer's
conversation with one tenant (business):
  * RAG: it searches only that tenant's documents in Qdrant (vector.py indexes them, live).
  * context: its own Claude Code CLI session, so every turn sees the earlier ones, plus its
    own cache of the passages already sent (CAG: sent once, then reused from history).
  * memory: lasting facts about the customer, kept in Redis under memory:<tenant>:<customer>.
The model runs on Ollama through its Anthropic-compatible API (Claude Agent SDK -> Claude
Code CLI -> Ollama).
"""

import argparse
import asyncio
import itertools
import json
import re
import sys
import threading
from typing import cast

import httpx
import redis
from claude_agent_sdk import (
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ResultMessage,
    StreamEvent,
)

import vector
from constants import EMBED_MODEL, KNOWLEDGE, MODEL, OLLAMA_URL, REDIS_URL, system_prompt

BLOCK_STATUS = {"thinking": "thinking", "redacted_thinking": "thinking", "text": "typing"}
ID = re.compile(r"[A-Za-z0-9_-]{1,64}")  # tenant and customer ids: they end up in Redis keys
store = redis.Redis.from_url(REDIS_URL, decode_responses=True)


# ----------------------- TOOLS -----------------------
# None for now: the model gets no tools, so it can't call one by mistake. To add one, define
# it with @tool, serve it with create_sdk_mcp_server, and pass mcp_servers= and
# allowed_tools=["mcp__tool_server__<name>"] in Chat below. The model is trained without
# tools (and told it can't book or call): retrain with tool examples first (fine-tuning.py's
# POOL, data/<field>/claude/tools*.jsonl), and tell it in SYSTEM what it can now do.


# ----------------------- MEMORY -----------------------
# Memory isn't a tool: a 1.7B model calls a "remember" tool unreliably (2/9 in the check).
# Instead, after every message a separate small request asks the same model to copy two
# fields out of it, constrained by a JSON schema. Measured on 6 messages with a fact and
# 8 without: 6/6 found, 0/8 invented. A free-form list of facts invented facts for 5/8, and
# a third "name" field made it copy "email" from the examples into unrelated answers.
EXTRACT = """From one customer message, copy two things if the customer states them about themselves, otherwise leave them empty.
business: the business they run or the organisation they are (e.g. "runs a small bakery").
contact: how they want to be contacted (e.g. "text messages, not calls").
Questions and requests are not facts. Examples:
"Are you open on Saturday?" -> business: "", contact: ""
"How can I get in touch with you?" -> business: "", contact: ""
"I own a salon, can you draft a lease?" -> business: "owns a salon", contact: ""
"Email me please, I can't take calls." -> business: "", contact: "email, no calls\""""
FACTS = {"type": "object", "required": ["business", "contact"],
         "properties": {"business": {"type": "string"}, "contact": {"type": "string"}}}


def memory_key(tenant: str, customer: str) -> str:
    return f"memory:{tenant}:{customer}"


def saved_facts(tenant: str, customer: str) -> list[str]:
    """The facts remembered about a customer, oldest first."""
    # str, not bytes: the client has decode_responses=True, which redis's type hints can't see.
    return cast(list[str], store.lrange(memory_key(tenant, customer), 0, -1))


def remember_facts(tenant: str, customer: str, message: str) -> list[str]:
    """Save the lasting facts in one customer message to their memory; return the new ones."""
    r = httpx.post(f"{OLLAMA_URL}/api/chat", timeout=120, json={
        "model": MODEL, "stream": False, "think": False, "format": FACTS,
        "options": {"temperature": 0, "num_ctx": 2048},
        "messages": [{"role": "system", "content": EXTRACT}, {"role": "user", "content": message}]})
    r.raise_for_status()
    got = json.loads(r.json()["message"]["content"])
    # Grounded: a fact must share a word with the message. The model sometimes copies a
    # word from the prompt's examples ("How can I get in touch?" -> contact: "email").
    said = set(re.findall(r"[a-z]{4,}", message.lower()))
    key = memory_key(tenant, customer)
    known = " ".join(saved_facts(tenant, customer)).lower()
    new = [f"{k}: {v.strip()}" for k, v in got.items()
           if k in FACTS["properties"] and v.strip() and v.strip().lower() not in known
           and set(re.findall(r"[a-z]{4,}", v.lower())) & said]
    if new:
        store.rpush(key, *new)
    return new


# ----------------------- THE CONVERSATION -----------------------
def is_tenant(tenant: str) -> bool:
    """A tenant exists once its documents are indexed: its id is a Qdrant alias (vector.py)."""
    return bool(ID.fullmatch(tenant)) and tenant in vector.tenants()


class Chat:
    """One customer's conversation with one tenant. `async with Chat(t, c) as chat: await chat.ask(...)`."""

    def __init__(self, tenant: str, customer: str):
        if not ID.fullmatch(customer) or not is_tenant(tenant):
            raise ValueError(f"unknown tenant or invalid customer id: {tenant!r}, {customer!r}")
        self.tenant, self.customer = tenant, customer
        memories = saved_facts(tenant, customer)
        # CAG cache: id -> label of every passage already sent in this conversation.
        # ponytail: grows for the whole session; past the 8k context Ollama drops the oldest
        # turns, passages included. Evict old ids (or summarise) if sessions get that long.
        self.sent: dict = {}
        self.saving: set[asyncio.Task] = set()  # memory extractions still running
        self.lock = asyncio.Lock()  # one message at a time per conversation
        self.client = ClaudeSDKClient(options=ClaudeAgentOptions(
            model=MODEL,
            system_prompt=system_prompt(memories),  # the same text the model was trained with
            # Keep the request inside the local model's 8k context: no built-in tools,
            # no MCP servers/plugins/settings inherited from ~/.claude.
            tools=[],
            strict_mcp_config=True,
            setting_sources=[],
            env={"ANTHROPIC_BASE_URL": OLLAMA_URL, "ANTHROPIC_AUTH_TOKEN": "ollama", "ANTHROPIC_API_KEY": "ollama"},
            permission_mode="default",
            include_partial_messages=True,  # stream events, so the terminal spinner can show live status
            # Don't save sessions to ~/.claude/projects: the VS Code panel lists them and
            # tries to title them with the local model -> unrecognized_model warning.
            extra_args={"no-session-persistence": None},
            # The CLI also prints that warning itself; drop it, pass other stderr through.
            stderr=lambda line: None if "unrecognized_model" in line else print(line, file=sys.stderr),
        ))

    async def __aenter__(self):
        await self.client.connect()
        return self

    async def __aexit__(self, *exc):
        await asyncio.gather(*self.saving, return_exceptions=True)
        await self.client.disconnect()

    async def ask(self, message: str, status=lambda s: None) -> str:
        """Send one customer message, return the reply. `status` gets live updates ("thinking", "using ...")."""
        async with self.lock:
            status("searching documents")
            passages = await asyncio.to_thread(self._retrieve, message)
            status("thinking")
            await self.client.query(f"{passages}\n\nMy question: {message}")
            result = None
            async for m in self.client.receive_response():
                if isinstance(m, StreamEvent) and m.event.get("type") == "content_block_start":
                    block = m.event["content_block"]
                    status(f"using {block['name'].split('__')[-1]}" if block["type"] == "tool_use"
                           else BLOCK_STATUS.get(block["type"], "thinking"))
                elif isinstance(m, ResultMessage):
                    result = m
        # Memory after the reply, in the background: it only matters for later conversations.
        task = asyncio.create_task(asyncio.to_thread(remember_facts, self.tenant, self.customer, message))
        self.saving.add(task)
        task.add_done_callback(self._saved)
        if result is None or result.is_error:
            raise RuntimeError(f"the model failed: {result.result if result else 'no result'}")
        return result.result or ""

    def _saved(self, task: asyncio.Task):
        self.saving.discard(task)
        if task.cancelled():
            return
        if task.exception():
            print(f"memory: extraction failed: {task.exception()}", file=sys.stderr)
        elif new := task.result():
            print(f"memory {self.tenant}/{self.customer}: saved {'; '.join(new)}", file=sys.stderr)

    def _retrieve(self, question: str) -> str:
        """RAG + CAG: look up the tenant's nearest passages, but send only the new ones.

        Everything sent stays in the chat history, and Ollama keeps that history in its
        KV cache. So a passage sent once is reused by every later question: it is never
        sent or re-read again, only pointed to by its label.
        Runs on every message, not as a tool: qwen3 1.7b rarely calls a search tool.
        """
        # ponytail: always 4 passages, even for "hi"; add a score cutoff if that adds noise.
        hits = vector.search(self.tenant, question, 4)
        reused = [self.sent[h.id] for h in hits if h.id in self.sent]
        new = [h for h in hits if h.id not in self.sent]
        self.sent.update({h.id: f"[{h.payload['source']} · {h.payload['section']}]" for h in new})  # type: ignore
        text = "".join(f"\n\n{self.sent[h.id]}\n{h.payload['text']}" for h in new)  # type: ignore
        if reused:
            text += "\n\nAlso relevant, sent earlier in this conversation:\n" + "\n".join(reused)
        return "Passages from my documents that may help:" + text


def warm_up():
    """Ask Ollama to load both models now and keep them in memory for 30 minutes.

    A request with a model and no prompt/input just loads it (~3s for qwen3 cold).
    Later chat requests restart the 30-minute timer, so they stay loaded while in use.
    """
    for endpoint, model in [("generate", MODEL), ("embed", EMBED_MODEL)]:
        try:
            httpx.post(f"{OLLAMA_URL}/api/{endpoint}", json={"model": model, "keep_alive": "30m"}, timeout=120)
        except httpx.HTTPError:
            pass  # best effort: if it fails, the first message loads the model instead


# ----------------------- TERMINAL -----------------------
async def _spin(state):
    for frame in itertools.cycle("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"):
        print(f"\r{frame} {state['status']}…\033[K", end="", flush=True)
        await asyncio.sleep(0.1)


async def _terminal(tenant: str, customer: str):
    async with Chat(tenant, customer) as chat:
        while (message := input("Type here: ")).strip().lower() != "exit":
            state = {"status": "thinking"}
            spinner = asyncio.create_task(_spin(state))
            try:
                reply = await chat.ask(message, lambda s: state.update(status=s))
            except RuntimeError as e:
                reply = f"Error: {e}"
            finally:
                spinner.cancel()
                print("\r\033[K", end="")  # wipe the spinner line
            print("Assistant's response:", reply)


def begin():
    p = argparse.ArgumentParser()
    p.add_argument("--tenant", default=KNOWLEDGE, help="which business's documents to use (a Qdrant collection)")
    p.add_argument("--customer", default="local", help="whose memory to use")
    a = p.parse_args()
    try:
        store.ping()
    except redis.ConnectionError:
        sys.exit(f"Redis isn't reachable at {REDIS_URL} (customer memory lives there). "
                 "Start one: docker run -d -p 6379:6379 redis:7-alpine")
    threading.Thread(target=warm_up, daemon=True).start()  # load the models while the CLI starts
    asyncio.run(_terminal(a.tenant, a.customer))


if __name__ == "__main__":
    begin()
