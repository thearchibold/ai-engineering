import asyncio
import itertools
import sys
import threading
from datetime import datetime
from pathlib import Path

import httpx
from claude_agent_sdk import (
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ResultMessage,
    StreamEvent,
    create_sdk_mcp_server,
    tool,
)

import vector

# Long-term memory is just a text file. The model writes to it with the `remember`
# tool, and begin() pastes it into the system prompt at every startup.
MEMORY_FILE = Path(__file__).parent / "memory.md"


@tool(
        "get_current_time",
        description="Get the current time in a human-readable format.",
        input_schema={},
)
async def get_current_time(args):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return {"content": [{"type": "text", "text": now}]}


@tool(
        "remember",
        description="Save a lasting fact about the user (name, preferences, projects) "
        "to long-term memory so you still know it in future sessions.",
        input_schema={"fact": str},
)
async def remember(args):
    with MEMORY_FILE.open("a") as f:
        f.write(f"- {args['fact']}\n")
    return {"content": [{"type": "text", "text": "Saved to memory."}]}

@tool(
        "search_documents",
        description="Search the user's documents for relevant passages to answer their question.",
        input_schema={"question": str},
)
async def get_context(args):
    question = args["question"]
    """RAG: fetch the nearest chunks from Qdrant and send them along with the question.

    Retrieval runs on every message instead of as a tool: qwen3 1.7b called a
    search tool 1 time in 6, but answered from attached passages 6 times in 6.
    """
    # ponytail: always 4 passages, even for "hi"; add a score cutoff if that adds noise.
    hits = vector.search(question, 4)
    passages = "\n\n".join(
        f"[{h.payload['source']} · {h.payload['section']}]\n{h.payload['text']}" for h in hits  # type: ignore
    )
    return {"content": [{"type": "text", "text": f"Passages from my documents that may help:\n\n{passages}\n\nMy question: {question}"}]   }



mcp_tools = create_sdk_mcp_server(
    name="tool_server",
    version="1.0.0",
    tools=[get_current_time, remember, get_context],
)



def begin():
    memories = MEMORY_FILE.read_text() if MEMORY_FILE.exists() else "(nothing yet)"
    options = ClaudeAgentOptions(
        model="qwen3-small",
        system_prompt=(
            "You are a helpful assistant.\n"
            "When the user tells you a lasting fact about themselves, call the remember tool.\n"
            "Each message may come with passages from the user's documents. For questions "
            "about their CV, work or documents, answer only from those passages.\n\n"
            f"What you remember about the user from past sessions:\n{memories}"
        ),
        mcp_servers={"tool_server": mcp_tools},
        # Keep the request inside the local model's 8k context: no built-in tools,
        # no MCP servers/plugins/settings inherited from ~/.claude.
        tools=[],  # built-ins off; MCP tools from mcp_servers still load
        strict_mcp_config=True,
        setting_sources=[],
        allowed_tools=[
            "mcp__tool_server__get_current_time",
            "mcp__tool_server__remember",
            "mcp__tool_server__search_documents",
        ],
        env={
            "ANTHROPIC_BASE_URL": "http://localhost:11434",
            "ANTHROPIC_AUTH_TOKEN": "ollama",
            "ANTHROPIC_API_KEY": "ollama",
        },
        permission_mode="default",
        include_partial_messages=True,  # stream events, so the spinner can show live status
        # Don't save sessions to ~/.claude/projects: the VS Code panel lists them and
        # tries to title them with qwen3-small -> unrecognized_model warning.
        extra_args={"no-session-persistence": None},
        # The CLI also prints that warning itself; drop it, pass other stderr through.
        stderr=lambda line: None if "unrecognized_model" in line else print(line, file=sys.stderr),
    )
    # Load the models while the CLI starts up, so the first message doesn't wait for it.
    threading.Thread(target=_warm_up, daemon=True).start()
    asyncio.run(_run(options))


def _warm_up():
    """Ask Ollama to load both models now and keep them in memory for 30 minutes.

    A request with a model and no prompt/input just loads it (~3s for qwen3 cold).
    Later chat requests restart the 30-minute timer, so they stay loaded while in use.
    """
    for endpoint, model in [("generate", "qwen3-small"), ("embed", vector.EMBED_MODEL)]:
        try:
            httpx.post(f"http://localhost:11434/api/{endpoint}",
                       json={"model": model, "keep_alive": "30m"}, timeout=60)
        except httpx.HTTPError:
            pass  # best effort: if it fails, the first message loads the model instead


async def _run(options):
    # Short-term memory: one ClaudeSDKClient = one conversation, so every turn sees
    # the earlier turns. (A fresh query() per message would start from zero each time.)
    async with ClaudeSDKClient(options=options) as client:
        while (user_message := input("Type here: ")).strip().lower() != "exit":
            state = {"status": "thinking"}
            spinner = asyncio.create_task(_spin(state))
            result = None
            try:
                await client.query(user_message)
                async for message in client.receive_response():
                    # Live events: a new content block starting tells us what the model is doing.
                    if isinstance(message, StreamEvent) and message.event.get("type") == "content_block_start":
                        block = message.event["content_block"]
                        if block["type"] == "tool_use":
                            state["status"] = f"using {block['name'].split('__')[-1]}"
                        else:
                            state["status"] = BLOCK_STATUS.get(block["type"], state["status"])
                    elif isinstance(message, ResultMessage):
                        result = message
            finally:
                spinner.cancel()
                print("\r\033[K", end="")  # wipe the spinner line
            if result:
                label = "Error:" if result.is_error else "Assistant's response:"
                print(label, result.result)


BLOCK_STATUS = {"thinking": "thinking", "redacted_thinking": "thinking", "text": "typing"}


async def _spin(state):
    for frame in itertools.cycle("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"):
        print(f"\r{frame} {state['status']}…\033[K", end="", flush=True)
        await asyncio.sleep(0.1)
