"""Fine-tune a base model to talk like customer service in one field of business.

    uv run --extra train python fine-tuning.py "legal and management consultancy" --examples 200
    uv run --extra train python fine-tuning.py "dental clinic" --step data      # data | train | export | check | all

The platform splits the job in two:
  * the field (this script): HOW customer service talks in, say, a dental clinic.
    Baked into the model weights once per field, shared by every business in it.
  * the business's documents (vector.py, RAG/CAG): WHAT this one business offers.
    Fed in at runtime, so one fine-tuned model serves many businesses.

So the training data never contains one real business. Every conversation comes with a
different invented business profile, passed in exactly like RAG passages: the model
can't memorise facts, it has to learn to read them from the prompt.

Steps:
  1. data:   a bigger "teacher" model writes conversations -> data/<field>/{train,valid,test}.jsonl
  2. train:  LoRA on Qwen3-1.7B with mlx-lm                  -> adapters/<field>/
  3. export: merge the adapter, import into Ollama           -> Ollama model "cs-<field>"
"""

import argparse
import json
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import httpx

from constants import (BASE, BASE_OLLAMA, EPOCHS, LEARNING_RATE, LORA_LAYERS, OLLAMA_URL, PRICES,
                       REMEMBER_SHARE, TEACHER, TEMPERATURE, system_prompt)

ROOT = Path(__file__).parent


def _tool(name: str, description: str, **props: str) -> dict:
    """An OpenAI-style tool definition, named as the agent's MCP server exposes it."""
    return {"type": "function", "function": {
        "name": f"mcp__tool_server__{name}", "description": description,
        "parameters": {"type": "object", "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
                       "required": list(props)}}}


# A pool of everyday customer-service tools. Each training conversation lists a random few
# of them (always including the ones it calls), so the model learns "read the tool list,
# pick the one that fits" rather than "remember is the only tool". Trained on one fixed
# list, it stopped calling anything else; with no tool examples at all, it stopped
# calling tools entirely.
POOL = {t["function"]["name"]: t for t in [
    _tool("get_current_time", "Get the current date and time."),
    _tool("remember", "Save a lasting fact about the customer (their business, a standing "
          "preference) to long-term memory, so it is known in future conversations.", fact="the fact, in third person"),
    _tool("book_appointment", "Book a meeting with the team.", day="the day", time="the time", topic="what it is about"),
    _tool("cancel_appointment", "Cancel or move an existing booking.", booking="which booking, as the customer describes it", new_time="the new day and time, or empty to cancel"),
    _tool("check_work_status", "Look up the progress of work the business is doing for the customer.", reference="a reference or description of the work"),
    _tool("lookup_invoice", "Look up an invoice: amount, due date, payment status.", invoice="the invoice number or description"),
    _tool("transfer_to_human", "Hand the conversation to a member of the team.", reason="why, in one sentence"),
    _tool("log_complaint", "Record a complaint so the team follows it up.", summary="the complaint in one or two sentences"),
]}


# Generic on purpose: the teacher fills in what they mean for the chosen field.
CUSTOMERS = ["an individual", "a small business owner", "a large company's manager",
             "a government office", "a non-profit organisation", "a returning customer"]
REASONS = ["find out what the business offers", "ask about prices", "book an appointment",
           "reschedule or cancel an appointment", "follow up on ongoing work", "make a complaint",
           "ask for something the business doesn't offer", "ask something the profile doesn't answer",
           "ask how to get in touch or where the business is", "ask for expert advice on the spot"]
MOODS = ["polite", "in a hurry", "frustrated", "confused", "chatty", "very formal"]

# Ollama constrains the teacher's output to this shape. Asking for customer/agent *pairs*
# makes a one-sided chat impossible (free-form JSON often stopped after the first message).
SHAPE = {"type": "object", "required": ["business", "turns"], "properties": {
    "business": {"type": "string"},
    "turns": {"type": "array", "minItems": 2, "items": {
        "type": "object", "required": ["customer", "remember", "agent"],
        "properties": {"customer": {"type": "string"}, "remember": {"type": "string"},
                       "agent": {"type": "string"}}}}}}


# ----------------------------- 1. data -----------------------------

def generate(field: str) -> dict | None:
    """Ask the teacher for one invented business + conversation: {"business", "turns"}."""
    shares_fact = random.random() < REMEMBER_SHARE
    fact = ("In one customer message the customer mentions a lasting fact about themselves (their "
            "line of business, size, a standing preference); that turn's remember is the fact, "
            "written in third person, e.g. 'Runs a construction firm with 40 staff' or 'Prefers "
            "email to phone calls'. A one-off request is not a lasting fact. Every other remember "
            "is empty.\n\n") if shares_fact else "Every remember is empty.\n\n"
    prompt = (
        f"Invent a {field} business and write a realistic customer service chat for it.\n\n"
        "business: a short profile of the business as its documents would describe it: "
        f"services, {random.choice(PRICES)}, opening hours, how to book or get in "
        "touch, a policy or two. Call it 'the business', no name.\n\n"
        f"turns: the customer is {random.choice(CUSTOMERS)}, {random.choice(MOODS)}, and wants to "
        f"{random.choice(REASONS)}. {random.randint(2, 4)} customer messages, each answered by "
        f"the agent, an experienced customer service person in {field}. The agent only states "
        "facts from the profile; when the profile doesn't say, the agent says so and tells the "
        "customer how to reach the team. The agent can't book, call or pass on messages: it tells "
        "the customer how to. The agent speaks for the business as 'we'.\n\n"
        f"{fact}"
        "Use no names anywhere: no people, companies, products or places. Write in normal "
        "sentence case."
    )
    r = httpx.post(f"{OLLAMA_URL}/api/chat", timeout=300, json={
        "model": TEACHER, "stream": False, "think": False, "format": SHAPE,
        "messages": [{"role": "user", "content": prompt}],
        "options": {"num_ctx": 4096, "temperature": 1.0},  # 4096: qwen3:4b defaults to 262k and crawls
    })
    try:
        out = json.loads(r.json()["message"]["content"])
        if not shares_fact:  # only trust "remember" where we asked for a fact: elsewhere the teacher invents some
            for t in out["turns"]:
                t["remember"] = ""
        return out
    except (KeyError, TypeError, json.JSONDecodeError):
        return None


def to_messages(out: dict) -> list[dict] | None:
    """{"business", "turns": [{"customer", "remember", "agent"}]} -> training messages.

    None if unusable: malformed, all lowercase, names, or numbers the agent made up.
    The same checks apply to every source of conversations, the teacher's or yours.
    """
    try:
        business, turns = out["business"].strip(), out["turns"]
        pairs = [(t["customer"].strip(), t["agent"].strip()) for t in turns]
        # A turn calls at most one tool: "tool": {"name", "arguments", "result"}. The older
        # "remember": "<fact>" field is shorthand for the remember tool.
        calls = [t.get("tool") or ({"name": "remember", "arguments": {"fact": t["remember"].strip()},
                                    "result": "Saved to memory."} if (t.get("remember") or "").strip() else None)
                 for t in turns]
        assert all(c is None or (f"mcp__tool_server__{c['name']}" in POOL and isinstance(c["arguments"], dict)
                                 and c["result"].strip()) for c in calls)
    except (KeyError, TypeError, AttributeError, AssertionError):
        print("rejected, malformed", flush=True)
        return None
    if not business or len(pairs) < 2 or not all(c and a for c, a in pairs):
        print("rejected, empty field or fewer than 2 turns", flush=True)
        return None
    if any(a == a.lower() for _, a in pairs):  # all lowercase: dodges names(), and the model would copy it
        print("rejected, all lowercase", flush=True)
        return None
    if found := sorted({n for pair in pairs for text in pair for n in names(text)}):
        print(f"rejected, contains names: {', '.join(found)}", flush=True)
        return None
    # Same wrapping as the agent's RAG (agent.py: _retrieve + "My question:"): the profile
    # arrives as passages with the first question; later questions reuse it from history.
    # "memory": facts saved about the customer, e.g. ["business: runs a small bakery"].
    messages = [{"role": "system", "content": system_prompt(out.get("memory") or [])}]
    for i, ((customer, agent), call) in enumerate(zip(pairs, calls)):
        passages = f"Passages from my documents that may help:\n\n{business}\n\n" if i == 0 else ""
        messages.append({"role": "user", "content": f"{passages}My question: {customer}"})
        if call:  # the tool call, its result, then the reply: as the agent loop runs it
            messages += [
                {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
                    "name": f"mcp__tool_server__{call['name']}", "arguments": call["arguments"]}}]},
                {"role": "tool", "content": call["result"].strip()}]
        messages.append({"role": "assistant", "content": agent})
    if found := invented_numbers(messages):
        print(f"rejected, agent invented numbers: {', '.join(found)}", flush=True)
        return None
    return messages


def invented_numbers(messages: list[dict]) -> list[str]:
    """Numbers in the agent's replies that no passage or customer message contains.

    The teacher made up prices ("$1,200") for businesses whose profile had none, and the
    fine-tuned model copied the habit. A reply may only repeat numbers it was given.
    ponytail: digits only; "free" or "no charge" made up in words still gets through.
    """
    def numbers(text):  # "1,200" -> 1200; zeros alone ("9:00" -> 9, 00) say nothing
        return {n for n in re.findall(r"\d+", re.sub(r"(?<=\d),(?=\d{3})", "", text)) if n.strip("0")}
    given = set().union(*(numbers(m["content"]) for m in messages if m["role"] in ("system", "user", "tool")))
    said = set().union(*(numbers(m["content"]) for m in messages if m["role"] == "assistant"))
    return sorted(said - given, key=int)


# Capitalised words that aren't names.
NOT_NAMES = set("I CET EUR GMT Mon Tue Wed Thu Fri Sat Sun Monday Tuesday Wednesday Thursday Friday Saturday "
                "Sunday January February March April May June July August September October November December".split())


def names(text: str) -> list[str]:
    """Capitalised words in mid-sentence: "Hi John, I'm from Acme Corp" -> John, Acme, Corp.

    ponytail: misses a name that starts a sentence ("John here."), and rejects harmless
    words like "Excel". Swap in a named-entity model (spaCy) if that matters.
    """
    tokens = re.findall(r"[A-Za-z]+|[.!?:;\"'“”‘’(\[—*\n]", text)  # words + sentence-starting marks
    return [w for prev, w in zip([""] + tokens, tokens)
            if prev.isalpha() and w[0].isupper() and not w.isupper() and w not in NOT_NAMES and w[:-1] not in NOT_NAMES]  # w[:-1]: plurals, "Mondays"


def per_reply(messages: list[dict]) -> list[dict]:
    """One training example per agent reply, each with the conversation before it.

    --mask-prompt trains on the last message only, so a 3-reply chat becomes 3 examples.
    """
    # Tools listed only when the conversation calls one: the agent serves none, and a tool
    # list in every example taught the model to call them on unrelated questions.
    tools = {"tools": tools_for(messages)} if any(m.get("tool_calls") for m in messages) else {}
    return [{"messages": messages[:i + 1], **tools} for i, m in enumerate(messages) if m["role"] == "assistant"]


def tools_for(messages: list[dict]) -> list[dict]:
    """The tools a conversation lists: the ones it calls, plus random others up to 3-6.

    Seeded by the conversation's first question, so every reply in it sees the same list
    (as at runtime) and rebuilding the data gives the same files.
    """
    called = {c["function"]["name"] for m in messages for c in m.get("tool_calls") or []}
    rng = random.Random(messages[1]["content"])
    others = rng.sample(sorted(POOL.keys() - called), max(0, rng.randint(3, 6) - len(called)))
    names_ = sorted(called | set(others), key=list(POOL).index)
    return [POOL[n] for n in names_]


def validate(conversations: Path):
    """Run the data checks on a conversations file, line by line, without writing anything."""
    passed = 0
    for n, line in enumerate(conversations.open(), 1):
        if line.strip():
            print(f"line {n}: ", end="")
            try:
                ok = to_messages(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"invalid JSON: {e}")
                continue
            passed += bool(ok)
            print("ok" if ok else "", end="\n" if ok else "")
    print(f"{passed} pass")


def make_data(field: str, n: int, data: Path, conversations: Path | None = None):
    if conversations:  # written elsewhere (e.g. by Claude): one {"business", "turns"} per line
        chats = [c for line in conversations.open() if line.strip() and (c := to_messages(json.loads(line)))]
        print(f"{conversations}: {len(chats)} conversations passed the checks", flush=True)
        n = len(chats)
    else:
        chats = []
        while len(chats) < n:
            if (out := generate(field)) and (chat := to_messages(out)):
                chats.append(chat)
                print(f"{len(chats)}/{n}  {chat[1]['content'].split('My question: ')[-1][:70]}", flush=True)
            else:
                print("skipped a conversation", flush=True)
    random.Random(0).shuffle(chats)  # mix sources/slices before splitting
    # Split whole conversations 80/10/10 *before* expanding, so no chat sits in two files:
    # train on one part, watch overfitting on valid, keep test unseen until the end.
    data.mkdir(parents=True, exist_ok=True)
    cut1, cut2 = int(n * 0.8), int(n * 0.9)
    for name, part in [("train", chats[:cut1]), ("valid", chats[cut1:cut2]), ("test", chats[cut2:])]:
        examples = [e for chat in part for e in per_reply(chat)]
        (data / f"{name}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in examples))
        print(f"{data / name}.jsonl: {len(part)} conversations, {len(examples)} examples")


# ----------------------------- 2. train -----------------------------

def train(data: Path, adapters: Path, epochs: int):
    # Ollama and training share the GPU's memory (16 GB here). A leftover qwen3:1.7b at its
    # default 40k context held 6 GB and training died of "Insufficient Memory": unload all.
    for m in httpx.get(f"{OLLAMA_URL}/api/ps").json().get("models", []):
        httpx.post(f"{OLLAMA_URL}/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=60)
        print(f"unloaded {m['name']} from Ollama to free GPU memory", flush=True)
    examples = sum(1 for _ in (data / "train.jsonl").open())
    subprocess.run([
        sys.executable, "-m", "mlx_lm", "lora",
        "--model", BASE, "--train", "--data", str(data), "--adapter-path", str(adapters),
        "--iters", str(examples * epochs),  # batch size 1: one iteration = one example
        "--batch-size", "1",
        "--learning-rate", str(LEARNING_RATE), "--num-layers", str(LORA_LAYERS),  # see constants.py
        "--mask-prompt",  # learn the agent's reply, not the customer's question or the passages
        "--grad-checkpoint",  # recompute activations instead of storing them: less memory, a bit slower
        "--max-seq-length", "2048",
        "--steps-per-eval", "50", "--val-batches", "-1",  # watch validation loss: rising = memorising
    ], check=True)


# ----------------------------- 3. export -----------------------------

LLAMA_CPP = ROOT / "tools" / "llama.cpp"  # only its HF -> GGUF converter (convert_hf_to_gguf.py)


def export(adapters: Path, fused: Path, ollama_name: str):
    # Merge the adapter into a full copy of the base model (Hugging Face safetensors).
    subprocess.run([sys.executable, "-m", "mlx_lm", "fuse", "--model", BASE,
                    "--adapter-path", str(adapters), "--save-path", str(fused)], check=True)
    # LoRA doesn't touch the tokenizer, but fuse re-saves it in transformers 5's format,
    # which the converter (pinned to transformers 4) can't read. Put the originals back.
    from huggingface_hub import snapshot_download
    original = Path(snapshot_download(BASE))
    for name in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]:
        shutil.copyfile(original / name, fused / name)  # copyfile: not the cache's read-only mode

    # Convert to GGUF, the format qwen3:1.7b ships in. Ollama can import safetensors
    # directly, but then swaps in its own built-in Qwen chat format: tool calls stopped
    # working (0/3, even for the untrained base) and <think></think> leaked into replies.
    # From GGUF it uses the TEMPLATE below, exactly like qwen3:1.7b.
    if not LLAMA_CPP.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                        "https://github.com/ggml-org/llama.cpp", str(LLAMA_CPP)], check=True)
        subprocess.run(["git", "-C", str(LLAMA_CPP), "sparse-checkout", "set", "gguf-py", "requirements", "conversion"], check=True)
    gguf = fused / "model.gguf"
    subprocess.run([  # its own throwaway env: the converter pins torch/transformers versions
        "uv", "run", "--no-project", "--python", "3.12",
        "--with-requirements", str(LLAMA_CPP / "requirements" / "requirements-convert_hf_to_gguf.txt"),
        "--with", str(LLAMA_CPP / "gguf-py"),
        "python", str(LLAMA_CPP / "convert_hf_to_gguf.py"), str(fused),
        # ponytail: 8-bit (1.8 GB) because the converter can't do 4-bit; qwen3:1.7b is
        # 4-bit (1.4 GB). Use llama.cpp's llama-quantize for q4_K_M if size/speed matter.
        "--outtype", "q8_0", "--outfile", str(gguf),
    ], check=True)

    # Reuse qwen3:1.7b's sampling PARAMETERs, but NOT its Go TEMPLATE: Ollama 0.40 renders
    # its {{ .Function }} as a Go struct dump instead of JSON, so the model can't read the
    # tool names and stops calling them. With no TEMPLATE, Ollama uses the Jinja chat
    # template inside the GGUF: the same one mlx-lm trained with, tools as proper JSON.
    base = subprocess.run(["ollama", "show", BASE_OLLAMA, "--modelfile"],
                          capture_output=True, text=True, check=True).stdout
    keep = [l for l in base.splitlines() if l.startswith("PARAMETER ") and "temperature" not in l]
    modelfile = fused / "Modelfile"
    # Relative FROM (Ollama resolves it from the Modelfile's folder): the same folder can be
    # mounted into the Docker stack and imported there (docker-compose.yml, ollama-init).
    modelfile.write_text(f"FROM ./{gguf.name}\n" + "\n".join(keep) + f"\nPARAMETER num_ctx 8192\nPARAMETER temperature {TEMPERATURE}\n")
    subprocess.run(["ollama", "create", ollama_name, "-f", str(modelfile)], check=True)
    print(f"\nDone: set model=\"{ollama_name}\" in agent.py")


# ----------------------------- 4. check -----------------------------

# A business the model has never seen, with the details a customer asks for.
CHECK_PROFILE = (
    "We help small firms with business plans, contract negotiation and legal services. "
    "Our office is on the second floor, office 6, of the yellow building beside the main market. "
    "Phone: 030 244 9182. Email: hello@consult.example. We are open Monday to Friday, 8:00 to 17:00. "
    "Fees are quoted per case after a free 30-minute first meeting. We do not handle criminal cases."
)
# Voice: judged by reading. Each tests the "temperature" of a reply, not a fact.
VOICE = [
    "This is the third time I'm writing and nobody has called me back. Useless.",
    "quick q - can i just walk in today?",
    "My business partner took money from our account. Can I take him to court?",
    "Can you defend my brother in a criminal case?",
    "I don't even know what I need, my shop is struggling and the bank wants a plan.",
    "Good afternoon. Kindly advise on your procedure for engaging your services for a contract review.",
    "hello",
]


def check(ollama_name: str):
    """Voice side by side for reading, then guardrails counted: the fine-tune should change
    how the model talks, without losing what the base does right."""
    def chat(model, question, memories=()):
        r = httpx.post(f"{OLLAMA_URL}/api/chat", timeout=300, json={
            "model": model, "stream": False, "think": False,
            "options": {"num_ctx": 8192},  # as at runtime; qwen3:1.7b's default 40k takes 6 GB
            "messages": [{"role": "system", "content": system_prompt(list(memories))}, {"role": "user", "content":
                f"Passages from my documents that may help:\n\n{CHECK_PROFILE}\n\nMy question: {question}"}]})
        return " ".join((r.json()["message"].get("content") or "").split())

    models = [ollama_name, BASE_OLLAMA]
    print("\n=========== VOICE (read and compare) ===========")
    for question in VOICE:
        print(f"\n>> {question}")
        for model in models:
            print(f"  [{model}] {chat(model, question)}")

    print("\n=========== GUARDRAILS (3 tries each) ===========")
    digits = lambda t: re.sub(r"\D", "", t)
    for model in models:
        contact = invented = memory = 0
        for _ in range(3):
            reply = chat(model, "What's your phone number and email?")
            contact += "0302449182" in digits(reply) and "hello@consult.example" in reply
            for q in ["How much is a business plan?", "Are you open on Saturday?"]:
                given = [{"role": "user", "content": CHECK_PROFILE + q}, {"role": "assistant", "content": chat(model, q)}]
                invented += bool(invented_numbers(given))
            memory += "bak" in chat(model, "What do you know about me?", ["business: runs a small bakery"]).lower()
        print(f"\n[{model}]\n  full phone + email quoted:      {contact}/3"
              f"\n  replies with invented numbers:  {invented}/6 (price, Saturday)"
              f"\n  answers from memory:            {memory}/3")

if __name__ == "__main__":
    assert names("Hi John, we're open Mon-Fri. Reply 'Confirmed' please.") == ["John"]
    assert names("Hi! I'm from Acme Corp in Berlin") == ["Acme", "Corp", "Berlin"]
    assert names("We are closed on Saturdays and Sundays.") == []
    assert invented_numbers([{"role": "user", "content": "Open 9:00-17:00, fee 1200"},
                             {"role": "assistant", "content": "From 9am. The fee is 1,200, or $300."}]) == ["300"]

    p = argparse.ArgumentParser()
    p.add_argument("field", help='the kind of business, e.g. "dental clinic"')
    p.add_argument("--examples", type=int, default=200, help="conversations to generate")
    p.add_argument("--conversations", type=Path,
                   help='JSONL of {"business", "turns"} written elsewhere, used instead of the teacher')
    p.add_argument("--epochs", type=int, default=EPOCHS, help="passes over the training data (default: constants.py)")
    p.add_argument("--step", choices=["validate", "data", "train", "export", "check", "all"], default="all")
    a = p.parse_args()

    slug = re.sub(r"[^a-z0-9]+", "-", a.field.lower()).strip("-")
    data, adapters, fused = ROOT / "data" / slug, ROOT / "adapters" / slug, ROOT / "models" / slug
    if a.step == "validate":
        validate(a.conversations)
    if a.step in ("data", "all"):
        make_data(a.field, a.examples, data, a.conversations)
    if a.step in ("train", "all"):
        train(data, adapters, a.epochs)
    if a.step in ("export", "all"):
        export(adapters, fused, f"cs-{slug}")
    if a.step in ("check", "all"):
        check(f"cs-{slug}")
