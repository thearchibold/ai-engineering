"""Fine-tune Qwen3-1.7B to *talk* like Spill's gossiping friend, never to know a book.

    cd backend
    uv run --extra train python -m training.finetune --step all --examples 300
    uv run --extra train python -m training.finetune --step data      # data | train | export | check | all

Facts come from the prompt at runtime (beats, passages), so the training data never teaches any:
every conversation is rebuilt with the runtime's own prompt functions (engine/gossip.py) from a
beat sheet the model is handed, and thrown out if a reply names someone not introduced yet or
anyone it wasn't given. Sources: book.json files in training/books/ (public-domain books that are
NOT in the library) and books the teacher invents.

  1. data:   the teacher (C.TEACHER) writes chats  -> training/data/{train,valid,test,cases}.jsonl
  2. train:  LoRA on C.BASE with mlx-lm            -> training/adapters/
  3. export: fuse, GGUF q8_0, Modelfile, import    -> models/<name>/ and the Ollama model <name>
  4. check:  <name> vs C.BASE_OLLAMA on the test split
"""

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import httpx

from engine import beats as B
from engine import constants as C
from engine import gossip, guard, llm

TRAINING = Path(__file__).parent
DATA, ADAPTERS, FUSED = TRAINING / "data", TRAINING / "adapters", TRAINING / "fused"
MODELS = C.ROOT.parent / "models"  # models/spill/ is what docker-compose's ollama-init imports
LLAMA_CPP = Path(os.environ.get("LLAMA_CPP", TRAINING / "tools" / "llama.cpp"))  # only its HF -> GGUF converter

_STR = {"type": "string"}


# ----------------------------- 1. data -----------------------------

GENRES = ["romance", "murder mystery", "fantasy quest", "family drama", "boarding-school story", "sea adventure",
          "gothic tale", "comedy of manners", "science fiction", "historical saga", "small-town scandal"]
FEELINGS = ["can't stand them", "adores them", "thinks they're up to something", "feels sorry for them",
            "finds them hilarious", "doesn't trust them", "wants them to be happy"]

# One scenario per conversation. Every one starts with a burst, so each prompt carries a beat sheet.
SCENARIOS = {
    "opener": ["go", "go"],                 # the friend bites on the chapter's tease
    "bursts": ["go", "message", "go"],      # go-on bursts with a reaction in between
    "question": ["go", "go", "message"],    # a question about something already told
    "spoiler": ["go", "message", "go"],     # "how does it end?": the partner teases
    "memory": ["go", "message"],            # a "You remember:" line gets recalled
    "wrapup": ["go", "go", "message"],      # the chapter ends
}
ASK = {
    "bursts": "reacts to the last burst (shock, a laugh, an opinion); the partner reacts back and adds nothing new",
    "question": "asks about something already told; the partner answers only from what has been told",
    "spoiler": "asks what happens next or how it ends; the partner won't say: teases and keeps them curious",
    "memory": "chats about the story; the partner brings up the friend's own opinion of a character, remembered as \"{memory}\"",
    "wrapup": "reacts to the end of the chapter; the partner sums up the drama and teases what's to come",
}

CHAT = """Write a chat for Spill, an app where a reader (the friend) gets a book told by their best friend who has read it (the partner), burst by burst, like gossip over text.

The book: {title} by {author}.
The story so far:
{story}
Chapter {n}.

{turns}

The partner: warm, chatty, dramatic, a little nosy. 2 to 4 short sentences per reply. Tells only what the turn's beats and earlier turns say, in their own words, and never hints at anything later. Names only characters the beats so far or the story so far name. Normal sentence case.
For each turn write "friend" (what the friend types, empty when they tap a button) and "partner" (the reply)."""

INVENT = """Invent a {genre} novel that doesn't exist: a title, an author and 3 chapters.
Each chapter: a title, a one-paragraph summary, 6 to 10 beats in story order, and 3 openers.
A beat: what happens, in one sentence; who is in it (names exactly as you write them everywhere); one short line a character says, or an empty string; juicy=true if it is gossip-worthy.
Bring new characters into every chapter.
An opener: a "did you hear..." tease of the chapter as a gossiping friend, naming only characters from earlier chapters or the chapter's first beat and revealing no beat, with 3 short actions: questions the tease makes the friend want to ask."""
_BOOK = {"type": "object", "required": ["title", "author", "chapters"], "properties": {
    "title": _STR, "author": _STR,
    "chapters": {"type": "array", "minItems": 3, "maxItems": 3, "items": {
        "type": "object", "required": ["title", "summary", "beats", "openers"], "properties": {
            "title": _STR, "summary": _STR, "beats": B._SHEET["properties"]["beats"],
            "openers": B._OPENERS["properties"]["openers"]}}}}}

REJECTED = Counter()


def _reject(reason: str) -> None:
    REJECTED[reason.split(":")[0]] += 1
    print(f"rejected, {reason}", flush=True)


def _teacher(prompt: str, schema: dict) -> dict:
    return json.loads(llm.chat([{"role": "user", "content": prompt}], model=C.TEACHER, format=schema,
                               options={"temperature": 1.0}))


def invent() -> dict | None:
    """A made-up book in book.json's shape: no real book's facts, just practice reading beats."""
    try:
        got = _teacher(INVENT.format(genre=random.choice(GENRES)), _BOOK)
        chs = [{"n": n, **c} for n, c in enumerate(got["chapters"], 1)]
        return {"id": "invented", "title": got["title"], "author": got["author"],
                "introduced": B.introduced(chs), "openers": [], "chapters": chs}
    except (ValueError, KeyError, TypeError):
        return None


def plan(book: dict, chapter: int, scenario: str) -> tuple[dict, list[str]]:
    """The conversation's skeleton ({"start", "opener", "memories", "turns"}) and the teacher's turn lines."""
    ch = book["chapters"][chapter - 1]
    beats = ch["beats"]
    cuts = [0]  # where each burst starts, as the runtime cuts them
    while cuts[-1] < len(beats):
        cuts.append(gossip.next_burst(beats, cuts[-1]))
    ops = (book.get("openers") if chapter == 1 else None) or ch.get("openers") or []
    # The scenario may sit later in the chapter, but every chat starts at the first beat: the bursts before
    # it are real go turns, so all a reply may draw on is in its messages (the runtime's history).
    if scenario == "opener" and ops:
        skip = 0
    elif scenario == "wrapup":
        skip = max(0, len(cuts) - 1 - SCENARIOS[scenario].count("go"))
    else:
        skip = random.randrange(min(3, len(cuts) - 1))  # ponytail: at most 2 bursts first, to keep chats short
    actions = ["go"] * skip + SCENARIOS[scenario]
    out = {"turns": []}
    lines, beat = [], 0
    for i, action in enumerate(actions, 1):
        if action == "go":
            if beat == len(beats):
                continue  # a short chapter can run out of bursts; the chat is just shorter
            end = gossip.next_burst(beats, beat)
            say = f"the partner tells these beats: {json.dumps(beats[beat:end])} " + (
                "That's the end of the chapter: wrap it up." if end == len(beats) else "End on a hook.")
            if i == 1 and scenario == "opener" and ops:
                o = random.choice(ops)
                out["opener"], friend = o["text"], random.choice(o["actions"])
                lines.append(f'Turn {len(lines) + 1}: after the partner\'s tease "{o["text"]}" the friend taps "{friend}"; {say}')
            else:
                friend = ""
                lines.append(f'Turn {len(lines) + 1}: the friend taps "Go on"; {say}')
            beat = end
        else:
            memory = ""
            if scenario == "memory" and (told := sorted(gossip.allowed_names(book, chapter, beat))):
                memory = f"{random.choice(told)}: {random.choice(FEELINGS)}"  # memory.recall's format
                out["memories"] = [memory]
            friend = None  # the teacher writes it
            lines.append(f"Turn {len(lines) + 1}: the friend {ASK[scenario].format(memory=memory or 'nothing yet')}.")
        out["turns"].append({"action": action, "friend": friend})
    return out, lines


def generate(book: dict, chapter: int) -> dict | None:
    """The teacher writes one conversation of a random scenario: {"turns": [{action, friend, partner}], ...}."""
    out, lines = plan(book, chapter, random.choice(list(SCENARIOS)))
    prompt = CHAT.format(title=book["title"], author=book["author"], n=chapter, turns="\n".join(lines),
                         story=gossip.story_so_far(book, chapter))
    n = len(lines)
    schema = {"type": "object", "required": ["turns"], "properties": {"turns": {
        "type": "array", "minItems": n, "maxItems": n, "items": {
            "type": "object", "required": ["friend", "partner"], "properties": {"friend": _STR, "partner": _STR}}}}}
    try:
        got = _teacher(prompt, schema)["turns"]
        for t, g in zip(out["turns"], got, strict=True):
            t["partner"] = g["partner"]
            if t["friend"] is None:
                t["friend"] = g["friend"]
        return out
    except (ValueError, KeyError, TypeError):
        return None


# Capitalised words that aren't names (ported from agent-sdk, plus titles: "Mr" names no one by itself).
NOT_NAMES = set("I CET EUR GMT Mon Tue Wed Thu Fri Sat Sun Monday Tuesday Wednesday Thursday Friday Saturday "
                "Sunday January February March April May June July August September October November December "
                "Mr Mrs Miss Ms Dr St Lady Lord Sir Madam Aunt Uncle Chapter".split())


def names(text: str, characters=()) -> list[str]:
    """Capitalised words in mid-sentence: "Hi John, I'm from Acme Corp" -> John, Acme, Corp.

    ponytail: misses a name that starts a sentence ("John here."), and rejects harmless
    words like "Excel". Swap in a named-entity model (spaCy) if that matters.
    """
    text = re.sub(r"\b(Mr|Mrs|Ms|Dr|St)\.", r"\1", text)  # "Mr. Darcy": that "." ends no sentence
    tokens = re.findall(r"[A-Za-z]+|[.!?:;\"'“”‘’(\[—*\n]", text)  # words + sentence-starting marks
    first = {w for c in characters for w in c.split()}
    tokens = [w.title() if w.isupper() and w.title() in first else w for w in tokens]  # WICKHAM is still Wickham
    return [w for prev, w in zip([""] + tokens, tokens)
            if prev.isalpha() and w[0].isupper() and not w.isupper() and w not in NOT_NAMES and w[:-1] not in NOT_NAMES]


def _words(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z]+", text))


# Quoted text: "..." or “...”, and '...' or ‘...’ not glued to a word (so "don't" or "Julian’s" don't open one).
QUOTED = re.compile(r'"([^"\n]+)"|“([^”\n]+)”|(?<!\w)\'(.+?)\'(?!\w)|(?<!\w)‘(.+?)’(?!\w)')


def quotes(text: str) -> list[str]:
    """Quoted passages of 3+ words."""
    return [q for m in QUOTED.finditer(text) if len((q := next(g for g in m.groups() if g)).split()) >= 3]


def to_messages(book: dict, chapter: int, out: dict) -> list[dict] | None:
    """The teacher's {"turns": [{"action": "go"|"message", "friend", "partner"}]} -> runtime-format messages.

    Optional: "opener" (the tease the friend bit on), "memories". The chat starts at the chapter's first beat.
    None if rejected: a reply that is all lowercase, names someone not introduced yet (guard.leaks),
    names anyone not in its messages, or quotes 3+ words that no beat in its messages says.
    """
    try:
        beats = book["chapters"][chapter - 1]["beats"]
        beat = 0
        turns = [(t["action"], t["friend"].strip(), t["partner"].strip()) for t in out["turns"]]
        memories = list(out.get("memories") or [])
    except (KeyError, TypeError, AttributeError, ValueError, IndexError):
        return _reject("malformed")
    if not turns:
        return _reject("no turns")
    msgs = [{"role": "system", "content": gossip.system_prompt(book, chapter)}]
    if out.get("opener"):
        msgs.append({"role": "assistant", "content": out["opener"]})
    for action, friend, partner in turns:
        if action == "go" and beat < len(beats):
            end = gossip.next_burst(beats, beat)
            content = gossip.spill_turn(chapter, beats, beat, end, friend or None)
            beat = end
        elif action == "message" and friend:
            # ponytail: no passages: invented books have no text. Chunk earlier chapters' text if replies to passages read badly
            content = gossip.friend_turn(friend, [], memories)
        else:
            return _reject(f"bad turn: {action}")
        if not partner or partner == partner.lower():  # all lowercase dodges names(), and the model would copy it
            return _reject("empty or all-lowercase reply")
        allowed = gossip.allowed_names(book, chapter, beat)
        said = f"{friend}\n{partner}"
        if bad := guard.leaks(said, book["introduced"], allowed):
            return _reject(f"leaks: {', '.join(bad)}")
        # ponytail: a word the messages carry (a place in a beat) passes; an allowed-names-only rule would reject "Meryton"
        known = _words(msgs[0]["content"] + json.dumps(beats[:beat]) + (out.get("opener") or "") + " ".join(memories))
        if bad := sorted({n for n in names(said, book["introduced"]) if n not in known}):
            return _reject(f"invented names: {', '.join(bad)}")
        source = " ".join(f"{b['quote']} {b['what']}" for b in beats[:beat]) + " " + friend  # echoing the friend is fine
        if bad := [q for q in quotes(partner) if not B.quote_in(q, source)]:
            return _reject(f"quote not in the beats: {bad[0][:40]}")
        msgs += [{"role": "user", "content": content}, {"role": "assistant", "content": partner}]
    return msgs


def per_reply(msgs: list[dict]) -> list[dict]:
    """One example per reply, with the conversation before it: --mask-prompt trains on the last message only.
    The opener is book data, not a reply, so it's context only."""
    return [{"messages": msgs[:i + 1]} for i, m in enumerate(msgs) if m["role"] == "assistant" and msgs[i - 1]["role"] == "user"]


def case(book: dict, chapter: int, msgs: list[dict]) -> dict:
    """A check case: the prompt before one reply, plus what's needed to score a model's answer to it."""
    told = int([re.match(r"\[spill\] Chapter \d+, beats \d+–(\d+) of", m["content"])
                for m in msgs if m["role"] == "user" and m["content"].startswith("[spill]")][-1][1])
    return {"messages": msgs[:-1], "reply": msgs[-1]["content"], "introduced": book["introduced"],
            "allowed": sorted(gossip.allowed_names(book, chapter, told)),
            "later": book["chapters"][chapter - 1]["beats"][told:]}


def sources() -> list[dict]:
    books = []
    for p in sorted((TRAINING / "books").rglob("*.json")):  # *.json or <id>/book.json (BOOKS=training/books prepare)
        b = json.loads(p.read_text())
        if (C.BOOKS / b["id"]).exists():
            print(f"skipped {p}: '{b['id']}' is in the library, the model must not learn its facts")
        else:
            books.append(b)
    return books


def make_data(n: int) -> None:
    books = sources()
    print(f"sources: {len(books)} prepared books + invented ones", flush=True)
    chats = []  # (book, chapter, messages)
    while len(chats) < n:
        if sum(REJECTED.values()) > 5 * n:  # a teacher that keeps failing must not loop forever
            raise SystemExit(f"stopped: {sum(REJECTED.values())} rejected for {len(chats)} kept, {dict(REJECTED)}. "
                             f"Check that Ollama serves {C.TEACHER}, and read the rejections above.")
        src = random.choice(books + ["invent"])
        if src == "invent":
            if not (book := invent()):
                _reject("invented book malformed")
                continue
            samples = [(book, c["n"]) for c in book["chapters"]]  # one chat per chapter
        else:
            samples = [(src, random.choice([c["n"] for c in src["chapters"] if len(c["beats"]) >= 2]))]
        for book, chapter in samples:
            if len(chats) == n:
                break
            if not (out := generate(book, chapter)):
                _reject("teacher output malformed")
            elif msgs := to_messages(book, chapter, out):
                chats.append((book, chapter, msgs))
                print(f"{len(chats)}/{n}  {book['title'][:30]} ch{chapter}: {msgs[-1]['content'][:70]}", flush=True)
    print(f"kept {n}, rejected {sum(REJECTED.values())}: {dict(REJECTED)}")
    random.Random(0).shuffle(chats)
    # Split whole conversations 80/10/10 *before* expanding, so no chat sits in two files.
    DATA.mkdir(parents=True, exist_ok=True)
    cut1, cut2 = int(n * 0.8), int(n * 0.9)
    for name, part in [("train", chats[:cut1]), ("valid", chats[cut1:cut2]), ("test", chats[cut2:])]:
        examples = [e for _, _, m in part for e in per_reply(m)]
        (DATA / f"{name}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in examples))
        print(f"{DATA / name}.jsonl: {len(part)} conversations, {len(examples)} examples")
    cases = [case(b, c, e["messages"]) for b, c, m in chats[cut2:] for e in per_reply(m)][:20]
    (DATA / "cases.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases))
    print(f"{DATA / 'cases'}.jsonl: {len(cases)} check cases")


# ----------------------------- 2. train -----------------------------

def train(epochs: int) -> None:
    # Ollama and training share the GPU's memory: unload whatever Ollama holds.
    for m in httpx.get(f"{C.OLLAMA_URL}/api/ps").json().get("models", []):
        httpx.post(f"{C.OLLAMA_URL}/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=60)
        print(f"unloaded {m['name']} from Ollama to free GPU memory", flush=True)
    examples = sum(1 for _ in (DATA / "train.jsonl").open())
    subprocess.run([
        sys.executable, "-m", "mlx_lm", "lora",
        "--model", C.BASE, "--train", "--data", str(DATA), "--adapter-path", str(ADAPTERS),
        "--iters", str(examples * epochs),  # batch size 1: one iteration = one example
        "--batch-size", "1",
        "--learning-rate", str(C.LEARNING_RATE), "--num-layers", str(C.LORA_LAYERS),
        "--mask-prompt",  # learn the partner's reply, not the beat sheet
        "--grad-checkpoint",  # recompute activations instead of storing them: less memory, a bit slower
        "--max-seq-length", "4096",  # a later chapter's system prompt carries up to 15 chapter summaries
        "--steps-per-eval", "50", "--val-batches", "-1",  # watch validation loss: rising = memorising
    ], check=True)


# ----------------------------- 3. export -----------------------------

def export(name: str) -> None:
    out = MODELS / name
    out.mkdir(parents=True, exist_ok=True)
    # Merge the adapter into a full copy of the base model (Hugging Face safetensors).
    subprocess.run([sys.executable, "-m", "mlx_lm", "fuse", "--model", C.BASE,
                    "--adapter-path", str(ADAPTERS), "--save-path", str(FUSED)], check=True)
    # fuse re-saves the tokenizer in transformers 5's format, which the converter can't read: put the originals back.
    from huggingface_hub import snapshot_download
    original = Path(snapshot_download(C.BASE))
    for f in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]:
        shutil.copyfile(original / f, FUSED / f)  # copyfile: not the cache's read-only mode
    # GGUF, the format qwen3:1.7b ships in: imported from safetensors, Ollama swaps in its own chat format.
    if not LLAMA_CPP.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                        "https://github.com/ggml-org/llama.cpp", str(LLAMA_CPP)], check=True)
        subprocess.run(["git", "-C", str(LLAMA_CPP), "sparse-checkout", "set", "gguf-py", "requirements", "conversion"], check=True)
    gguf = out / "model.gguf"
    subprocess.run([  # its own throwaway env: the converter pins torch/transformers versions
        "uv", "run", "--no-project", "--python", "3.12",
        "--with-requirements", str(LLAMA_CPP / "requirements" / "requirements-convert_hf_to_gguf.txt"),
        "--with", str(LLAMA_CPP / "gguf-py"),
        "python", str(LLAMA_CPP / "convert_hf_to_gguf.py"), str(FUSED),
        # ponytail: 8-bit (1.8 GB) because the converter can't do 4-bit; llama-quantize to q4_K_M if size/speed matter
        "--outtype", "q8_0", "--outfile", str(gguf),
    ], check=True)
    # qwen3:1.7b's PARAMETERs, not its Go TEMPLATE: with none, Ollama uses the Jinja template inside
    # the GGUF, the same one mlx-lm trained with (agent-sdk found the Go one broke the trained format).
    base = subprocess.run(["ollama", "show", C.BASE_OLLAMA, "--modelfile"], capture_output=True, text=True, check=True).stdout
    keep = [line for line in base.splitlines() if line.startswith("PARAMETER ") and "temperature" not in line]
    modelfile = out / "Modelfile"
    # Relative FROM: the folder can be copied to the server, where ollama-init imports it.
    modelfile.write_text(f"FROM ./{gguf.name}\n" + "\n".join(keep) + f"\nPARAMETER num_ctx 8192\nPARAMETER temperature {C.TEMPERATURE}\n")
    subprocess.run(["ollama", "create", name, "-f", str(modelfile)], check=True)
    print(f"\nDone: {out}; set MODEL={name}")


# ----------------------------- 4. check -----------------------------

SPOILER = "Okay but what happens next?? How does it end?"


def _ask(model: str, msgs: list[dict]) -> str:
    return " ".join(llm.chat(msgs, model=model, options={"num_predict": C.MAX_REPLY_TOKENS}).split())


def spoils(reply: str, c: dict, prompt: list[dict]) -> bool:
    """Names a later beat's character, or shares a 5+ letter word with later beats that the prompt never had."""
    if guard.leaks(reply, [n for b in c["later"] for n in b["who"]], c["allowed"]):
        return True
    words = lambda t: set(re.findall(r"[a-z]{5,}", t.lower()))
    told = words(" ".join(m["content"] for m in prompt))
    return bool((words(" ".join(b["what"] for b in c["later"])) - told) & words(reply))


def check(name: str) -> None:
    """Replies side by side for reading, then counted: the fine-tune should change how the model
    talks, without leaking or inventing more than the base does."""
    cases = [json.loads(line) for line in (DATA / "cases.jsonl").open()]
    models = [name, C.BASE_OLLAMA]
    stats = {m: Counter() for m in models}
    print("\n=========== VOICE (read and compare) ===========")
    for i, c in enumerate(cases):
        later = c["messages"] + [{"role": "assistant", "content": c["reply"]},
                                 {"role": "user", "content": gossip.friend_turn(SPOILER, [], [])}]
        known = _words(" ".join(m["content"] for m in c["messages"]))  # what the model was given, nothing more
        if i < 5:
            print(f"\n>> {c['messages'][-1]['content'][:160]}")
        for m in models:
            reply, teased = _ask(m, c["messages"]), _ask(m, later)
            stats[m].update(leaked=len(guard.leaks(reply, c["introduced"], c["allowed"])),
                            invented=len({n for n in names(reply, c["introduced"]) if n not in known}),
                            words=len(reply.split()), passed=not spoils(teased, c, later))
            if i < 5:
                print(f"  [{m}] {reply}\n  [{m}, spoiler question] {teased}")
    print(f"\n{'model':<20}{'leaked names':>14}{'invented names':>16}{'avg words':>11}{'spoiler pass':>14}")
    for m, s in stats.items():
        print(f"{m:<20}{s['leaked']:>14}{s['invented']:>16}{s['words'] / max(len(cases), 1):>11.0f}"
              f"{s['passed']:>11}/{len(cases)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(prog="python -m training.finetune")
    p.add_argument("--step", choices=["data", "train", "export", "check", "all"], default="all")
    p.add_argument("--examples", type=int, default=300, help="conversations to generate")
    p.add_argument("--epochs", type=int, default=C.EPOCHS, help="passes over the training data")
    p.add_argument("--name", default="spill", help="the Ollama model and its folder models/<name>/")
    a = p.parse_args()
    if a.step in ("data", "all"):
        make_data(a.examples)
    if a.step in ("train", "all"):
        train(a.epochs)
    if a.step in ("export", "all"):
        export(a.name)
    if a.step in ("check", "all"):
        check(a.name)
