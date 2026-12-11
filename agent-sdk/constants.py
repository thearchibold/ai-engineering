"""Every setting you'd change, in one place. agent.py, vector.py and fine-tuning.py import from here.

Settings in CAPS with an os.environ lookup can be overridden by an environment variable of
the same name: docker-compose.yml uses that to point the agent at its containers.
"""

import os
from pathlib import Path

ROOT = Path(__file__).parent

# --- Services ---
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
QDRANT_HOST = os.environ.get("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", "6333"))
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")  # customer memory

# --- The chatbot (agent.py) ---
# The chat model served by Ollama: the fine-tuned customer-service model. It expects SYSTEM
# below as its system prompt (the one it was trained with). Untuned fallback: "qwen3-small".
MODEL = os.environ.get("MODEL", "cs-legal-run7")
# Multi-tenant: one model serves many businesses ("tenants"). A tenant's id is the name of
# its Qdrant collection, built from the folder DOCUMENTS/<tenant> by `python vector.py
# documents/<tenant>`. Every conversation belongs to one tenant: it only searches that
# collection, and its customers' memory is stored under that tenant in Redis.
DOCUMENTS = Path(os.environ.get("DOCUMENTS", ROOT / "documents"))  # one subfolder of files per tenant
KNOWLEDGE = os.environ.get("KNOWLEDGE", "nynkotab")  # the default tenant: terminal chat and `vector.py` with no args

# --- Retrieval (vector.py) ---
# Embeds documents at indexing time and questions at search time. Changing it means
# re-indexing every collection: vectors from different models don't match.
EMBED_MODEL = "nomic-embed-text"

# --- Fine-tuning (fine-tuning.py) ---
BASE = "Qwen/Qwen3-1.7B"  # Hugging Face weights that get fine-tuned...
BASE_OLLAMA = "qwen3:1.7b"  # ...and the same model in Ollama: its chat template is reused, and checks compare against it
TEACHER = "qwen3:4b"  # writes the training data. "kimi-k3:cloud" writes better but sends prompts off the machine

# The system prompt the fine-tuned chatbot runs with. Training and runtime must use the same one.
SYSTEM = (
    "You are the customer service assistant of a business. Messages come with passages from "
    "the business's documents: answer only from them. If they don't cover something, say so "
    "and tell the customer how to reach the team. You can't book, call, email or pass on "
    "messages yourself: tell the customer how to do it. Be warm, concise and professional. "
    # Without this, "hello" got a summary of the passages.
    "If the customer only greets you, thanks you or says goodbye, reply in one short, friendly "
    "sentence (after a greeting, ask how you can help). Don't describe the business unless they ask. "
    "Never estimate a price, duration or date that the passages don't state."
)


def system_prompt(memories: list[str]) -> str:
    """SYSTEM plus what is remembered about the customer: word for word the same in training
    (fine-tuning.py) and at runtime (agent.py). The hint on its own line above the facts took
    "What do you know about me?" from 1/10 to 10/10 answered from memory."""
    facts = "\n".join(f"- {m}" for m in memories) or "(nothing yet)"
    return (f"{SYSTEM}\n\nWhat you remember about this customer from past conversations:\n"
            f"When they ask what you know about them, tell them this.\n{facts}")

# Weighted 1:1:1, so a third of the invented businesses publish no prices at all: the model
# must learn to say "the team will quote you" instead of inventing a number.
PRICES = ["its prices", "that prices are quoted per case", "nothing about prices"]
REMEMBER_SHARE = 0.3  # share of training conversations where the customer shares a lasting fact -> remember call

# Training strength. The goal is the *voice* of customer service (wording, warmth), not new
# knowledge: a light touch keeps the base model's grounding and tool calling intact.
# At 16 layers / 1e-4 the model also learned to over-call remember and drop contact details.
LORA_LAYERS = 8  # transformer layers that get a LoRA adapter (Qwen3-1.7B has 28; -1 = all)
LEARNING_RATE = 5e-5
EPOCHS = 2  # passes over the training data; watch validation loss, rising = memorising

# Sampling temperature of the exported Ollama model: not learned, set in its Modelfile.
# Lower = more consistent, predictable replies; higher = more varied. qwen3:1.7b ships with 0.6.
TEMPERATURE = 0.6
