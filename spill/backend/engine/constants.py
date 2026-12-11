"""Every setting in one place. Modules do `from engine import constants as C` and read C.NAME at call time.

Settings with an os.environ lookup can be overridden by an environment variable of the same name.
"""

import os
from pathlib import Path

ROOT = Path(__file__).parent.parent

# --- Services ---
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
QDRANT_HOST = os.environ.get("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", "6333"))
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

# --- Models ---
MODEL = os.environ.get("MODEL", "qwen3:1.7b")  # the gossip partner
TEACHER = os.environ.get("TEACHER", "qwen3:8b")  # writes training data and summaries
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")  # changing it means re-indexing

# --- Fine-tuning (training/finetune.py): the gossip *voice*, never facts ---
BASE = "Qwen/Qwen3-1.7B"  # Hugging Face weights that get the LoRA...
BASE_OLLAMA = "qwen3:1.7b"  # ...and the same model in Ollama: its parameters are reused, `check` compares against it
LORA_LAYERS = 8  # a light touch (Qwen3-1.7B has 28 layers): keep the base model's grounding
LEARNING_RATE = 5e-5
EPOCHS = 2  # passes over the training data; watch validation loss, rising = memorising

# --- App ---
BOOKS = Path(os.environ.get("BOOKS", ROOT / "data" / "books"))
INVITE_CODE = os.environ.get("INVITE_CODE", "")  # empty: a later task warns
SESSION_SECRET = os.environ.get("SESSION_SECRET", "")  # empty: a later task warns
HTTPS = os.environ.get("HTTPS", "") == "1"  # secure session cookie, set when served over HTTPS
ADMINS = [a.strip() for a in os.environ.get("ADMINS", "").split(",") if a.strip()]

# --- Chat ---
HISTORY_CHARS = 16000  # how much chat history goes into a prompt
STORY_CHAPTERS = 15
RESUME_AFTER = 1800  # seconds of silence before the partner greets you again
TEACHER_WORDS = 3000
TEMPERATURE = 0.7
MAX_REPLY_TOKENS = 300  # a burst is a few sentences; stops a small model looping forever

SYSTEM = (
    "You are the reader's best friend who has already read this book and can't wait to gossip. "
    "You are given beats and passages from the book: tell only what they say, in your own chatty "
    "words. Never name or hint at any character, event or twist that isn't in what you were given. "
    "Tell it in short bursts and end each burst on a hook that makes them ask for more. "
    "If they ask what happens next or how it ends, don't answer: tease, keep them curious and "
    "carry on with the next beat."
)
