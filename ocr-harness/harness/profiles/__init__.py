"""Profiles: the per-client part of the harness.

A profile is a plain module exposing SCHEMA, EXTRACT_PROMPT, GROUNDED_FIELDS,
FUZZY_FIELDS, LIST_SORT_KEYS and checks(doc). New client or document type →
new module here. The harness itself doesn't change.
"""
import importlib
import pkgutil
import re
from types import ModuleType


def list_profiles() -> list[str]:
    return sorted(m.name for m in pkgutil.iter_modules(__path__))


def load_profile(name: str) -> ModuleType:
    # The name can come from an HTTP request: allow only known module names.
    if not re.fullmatch(r"[a-z_]+", name) or name not in list_profiles():
        raise ValueError(f"unknown profile: {name!r}")
    return importlib.import_module(f"{__name__}.{name}")
