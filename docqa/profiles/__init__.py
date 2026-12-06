"""Profiles: optional document-type rules layered on the generic pipeline.

    get_profile(None)             -> the generic default (no special rules)
    get_profile("policy_manual")  -> the rules for a policy manual with General Orders and memoranda

The name can also come from the DOCQA_PROFILE environment variable (see cli.py).
"""
from __future__ import annotations

from .base import Profile


def _registry() -> dict[str, type[Profile]]:
    from .policy_manual import PolicyManual

    return {"default": Profile, PolicyManual.name: PolicyManual}


def available() -> list[str]:
    return sorted(_registry())


def get_profile(name: str | None) -> Profile:
    name = (name or "").strip().lower().replace("-", "_") or "default"
    if name == "none":
        name = "default"
    try:
        return _registry()[name]()
    except KeyError:
        raise ValueError(f"unknown profile {name!r}; available: {', '.join(available())}") from None
