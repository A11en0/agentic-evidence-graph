"""Shared content hashing."""

from __future__ import annotations

from hashlib import md5


def compute_mdhash_id(content: str, prefix: str = "") -> str:
    return prefix + md5(content.encode()).hexdigest()
