"""Deterministic, order-stable child seeds."""

from __future__ import annotations

import hashlib
from typing import Any


def child_seed(master_seed: int, *parts: Any) -> int:
    """Derive a NumPy/PyTorch-compatible uint32 seed from stable identifiers."""
    payload = "|".join([str(int(master_seed)), *(str(part) for part in parts)])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**32)
