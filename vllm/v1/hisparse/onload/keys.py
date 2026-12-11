# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Object keys that pass the DataSystem key validator (letters, digits and `. - _ ! @ # % ^ * ( ) + = : ;`)."""
from __future__ import annotations

import hashlib
import string
from typing import Sequence

ALLOWED = frozenset(string.ascii_letters + string.digits + ".-_!@#%^*()+=:;")
SHARED = "p"
PRIVATE = "d"


def chain_digest(tokens: Sequence[int], parent: str = "") -> str:
    payload = f"{parent}:{','.join(str(token) for token in tokens)}"
    return hashlib.sha1(payload.encode()).hexdigest()[:20]


def page_key(model: str, kind: str, chain: str) -> str:
    return f"{model}.{kind}.{chain}"


def object_key(model: str, kind: str, layer: int, shard: str, chain: str) -> str:
    return f"{model}.{kind}.L{layer}.{shard}.{chain}"


def is_legal(key: str) -> bool:
    return 0 < len(key.encode()) <= 1024 and all(character in ALLOWED for character in key)
