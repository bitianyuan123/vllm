# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-layer counters behind a run-time switch. A disabled counter costs one boolean test per scope."""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from typing import Dict, Tuple

ENABLED = os.environ.get("VLLM_HISPARSE_ONLOAD_PROF", "0") == "1"
_counters: Dict[str, Tuple[int, int]] = {}


@contextmanager
def profile(name: str):
    if not ENABLED:
        yield
        return
    start = time.perf_counter_ns()
    try:
        yield
    finally:
        calls, total = _counters.get(name, (0, 0))
        _counters[name] = (calls + 1, total + time.perf_counter_ns() - start)


def report() -> str:
    lines = []
    for name in sorted(_counters):
        calls, total = _counters[name]
        lines.append(f"{name} calls={calls} avg_us={total // max(calls, 1) // 1000} total_us={total // 1000}")
    return "\n".join(lines)


def reset() -> None:
    _counters.clear()
