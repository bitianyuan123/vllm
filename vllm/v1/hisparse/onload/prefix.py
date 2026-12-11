# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Longest contiguous prefix whose pages are all published, and the references that keep it alive."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from yr.datasystem.hisparse_onload.contract import LogicalRef, Status


@dataclass
class PrefixMatch:
    page_keys: List[str] = field(default_factory=list)
    manifest_versions: List[int] = field(default_factory=list)
    logical_refs: List[LogicalRef] = field(default_factory=list)
    truncated_at: int = -1
    page_tokens: int = 0

    @property
    def reusable_tokens(self) -> int:
        return len(self.page_keys) * self.page_tokens


def match_prefix(backend, page_keys: List[str], request_epoch: int, page_tokens: int = 0) -> PrefixMatch:
    """Keeps the leading pages whose manifest is published and retainable; drops everything after the first gap."""
    match = PrefixMatch(page_tokens=page_tokens)
    if not page_keys:
        return match
    hints = backend.resolve(page_keys)
    for page, hint in zip(page_keys, hints):
        if hint.manifest_version < 0:
            match.truncated_at = len(match.page_keys)
            break
        status, logical = backend.retain(page, hint.manifest_version, request_epoch)
        if status != Status.OK:
            match.truncated_at = len(match.page_keys)
            break
        match.page_keys.append(page)
        match.manifest_versions.append(hint.manifest_version)
        match.logical_refs.append(logical)
    release_prefix(backend, match, len(match.page_keys))
    return match


def release_prefix(backend, match: PrefixMatch, keep: int) -> None:
    """Returns the references of every page at or after `keep` (unused candidates or a shorter final prefix)."""
    for logical in match.logical_refs[keep:]:
        backend.drop_logical_ref(logical)
    match.page_keys = match.page_keys[:keep]
    match.manifest_versions = match.manifest_versions[:keep]
    match.logical_refs = match.logical_refs[:keep]
