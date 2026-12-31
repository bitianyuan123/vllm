# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from vllm.v1.hisparse.request_handoff import _put_index_groups


@pytest.mark.parametrize("count,width", [(9, 2), (12, 1), (15, 2), (1, 4), (10, 4)])
def test_group_frozen_index(count, width):
    data = memoryview(bytes(range(count * 2)))
    entries = [(str(i), data[2 * i : 2 * i + 2]) for i in range(count)]
    seen = []

    def grouped(parts, size):
        assert 0 < len(parts) <= width and size == 2
        for key, value in parts:
            assert value.obj is data.obj and value.readonly
            assert value[0] == int(key) * size and 2 <= len(value) // size <= 4
        seen.append(len(parts))
        return [i for _, part in parts for i in part[::size]]

    scope = SimpleNamespace(
        store=SimpleNamespace(extent_batch=width),
        put_batch=lambda group: [group[0][1][0]],
        put_extents=grouped,
    )
    result = _put_index_groups(scope, entries, data, 4)
    assert result == list(range(0, count * 2, 2))
    assert sum(seen) == (count + 2) // 4
