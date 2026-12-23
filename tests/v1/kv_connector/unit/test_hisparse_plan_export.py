# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.v1.hisparse.plan_export import HostPlanExporter, MissRows


@pytest.mark.parametrize("dtype", (torch.int32, torch.int64))
@pytest.mark.parametrize("affinity", (False, True))
def test_export_matches_native_compaction(dtype, affinity):
    generator = torch.Generator().manual_seed(35)
    for batch, width in ((0, 4), (3, 0), (1, 4), (7, 19), (17, 256)):
        src, dst = torch.randint(
            -3, 80, (2, width, batch), generator=generator, dtype=dtype
        ).transpose(1, 2)
        counts = torch.randint(width + 1, (batch,), generator=generator, dtype=dtype)
        states = torch.tensor([13, 82, 7], dtype=torch.int64)
        reqs = torch.arange(batch + 3, dtype=dtype) % 3
        if batch:
            counts[-1], reqs[batch - 1] = 0, -1
        opts = dict(requests=reqs if affinity else None, states=states)
        reference = HostPlanExporter("compact")
        expected = reference.decode(MissRows(src, dst, counts), **opts)
        mask = (src % 3 == 0).to(torch.int32)
        prefill = reference.prefill(src, dst, mask, page_rows=16)
        for plan in (
            HostPlanExporter(),
            HostPlanExporter("packed"),
            HostPlanExporter(max_bytes=32),
        ):
            assert plan.decode(MissRows(src, dst, counts), **opts) == expected
            assert plan.prefill(src, dst, mask, page_rows=16) == prefill


def test_export_preserves_big_offsets_and_rejects_an_unmapped_request():
    plan = HostPlanExporter("packed")
    src, dst = torch.tensor([[2**34], [-1]]), torch.tensor([[13], [44]])
    counts = torch.tensor([1, 1])
    states = torch.tensor([97])
    req = torch.tensor([0, -1])
    pairs = plan.decode(MissRows(src, dst, counts), requests=req, states=states)
    src.fill_(4)
    assert pairs == [[2**34, 13, 97]]
    with pytest.raises(IndexError, match="request index"):
        plan.decode(MissRows(src, dst, counts), requests=req, states=states)
    with pytest.raises(ValueError, match="swap counts"):
        plan.decode(MissRows(src, dst, counts + 1))
    with pytest.raises(ValueError, match="mapping"):
        plan.decode(MissRows(src, dst, counts), requests=req)
    with pytest.raises(ValueError, match="prefill"):
        plan.prefill(src, dst, counts, page_rows=4)
    with pytest.raises(TypeError, match="integer"):
        plan.decode(MissRows(src, dst.float(), counts))
    with pytest.raises(ValueError, match="export mode"):
        HostPlanExporter("implicit")


def test_subbatch_resolver_views_are_disjoint_and_contiguous():
    slab = torch.full((7, 9), -1, dtype=torch.int32)
    rows = MissRows.bind(slab[2:5])
    for t, val in ((rows.source, 37), (rows.destination, 11), (rows.counts, 1)):
        assert t.is_contiguous()
        t.fill_(val)
    before = slab.clone()
    assert HostPlanExporter("packed").decode(rows) == [[37, 11]] * 3
    MissRows.bind(slab[5:]).source.fill_(2)
    assert torch.equal(slab[:5], before[:5])
    assert torch.all(slab[:2] == -1)
    assert slab[2:5].flatten().tolist() == [37] * 12 + [11] * 12 + [1] * 3
    with pytest.raises(ValueError, match="resolver buffer"):
        MissRows.bind(slab[:, :-1])


def test_profile_distinguishes_device_direct_and_compact_plans():
    from collections import Counter

    plan = HostPlanExporter("auto", max_bytes=40)
    plan.counters = Counter()
    assert plan.try_device_only(torch.zeros(4, dtype=torch.int32))
    small = MissRows.bind(torch.zeros((2, 5), dtype=torch.int32))
    large = MissRows.bind(torch.zeros((3, 5), dtype=torch.int32))
    assert not plan.decode(small)
    assert not plan.decode(large)
    assert plan.counters == {
        "device_only_plans": 1,
        "direct_slabs": 1,
        "packed_plans": 1,
        "packed_input_bytes": 40,
        "compact_plans": 1,
    }


def test_indexer_queue_exports_only_resolver_misses(monkeypatch):
    from collections import Counter

    pytest.importorskip("hisparse_onload.indexer_queue")
    monkeypatch.setenv("HISPARSE_INDEXER_QUEUE", "1")
    plan = HostPlanExporter()
    plan.counters = Counter()
    rows = MissRows.bind(torch.full((3, 9), -1, dtype=torch.int32))
    rows.source[:, :2] = torch.tensor([[4, 6], [8, 9], [10, 12]])
    rows.destination[:, :2] = torch.tensor([[1, 3], [-1, 6], [7, 4]])
    rows.counts[:] = torch.tensor([1, 2, 0])
    opts = dict(requests=torch.tensor([1, 0, -1]), states=torch.tensor([55, 99]))
    assert plan.decode(rows, **opts) == [[4, 1, 99], [9, 6, 55]]
    assert plan.counters["indexer_queue_record_bytes"] == 16 * (3 + 3)
    assert plan.counters["indexer_queue_input_rows"] == 12
    rows.counts.zero_()
    assert plan.decode(rows, **opts) == []
    assert plan.counters["indexer_queue_record_bytes"] == 16 * (6 + 3)
    assert plan.counters["indexer_queue_plans"] == 2
    rows.counts[-1] = 1
    with pytest.raises(IndexError, match="request index"):
        plan.decode(rows, **opts)
    assert plan.decode(rows) == [[10, 7]]
    assert "packed_plans" not in plan.counters
    monkeypatch.setenv("HISPARSE_INDEXER_QUEUE", "invalid")
    with pytest.raises(ValueError, match="HISPARSE_INDEXER_QUEUE"):
        HostPlanExporter()
