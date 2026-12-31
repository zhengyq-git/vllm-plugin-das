# SPDX-License-Identifier: Apache-2.0
"""Exercise the Step5 wire format on mixed, nonconsecutive Mooncake pages."""
import asyncio
import ctypes
from types import SimpleNamespace

import pytest
import torch

codec = pytest.importorskip("kvserve_v1.compression.runtime.hcu.step5_runtime")
from vllm_hcu.distributed.kv_transfer.kv_connector.v1.mooncake import (
    mooncake_connector as mc,
)
from vllm_hcu.distributed.kv_transfer.kv_connector.v1.mooncake.step5_kvserve import (
    Step5KVServe,
)


def _worker(cache, producer):
    worker = object.__new__(mc.MooncakeConnectorWorker)
    worker.shutdown = lambda: None
    worker.is_kv_producer = producer
    worker.is_kv_consumer = not producer
    worker._physical_blocks_per_logical_kv_block = 1
    worker._layer_group_indices = {"dsa": 1}
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=object()) for _ in range(2)]
    )
    worker._step5_state = SimpleNamespace(
        layers={"dsa": object()}, caches={"dsa": cache},
        replicated_regions={"summary"}, received={},
    )
    worker._step5_kvserve = Step5KVServe(worker, worker._step5_state, codec.PROFILE)
    worker.transfer_topo = mc.TransferTopology(
        tp_rank=0, tp_size=1, block_size=16, engine_id="test", is_mla=False,
        is_mamba=False, total_num_kv_heads=4, attn_backends=[],
    )
    return worker


def _region(name, tensor, group):
    return mc.TransferRegion(name, 0, tensor.data_ptr(), tensor.stride(0),
                             tensor[0].numel(), group, len(tensor))


@pytest.mark.parametrize("rank", range(4))
def test_tp1_to_tp4_dsa_and_raw_states(rank):
    # A token-major P page, padded D page and a surplus P handoff block.
    src = torch.randn(6, 16, 4, 384).to(torch.float8_e4m3fn).transpose(1, 2)
    src[:, :, :, 192:] = 0
    dst = torch.full((6, 16 * 384 + 64), 99, dtype=torch.uint8)
    pages = dst[:, :-64].view(6, 1, 16, 384)
    p, d = _worker(src, True), _worker(pages, False)
    p._step5_kvserve.wire = p._step5_kvserve.wire[:codec.payload_bytes(16 * 384)]
    swa = torch.arange(6 * 4 * 16, dtype=torch.uint8).view(6, 4, 16)
    summary = torch.arange(6 * 8, dtype=torch.uint8).view(6, 8)
    out_swa = torch.zeros(6, 16, dtype=torch.uint8)
    out_summary = torch.zeros_like(summary)
    remote_groups = [[3], [2, 4]]
    meta = SimpleNamespace(remote_tp_size=4, remote_tp_rank=rank,
                           remote_hostname="localhost", remote_port=0,
                           req_blocks={"req": ("id", remote_groups)})
    send = SimpleNamespace(local_block_ids=[[4], [5, 1, 3]])
    jobs = []
    sources, targets, sizes, errors, message, _ = asyncio.run(
        p._build_transfer_params(
            [("req", send)], meta,
            [_region("swa", swa, 0), _region("dsa", src, 1), _region("summary", summary, 1)],
            [_region("swa", out_swa, 0), _region("dsa", pages, 1),
             _region("summary", out_summary, 1)], kvserve_jobs=jobs))
    assert not errors and message is None
    assert len(jobs) == 1 and sum(sizes) == 32
    writes = []

    def write(session, pointers, addresses, lengths, gather_jobs=None, slot_index=None):
        for source, target, size in zip(pointers, addresses, lengths, strict=True):
            ctypes.memmove(target, source, size)
            writes.append(size)
        return 0

    p._send_blocks = write
    assert p._step5_kvserve.send(p, jobs, "test", sources, targets, sizes) == 0
    assert sum(writes) == 32 + 2 * 16 * 384 * 36 // 64
    d._step5_kvserve.restore(d, remote_groups)
    assert torch.equal(out_swa[3], swa[4, rank])
    assert torch.equal(out_summary[[2, 4]], summary[[5, 1]])
    assert (dst[:, -64:] == 99).all() and (dst[[0, 1, 3, 5]] == 99).all()
    actual = pages[[2, 4], 0].view(torch.float8_e4m3fn).float()
    original = src.float()[[5, 1], rank]
    assert (actual[:, :, 192:] == 0).all()
    error = (actual - original).abs().view(-1, 64)
    assert (error.amax(1) <= original.abs().view(-1, 64).amax(1) * 0.13).all()


@pytest.mark.parametrize("arm", ["raw","vector","tiled","int4"])
def test_benchmark_protocol(arm, monkeypatch):
    from vllm_hcu.distributed.kv_transfer.kv_connector.v1.mooncake import step5_kvserve as impl

    monkeypatch.setattr(impl, "MEASURE", True)
    monkeypatch.setattr(impl, "DETAIL", True)
    tid = "bench-" + arm + "-test"
    src = torch.randn(5, 16, 4, 384).to(torch.float8_e4m3fn).transpose(1,2)
    dest = torch.zeros(5, 1, 16, 384, dtype=torch.uint8)
    p, d = _worker(src, True), _worker(dest, False)
    for worker in [p, d]:
        worker._step5_kvserve = Step5KVServe(worker, worker._step5_state, "step5-bench-v3")
        assert worker._step5_pd_version() == 3
        assert worker._step5_kvserve.mode(tid) == arm
    pages = [[], [4, 1]]
    meta = SimpleNamespace(remote_tp_size=4, remote_tp_rank=2,
                           remote_hostname="localhost", remote_port=0,
                           req_blocks={"req": (tid, pages)})
    sender = SimpleNamespace(local_block_ids=[[], [1, 3]], transfer_id=tid)
    jobs = []
    _, _, sizes, errors, _, _ = asyncio.run(p._build_transfer_params(
        [("req",sender)],meta,[_region("dsa",src,1)],[_region("dsa",dest,1)],
        kvserve_jobs=jobs))
    assert not errors
    if arm in ("raw","vector"):
        assert not jobs and sum(sizes) == 2 * 16 * 384
        monkeypatch.delenv("VLLM_STEP5_VECTOR_GATHER", raising=False)
        hit = []
        def send():
            hit.append(impl.vector_gather_enabled())
            return 0
        impl.measured_raw_send(send,[tid],2,arm=arm)
        assert hit == [arm=="vector"]
        assert not impl.vector_gather_enabled()
        monkeypatch.setenv("VLLM_STEP5_VECTOR_GATHER", "1")
        impl.measured_raw_send(send,[tid],2,arm=arm)
        assert hit[-1] is True
        return
    def write(session, sources, targets, lengths):
        for a,b,n in zip(sources,targets,lengths,strict=True):
            ctypes.memmove(b,a,n)
        return 0
    p._send_blocks = write
    assert p._step5_kvserve.send(p,jobs,"test",[],[],[],ids_for_stats=[tid]) == 0
    d._step5_kvserve.restore(d,pages,tid)
    actual = dest[[4,1],0].view(torch.float8_e4m3fn).float()
    expected = src.float()[[1,3],2]
    if arm == "tiled":
        assert torch.equal(actual,expected)
    else:
        assert (actual-expected).abs().max() <= expected.abs().max() * .13


def test_profile_and_failure():
    cache = torch.zeros(2, 1, 16, 384, dtype=torch.uint8)
    p = _worker(cache, True)
    assert p._step5_pd_version() == 2
    with pytest.raises(ValueError, match="Unsupported"):
        Step5KVServe(p, p._step5_state, "typo")
    job = p._step5_kvserve.plan("dsa", [0], [1], _region("dsa", cache, 1),
                              0, 0, cache[0].numel())
    p._send_blocks = lambda *args: -1
    assert p._step5_kvserve.send(p, [job], "test", [], [], []) == -1
    p._step5_kvserve = None
    assert p._step5_pd_version() == 1


def test_metrics_count_only_successful_writes(monkeypatch):
    from vllm_hcu.distributed.kv_transfer.kv_connector.v1.mooncake import step5_kvserve

    monkeypatch.setenv("STEP5_KVSERVE_METRICS", "1")
    monkeypatch.setattr(step5_kvserve, "MEASURE", True)
    records = []
    monkeypatch.setattr(step5_kvserve, "emit", lambda **data: records.append(data))
    cache = torch.zeros(2, 1, 16, 384, dtype=torch.uint8)
    p = _worker(cache, True)
    p.engine = SimpleNamespace(batch_transfer_sync_write=lambda *args: 0)
    p.xfer_stats = SimpleNamespace(record_transfer=lambda **kwargs: None,
                                   record_failed_transfer=lambda: None)
    codec_p = p._step5_kvserve
    job = codec_p.plan("dsa", [0], [1], _region("dsa", cache, 1), 0, 0, cache[0].numel())
    for status in (0, -1, 0):
        p.engine.batch_transfer_sync_write = lambda *args: status
        assert codec_p.send(p, [job], "test", [1], [2], [17],
                            ids_for_stats=["tx"], remote_tp=2) == status
    assert len(records) == 2
    for rec in records:
        assert rec["ids"] == ["tx"] and rec["tp"] == 2
        assert rec["dsa_raw"] == 6144 and rec["dsa_wire"] == 3456
        assert rec["wire_bytes"] == 3456 + 17
        assert rec["rdma_ms"] >= 0 and rec["pack_ms"] > 0


def test_restore_once_after_all_tp_peers(monkeypatch):
    # Four sender shards fill one strided NHD destination. No reader may
    # expand the compressed prefix until every shard has arrived.
    pages = torch.zeros(2, 16, 4, 384, dtype=torch.uint8).transpose(1, 2)
    d = _worker(pages, False)
    d.tp_rank = 0
    d.finished_recving_reqs = set()
    d._kv_load_error = None
    meta = SimpleNamespace(local_block_ids=[[], [1]], step5_prompt_tokens=16,
                           pull_tasks_count=4, d_req_id="req", transfer_id="t")
    events = []
    monkeypatch.setattr(mc, "log_ttft_event", lambda event, **kw: events.append(event))
    d._step5_state.restore = lambda *args: events.append("state")
    reply = mc.MooncakeXferResponse(
        status=mc.MooncakeXferResponseStatus.FINISH, ok_reqs=["req"],
        step5_tails={"req": {}},
    )
    remote = _region("dsa", pages, 1)
    for head in range(4):
        src = torch.full((1, 1, 16, 384), float(head + 1)).to(torch.float8_e4m3fn)
        p = _worker(src, True)
        job = p._step5_kvserve.plan("dsa", [0], [1], remote, 0,
                                  head * src.numel(), src.numel())
        wire = p._step5_kvserve.wire[:codec.payload_bytes(src.numel())]
        codec.encode(job.heads, wire)
        ctypes.memmove(job.destinations[0], wire.data_ptr(), wire.numel())
        d.process_pulling_result(reply, {"req": meta})
        assert bool(d.finished_recving_reqs) == (head == 3)
        assert not events

    async def finish():
        d.receiver_loop = asyncio.get_running_loop()
        assert await asyncio.to_thread(d.get_finished) == (None, {"req"})
        assert await asyncio.to_thread(d.get_finished) == (None, None)

    asyncio.run(finish())
    assert events == ["state", "d_kv_ready"]
    assert not pages[0].any()
    for head in range(4):
        assert (pages[1, head].view(torch.float8_e4m3fn).float() == head + 1).all()
