# SPDX-License-Identifier: Apache-2.0
"""Step5's optional DSA-only compression at the Mooncake P/D boundary."""
from dataclasses import dataclass
import json
import os
import threading
import time

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)
MEASURE = os.getenv("STEP5_KVSERVE_METRICS") == "1"
DETAIL = MEASURE and os.getenv("STEP5_KVSERVE_DETAIL") == "1"
# Multiple TP peers may be served concurrently by different executor threads.
_metrics = threading.local()


def vector_gather_enabled():
    """Override only on a v3 diagnostic sender thread, never across requests."""
    arm = getattr(_metrics, "arm", None)
    # The raw control must inherit the actual plugin default.
    if arm == "vector":
        return True
    return os.environ.get("VLLM_STEP5_VECTOR_GATHER") == "1"


def record_write(size, transfer_s, gather_s=0., sync_s=0., path="direct", count=0):
    stats = getattr(_metrics, "current", None)
    if stats is not None:
        stats["wire_bytes"] += size
        stats["rdma_ms"] += transfer_s * 1000
        if DETAIL:
            stats[path+"_calls"] = stats.get(path+"_calls", 0) + 1
            stats["gather_descriptors"] = stats.get("gather_descriptors",0) + count
            stats["other_gather_ms"] = stats.get("other_gather_ms", 0.) + gather_s * 1000
            stats["other_sync_ms"] = stats.get("other_sync_ms", 0.) + sync_s * 1000


def emit(**fields):
    print("KVSERVE_METRIC " + json.dumps(fields, separators=(",", ":")), flush=True)


def measured_raw_send(send, ids, tp, *args, planned_at=None, queued_at=None, arm=None):
    """Count the unmodified FP8 Mooncake calls on the sender thread."""
    stats = dict(wire_bytes=0, rdma_ms=0.)
    if DETAIL:
        stats.update(plan_start=planned_at, queued=queued_at, send_start=time.perf_counter(),
                     vector_env=os.getenv("VLLM_STEP5_VECTOR_GATHER"))
    _metrics.current = stats
    _metrics.arm = arm
    try:
        status = send(*args)
        if status == 0:
            if DETAIL:
                stats.update(send_end=time.perf_counter(), mode=arm or "raw")
            emit(phase="raw", ids=ids, tp=tp, **stats)
        return status
    finally:
        _metrics.current = None
        _metrics.arm = None


@dataclass
class DsaTransfer:
    heads: torch.Tensor
    source_ids: list[int]
    destinations: list[int]


class Step5KVServe:
    # Version 1 is the existing raw Step5 handoff. Old peers reject version 2.
    version = 2
    batch_bytes = 2 << 20

    def __init__(self, worker, state, profile):
        from kvserve_v1.compression.runtime.hcu import step5_runtime

        # The experiment uses its own protocol version. Regular peers always
        # keep their fixed codec, regardless of client-supplied transfer IDs.
        self.compare = profile == "step5-bench-v3"
        if self.compare:
            if not DETAIL:
                raise ValueError("Comparison requires STEP5_KVSERVE_DETAIL=1 and metrics")
            self.version = 3
        elif profile != step5_runtime.PROFILE:
            raise ValueError(f"Unsupported Step5 KVServe profile: {profile}")
        if worker.is_kv_producer == worker.is_kv_consumer:
            raise ValueError("Step5 KVServe requires a dedicated P or D worker")
        self.codec = step5_runtime
        self.caches = {name: state.caches[name] for name in state.layers}
        self.device = next(iter(self.caches.values())).device
        for cache in self.caches.values():
            self.codec.validate_cache(cache)
            if cache.device != self.device:
                raise ValueError("Step5 DSA pages must be on the worker device")
        self.lock = threading.Lock()
        if worker.is_kv_producer:
            largest = max(cache[0].numel() for cache in self.caches.values())
            capacity = max(self.batch_bytes, largest)
            self.wire = torch.empty(capacity if self.compare else self.codec.payload_bytes(capacity),
                                    dtype=torch.uint8, device=self.device)
        elif self.compare and any(c.shape[1] != 1 for c in self.caches.values()):
            raise ValueError("Comparison assumes one contiguous D192 KV head per D rank")
        logger.info("KVServe %s enabled for %d Step5 DSA layers", profile, len(self.caches))

    def mode(self, tid):
        if self.compare:
            if tid.startswith("bench-raw-"):
                return "raw"
            if tid.startswith("bench-vector-"):
                return "vector"
            if tid.startswith("bench-tiled-"):
                return "tiled"
        return "int4"

    def plan(self, name, source_ids, target_ids, remote, src_offset, dst_offset, length):
        cache = self.caches[name]
        head_bytes = cache[0, 0].numel()
        first, remainder = divmod(src_offset, head_bytes)
        count, tail = divmod(length, head_bytes)
        if (remainder or tail or not count or first + count > cache.shape[1]
                or dst_offset % head_bytes or dst_offset + length > remote.kv_block_len):
            raise ValueError("Step5 KVServe requires complete D192 KV heads")
        # Each incoming TP shard occupies a disjoint part of the page prefix.
        if self.compare and (dst_offset != 0 or count != 1):
            raise ValueError("Benchmark requires TP1 to TP4 with one complete head")
        # Physical block strides must stay uncompressed, including page padding.
        base = remote.base_addr + self.codec.payload_bytes(dst_offset)
        destinations = [base + int(block) * remote.block_len for block in target_ids]
        return DsaTransfer(cache[:, first:first + count], source_ids, destinations)

    @torch.inference_mode()
    def send(self, worker, jobs, session, raw_sources, raw_targets, raw_lengths,
             gather_jobs=None, slot_index=None, *, ids_for_stats=(), remote_tp=None,
             planned_at=None, queued_at=None):
        """Keep scratch leased through the synchronous Mooncake write."""
        raw_bytes = 0
        sent_bytes = 0
        encode_s = 0.
        stage_s = 0.
        tiled = self.compare and self.mode(ids_for_stats[0]) == "tiled"
        if MEASURE:
            stats = dict(wire_bytes=0, rdma_ms=0.)
            _metrics.current = stats
        if DETAIL:
            started = time.perf_counter()
            stats.update(plan_start=planned_at or started, queued=queued_at or started,
                         send_start=started, gather_gpu_ms=0., dsa_sync_ms=0.,
                         mode="tiled" if tiled else "int4")
        try:
            with self.lock:
                if DETAIL:
                    stats["lock_acquired"] = time.perf_counter()
                for job in jobs:
                    heads = job.heads.view(torch.uint8)
                    size = heads[0].numel()
                    stride = size if tiled else self.codec.payload_bytes(size)
                    batch = self.batch_bytes // size if self.compare else self.wire.numel() // stride
                    for start in range(0, len(job.source_ids), batch):
                        ids = job.source_ids[start:start + batch]
                        if MEASURE:
                            start_s = time.perf_counter()
                        index = torch.tensor(ids, dtype=torch.long, device=self.device)
                        if DETAIL and self.device.type == "cuda":
                            gather_begin = torch.cuda.Event(enable_timing=True)
                            gather_begin.record(torch.cuda.current_stream(self.device))
                        pages = heads.index_select(0, index)
                        if MEASURE and self.device.type == "cuda":
                            stream = torch.cuda.current_stream(self.device)
                            begin = torch.cuda.Event(enable_timing=True)
                            end = torch.cuda.Event(enable_timing=True)
                            begin.record(stream)
                        target = self.wire[:len(ids) * stride]
                        if tiled:
                            target.copy_(pages.reshape(-1))
                        else:
                            self.codec.encode(pages, target)
                        if MEASURE and self.device.type == "cuda":
                            end.record(stream)
                        del pages
                        if self.device.type == "cuda":
                            if DETAIL:
                                sync_start = time.perf_counter()
                            torch.cuda.current_stream(self.device).synchronize()
                            if DETAIL:
                                stats["dsa_sync_ms"] += (time.perf_counter() - sync_start) * 1000
                                stats["gather_gpu_ms"] += gather_begin.elapsed_time(begin)
                        if MEASURE:
                            stage_s += time.perf_counter() - start_s
                            if self.device.type == "cuda":
                                encode_s += begin.elapsed_time(end) / 1000
                        sources = [self.wire.data_ptr() + i * stride for i in range(len(ids))]
                        status = worker._send_blocks(
                            session, sources, job.destinations[start:start + batch],
                            [stride] * len(ids))
                        if status:
                            return status
                        raw_bytes += len(ids) * size
                        sent_bytes += len(ids) * stride
                if DETAIL:
                    stats.update(dsa_end=time.perf_counter(), dsa_rdma_ms=stats["rdma_ms"])
            logger.info("Step5 KVServe DSA send raw_bytes=%d wire_bytes=%d",
                        raw_bytes, sent_bytes)
            status = (worker._send_blocks(session, raw_sources, raw_targets, raw_lengths,
                                          gather_jobs, slot_index) if raw_sources else 0)
            if MEASURE and status == 0:
                if DETAIL:
                    stats["send_end"] = time.perf_counter()
                emit(phase="send", ids=ids_for_stats, tp=remote_tp, dsa_raw=raw_bytes,
                     dsa_wire=sent_bytes, other_bytes=sum(raw_lengths),
                     pack_ms=stage_s * 1000,
                     quant_gpu_ms=(0. if tiled else encode_s * 1000) if self.device.type == "cuda" else None,
                     tiled_copy_gpu_ms=encode_s * 1000 if tiled else 0.,
                     **stats)
            return status
        except Exception:
            logger.exception("Step5 KVServe transfer failed")
            return -1
        finally:
            if MEASURE:
                _metrics.current = None

    @torch.inference_mode()
    def restore(self, worker, groups, tid=None):
        """Run once per request on the D worker after all TP/PP responses."""
        if self.compare and self.mode(tid) != "int4":
            # Both FP8 controls already wrote the final bytes into the page.
            return dict(mode=self.mode(tid), read_gpu_ms=0., dequant_gpu_ms=0.,
                        writeback_gpu_ms=0., restore_sync_ms=0.)
        batches = []
        physical = worker._logical_to_kernel_block_ids(groups)
        for name, cache in self.caches.items():
            ids = physical[worker._layer_group_indices[name]]
            if not ids:
                continue
            if len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= len(cache):
                raise ValueError("Invalid Step5 KVServe destination blocks")
            batch = max(1, self.batch_bytes // cache[0].numel())
            for start in range(0, len(ids), batch):
                index = torch.tensor(ids[start:start + batch], dtype=torch.long,
                                     device=self.device)
                if DETAIL and self.device.type == "cuda":
                    # Read all timings only after the existing stream fence.
                    with torch.cuda.device(self.device):
                        events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                        events[0].record()
                        self.codec.restore(cache, index, events=events)
                        events[3].record()
                    batches.append(events)
                else:
                    self.codec.restore(cache, index)
        if self.device.type == "cuda":
            if DETAIL:
                sync_start = time.perf_counter()
            torch.cuda.current_stream(self.device).synchronize()
            if DETAIL:
                result = {"restore_sync_ms": (time.perf_counter()-sync_start)*1000, "mode":"int4"}
                for i, key in enumerate(("read_gpu_ms", "dequant_gpu_ms", "writeback_gpu_ms")):
                    result[key] = sum(e[i].elapsed_time(e[i+1]) for e in batches)
                return result
