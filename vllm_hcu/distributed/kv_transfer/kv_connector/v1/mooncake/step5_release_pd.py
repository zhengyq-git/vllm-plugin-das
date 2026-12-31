"""Experimental matched FP8 / Step5 release MZC8 transport, TP1 -> TP4 only."""
from contextlib import contextmanager
from dataclasses import dataclass
import os
import queue
import threading
from time import perf_counter as now

import torch
from vllm.logger import init_logger
from vllm.model_executor.models.utils import extract_layer_index
from .step5_kvserve import DETAIL, MEASURE, _metrics, emit

logger = init_logger(__name__)
PAGE = 64 * 384
FRAME = 1024


@dataclass
class Plan:
    pages: torch.Tensor
    src: list[int]
    dst: list[int]
    layer: int
    head: int


def spans(count):
    for i in range(0, count, FRAME):
        yield slice(i, min(count, i + FRAME))


def scatter_frame(ptr, length, destinations):
    """One entry per physical page. No writes into padding or beyond the frame."""
    if not 0 < length <= PAGE * len(destinations):
        raise ValueError("Step5 frame exceeds the logical target")
    starts = range(0, length, PAGE)
    return ([ptr+i for i in starts], destinations[:len(starts)],
            [min(length-i, PAGE) for i in starts])


def events(n):
    return [torch.cuda.Event(enable_timing=True) for _ in range(n)]


class _Slot:
    """Registered packet + private codec scratch, and a DMA-safe length header."""

    def __init__(self, wire):
        self.wire = wire
        self.device_header = wire[:20].view(torch.int32)
        self.header = torch.empty(5, dtype=torch.int32, device="cpu", pin_memory=True)
        self.ready = torch.cuda.Event()
        self.gather_start, self.gather_end, self.encode_start, self.encode_end = events(4)


@dataclass
class _Frame:
    slot: _Slot
    job: Plan
    part: slice
    count: int
    compressed: bool


class ReleaseTransfer:
    version = 4
    compare = True

    def __init__(self, worker, state, profile):
        from step5_release_runtime import Codec
        if profile != "step5-release-v4" or not (MEASURE and DETAIL):
            raise ValueError("Release comparison requires both metrics and detail")
        if worker.is_kv_producer == worker.is_kv_consumer:
            raise ValueError("Dedicated Step5 PD peers required")
        self.caches = {k:state.caches[k] for k in state.layers}
        self.device = next(iter(self.caches.values())).device
        self.layers = {k:extract_layer_index(k) for k in self.caches}
        heads = 4 if worker.is_kv_producer else 1
        if set(self.layers.values()) != set(range(3,92,4)):
            raise ValueError(f"Unexpected Step5 DSA layer layout: {self.layers}")
        for name,x in self.caches.items():
            if (x.device != self.device or x.dtype not in (torch.uint8, torch.float8_e4m3fn)
                or x.ndim!=4 or x.shape[1:] != (heads,64,384) or x.stride(-1)!=1
                or x.stride(0)<x[0].numel() or (heads==1 and not x[0].is_contiguous())):
                raise ValueError(f"Bad DSA layout {name}, {x.shape}, {x.stride()}, {x.dtype}")
        self.codec = Codec(self.device)
        self.trial = os.getenv("STEP5_PRECISION_TRIAL") == "1"
        self.buffer_trial = os.getenv("STEP5_BUFFER_TRIAL") == "1"
        self.pair_only = self.buffer_trial and os.getenv("STEP5_KVSERVE_PIPELINE", "0") == "0"
        self.fixed_all3 = os.getenv("STEP5_KVSERVE_ALL3") == "1"
        if self.buffer_trial and not self.trial:
            raise ValueError("STEP5_BUFFER_TRIAL requires STEP5_PRECISION_TRIAL")
        if self.trial and self.fixed_all3:
            raise ValueError("Select fixed All3 or precision comparison, not both")
        if self.trial or self.fixed_all3:
            # Reject a v4 peer before it can interpret a different wire format.
            self.version = 7 if self.fixed_all3 else (6 if self.buffer_trial else 5)
            if self.pair_only:
                self.version = 8
            self.all3 = Codec(self.device, all_high=True)
        if worker.is_kv_producer:
            self._init_buffers()
        logger.info("Step5 MZC8 release v4, %d DSA layers, %d heads, device %s",
                    len(self.layers), heads, self.device)

    def _init_buffers(self):
        count = int(os.getenv("STEP5_KVSERVE_BUFFERS", "1"))
        pipeline = os.getenv("STEP5_KVSERVE_PIPELINE", "0")
        if not 1 <= count <= 8 or pipeline not in ("0", "1"):
            raise ValueError("Expected 1..8 Step5 senders and pipeline 0 or 1")
        depth = 1 + int(pipeline)
        if self.buffer_trial and count < 2:
            raise ValueError("Buffer comparison requires >=2 senders")
        self.default_buffer = "pipe" if depth == 2 else ("multi" if count > 1 else "single")
        # The connector registers wire.data_ptr() through wire.numel() once.
        # Keep a separate serial reference only for matched in-process trials.
        extra = int(self.buffer_trial)
        self.wire = torch.empty((extra + count*depth)*PAGE*FRAME,
                                device=self.device, dtype=torch.uint8)
        slots = [_Slot(view) for view in self.wire.view(-1, PAGE*FRAME)]
        self.serial = slots[0]
        self.lock = threading.Lock()
        self.lanes = queue.Queue(maxsize=count)
        if self.default_buffer != "single":
            for i in range(count):
                start = extra + i*depth
                self.lanes.put((i, torch.cuda.Stream(device=self.device), slots[start:start+depth]))
        logger.info("Step5 DSA senders=%d depth=%d trial=%s registered=%d MiB",
                    count, depth, self.buffer_trial, self.wire.numel() >> 20)

    def mode(self, tid):
        if self.pair_only:
            return "fp8" if tid.startswith("bench-fp8-") else "all3"
        if self.fixed_all3 or (self.trial and tid.startswith("bench-all3-")):
            return "all3"
        if self.buffer_trial and tid.startswith(("bench-multi-", "bench-pipe-")):
            return "all3"
        return "fp8" if tid.startswith("bench-fp8-") else "release"

    def buffer_mode(self, tid):
        if not self.buffer_trial:
            return self.default_buffer
        if self.pair_only:
            return "single" if self.mode(tid) == "fp8" else "multi"
        if tid.startswith(("bench-pipe-", "bench-fp8-pipe-")):
            return "pipe"
        if tid.startswith(("bench-multi-", "bench-fp8-multi-")):
            return "multi"
        return "single"

    @contextmanager
    def _lease(self, kind, stats):
        """Return a lane only after its last synchronous write and GPU work."""
        if kind == "single":
            with self.lock:
                stats.update(lock_acquired=now(), lane=-1)
                stream = torch.cuda.current_stream(self.device)
                try:
                    yield stream, [self.serial]
                except BaseException:
                    stream.synchronize()
                    raise
            return
        lane = self.lanes.get()
        index, stream, slots = lane
        stats.update(lock_acquired=now(), lane=index)
        try:
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                yield stream, slots if kind == "pipe" else slots[:1]
        finally:
            # An early RDMA error may leave the lookahead frame in flight.
            # Normal completion has already fenced the last header.
            if "dsa_end" not in stats:
                stream.synchronize()
            self.lanes.put(lane)

    def plan(self, name, source_ids, target_ids, remote, src_offset, dst_offset, length):
        head, rem = divmod(src_offset,PAGE)
        if (rem or head not in range(4) or dst_offset or length!=PAGE or
            remote.kv_block_len < PAGE or remote.block_len < PAGE or
            len(source_ids)!=len(target_ids)):
            raise ValueError("Expected one complete DSA head for TP1->TP4")
        return Plan(self.caches[name][:,head:head+1],source_ids,
                    [remote.base_addr+int(b)*remote.block_len for b in target_ids],
                    self.layers[name],head)

    def _enqueue(self, stream, slot, job, part, mode, codec, audit, s, indices):
        ids = job.src[part]
        threshold = 2 if self.trial or self.fixed_all3 else 4
        compress = mode != "fp8" and len(ids) >= threshold
        start = now()
        if s["buffer_mode"] == "single":
            idx = torch.tensor(ids, device=self.device, dtype=torch.long)
        else:
            # Reuse only within this head and request. DSA layers commonly
            # share the same page map, but different layer groups need not.
            key = tuple(ids)
            if key not in indices:
                indices.clear()
                host = torch.tensor(ids, dtype=torch.long, device="cpu", pin_memory=True)
                indices[key] = host.to(self.device, non_blocking=True)
            idx = indices[key]
        slot.gather_start.record(stream)
        pages = job.pages.view(torch.uint8).index_select(0, idx).contiguous()
        slot.gather_end.record(stream)
        if audit and len(ids) == FRAME:
            from step5_precision_probe import probe
            sample = probe(pages, job.layer, job.head, self.codec, self.all3)
            s.setdefault("probe", {})[str(job.layer)] = sample
        t = now()
        s["gather_host_ms"] += (t-start)*1000
        if compress:
            # The release ABI needs >=4 pages. Duplicate the last page only
            # for encoding, leaving the number of remote pages unchanged.
            if len(ids) < 4:
                pages = torch.cat([pages] + [pages[-1:]]*(4-len(ids)))
                s["padded"] += 1
            codec.encode(pages, slot.wire, job.layer, job.head,
                         events=(slot.encode_start, slot.encode_end),
                         defer_header=True)
            if s["buffer_mode"] != "pipe":
                slot.header.copy_(slot.device_header, non_blocking=True)
            s["encoded"] += 1
        else:
            slot.encode_start.record(stream)
            slot.wire[:pages.numel()].copy_(pages.view(-1))
            slot.encode_end.record(stream)
        # encode_end precedes the asynchronous D2H header copy.
        if not compress or s["buffer_mode"] != "pipe":
            slot.ready.record(stream)
        end = now()
        s["codec_host_ms"] += (end-t)*1000
        s["pack_ms"] += (end-start)*1000
        return _Frame(slot, job, part, len(ids), compress)

    @staticmethod
    def _prepare_write(frame, codec, s):
        slot, job = frame.slot, frame.job
        t = now()
        if frame.compressed and s["buffer_mode"] == "pipe":
            # Delay the 20-byte read until the previous write has returned.
            # The blocking D2H copy fences just this lane, including encode_end.
            slot.header.copy_(slot.device_header, non_blocking=False)
        else:
            slot.ready.synchronize()
        wait_ms = (now()-t)*1000
        s["dsa_sync_ms"] += wait_ms
        s["pack_ms"] += wait_ms
        raw = frame.count*PAGE
        size = raw
        if frame.compressed:
            size = codec.checked_size(slot.header, max(4, frame.count), job.layer, job.head)
        s["gather_gpu_ms"] += slot.gather_start.elapsed_time(slot.gather_end)
        metric = "quant_gpu_ms" if frame.compressed else "tiled_copy_gpu_ms"
        s[metric] += slot.encode_start.elapsed_time(slot.encode_end)
        t = now()
        descriptors = scatter_frame(slot.wire.data_ptr(), size, job.dst[frame.part])
        s["desc_ms"] += (now()-t)*1000
        s["dsa_raw"] += raw
        s["dsa_wire"] += size
        s["frames"] += 1
        return descriptors

    @staticmethod
    def _write(worker, session, descriptors, following, s):
        # Event samples bracket the host send call, not the NIC transaction.
        watch = following is not None and following.compressed
        if watch:
            s["lookahead"] += 1
            pending = not following.slot.encode_end.query()
            s["quant_pending_before_send"] += int(pending)
        status = worker._send_blocks(session, *descriptors)
        if watch and pending and following.slot.encode_end.query():
            s["quant_completed_during_send"] += 1
        return status

    @torch.inference_mode()
    def send(self, worker, jobs, session, raw_sources, raw_targets, raw_lengths,
             gather_jobs=None, slot_index=None, *, ids_for_stats=(), remote_tp=None,
             planned_at=None, queued_at=None):
        configs = {(self.mode(t), self.buffer_mode(t)) for t in ids_for_stats}
        if len(configs) != 1:
            logger.error("Step5 requires a single codec and buffer mode per send batch")
            return -1
        mode, kind = configs.pop()
        codec = self.all3 if mode == "all3" else self.codec
        s = dict(wire_bytes=0, rdma_ms=0., mode=mode, plan_start=planned_at,
                 queued=queued_at, send_start=now(), dsa_raw=0, dsa_wire=0,
                 other_bytes=sum(raw_lengths), gather_gpu_ms=0., quant_gpu_ms=0.,
                 tiled_copy_gpu_ms=0., dsa_sync_ms=0., pack_ms=0., codec_host_ms=0.,
                 frames=0, encoded=0, padded=0, desc_ms=0., gather_host_ms=0.,
                 buffer_mode=kind, lookahead=0, quant_pending_before_send=0,
                 quant_completed_during_send=0)
        audit = self.trial and ids_for_stats[0].startswith("bench-fp8-probe-")
        _metrics.current = s
        try:
            with torch.cuda.device(self.device), self._lease(kind, s) as (stream, slots):
                pending = None
                index = 0
                indices = {}
                for job in jobs:
                    if job.head != remote_tp:
                        raise ValueError("Unexpected TP head mapping")
                    for part in spans(len(job.src)):
                        frame = self._enqueue(stream, slots[index], job, part, mode, codec,
                                              audit, s, indices)
                        if pending is not None:
                            # Launch the prepared write immediately after enqueue.
                            # Parsing headers here would hide the overlap on short kernels.
                            status = self._write(worker, session, pending, frame, s)
                            if status:
                                return status
                        pending = self._prepare_write(frame, codec, s)
                        if len(slots) == 1:
                            status = self._write(worker, session, pending, None, s)
                            if status:
                                return status
                            pending = None
                        else:
                            # The other slot's blocking write has already returned.
                            index ^= 1
                if pending is not None:
                    status = self._write(worker, session, pending, None, s)
                    if status:
                        return status
                s.update(dsa_end=now(), dsa_rdma_ms=s["rdma_ms"])
            status=(worker._send_blocks(session,raw_sources,raw_targets,raw_lengths,
                                        gather_jobs,slot_index) if raw_sources else 0)
            if not status:
                emit(phase="send",ids=ids_for_stats,tp=remote_tp,send_end=now(),**s)
            return status
        except Exception:
            logger.exception("Step5 release transmit failed")
            return -1
        finally:
            _metrics.current=None

    @torch.inference_mode()
    def restore(self,worker,groups,tid):
        s=dict(mode=self.mode(tid),read_gpu_ms=0.,dequant_gpu_ms=0.,writeback_gpu_ms=0.,
               restore_sync_ms=0.,decode_host_ms=0.,decoded=0)
        if s["mode"]=="fp8":
            return s
        codec = self.all3 if s["mode"]=="all3" else self.codec
        physical=worker._logical_to_kernel_block_ids(groups)
        batch=[]
        with torch.cuda.device(self.device):
            stream=torch.cuda.current_stream(self.device)
            for name,cache in self.caches.items():
                ids=physical[worker._layer_group_indices[name]]
                if not ids:
                    continue
                if min(ids)<0 or max(ids)>=len(cache) or len(set(ids))!=len(ids):
                    raise ValueError("Invalid DSA physical page mapping")
                data=cache.view(torch.uint8)
                for part in spans(len(ids)):
                    sel=ids[part]
                    if len(sel)<(2 if self.trial or self.fixed_all3 else 4):
                        continue
                    idx=torch.tensor(sel,device=self.device,dtype=torch.long)
                    a,b,c,d,e,f=events(6)
                    a.record(stream)
                    packet=data.index_select(0,idx).contiguous()
                    if len(sel)<4:
                        packet=torch.cat([packet,packet.new_zeros((4-len(sel),*packet.shape[1:]))])
                    b.record(stream)
                    t=now()
                    rec=codec.decode(packet,self.layers[name],worker.tp_rank,events=(c,d))
                    s["decode_host_ms"]+=(now()-t)*1000
                    e.record(stream)
                    data.index_copy_(0,idx,rec[:len(sel)])
                    f.record(stream)
                    batch.append((a,b,c,d,e,f))
            t=now()
            stream.synchronize()
            s["restore_sync_ms"]=(now()-t)*1000
            s["decoded"]=len(batch)
            for a,b,c,d,e,f in batch:
                s["read_gpu_ms"]+=a.elapsed_time(b)
                s["dequant_gpu_ms"]+=c.elapsed_time(d)
                s["writeback_gpu_ms"]+=e.elapsed_time(f)
        return s
