"""The host copy of every expert, the transfer of experts into GPU slots, and the loads that
fill it."""

from __future__ import annotations

import concurrent.futures
import contextlib
import ctypes
import functools
import logging
import math
import mmap
import os
import sys
import threading
import weakref
from typing import (
    AbstractSet,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import torch

logger = logging.getLogger(__name__)


def exclusive_enabled() -> bool:
    """Whether in-memory exclusive GPU+Host expert paging is enabled
    (``SGLANG_PAGED_EXPERTS_EXCLUSIVE=1``): only the ``E - K`` non-resident
    experts are kept in pinned host memory, and GPU evictions swap in place
    with the incoming expert's host row."""
    return os.environ.get("SGLANG_PAGED_EXPERTS_EXCLUSIVE", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


class _PinHandle:
    """Tracks an anonymous mmap-backed CUDA-registered host buffer so sleep mode can
    temporarily unpin + MADV_DONTNEED its physical RAM while preserving its VA/UVA pointer."""

    __slots__ = ("mm", "ptr", "nbytes", "pinned")

    def __init__(self, mm: mmap.mmap, ptr: int, nbytes: int, pinned: bool) -> None:
        self.mm = mm
        self.ptr = ptr
        self.nbytes = nbytes
        self.pinned = pinned

    def unpin_and_evict(self) -> int:
        from sglang.srt.layers.moe.paged_experts.sleep_spill import madvise_dontneed

        if self.pinned:
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
            rc = int(torch.cuda.cudart().cudaHostUnregister(self.ptr))
            if rc != 0:
                logger.warning("Paged experts: cudaHostUnregister failed (error %d)", rc)
            self.pinned = False
        madvise_dontneed(self.ptr, self.nbytes)
        return self.nbytes

    def repin(self) -> None:
        from sglang.srt.layers.moe.paged_experts.sleep_spill import madvise_hugepage

        madvise_hugepage(self.ptr, self.nbytes)
        if not self.pinned and self.nbytes > 0:
            rc = int(torch.cuda.cudart().cudaHostRegister(self.ptr, self.nbytes, 0))
            if rc != 0:
                raise RuntimeError(
                    f"Paged experts: cudaHostRegister({self.nbytes} bytes) on wake failed (error {rc})"
                )
            self.pinned = True


def _finalize_pin(handle: _PinHandle) -> None:
    if handle.pinned:
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        rc = int(torch.cuda.cudart().cudaHostUnregister(handle.ptr))
        if rc != 0:
            logger.warning("Paged experts: cudaHostUnregister failed (error %d)", rc)
        handle.pinned = False
    try:
        handle.mm.close()
    except Exception:
        pass


def _pin_until_freed(shape, dtype: torch.dtype) -> Tuple[torch.Tensor, Optional[_PinHandle]]:
    """Page-locked host memory of exactly the tensor's size using MAP_PRIVATE | MAP_ANONYMOUS
    mmap + MADV_HUGEPAGE + cudaHostRegister, so sleep mode can unpin and MADV_DONTNEED it
    in place without changing its UVA virtual address.
    """
    nbytes = math.prod(shape) * dtype.itemsize
    if nbytes == 0:
        return torch.empty(shape, dtype=dtype, device="cpu"), None
    mm = mmap.mmap(
        -1,
        nbytes,
        flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
        prot=mmap.PROT_READ | mmap.PROT_WRITE,
    )
    try:
        mm.madvise(mmap.MADV_HUGEPAGE)
    except (AttributeError, OSError):
        pass
    raw = torch.frombuffer(mm, dtype=torch.uint8)
    ptr = raw.data_ptr()
    rc = int(torch.cuda.cudart().cudaHostRegister(ptr, nbytes, 0))
    if rc != 0:
        del raw
        mm.close()
        raise RuntimeError(
            f"Paged experts: cudaHostRegister of {nbytes} bytes failed (error {rc})"
        )
    handle = _PinHandle(mm=mm, ptr=ptr, nbytes=nbytes, pinned=True)
    tensor = raw.view(dtype).view(tuple(shape))
    weakref.finalize(tensor.untyped_storage(), _finalize_pin, handle)
    return tensor, handle


def pinned_host(shape, dtype: torch.dtype) -> torch.Tensor:
    """Page-locked host memory for the current accelerator: exact-size registered shared
    memory (``_pin_until_freed``) on CUDA and ROCm; elsewhere the host allocator sglang's
    host KV pools use for that device (``ALLOC_MEMORY_FUNCS``)."""
    device = accelerator_type()
    if device in ("cuda", "hip"):
        tensor, _ = _pin_until_freed(shape, dtype)
        return tensor
    from sglang.srt.mem_cache.pool_host.common import ALLOC_MEMORY_FUNCS

    return ALLOC_MEMORY_FUNCS[device](
        dims=tuple(shape), dtype=dtype, device="cpu", pin_memory=True, allocator=None
    )


def accelerator_type() -> str:
    """The current accelerator's device type (cuda, also on ROCm; npu, xpu, ...)."""
    accelerator = getattr(torch, "accelerator", None)
    current = accelerator.current_accelerator() if accelerator is not None else None
    return current.type if current is not None else "cuda"


RowsLike = Dict[str, Tuple[Tuple[int, ...], torch.dtype]]


def rows_like(layer, names: Sequence[str]) -> RowsLike:
    """Each tensor's row shape and dtype, as the layer has it."""
    return {
        name: (tuple(getattr(layer, name).shape[1:]), getattr(layer, name).dtype)
        for name in names
    }


class HostExpertStore:
    """Holds all E experts of each paged tensor on the host, in the layer's GPU layout,
    page-locked. ``page_in`` is planned on the host; ``gather`` reads a plan on the GPU.

    The GPU tensors are looked up on the layer at every transfer, because a quantization
    method may rebind them after loading.
    """

    is_exclusive: bool = False

    def __init__(self, rows: RowsLike, num_experts: int, *, pin: bool = True):
        self._pin = pin
        self._pin_handles: Dict[str, _PinHandle] = {}
        self.host: Dict[str, torch.Tensor] = {}
        for name, (shape, dtype) in rows.items():
            tensor, handle = self._alloc_with_handle((num_experts, *shape), dtype)
            self.host[name] = tensor
            if handle is not None:
                self._pin_handles[name] = handle

    def _alloc(self, shape, dtype: torch.dtype) -> torch.Tensor:
        if not self._pin or math.prod(shape) == 0:
            return torch.empty(shape, dtype=dtype, device="cpu")
        return pinned_host(shape, dtype)

    def _alloc_with_handle(
        self, shape, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, Optional[_PinHandle]]:
        if type(self)._alloc is not HostExpertStore._alloc:
            return self._alloc(shape, dtype), None
        if not self._pin or math.prod(shape) == 0:
            return torch.empty(shape, dtype=dtype, device="cpu"), None
        if accelerator_type() in ("cuda", "hip"):
            return _pin_until_freed(shape, dtype)
        return pinned_host(shape, dtype), None

    def evict_host_memory(self) -> int:
        """Unpin and release physical RAM of host expert buffers while keeping VA/UVA pointers."""
        freed = 0
        for handle in self._pin_handles.values():
            freed += handle.unpin_and_evict()
        return freed

    def repin_host_memory(self) -> None:
        """Re-pin host expert buffers after restoring their contents from NVMe cache."""
        for handle in self._pin_handles.values():
            handle.repin()

    @contextlib.contextmanager
    def host_planned(self):
        """Around the planning and the waves of a host-planned step."""
        yield

    def in_host_rows(self) -> AbstractSet[int]:
        """The experts in host rows, for a store that reads the others from disk (inside
        ``host_planned``); empty for a store that holds every expert."""
        return frozenset()

    def page_in(self, layer, loads: Sequence[Tuple[int, int]]) -> None:
        """Copy each ``(expert, slot)`` pair's expert, of every paged tensor, into its slot."""
        for name, host in self.host.items():
            gpu = getattr(layer, name).data
            for expert, slot in loads:
                gpu[slot].copy_(host[expert], non_blocking=True)

    def bind_device_gather(self, layer) -> None:
        """Prepare ``gather``; called once the layer's tensors are final. The gather kernel
        reads the pinned store directly, through its UVA address."""
        from sglang.kernels.ops.moe.paged_experts import (
            paged_experts_host_device_pointer,
        )

        hosts, gpus, sizes = [], [], []
        for name, host in self.host.items():
            gpu = getattr(layer, name).data
            row_bytes = host[0].numel() * host.element_size()
            if row_bytes == 0:
                continue  # e.g. GPTQ without act-order keeps empty g_idx tensors
            if not (gpu.is_contiguous() and row_bytes % 2 == 0):
                raise RuntimeError(
                    f"Paged experts: CUDA graphs need contiguous expert rows of an even "
                    f"size; {name} has {row_bytes} bytes per expert, "
                    f"contiguous={gpu.is_contiguous()}"
                )
            hosts.append(paged_experts_host_device_pointer(host))
            gpus.append(gpu.data_ptr())
            sizes.append(row_bytes)
        self._gather_args = [
            torch.tensor(v, dtype=torch.int64, device=gpu.device)
            for v in (hosts, gpus, sizes)
        ]

    def bind(self, layer, device_planned: bool) -> None:
        """Prepare the transfers once the layer's tensors are final; with
        ``device_planned``, steps are also decided on the GPU (``gather``)."""
        if device_planned:
            self.bind_device_gather(layer)

    def gather(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        count: torch.Tensor,
        blocks: int = 256,
    ) -> None:
        """Copy expert ``src[i]`` into GPU slot ``dst[i]`` for ``i < count[0]``, with every
        index read on the GPU (a device-planned step): capturable in a CUDA graph. ``blocks``:
        the copy's grid (narrow beside compute)."""
        from sglang.kernels.ops.moe.paged_experts import paged_experts_gather

        paged_experts_gather(*self._gather_args, src, dst, count, blocks=blocks)

    def resolve_pending(self) -> None:
        """Finish what the last ``gather`` left to the host."""


class ExclusiveHostExpertStore(HostExpertStore):
    """Holds only the ``E - K`` non-resident experts in pinned host rows (exclusive with
    the ``K`` GPU slots: every expert lives in either one GPU slot or one host row, never
    both). On a GPU miss, the evicted expert and incoming expert swap places in full-duplex
    UVA memory without temporary buffers or disk I/O."""

    is_exclusive: bool = True

    def __init__(
        self,
        rows: RowsLike,
        *,
        num_resident: int,
        num_experts: int,
        pin: bool = True,
    ):
        num_rows = num_experts - num_resident
        if num_rows <= 0:
            raise ValueError(
                f"ExclusiveHostExpertStore requires num_resident ({num_resident}) < "
                f"num_experts ({num_experts})"
            )
        self.num_resident = num_resident
        self.num_experts = num_experts
        self.num_rows = num_rows
        # Logical expert -> host row in [0, E - K), or -1 if currently resident on GPU.
        # Initially slots 0..K-1 hold experts 0..K-1 and host rows 0..R-1 hold K..E-1.
        self.expert_row: List[int] = [-1] * num_resident + list(range(num_rows))
        self._gather_args = None
        super().__init__(rows, num_rows, pin=pin)

    @classmethod
    def from_full_store(
        cls,
        full_store: HostExpertStore,
        *,
        num_resident: int,
        num_experts: int,
        pin: bool = True,
    ) -> "ExclusiveHostExpertStore":
        """Shrink an inclusive ``E``-expert staging store into an exclusive ``E - K``-row
        pinned store holding experts ``num_resident..num_experts-1``."""
        rows: RowsLike = {
            name: (tuple(t.shape[1:]), t.dtype) for name, t in full_store.host.items()
        }
        store = cls(
            rows, num_resident=num_resident, num_experts=num_experts, pin=pin
        )
        for name, dst in store.host.items():
            dst.copy_(full_store.host[name][num_resident:])
        return store

    def bind(self, layer, device_planned: bool) -> None:
        if device_planned:
            self.bind_device_gather(layer)
            return
        first_name = next(iter(self.host), None)
        if first_name is not None and self._pin and getattr(layer, first_name).is_cuda:
            try:
                self.bind_device_gather(layer)
            except RuntimeError:
                self._gather_args = None

    def page_in(
        self,
        layer,
        loads: Sequence[Tuple[int, int]],
        evicted: Optional[Sequence[int]] = None,
    ) -> None:
        """Swap each ``(new_expert, slot)`` with the evicted expert in ``slot``."""
        if not loads:
            return
        if evicted is None or len(evicted) != len(loads):
            raise RuntimeError(
                "Paged experts (exclusive): page_in requires evicted expert ids matching loads"
            )
        swap_rows: List[int] = []
        swap_slots: List[int] = []
        for (new_e, slot), old_e in zip(loads, evicted):
            row = self.expert_row[new_e]
            if row < 0:
                raise RuntimeError(
                    f"Paged experts (exclusive): incoming expert {new_e} is not in host store"
                )
            self.expert_row[new_e] = -1
            self.expert_row[old_e] = row
            swap_rows.append(row)
            swap_slots.append(slot)
        if self._gather_args is not None:
            from sglang.kernels.ops.moe.paged_experts import paged_experts_swap

            dev = self._gather_args[0].device
            rows_t = torch.tensor(swap_rows, dtype=torch.int32, device=dev)
            slots_t = torch.tensor(swap_slots, dtype=torch.int32, device=dev)
            count_t = torch.tensor([len(swap_rows)], dtype=torch.int32, device=dev)
            paged_experts_swap(*self._gather_args, rows_t, slots_t, count_t, blocks=256)
            return
        for name, host in self.host.items():
            gpu = getattr(layer, name).data
            for row, slot in zip(swap_rows, swap_slots):
                saved = gpu[slot].clone()
                gpu[slot].copy_(host[row])
                host[row].copy_(saved)

    def gather(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        count: torch.Tensor,
        blocks: int = 256,
    ) -> None:
        """Swap host rows ``src[i]`` with GPU slots ``dst[i]`` in place for ``i < count[0]``
        (device-planned / CUDA-graph-capturable)."""
        from sglang.kernels.ops.moe.paged_experts import paged_experts_swap

        paged_experts_swap(*self._gather_args, src, dst, count, blocks=blocks)


class ExpertLoads:
    """A layer's expert loads until the post-load step. A load waits (``defer``) as a write
    on a view of the mapped checkpoint, and ``rows`` replays a few experts' loads into K rows,
    so no table of all E experts is filled; a load that cannot wait (a stacked tensor, a
    copy) sends the waiting loads and every later one to ``table``, as without waiting."""

    def __init__(
        self,
        layer,
        names: Sequence[str],
        num_experts: int,
        num_slots: int,
        wait: bool = True,
    ):
        self.rows_like = rows_like(layer, names)
        self.num_experts = num_experts
        self.num_slots = num_slots
        # What a row holds where no load writes (e.g. padding a kernel adds), as on the GPU.
        self._created = {name: getattr(layer, name).data[:1].cpu() for name in names}
        self.waiting = wait
        # Experts whose checkpoint pages stay after a replay: a caller replays them again
        # soon and gives them back itself. Every other replayed expert's are given back.
        self.keep: Set[int] = set()
        self._writes: Dict[int, List[Tuple[str, Callable, torch.Tensor]]] = {}
        self._table: Optional[Dict[str, torch.Tensor]] = None
        self._buffer: Optional[Dict[str, torch.Tensor]] = None
        self._lock = threading.Lock()  # a model's loader may run in threads
        # Gives replayed pages back off the loading thread (``page_out``); ``drop`` ends it.
        self._pager: Optional[concurrent.futures.ThreadPoolExecutor] = None

    def defer(
        self, expert: int, name: str, write: Callable, view: torch.Tensor
    ) -> bool:
        """Keep ``write`` (of ``name``'s row of ``expert`` into the one-row tensor it is
        given, reading ``view``) for later; False once the loads stopped waiting."""
        with self._lock:
            if not self.waiting:
                return False
            self._writes.setdefault(expert, []).append((name, write, view))
            return True

    @property
    def table(self) -> Dict[str, torch.Tensor]:
        """Every expert's rows; the waiting loads are written, and loads stop waiting."""
        with self._lock:  # a load in another thread waits until the rows are filled
            if self._table is None:
                self._table = {
                    name: c.expand(self.num_experts, *c.shape[1:]).clone()
                    for name, c in self._created.items()
                }
                writes, self._writes, self.waiting = self._writes, {}, False
                for expert, items in writes.items():
                    for name, write, _ in items:
                        write(self._table[name][expert : expert + 1])
        return self._table

    def rows(
        self,
        experts: Sequence[int],
        out: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Each tensor's rows of ``experts`` (at most K; repeats allowed), in ``out`` or in a
        buffer the next call reuses; their checkpoint pages are then given back, unless
        ``keep`` holds them."""
        if out is None:
            if self._buffer is None:
                self._buffer = {
                    name: torch.empty((self.num_slots, *shape), dtype=dtype)
                    for name, (shape, dtype) in self.rows_like.items()
                }
            out = {name: b[: len(experts)] for name, b in self._buffer.items()}
        if self._table is not None:
            for name, r in out.items():
                r.copy_(self._table[name][list(experts)])
            return out
        first = {}
        for i, expert in enumerate(experts):
            if expert in first:  # a repeat (padding): copy the row written already
                for r in out.values():
                    r[i].copy_(r[first[expert]])
                continue
            first[expert] = i
            for name, r in out.items():
                r[i].copy_(self._created[name][0])
            for name, write, _ in self._writes.get(expert, ()):
                write(out[name][i : i + 1])
        self.page_out(e for e in first if e not in self.keep)
        return out

    def read_ahead(self, experts: Iterable[int]) -> None:
        """Read the checkpoint pages of ``experts``' waiting loads ahead
        (``MADV_WILLNEED``)."""
        self._advise(experts, _MADV_WILLNEED)

    def page_out(self, experts: Iterable[int]) -> None:
        """Give the checkpoint pages of ``experts``' waiting loads back (``MADV_PAGEOUT``), once
        replayed, so that they push no other memory to swap. The kernel reclaims them
        synchronously, so this runs on a thread of its own, next to the next chunk's replay."""
        views = [v for e in experts for _, _, v in self._writes.get(e, ())]
        if not views or _MADV_PAGEOUT is None:
            return
        if self._pager is None:
            self._pager = concurrent.futures.ThreadPoolExecutor(
                1, thread_name_prefix="paged-experts-pageout"
            )
        self._pager.submit(_madvise_all, views, _MADV_PAGEOUT)

    def _advise(self, experts: Iterable[int], advice: Optional[int]) -> None:
        _madvise_all(
            [v for e in experts for _, _, v in self._writes.get(e, ())], advice
        )

    def drop(self) -> None:
        """Release the loads and the checkpoint views they hold, once the pages handed to
        ``page_out`` are given back."""
        if self._pager is not None:
            pager, self._pager = self._pager, None
            pager.shutdown(wait=True)
        with self._lock:
            self._writes, self._table, self._buffer = {}, None, None
            self.waiting = False
            self.keep = set()


# Linux's values; Python's mmap module exports MADV_PAGEOUT only where it was built with it.
_LINUX = sys.platform.startswith("linux")
_MADV_WILLNEED = getattr(mmap, "MADV_WILLNEED", None)
_MADV_PAGEOUT = getattr(mmap, "MADV_PAGEOUT", 21 if _LINUX else None)


@functools.lru_cache(maxsize=None)
def _libc():
    """The C library's ``madvise``, loaded on first use; None where there is none."""
    if not _LINUX:
        return None
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    except (OSError, AttributeError):
        return None
    return libc


def _madvise_all(views: Sequence[torch.Tensor], advice: Optional[int]) -> None:
    for view in views:
        _madvise(view, advice)


def _madvise(view: torch.Tensor, advice: Optional[int]) -> None:
    """``madvise`` the pages a tensor (a view of a mapped file) spans. Advice the kernel does
    not know (``MADV_PAGEOUT`` before Linux 5.4) is ignored: never ``MADV_DONTNEED``, which
    would zero memory that is not backed by a file."""
    nbytes = view.numel() * view.element_size()
    libc = _libc()
    if not nbytes or advice is None or libc is None:
        return
    start = view.data_ptr() // mmap.PAGESIZE * mmap.PAGESIZE
    length = view.data_ptr() + nbytes - start
    libc.madvise(start, length, advice)


def same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Equal as bytes: NaN equals itself and -0.0 differs from 0.0, unlike ``torch.equal``."""
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(
            a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)
        )
    )
