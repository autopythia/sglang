"""Sleep/wake backup and restore for paged-experts GPU slabs and optional host params.

Supports five backup policies (configured via ``SGLANG_SLEEP_EXPERT_BACKUP``):
  - ``ram``        : Back up GPU expert slabs purely in host RAM (fastest wake; ~2-3s).
  - ``hybrid``     : Back up as much as fits in host RAM (respecting cgroup limits and
                     ``SGLANG_SLEEP_RAM_RESERVE_GB``) and spill only the remainder to a
                     temporary unlinked file (O_DIRECT or buffered + posix_fadvise DONTNEED).
  - ``disk``       : Spill 100% of GPU expert slabs to a temporary unlinked file (0 B extra RAM).
  - ``nvme_cache`` : Optional persistent write-once repacked expert cache on fast NVMe
                     (``SGLANG_SLEEP_PARAMS_CACHE_DIR``). Sleep #1 writes each expert once;
                     sleep #2+ writes 0 B (<0.1s). Also enables optional host-param offload
                     (``SGLANG_SLEEP_OFFLOAD_HOST_PARAMS=1``) for ExclusiveHostExpertStore
                     and Engram CPU tables via cudaHostUnregister + MADV_DONTNEED.
  - ``auto``       : Picks ``ram`` if cgroup RAM suffices, else ``nvme_cache`` if
                     ``SGLANG_SLEEP_PARAMS_CACHE_DIR`` is configured and has room,
                     else ``hybrid`` (or ``disk``).
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import errno
import fcntl
import hashlib
import json
import logging
import mmap
import os
import shutil
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

_CHUNK_BYTES = 64 << 20  # 64 MiB chunks (4 KiB-aligned)
_ALIGN = 4096
_FLUSH_EVERY_BYTES = 256 << 20  # fdatasync + DONTNEED every 256 MiB when buffered
_FREE_DISK_MARGIN = 8 << 30  # Keep at least 8 GiB free disk
_IO_WORKERS = 4
_CACHE_VERSION = 1

_O_DIRECT = getattr(os, "O_DIRECT", 0)
_POSIX_FADV_DONTNEED = getattr(os, "POSIX_FADV_DONTNEED", 4)
_MADV_DONTNEED = getattr(mmap, "MADV_DONTNEED", 4)
_MADV_HUGEPAGE = getattr(mmap, "MADV_HUGEPAGE", 14)


def _align_up(n: int, align: int = _ALIGN) -> int:
    return ((n + align - 1) // align) * align


def _libc():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    libc.madvise.restype = ctypes.c_int
    return libc


def madvise_dontneed(ptr: int, nbytes: int) -> None:
    """Release physical pages backing an anonymous MAP_PRIVATE mapping while keeping VA."""
    if nbytes <= 0:
        return
    page = mmap.PAGESIZE
    lo = ((ptr + page - 1) // page) * page
    hi = ((ptr + nbytes) // page) * page
    if hi > lo:
        rc = _libc().madvise(
            ctypes.c_void_p(lo), ctypes.c_size_t(hi - lo), _MADV_DONTNEED
        )
        if rc != 0:
            err = ctypes.get_errno()
            logger.warning("madvise(MADV_DONTNEED) failed: errno=%d", err)


def madvise_hugepage(ptr: int, nbytes: int) -> None:
    if nbytes <= 0:
        return
    page = mmap.PAGESIZE
    lo = ((ptr + page - 1) // page) * page
    hi = ((ptr + nbytes) // page) * page
    if hi > lo:
        _libc().madvise(ctypes.c_void_p(lo), ctypes.c_size_t(hi - lo), _MADV_HUGEPAGE)


def _fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    fn = getattr(os, "posix_fadvise", None)
    if fn is not None:
        try:
            fn(fd, offset, length, _POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _read_stat_key(path: str, keys: Sequence[str]) -> int:
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0] in keys:
                    return int(parts[1])
    except (OSError, ValueError):
        pass
    return 0


def available_host_memory_bytes() -> int:
    """Conservative available host RAM respecting Linux cgroup v2 / v1 limits.

    Subtracts reclaimable ``inactive_file`` page cache from cgroup usage (matching Linux
    working-set accounting so cached checkpoint reads do not appear as unavailable RAM).
    """
    proc_avail: Optional[int] = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    proc_avail = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass

    cgroup_avail: Optional[int] = None
    # cgroup v2
    try:
        with open("/sys/fs/cgroup/memory.max", "r", encoding="utf-8") as f:
            raw_max = f.read().strip()
        if raw_max != "max":
            mem_max = int(raw_max)
            with open("/sys/fs/cgroup/memory.current", "r", encoding="utf-8") as f:
                mem_cur = int(f.read().strip())
            reclaimable = _read_stat_key(
                "/sys/fs/cgroup/memory.stat", ("inactive_file",)
            )
            working_set = max(0, mem_cur - reclaimable)
            cgroup_avail = max(0, mem_max - working_set)
    except (OSError, ValueError):
        pass

    # cgroup v1 fallback
    if cgroup_avail is None:
        try:
            with open(
                "/sys/fs/cgroup/memory/memory.limit_in_bytes", "r", encoding="utf-8"
            ) as f:
                mem_max = int(f.read().strip())
            # Ignore effectively unlimited cgroup v1 sentinel (>= 1 PiB)
            if 0 < mem_max < (1 << 50):
                with open(
                    "/sys/fs/cgroup/memory/memory.usage_in_bytes", "r", encoding="utf-8"
                ) as f:
                    mem_cur = int(f.read().strip())
                reclaimable = _read_stat_key(
                    "/sys/fs/cgroup/memory/memory.stat",
                    ("total_inactive_file", "inactive_file"),
                )
                working_set = max(0, mem_cur - reclaimable)
                cgroup_avail = max(0, mem_max - working_set)
        except (OSError, ValueError):
            pass

    if cgroup_avail is not None and proc_avail is not None:
        return min(cgroup_avail, proc_avail)
    if cgroup_avail is not None:
        return cgroup_avail
    if proc_avail is not None:
        return proc_avail
    return 0


def _local_rank_topology() -> Tuple[int, int, int]:
    """Return (remaining_pp_stages_on_node, tp_local_ranks_on_node, rank_tag)."""
    try:
        from sglang.srt.runtime_context import get_parallel

        p = get_parallel()
        nnodes = max(1, int(getattr(p, "nnodes", 1)))
        pp_size = max(1, int(getattr(p, "pp_size", 1)))
        pp_rank = int(getattr(p, "pp_rank", 0))
        tp_size = max(1, int(getattr(p, "tp_size", 1)))
        pp_local = max(1, pp_size // nnodes)
        tp_local = max(1, tp_size // nnodes) if pp_size == 1 else tp_size
        return pp_local, tp_local, pp_rank * tp_size + int(getattr(p, "tp_rank", 0))
    except Exception:
        return 1, 1, 0


def compute_local_ram_budget_bytes(reserve_gb: float) -> int:
    """Host RAM budget this rank may use for sleep backup without breaching cgroup limits.

    All local PP and TP ranks execute sleep backup concurrently, so divide available
    headroom above ``reserve_gb`` evenly across ``pp_local * tp_local``.
    """
    avail = available_host_memory_bytes()
    reserve = int(max(0.0, reserve_gb) * (1 << 30))
    usable = max(0, avail - reserve)
    pp_local, tp_local, _ = _local_rank_topology()
    return usable // max(1, pp_local * tp_local)


def default_spill_dir() -> str:
    try:
        from sglang.srt.environ import envs

        base = os.path.expanduser(envs.SGLANG_CACHE_DIR.get())
    except Exception:
        base = os.path.expanduser("~/.cache/sglang")
    return os.path.abspath(os.path.join(base, "sleep_spill"))


def params_cache_dir() -> Optional[str]:
    try:
        from sglang.srt.environ import envs

        raw = envs.SGLANG_SLEEP_PARAMS_CACHE_DIR.get().strip()
    except Exception:
        raw = os.environ.get("SGLANG_SLEEP_PARAMS_CACHE_DIR", "").strip()
    if not raw:
        return None
    return os.path.abspath(os.path.expanduser(raw))


def offload_host_params_enabled() -> bool:
    try:
        from sglang.srt.environ import envs

        return bool(envs.SGLANG_SLEEP_OFFLOAD_HOST_PARAMS.get())
    except Exception:
        return os.environ.get("SGLANG_SLEEP_OFFLOAD_HOST_PARAMS", "0").strip().lower() in (
            "1",
            "true",
            "yes",
        )


def sleep_expert_backup_policy() -> str:
    try:
        from sglang.srt.environ import envs

        raw = envs.SGLANG_SLEEP_EXPERT_BACKUP.get().strip().lower()
    except Exception:
        raw = os.environ.get("SGLANG_SLEEP_EXPERT_BACKUP", "auto").strip().lower()
    if raw in ("auto", "ram", "hybrid", "disk", "nvme_cache"):
        return raw
    logger.warning(
        "Unknown SGLANG_SLEEP_EXPERT_BACKUP=%r; falling back to 'auto'", raw
    )
    return "auto"


def sleep_ram_reserve_gb() -> float:
    try:
        from sglang.srt.environ import envs

        return float(envs.SGLANG_SLEEP_RAM_RESERVE_GB.get())
    except Exception:
        try:
            return float(os.environ.get("SGLANG_SLEEP_RAM_RESERVE_GB", "64.0"))
        except ValueError:
            return 64.0


def _open_spill_fd(directory: str, prefix: str = "slab") -> Tuple[int, bool]:
    """Open an immediately-unlinked temporary file for raw slab spilling.

    Tries O_DIRECT first; falls back cleanly to buffered I/O (with fdatasync + DONTNEED)
    on filesystems like Docker overlayfs that reject O_DIRECT with EINVAL.
    """
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(
        directory, f"{prefix}_{os.getpid()}_{time.monotonic_ns()}.spill"
    )
    flags = os.O_CREAT | os.O_RDWR | os.O_TRUNC
    direct = False
    fd = -1
    if _O_DIRECT:
        try:
            fd = os.open(path, flags | _O_DIRECT, 0o600)
            direct = True
        except OSError as e:
            if e.errno not in (errno.EINVAL, errno.EOPNOTSUPP):
                raise
    if fd < 0:
        fd = os.open(path, flags, 0o600)
    try:
        os.unlink(path)
    except OSError:
        pass
    return fd, direct


def _pwrite_all(fd: int, mv: memoryview, offset: int) -> None:
    total = len(mv)
    written = 0
    while written < total:
        n = os.pwrite(fd, mv[written:], offset + written)
        if n <= 0:
            raise OSError("Short pwrite on sleep spill file")
        written += n


def _pread_all_into(fd: int, mv: memoryview, offset: int) -> None:
    total = len(mv)
    read = 0
    preadv = getattr(os, "preadv", None)
    while read < total:
        if preadv is not None:
            n = preadv(fd, [mv[read:]], offset + read)
            if n <= 0:
                raise OSError("Unexpected EOF reading sleep spill file")
        else:
            data = os.pread(fd, total - read, offset + read)
            if not data:
                raise OSError("Unexpected EOF reading sleep spill file")
            n = len(data)
            mv[read : read + n] = data
        read += n


def reserve_cache_file_or_skip(
    cache_dir: str, final_path: str, nbytes: int, margin: int = _FREE_DISK_MARGIN
) -> Optional[str]:
    """Atomically check free disk under a directory flock and pre-allocate a staging file.

    Prevents concurrent PP/TP ranks on the same node from overcommitting free disk when
    populating persistent NVMe sleep caches. Returns the pre-allocated staging path, or
    None if insufficient free disk remains (or if ``final_path`` is already complete).
    """
    os.makedirs(cache_dir, exist_ok=True)
    lock_path = os.path.join(cache_dir, ".sleep_cache_alloc.lock")
    with open(lock_path, "a+") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            if os.path.isfile(final_path) and os.path.getsize(final_path) == nbytes:
                return ""  # sentinel: already cached
            free_disk = shutil.disk_usage(cache_dir).free
            if free_disk < nbytes + margin:
                return None
            tmp_path = f"{final_path}.tmp.{os.getpid()}"
            fd = os.open(tmp_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            try:
                if hasattr(os, "posix_fallocate") and nbytes > 0:
                    os.posix_fallocate(fd, 0, nbytes)
                else:
                    os.ftruncate(fd, nbytes)
            except OSError:
                os.close(fd)
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                return None
            os.close(fd)
            return tmp_path
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def write_host_bytes_to_file(
    path: str,
    buf: torch.Tensor,
    *,
    workers: int = _IO_WORKERS,
    preallocated_tmp: Optional[str] = None,
) -> None:
    """Write a contiguous uint8 CPU tensor to ``path`` using parallel pwrite + DONTNEED."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = preallocated_tmp or f"{path}.tmp.{os.getpid()}"
    flat = buf.view(torch.uint8).contiguous()
    nbytes = flat.numel()
    mv = memoryview(flat.numpy()).cast("B")
    flags = os.O_RDWR if preallocated_tmp else (os.O_CREAT | os.O_RDWR | os.O_TRUNC)
    fd = os.open(tmp_path, flags, 0o600)
    try:
        if not preallocated_tmp:
            os.ftruncate(fd, nbytes)
        chunks = [
            (off, min(_CHUNK_BYTES, nbytes - off))
            for off in range(0, nbytes, _CHUNK_BYTES)
        ]

        def _write_chunk(item: Tuple[int, int]) -> None:
            off, length = item
            _pwrite_all(fd, mv[off : off + length], off)
            os.fdatasync(fd)
            _fadvise_dontneed(fd, off, length)

        if workers > 1 and len(chunks) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                list(ex.map(_write_chunk, chunks))
        else:
            for item in chunks:
                _write_chunk(item)
        os.fsync(fd)
        _fadvise_dontneed(fd, 0, 0)
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    os.close(fd)
    os.replace(tmp_path, path)


def read_file_into_host_bytes(
    path: str, buf: torch.Tensor, *, workers: int = _IO_WORKERS
) -> None:
    """Read ``path`` into a contiguous uint8 CPU tensor using parallel pread + DONTNEED."""
    flat = buf.view(torch.uint8).contiguous()
    nbytes = flat.numel()
    mv = memoryview(flat.numpy()).cast("B")
    fd = os.open(path, os.O_RDONLY)
    try:
        st_size = os.fstat(fd).st_size
        if st_size != nbytes:
            raise RuntimeError(
                f"Sleep params cache file {path} size mismatch: {st_size} != {nbytes}"
            )
        chunks = [
            (off, min(_CHUNK_BYTES, nbytes - off))
            for off in range(0, nbytes, _CHUNK_BYTES)
        ]

        def _read_chunk(item: Tuple[int, int]) -> None:
            off, length = item
            _pread_all_into(fd, mv[off : off + length], off)
            _fadvise_dontneed(fd, off, length)

        if workers > 1 and len(chunks) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                list(ex.map(_read_chunk, chunks))
        else:
            for item in chunks:
                _read_chunk(item)
        _fadvise_dontneed(fd, 0, 0)
    finally:
        os.close(fd)


def _alloc_bounce_buffer(
    nbytes: int, is_cuda: bool
) -> Tuple[torch.Tensor, Optional[mmap.mmap], bool]:
    """Allocate a 4 KiB-aligned bounce buffer (pinned on CUDA for fast PCIe transfers)."""
    aligned = _align_up(nbytes, _ALIGN)
    mm = mmap.mmap(
        -1,
        aligned,
        flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
        prot=mmap.PROT_READ | mmap.PROT_WRITE,
    )
    t = torch.frombuffer(mm, dtype=torch.uint8)
    pinned = False
    if is_cuda and torch.cuda.is_initialized():
        rc = int(torch.cuda.cudart().cudaHostRegister(t.data_ptr(), aligned, 0))
        if rc == 0:
            pinned = True
        else:
            logger.debug(
                "Sleep bounce cudaHostRegister rc=%d; using pageable bounce", rc
            )
    return t, mm, pinned


def _free_bounce_buffer(
    t: torch.Tensor, mm: Optional[mmap.mmap], pinned: bool
) -> None:
    ptr = t.data_ptr()
    del t
    if pinned and torch.cuda.is_initialized():
        try:
            torch.cuda.cudart().cudaHostUnregister(ptr)
        except Exception:
            pass
    if mm is not None:
        try:
            mm.close()
        except Exception:
            pass


def _parallel_cpu_copy(
    dst: torch.Tensor,
    src: torch.Tensor,
    executor: concurrent.futures.ThreadPoolExecutor,
    workers: int = _IO_WORKERS,
) -> None:
    """Copy contiguous uint8 CPU tensors across ``workers`` threads (releases GIL)."""
    n = dst.numel()
    if workers <= 1 or n < (4 << 20):
        dst.copy_(src)
        return
    step = _align_up((n + workers - 1) // workers, _ALIGN)
    ranges = [(i, min(n, i + step)) for i in range(0, n, step)]
    list(executor.map(lambda ab: dst[ab[0] : ab[1]].copy_(src[ab[0] : ab[1]]), ranges))


@dataclass
class _SlabChunkRef:
    tensor_idx: int
    byte_offset: int
    nbytes: int
    ram_offset: Optional[int] = None
    disk_offset: Optional[int] = None
    disk_aligned_bytes: int = 0


@dataclass
class _LayerExpertLayout:
    layer_idx: int
    layer_name: str
    num_experts: int
    num_resident: int
    tensor_names: List[str]
    row_bytes: Dict[str, int]
    row_offsets: Dict[str, int]
    expert_stride: int
    file_offset: int


class PagedExpertsSleepManager:
    """Coordinates sleep/wake backup for all paged-experts GPU slabs on a rank."""

    def __init__(self, layers: Sequence[Any], slabs: Sequence[torch.Tensor]) -> None:
        self.layers: List[Any] = list(layers)
        # Flat uint8 views of every GPU tensor holding paged expert slots on this rank.
        self.slabs: List[torch.Tensor] = [
            s.detach().view(torch.uint8).reshape(-1) for s in slabs if s.numel() > 0
        ]
        self.total_bytes: int = sum(s.numel() for s in self.slabs)
        self._active_mode: Optional[str] = None
        self._chunk_refs: List[_SlabChunkRef] = []
        self._ram_mm: Optional[mmap.mmap] = None
        self._ram_tensor: Optional[torch.Tensor] = None
        self._spill_fd: Optional[int] = None
        self._spill_direct: bool = False
        # For nvme_cache mode:
        self._cache_bin_path: Optional[str] = None
        self._cache_meta_path: Optional[str] = None
        self._cache_layouts: List[_LayerExpertLayout] = []
        self._saved_slot_experts: Dict[int, List[int]] = {}
        self._host_stores_evicted: bool = False

    @property
    def has_entries(self) -> bool:
        return self.total_bytes > 0

    def _model_fingerprint(self) -> str:
        h = hashlib.sha256()
        try:
            from sglang.srt.runtime_context import get_model, get_parallel

            m = get_model()
            p = get_parallel()
            model_path = str(getattr(m, "model_path", ""))
            h.update(model_path.encode("utf-8"))
            cfg_path = os.path.join(model_path, "config.json")
            if os.path.isfile(cfg_path):
                st = os.stat(cfg_path)
                h.update(f":{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
            h.update(
                f":pp{p.pp_rank}/{p.pp_size}:tp{p.tp_rank}/{p.tp_size}:ep{getattr(p, 'ep_size', 1)}".encode(
                    "utf-8"
                )
            )
        except Exception:
            h.update(f":pid{os.getpid()}".encode("utf-8"))

        for idx, layer in enumerate(self.layers):
            meth = layer.quant_method
            store = getattr(meth, "store", None)
            names = sorted(store.host.keys()) if store is not None else []
            h.update(
                f":L{idx}:{getattr(layer, 'layer_name', '')}:{meth.num_experts}:{names}".encode(
                    "utf-8"
                )
            )
            for name in names:
                t = getattr(layer, name).data
                h.update(f":{name}:{tuple(t.shape[1:])}:{t.dtype}".encode("utf-8"))
        return h.hexdigest()[:20]

    def _build_cache_layouts(self) -> Tuple[List[_LayerExpertLayout], int]:
        layouts: List[_LayerExpertLayout] = []
        file_offset = 0
        for idx, layer in enumerate(self.layers):
            meth = layer.quant_method
            store = getattr(meth, "store", None)
            if store is None or getattr(meth, "_fully_resident", False):
                continue
            names = sorted(store.host.keys())
            row_bytes: Dict[str, int] = {}
            row_offsets: Dict[str, int] = {}
            inner = 0
            for name in names:
                gpu_t = getattr(layer, name).data
                rb = gpu_t[0].numel() * gpu_t.element_size()
                row_bytes[name] = rb
                row_offsets[name] = inner
                inner += _align_up(rb, _ALIGN)
            expert_stride = max(_ALIGN, _align_up(inner, _ALIGN))
            layouts.append(
                _LayerExpertLayout(
                    layer_idx=idx,
                    layer_name=str(getattr(layer, "layer_name", f"layer_{idx}")),
                    num_experts=int(meth.num_experts),
                    num_resident=int(meth.num_resident),
                    tensor_names=names,
                    row_bytes=row_bytes,
                    row_offsets=row_offsets,
                    expert_stride=expert_stride,
                    file_offset=file_offset,
                )
            )
            file_offset += int(meth.num_experts) * expert_stride
        return layouts, file_offset

    def _current_slot_experts(self, layer) -> List[int]:
        meth = layer.quant_method
        dev_exec = getattr(meth, "device_executor", None)
        if dev_exec is not None and getattr(dev_exec, "residency", None) is not None:
            return dev_exec.residency.slot_expert.detach().cpu().to(torch.int64).tolist()
        policy = getattr(meth, "policy", None)
        if policy is not None and hasattr(policy, "slot_expert"):
            return [int(x) for x in policy.slot_expert]
        return list(range(int(meth.num_resident)))

    def _choose_policy(self) -> Tuple[str, int]:
        requested = sleep_expert_backup_policy()
        reserve_gb = sleep_ram_reserve_gb()
        ram_budget = compute_local_ram_budget_bytes(reserve_gb)
        cdir = params_cache_dir()

        if requested == "ram":
            return "ram", self.total_bytes
        if requested == "disk":
            return "disk", 0
        if requested == "hybrid":
            return "hybrid", min(ram_budget, self.total_bytes)
        if requested == "nvme_cache":
            if not cdir:
                raise RuntimeError(
                    "SGLANG_SLEEP_EXPERT_BACKUP=nvme_cache requires "
                    "SGLANG_SLEEP_PARAMS_CACHE_DIR to be set."
                )
            return "nvme_cache", 0

        # Policy == "auto"
        if self.total_bytes <= ram_budget:
            return "ram", self.total_bytes

        if cdir:
            layouts, total_cache_bytes = self._build_cache_layouts()
            if layouts:
                fp = self._model_fingerprint()
                bin_path = os.path.join(cdir, f"experts_{fp}.bin")
                os.makedirs(cdir, exist_ok=True)
                existing_bytes = (
                    os.path.getsize(bin_path) if os.path.isfile(bin_path) else 0
                )
                free_disk = shutil.disk_usage(cdir).free
                pp_local, tp_local, _ = _local_rank_topology()
                local_ranks = max(1, pp_local * tp_local)
                need_disk = max(0, total_cache_bytes - existing_bytes) * local_ranks
                if free_disk >= need_disk + _FREE_DISK_MARGIN:
                    return "nvme_cache", 0
                logger.warning(
                    "Paged experts sleep: nvme_cache dir %s needs %.2f GiB more "
                    "(free %.2f GiB); falling back to hybrid spill.",
                    cdir,
                    need_disk / (1 << 30),
                    free_disk / (1 << 30),
                )

        spill_dir = default_spill_dir()
        os.makedirs(spill_dir, exist_ok=True)
        free_disk = shutil.disk_usage(spill_dir).free
        spill_needed = max(0, self.total_bytes - ram_budget)
        if free_disk >= spill_needed + _FREE_DISK_MARGIN:
            mode = "hybrid" if ram_budget > 0 else "disk"
            return mode, min(ram_budget, self.total_bytes)

        raise RuntimeError(
            f"Paged experts sleep: GPU slabs require {self.total_bytes / (1 << 30):.2f} GiB, "
            f"local RAM budget is {ram_budget / (1 << 30):.2f} GiB (reserve={reserve_gb:.1f} GiB), "
            f"and spill dir {spill_dir} only has {free_disk / (1 << 30):.2f} GiB free "
            f"(need {(spill_needed + _FREE_DISK_MARGIN) / (1 << 30):.2f} GiB). "
            f"Lower SGLANG_SLEEP_RAM_RESERVE_GB or point SGLANG_SLEEP_PARAMS_CACHE_DIR / "
            f"SGLANG_CACHE_DIR to a larger NVMe volume."
        )

    def before_pause(self) -> None:
        if not self.has_entries or self._active_mode is not None:
            return
        t0 = time.monotonic()
        mode, ram_budget = self._choose_policy()
        if mode == "nvme_cache":
            self._backup_nvme_cache()
        else:
            self._backup_slab_chunks(mode, ram_budget)
        self._active_mode = mode
        elapsed = time.monotonic() - t0
        ram_used = sum(
            c.nbytes for c in self._chunk_refs if c.ram_offset is not None
        )
        disk_used = sum(
            c.nbytes for c in self._chunk_refs if c.disk_offset is not None
        )
        logger.info(
            "Paged experts sleep backup done: mode=%s, total=%.2f GiB, "
            "ram=%.2f GiB, temp_disk=%.2f GiB, elapsed=%.2fs",
            mode,
            self.total_bytes / (1 << 30),
            ram_used / (1 << 30),
            disk_used / (1 << 30),
            elapsed,
        )

    def after_resume(self) -> None:
        if not self.has_entries or self._active_mode is None:
            return
        t0 = time.monotonic()
        mode = self._active_mode
        if mode == "nvme_cache":
            self._restore_nvme_cache()
        else:
            self._restore_slab_chunks()
        self._active_mode = None
        logger.info(
            "Paged experts wake restore done: mode=%s, total=%.2f GiB, elapsed=%.2fs",
            mode,
            self.total_bytes / (1 << 30),
            time.monotonic() - t0,
        )

    def _backup_slab_chunks(self, mode: str, ram_budget: int) -> None:
        self._chunk_refs = []
        is_cuda = self.slabs[0].is_cuda
        ram_remaining = ram_budget if mode in ("ram", "hybrid") else 0

        # Plan chunks up front so RAM backup is a single THP mmap (zero 4 KiB page-fault storm).
        plan: List[Tuple[int, int, int, Optional[int], Optional[int], int]] = []
        ram_offset = 0
        disk_offset = 0
        spill_fd: Optional[int] = None
        spill_direct = False
        need_disk = False
        for t_idx, slab in enumerate(self.slabs):
            total = slab.numel()
            for off in range(0, total, _CHUNK_BYTES):
                n = min(_CHUNK_BYTES, total - off)
                if ram_remaining >= n:
                    plan.append((t_idx, off, n, ram_offset, None, 0))
                    ram_offset += n
                    ram_remaining -= n
                else:
                    need_disk = True
                    plan.append((t_idx, off, n, None, disk_offset, n))
                    disk_offset += _align_up(n, _ALIGN)

        ram_mm: Optional[mmap.mmap] = None
        ram_tensor: Optional[torch.Tensor] = None
        if ram_offset > 0:
            ram_mm = mmap.mmap(
                -1,
                ram_offset,
                flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
            try:
                ram_mm.madvise(mmap.MADV_HUGEPAGE)
            except (AttributeError, OSError):
                pass
            ram_tensor = torch.frombuffer(ram_mm, dtype=torch.uint8)

        if need_disk:
            spill_fd, spill_direct = _open_spill_fd(
                default_spill_dir(), prefix="paged_experts"
            )

        b0, mm0, pin0 = _alloc_bounce_buffer(_CHUNK_BYTES, is_cuda)
        b1, mm1, pin1 = _alloc_bounce_buffer(_CHUNK_BYTES, is_cuda)
        bounces = (b0, b1)
        copy_stream = torch.cuda.Stream() if is_cuda else None
        if copy_stream is not None:
            copy_stream.wait_stream(torch.cuda.current_stream())
        unflushed_disk = 0

        try:
            with (
                concurrent.futures.ThreadPoolExecutor(max_workers=1) as pipe_ex,
                concurrent.futures.ThreadPoolExecutor(max_workers=_IO_WORKERS) as copy_ex,
            ):
                pending_fut: Optional[concurrent.futures.Future] = None

                def _store_chunk(
                    slot_idx: int,
                    n: int,
                    r_off: Optional[int],
                    d_off: Optional[int],
                    w_len: int,
                ) -> None:
                    nonlocal unflushed_disk
                    buf = bounces[slot_idx]
                    if r_off is not None:
                        assert ram_tensor is not None
                        _parallel_cpu_copy(ram_tensor[r_off : r_off + n], buf[:n], copy_ex)
                    else:
                        assert spill_fd is not None and d_off is not None
                        mv = memoryview(buf[:w_len].numpy()).cast("B")
                        if _IO_WORKERS > 1 and w_len >= (4 << 20):
                            step = _align_up((w_len + _IO_WORKERS - 1) // _IO_WORKERS, _ALIGN)
                            slices = [
                                (a, min(w_len, a + step))
                                for a in range(0, w_len, step)
                            ]
                            list(
                                copy_ex.map(
                                    lambda ab: _pwrite_all(spill_fd, mv[ab[0] : ab[1]], d_off + ab[0]),
                                    slices,
                                )
                            )
                        else:
                            _pwrite_all(spill_fd, mv, d_off)
                        if not spill_direct:
                            unflushed_disk += w_len
                            if unflushed_disk >= _FLUSH_EVERY_BYTES:
                                os.fdatasync(spill_fd)
                                _fadvise_dontneed(spill_fd, 0, d_off + w_len)
                                unflushed_disk = 0

                for idx, (t_idx, off, n, r_off, d_off, _) in enumerate(plan):
                    slot = idx & 1
                    w_len = _align_up(n, _ALIGN) if (d_off is not None and spill_direct) else n
                    src = self.slabs[t_idx][off : off + n]
                    if copy_stream is not None:
                        with torch.cuda.stream(copy_stream):
                            bounces[slot][:n].copy_(src, non_blocking=True)
                        copy_stream.synchronize()
                    else:
                        bounces[slot][:n].copy_(src)
                    # Wait for previous slot's consumer before submitting next (keeps pipe_ex 1-deep).
                    if pending_fut is not None:
                        pending_fut.result()
                    pending_fut = pipe_ex.submit(_store_chunk, slot, n, r_off, d_off, w_len)
                    self._chunk_refs.append(
                        _SlabChunkRef(
                            tensor_idx=t_idx,
                            byte_offset=off,
                            nbytes=n,
                            ram_offset=r_off,
                            disk_offset=d_off,
                            disk_aligned_bytes=w_len if d_off is not None else 0,
                        )
                    )
                if pending_fut is not None:
                    pending_fut.result()

            if spill_fd is not None and not spill_direct:
                os.fdatasync(spill_fd)
                _fadvise_dontneed(spill_fd, 0, 0)
            self._ram_mm = ram_mm
            self._ram_tensor = ram_tensor
            self._spill_fd = spill_fd
            self._spill_direct = spill_direct
        except Exception:
            self._chunk_refs = []
            del ram_tensor
            if ram_mm is not None:
                try:
                    ram_mm.close()
                except Exception:
                    pass
            if spill_fd is not None:
                try:
                    os.close(spill_fd)
                except OSError:
                    pass
            raise
        finally:
            _free_bounce_buffer(b0, mm0, pin0)
            _free_bounce_buffer(b1, mm1, pin1)

    def _restore_slab_chunks(self) -> None:
        is_cuda = self.slabs[0].is_cuda
        b0, mm0, pin0 = _alloc_bounce_buffer(_CHUNK_BYTES, is_cuda)
        b1, mm1, pin1 = _alloc_bounce_buffer(_CHUNK_BYTES, is_cuda)
        bounces = (b0, b1)
        copy_stream = torch.cuda.Stream() if is_cuda else None
        if copy_stream is not None:
            copy_stream.wait_stream(torch.cuda.current_stream())
        try:
            refs = self._chunk_refs
            with (
                concurrent.futures.ThreadPoolExecutor(max_workers=1) as pipe_ex,
                concurrent.futures.ThreadPoolExecutor(max_workers=_IO_WORKERS) as copy_ex,
            ):

                def _load_chunk(slot_idx: int, ref: _SlabChunkRef) -> None:
                    buf = bounces[slot_idx]
                    if ref.ram_offset is not None:
                        assert self._ram_tensor is not None
                        _parallel_cpu_copy(
                            buf[: ref.nbytes],
                            self._ram_tensor[ref.ram_offset : ref.ram_offset + ref.nbytes],
                            copy_ex,
                        )
                    else:
                        assert self._spill_fd is not None and ref.disk_offset is not None
                        read_len = ref.disk_aligned_bytes
                        mv = memoryview(buf[:read_len].numpy()).cast("B")
                        if _IO_WORKERS > 1 and read_len >= (4 << 20):
                            step = _align_up((read_len + _IO_WORKERS - 1) // _IO_WORKERS, _ALIGN)
                            slices = [
                                (a, min(read_len, a + step))
                                for a in range(0, read_len, step)
                            ]
                            list(
                                copy_ex.map(
                                    lambda ab: _pread_all_into(
                                        self._spill_fd, mv[ab[0] : ab[1]], ref.disk_offset + ab[0]
                                    ),
                                    slices,
                                )
                            )
                        else:
                            _pread_all_into(self._spill_fd, mv, ref.disk_offset)
                        if not self._spill_direct:
                            _fadvise_dontneed(self._spill_fd, ref.disk_offset, read_len)

                next_fut: Optional[concurrent.futures.Future] = None
                if refs:
                    next_fut = pipe_ex.submit(_load_chunk, 0, refs[0])
                for idx, ref in enumerate(refs):
                    slot = idx & 1
                    assert next_fut is not None
                    next_fut.result()
                    # Kick off prefetch of idx+1 into the OTHER bounce slot while H2D runs on THIS slot!
                    if idx + 1 < len(refs):
                        next_fut = pipe_ex.submit(_load_chunk, (idx + 1) & 1, refs[idx + 1])
                    else:
                        next_fut = None
                    dst = self.slabs[ref.tensor_idx][
                        ref.byte_offset : ref.byte_offset + ref.nbytes
                    ]
                    if copy_stream is not None:
                        with torch.cuda.stream(copy_stream):
                            dst.copy_(bounces[slot][: ref.nbytes], non_blocking=True)
                        copy_stream.synchronize()
                    else:
                        dst.copy_(bounces[slot][: ref.nbytes])
                if copy_stream is not None:
                    torch.cuda.current_stream().wait_stream(copy_stream)
                    torch.cuda.synchronize()
        finally:
            _free_bounce_buffer(b0, mm0, pin0)
            _free_bounce_buffer(b1, mm1, pin1)
            self._chunk_refs = []
            self._ram_tensor = None
            if self._ram_mm is not None:
                try:
                    self._ram_mm.close()
                except Exception:
                    pass
                self._ram_mm = None
            if self._spill_fd is not None:
                try:
                    os.close(self._spill_fd)
                except OSError:
                    pass
                self._spill_fd = None

    def _backup_nvme_cache(self) -> None:
        cdir = params_cache_dir()
        assert cdir is not None
        os.makedirs(cdir, exist_ok=True)
        fp = self._model_fingerprint()
        bin_path = os.path.join(cdir, f"experts_{fp}.bin")
        meta_path = os.path.join(cdir, f"experts_{fp}.meta.json")
        layouts, total_cache_bytes = self._build_cache_layouts()
        self._cache_layouts = layouts
        self._cache_bin_path = bin_path
        self._cache_meta_path = meta_path

        # Load existing verified metadata if present
        cached_per_layer: Dict[str, set] = {}
        if os.path.isfile(bin_path) and os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if (
                    meta.get("version") == _CACHE_VERSION
                    and meta.get("fingerprint") == fp
                    and meta.get("total_bytes") == total_cache_bytes
                    and os.path.getsize(bin_path) == total_cache_bytes
                ):
                    for k, v in meta.get("cached_experts", {}).items():
                        cached_per_layer[k] = set(int(x) for x in v)
            except Exception as e:
                logger.warning("Ignoring stale sleep expert cache %s: %s", meta_path, e)
                cached_per_layer = {}

        # Snapshot current GPU slot -> expert mapping before GPU memory is unmapped
        self._saved_slot_experts = {}
        missing_work = 0
        for lay in layouts:
            layer = self.layers[lay.layer_idx]
            slot_experts = self._current_slot_experts(layer)
            self._saved_slot_experts[lay.layer_idx] = slot_experts
            have = cached_per_layer.setdefault(str(lay.layer_idx), set())
            if len(have) < lay.num_experts:
                missing_work += lay.num_experts - len(have)

        if missing_work == 0:
            logger.info("Paged experts nvme_cache hit (0 B written): %s", bin_path)
            return

        # Write all missing experts (both GPU-resident and host-resident) once!
        is_cuda = self.slabs[0].is_cuda
        max_stride = max(lay.expert_stride for lay in layouts)
        bounce, bounce_mm, bounce_pinned = _alloc_bounce_buffer(
            max(max_stride, _CHUNK_BYTES), is_cuda
        )
        fd = os.open(bin_path, os.O_CREAT | os.O_RDWR, 0o600)
        unflushed = 0
        written_experts = 0
        try:
            if os.fstat(fd).st_size != total_cache_bytes:
                os.ftruncate(fd, total_cache_bytes)
            for lay in layouts:
                layer = self.layers[lay.layer_idx]
                meth = layer.quant_method
                store = meth.store
                have = cached_per_layer[str(lay.layer_idx)]
                if len(have) >= lay.num_experts:
                    continue
                slot_experts = self._saved_slot_experts[lay.layer_idx]
                expert_to_slot = {
                    int(e): s for s, e in enumerate(slot_experts) if e >= 0
                }
                is_excl = bool(getattr(store, "is_exclusive", False))
                expert_row = getattr(store, "expert_row", None)

                for eid in range(lay.num_experts):
                    if eid in have:
                        continue
                    slot = expert_to_slot.get(eid)
                    row = (
                        expert_row[eid]
                        if (is_excl and expert_row is not None)
                        else (eid if not is_excl else -1)
                    )
                    if slot is not None:
                        for name in lay.tensor_names:
                            rb = lay.row_bytes[name]
                            ro = lay.row_offsets[name]
                            src = (
                                getattr(layer, name)
                                .data[slot]
                                .reshape(-1)
                                .view(torch.uint8)
                            )
                            bounce[ro : ro + rb].copy_(src, non_blocking=False)
                    elif row >= 0:
                        for name in lay.tensor_names:
                            rb = lay.row_bytes[name]
                            ro = lay.row_offsets[name]
                            src = store.host[name][row].reshape(-1).view(torch.uint8)
                            bounce[ro : ro + rb].copy_(src)
                    else:
                        raise RuntimeError(
                            f"Paged experts nvme_cache: expert {eid} in layer "
                            f"{lay.layer_name} found on neither GPU nor host store"
                        )
                    off = lay.file_offset + eid * lay.expert_stride
                    mv = memoryview(bounce[: lay.expert_stride].numpy()).cast("B")
                    _pwrite_all(fd, mv, off)
                    have.add(eid)
                    written_experts += 1
                    unflushed += lay.expert_stride
                    if unflushed >= _FLUSH_EVERY_BYTES:
                        os.fdatasync(fd)
                        _fadvise_dontneed(fd, 0, off + lay.expert_stride)
                        unflushed = 0
            os.fsync(fd)
            _fadvise_dontneed(fd, 0, 0)
        finally:
            os.close(fd)
            _free_bounce_buffer(bounce, bounce_mm, bounce_pinned)

        meta_obj = {
            "version": _CACHE_VERSION,
            "fingerprint": fp,
            "total_bytes": total_cache_bytes,
            "cached_experts": {k: sorted(v) for k, v in cached_per_layer.items()},
        }
        tmp_meta = f"{meta_path}.tmp.{os.getpid()}"
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(meta_obj, f)
        os.replace(tmp_meta, meta_path)
        logger.info(
            "Paged experts nvme_cache populated %d experts into %s (%.2f GiB)",
            written_experts,
            bin_path,
            total_cache_bytes / (1 << 30),
        )

    def _restore_nvme_cache(self) -> None:
        assert self._cache_bin_path is not None
        is_cuda = self.slabs[0].is_cuda
        max_stride = max(lay.expert_stride for lay in self._cache_layouts)
        bounce, bounce_mm, bounce_pinned = _alloc_bounce_buffer(
            max(max_stride, _CHUNK_BYTES), is_cuda
        )
        fd = os.open(self._cache_bin_path, os.O_RDONLY)
        try:
            for lay in self._cache_layouts:
                layer = self.layers[lay.layer_idx]
                slot_experts = self._saved_slot_experts.get(
                    lay.layer_idx, self._current_slot_experts(layer)
                )
                batch_k = max(1, _CHUNK_BYTES // lay.expert_stride)
                for s0 in range(0, len(slot_experts), batch_k):
                    s1 = min(len(slot_experts), s0 + batch_k)
                    count = s1 - s0

                    def _read_one(local_i: int) -> None:
                        slot = s0 + local_i
                        eid = int(slot_experts[slot])
                        off = lay.file_offset + eid * lay.expert_stride
                        base = local_i * lay.expert_stride
                        mv = memoryview(
                            bounce[base : base + lay.expert_stride].numpy()
                        ).cast("B")
                        _pread_all_into(fd, mv, off)
                        _fadvise_dontneed(fd, off, lay.expert_stride)

                    if _IO_WORKERS > 1 and count > 1:
                        with concurrent.futures.ThreadPoolExecutor(
                            max_workers=_IO_WORKERS
                        ) as ex:
                            list(ex.map(_read_one, range(count)))
                    else:
                        for li in range(count):
                            _read_one(li)

                    for li in range(count):
                        slot = s0 + li
                        base = li * lay.expert_stride
                        for name in lay.tensor_names:
                            rb = lay.row_bytes[name]
                            ro = lay.row_offsets[name]
                            dst = (
                                getattr(layer, name)
                                .data[slot]
                                .reshape(-1)
                                .view(torch.uint8)
                            )
                            dst.copy_(
                                bounce[base + ro : base + ro + rb],
                                non_blocking=is_cuda,
                            )
                    if is_cuda and torch.cuda.is_initialized():
                        torch.cuda.synchronize()
            _fadvise_dontneed(fd, 0, 0)
        finally:
            os.close(fd)
            _free_bounce_buffer(bounce, bounce_mm, bounce_pinned)

    def offload_host_stores(self) -> int:
        """Optional: evict ExclusiveHostExpertStore / HostExpertStore RAM while asleep.

        Requires nvme_cache mode so every expert is already committed on NVMe.
        Returns bytes freed.
        """
        if (
            self._active_mode != "nvme_cache"
            or self._cache_bin_path is None
            or self._host_stores_evicted
        ):
            return 0
        freed = 0
        for lay in self._cache_layouts:
            store = getattr(self.layers[lay.layer_idx].quant_method, "store", None)
            if store is not None and hasattr(store, "evict_host_memory"):
                freed += store.evict_host_memory()
        if freed > 0:
            self._host_stores_evicted = True
            logger.info(
                "Paged experts sleep: evicted %.2f GiB pinned host expert stores "
                "(backed by %s)",
                freed / (1 << 30),
                self._cache_bin_path,
            )
        return freed

    def restore_host_stores(self) -> None:
        if not self._host_stores_evicted or self._cache_bin_path is None:
            return
        t0 = time.monotonic()
        fd = os.open(self._cache_bin_path, os.O_RDONLY)
        restored_bytes = 0
        try:
            for lay in self._cache_layouts:
                store = getattr(self.layers[lay.layer_idx].quant_method, "store", None)
                if store is None or not hasattr(store, "repin_host_memory"):
                    continue
                is_excl = bool(getattr(store, "is_exclusive", False))
                expert_row = getattr(store, "expert_row", None)
                pairs: List[Tuple[int, int]] = []
                if is_excl and expert_row is not None:
                    for eid, row in enumerate(expert_row):
                        if row >= 0:
                            pairs.append((eid, row))
                else:
                    pairs = [(eid, eid) for eid in range(lay.num_experts)]

                def _load_host_expert(pair: Tuple[int, int]) -> int:
                    eid, row = pair
                    off = lay.file_offset + eid * lay.expert_stride
                    total_rb = 0
                    for name in lay.tensor_names:
                        rb = lay.row_bytes[name]
                        ro = lay.row_offsets[name]
                        dst = store.host[name][row].reshape(-1).view(torch.uint8)
                        mv = memoryview(dst.numpy()).cast("B")
                        _pread_all_into(fd, mv, off + ro)
                        total_rb += rb
                    _fadvise_dontneed(fd, off, lay.expert_stride)
                    return total_rb

                if _IO_WORKERS > 1 and len(pairs) > 1:
                    with concurrent.futures.ThreadPoolExecutor(
                        max_workers=_IO_WORKERS
                    ) as ex:
                        restored_bytes += sum(ex.map(_load_host_expert, pairs))
                else:
                    for pair in pairs:
                        restored_bytes += _load_host_expert(pair)
                store.repin_host_memory()
            _fadvise_dontneed(fd, 0, 0)
        finally:
            os.close(fd)
        self._host_stores_evicted = False
        logger.info(
            "Paged experts wake: restored %.2f GiB pinned host expert stores in %.2fs",
            restored_bytes / (1 << 30),
            time.monotonic() - t0,
        )


def get_paged_experts_sleep_manager(model: Any) -> Optional[PagedExpertsSleepManager]:
    return getattr(model, "_paged_experts_sleep_manager", None)


def register_paged_experts_sleep_manager(
    model: Any, layers: Sequence[Any], slabs: Sequence[torch.Tensor]
) -> PagedExpertsSleepManager:
    mgr = PagedExpertsSleepManager(layers, slabs)
    model._paged_experts_sleep_manager = mgr
    return mgr


def offload_engram_host_tables(model: Any) -> int:
    """Optional: evict Engram CPU host tables to fast-NVMe cache BEFORE pausing GPU
    regions so their host RAM is freed ahead of GPU->CPU weight/KV backup."""
    if not offload_host_params_enabled():
        return 0
    cdir = params_cache_dir()
    if not cdir:
        logger.warning(
            "SGLANG_SLEEP_OFFLOAD_HOST_PARAMS=1 ignored because "
            "SGLANG_SLEEP_PARAMS_CACHE_DIR is unset."
        )
        return 0

    freed = 0
    try:
        from sglang.srt.layers.engram import EngramEmbedding
    except Exception:
        EngramEmbedding = None

    if EngramEmbedding is not None and model is not None:
        for mod_name, mod in model.named_modules():
            if isinstance(mod, EngramEmbedding) and mod.host_table is not None:
                ht = mod.host_table
                if hasattr(ht, "offload_to_nvme_cache"):
                    freed += ht.offload_to_nvme_cache(cdir, mod_name)
    return freed


def restore_engram_host_tables(model: Any) -> None:
    """Restore any Engram CPU host tables evicted by ``offload_engram_host_tables``."""
    try:
        from sglang.srt.layers.engram import EngramEmbedding
    except Exception:
        EngramEmbedding = None

    if EngramEmbedding is not None and model is not None:
        for _, mod in model.named_modules():
            if isinstance(mod, EngramEmbedding) and mod.host_table is not None:
                ht = mod.host_table
                if hasattr(ht, "restore_from_nvme_cache"):
                    ht.restore_from_nvme_cache()


def offload_model_host_params(model: Any) -> int:
    """Evict all configured host-resident read-only params (paged stores & Engram)."""
    freed = 0
    if offload_host_params_enabled() and params_cache_dir():
        mgr = get_paged_experts_sleep_manager(model)
        if mgr is not None:
            freed += mgr.offload_host_stores()
    freed += offload_engram_host_tables(model)
    return freed


def restore_model_host_params(model: Any) -> None:
    """Restore all host-resident params evicted by ``offload_model_host_params``."""
    mgr = get_paged_experts_sleep_manager(model)
    if mgr is not None:
        mgr.restore_host_stores()
    restore_engram_host_tables(model)
