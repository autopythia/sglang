"""Idle-aware per-core CPU frequency keeper for pipeline-parallel schedulers.

Under Linux's ``schedutil`` governor on per-core DVFS CPUs (e.g. Intel Xeon 6),
low-concurrency PP schedulers (C=1..2) execute for ~1-2 ms and sleep for ~15 ms
while downstream stages run, causing ``schedutil`` to drop their core to minimum
frequency (~800 MHz, ~5x slower Python/IPC/CUDA launch).

When enabled via ``SGLANG_PP_CPU_TURBO=1``, ``PPCpuTurbo``:
  1. Pins ONLY the PP scheduler's main thread (leaving Gloo/Engram/torch threads
     free across the rest of the NUMA node) to one dedicated physical core.
  2. Spawns a tiny CUDA-safe helper subprocess (zero GIL contention) pinned to
     that same physical core with ``SCHED_IDLE`` priority. Linux immediately
     preempts ``SCHED_IDLE`` whenever the PP scheduler is runnable (zero SMT
     contention), while keeping the core in C0 / max turbo between PP hops.
  3. Auto-sleeps on ``select`` 300 ms after the last active batch (0% idle CPU)
     and exits automatically on EOF if the parent terminates.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)

_HELPER_CODE = r"""
import os, select, sys, time

cpu = int(sys.argv[1])
hold_s = float(sys.argv[2])
os.sched_setaffinity(0, {cpu})
try:
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
except OSError:
    os.nice(19)

fd = 0
os.set_blocking(fd, False)
boost_until = 0.0
while True:
    now = time.monotonic()
    if now < boost_until:
        # Spin briefly in SCHED_IDLE, then drain any new pings without blocking.
        for _ in range(40000):
            pass
        r, _, _ = select.select([fd], [], [], 0.0)
        if r:
            try:
                data = os.read(fd, 4096)
            except BlockingIOError:
                data = b""
            if not data:
                break
            boost_until = time.monotonic() + hold_s
    else:
        r, _, _ = select.select([fd], [], [], None)
        if not r:
            continue
        try:
            data = os.read(fd, 4096)
        except BlockingIOError:
            continue
        if not data:
            break
        boost_until = time.monotonic() + hold_s
"""


def _pick_physical_core(pp_rank: int) -> Optional[int]:
    """Pick one unique physical core's first logical CPU from the current affinity."""
    try:
        avail = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None
    if not avail:
        return None
    seen_cores = set()
    primary_cpus = []
    for cpu in avail:
        try:
            pkg = int(
                open(
                    f"/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id"
                ).read()
            )
            core = int(
                open(f"/sys/devices/system/cpu/cpu{cpu}/topology/core_id").read()
            )
            key = (pkg, core)
        except OSError:
            key = (0, cpu)
        if key not in seen_cores:
            seen_cores.add(key)
            primary_cpus.append(cpu)
    if not primary_cpus:
        return avail[pp_rank % len(avail)]
    return primary_cpus[pp_rank % len(primary_cpus)]


class PPCpuTurbo:
    """Manages per-rank physical-core pinning and idle-aware SCHED_IDLE turbo."""

    def __init__(
        self,
        pp_rank: int,
        *,
        hold_s: float = 0.30,
        ping_interval_s: float = 0.10,
    ) -> None:
        self._proc: Optional[subprocess.Popen] = None
        self._fd: Optional[int] = None
        self._last_ping = 0.0
        self._ping_interval_s = ping_interval_s
        self.cpu: Optional[int] = None

        if not sys.platform.startswith("linux"):
            return
        cpu = _pick_physical_core(pp_rank)
        if cpu is None:
            return
        try:
            tid = threading.get_native_id()
            os.sched_setaffinity(tid, {cpu})
        except OSError as exc:
            logger.warning("PPCpuTurbo: failed to pin PP rank %d to cpu %d: %s", pp_rank, cpu, exc)
            return
        try:
            proc = subprocess.Popen(
                [sys.executable, "-c", _HELPER_CODE, str(cpu), str(hold_s)],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
            )
            assert proc.stdin is not None
            fd = proc.stdin.fileno()
            os.set_blocking(fd, False)
            self._proc = proc
            self._fd = fd
            self.cpu = cpu
            logger.info(
                "PPCpuTurbo: pinned PP rank %d scheduler thread (tid=%d) to cpu %d "
                "with idle-aware SCHED_IDLE helper (pid=%d)",
                pp_rank,
                tid,
                cpu,
                proc.pid,
            )
        except Exception as exc:
            logger.warning("PPCpuTurbo: failed to start helper on cpu %d: %s", cpu, exc)

    @classmethod
    def maybe_create(cls, pp_rank: int) -> Optional["PPCpuTurbo"]:
        if os.environ.get("SGLANG_PP_CPU_TURBO", "0").strip().lower() not in (
            "1",
            "true",
            "yes",
        ):
            return None
        turbo = cls(pp_rank)
        return turbo if turbo._fd is not None else None

    def touch(self) -> None:
        """Signal active serving (non-blocking, throttled to once per ~100 ms)."""
        fd = self._fd
        if fd is None:
            return
        now = time.monotonic()
        if now - self._last_ping < self._ping_interval_s:
            return
        self._last_ping = now
        try:
            os.write(fd, b"1")
        except BlockingIOError:
            pass
        except OSError:
            self._fd = None

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except OSError:
                pass
            try:
                self._proc.terminate()
            except OSError:
                pass
            self._proc = None
            self._fd = None
