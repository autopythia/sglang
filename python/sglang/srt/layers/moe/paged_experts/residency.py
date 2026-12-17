"""Which expert sits in which GPU slot, and how a step's experts are split into waves.

Pure bookkeeping: no expert moves here. The executor pages ``Wave.loads`` into place before it
runs the wave. With CUDA graphs, decode steps decide on the device (``DeviceResidency``), and
host-planned steps load that state into the policy and store it back.
"""

from __future__ import annotations

from collections import OrderedDict
import atexit
import logging
import os
import time
from typing import AbstractSet, List, Optional, Sequence, Tuple

import msgspec
import torch

logger = logging.getLogger(__name__)

_STATS_RESIDENCIES: List["DeviceResidency"] = []
_STATS_LOG = {"next": 0.0}
_STATS_ATEXIT_REGISTERED = False


def stats_enabled() -> bool:
    return os.environ.get("SGLANG_PAGED_EXPERTS_STATS", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def log_device_stats(*, force: bool = False, interval_s: float = 10.0) -> None:
    """Log cumulative GPU-side paged-expert miss counts across this rank's layers."""
    if not _STATS_RESIDENCIES:
        return
    now = time.monotonic()
    if not force and now < _STATS_LOG["next"]:
        return
    _STATS_LOG["next"] = now + interval_s
    try:
        misses = sum(int(r.stat_misses.item()) for r in _STATS_RESIDENCIES)
        steps = int(_STATS_RESIDENCIES[0].stat_steps.item())
        routed = sum(int(r.stat_routed.item()) for r in _STATS_RESIDENCIES)
    except Exception:
        return
    if steps == 0:
        return
    n_layers = len(_STATS_RESIDENCIES)
    avg_per_layer = misses / (steps * n_layers)
    hit_rate = (1.0 - misses / max(routed, 1)) * 100.0
    from sglang.srt.layers.moe.paged_experts import precopy

    pc = precopy.counts()
    pc_str = f" precopy={pc}" if pc else ""
    logger.info(
        "Paged experts stats (gpu=%s, layers=%d): decode_steps=%d total_misses=%d "
        "avg_misses/layer/step=%.3f routed=%d hit_rate=%.2f%%%s",
        _STATS_RESIDENCIES[0].step.device,
        n_layers,
        steps,
        misses,
        avg_per_layer,
        routed,
        hit_rate,
        pc_str,
    )


class Wave(msgspec.Struct, frozen=True):
    experts: List[int]  # logical expert ids served by this wave
    slots: List[int]  # the GPU slot of each expert, same order
    loads: List[Tuple[int, int]]  # (expert, slot) pairs to page in before the wave runs
    # Parallel to ``loads``: the logical expert id evicted from each slot (used by exclusive store).
    evicted: List[int] = msgspec.field(default_factory=list)


class LRUPolicy:
    """Chooses the slot of each expert of a wave, evicting the least recently used experts
    outside it. Slots start holding experts 0..K-1."""

    def __init__(self, num_slots: int):
        self.num_slots = num_slots
        # Logical expert -> slot for the resident experts, least recently used first.
        self.resident = OrderedDict((e, e) for e in range(num_slots))

    def place(self, experts: List[int]) -> Wave:
        """Make ``experts`` (at most ``num_slots``) resident and return where they are."""
        for e in experts:
            if e in self.resident:
                self.resident.move_to_end(e)
        loads = []
        evicted = []
        for e in experts:
            if e not in self.resident:
                # Every expert of this wave sits at the LRU tail, so the head is never one of them.
                old_e, slot = self.resident.popitem(last=False)
                self.resident[e] = slot
                loads.append((e, slot))
                evicted.append(old_e)
        return Wave(
            experts=experts,
            slots=[self.resident[e] for e in experts],
            loads=loads,
            evicted=evicted,
        )


def plan_waves(
    policy: LRUPolicy, distinct: List[int], in_host_rows: AbstractSet[int] = frozenset()
) -> List[Wave]:
    """Split a step's distinct experts into waves of at most ``num_slots`` and place each:
    the resident experts first, then those in host rows (``in_host_rows``, with a store that
    also reads experts from disk), then the rest, so a disk read never evicts a host row a
    later wave of the step still needs.

    A step with no routed expert (all padding) still gets one empty wave, so the layer runs.
    """
    k = policy.num_slots
    ordered = (
        [e for e in distinct if e in policy.resident]
        + [e for e in distinct if e not in policy.resident and e in in_host_rows]
        + [e for e in distinct if e not in policy.resident and e not in in_host_rows]
    )
    groups = [ordered[i : i + k] for i in range(0, len(ordered), k)] or [[]]
    return [policy.place(group) for group in groups]


class DeviceResidency:
    """The LRU residency state on the GPU, which the decide kernel updates in place, plus the
    buffers of its page-in plan. Slots start holding experts 0..K-1, like ``LRUPolicy``."""

    def __init__(
        self, num_experts: int, num_slots: int, device, *, exclusive: bool = False
    ):
        self.num_experts = num_experts
        self.num_slots = num_slots
        self.exclusive = exclusive
        i32 = dict(dtype=torch.int32, device=device)
        self.step = torch.zeros(1, **i32)
        self.slot_expert = torch.arange(num_slots, **i32)
        self.expert_slot = torch.full((num_experts,), -1, **i32)
        self.expert_slot[:num_slots] = self.slot_expert
        self.expert_row: Optional[torch.Tensor] = None
        if exclusive:
            num_rows = num_experts - num_slots
            self.expert_row = torch.full((num_experts,), -1, **i32)
            if num_rows > 0:
                self.expert_row[num_slots:] = torch.arange(num_rows, **i32)
        self.slot_lastuse = torch.zeros(num_slots, **i32)
        self.src = torch.zeros(num_slots, **i32)
        self.dst = torch.zeros(num_slots, **i32)
        self.count = torch.zeros(1, **i32)
        self._step = 0  # the step the last ``load_into`` read
        # An event after a pre-copy into this layer (``precopy``), which its next step waits for.
        self.precopy_join = None
        self.stat_misses = None
        self.stat_steps = None
        self.stat_routed = None
        if stats_enabled():
            i64 = dict(dtype=torch.int64, device=device)
            self.stat_misses = torch.zeros(1, **i64)
            self.stat_steps = torch.zeros(1, **i64)
            self.stat_routed = torch.zeros(1, **i64)
            _STATS_RESIDENCIES.append(self)
            global _STATS_ATEXIT_REGISTERED
            if not _STATS_ATEXIT_REGISTERED:
                _STATS_ATEXIT_REGISTERED = True
                atexit.register(log_device_stats, force=True)

    def load_into(
        self,
        policy: LRUPolicy,
        counts: torch.Tensor,
        *,
        expert_row_out: Optional[List[int]] = None,
    ) -> List[int]:
        """Make ``policy`` hold this state: the same residents, least recently used first. The
        state is read with ``counts`` (a step's routed entries per expert) in one copy, and
        ``counts`` is returned."""
        k = self.slot_expert.numel()
        parts = [self.slot_expert, self.slot_lastuse, self.step]
        if self.expert_row is not None:
            parts.append(self.expert_row)
        parts.append(counts)
        host = torch.cat(parts).tolist()
        experts, lastuse, self._step = host[:k], host[k : 2 * k], host[2 * k]
        offset = 2 * k + 1
        if self.expert_row is not None:
            e = self.expert_row.numel()
            if expert_row_out is not None:
                expert_row_out[:] = host[offset : offset + e]
            offset += e
        order = sorted(range(k), key=lambda s: (lastuse[s], s))
        policy.resident = OrderedDict((experts[s], s) for s in order)
        return host[offset:]

    def store_from(
        self,
        policy: LRUPolicy,
        *,
        expert_row: Optional[Sequence[int]] = None,
    ) -> None:
        """Make this state hold ``policy``'s, its recency order as the last steps, in one
        upload that does not wait for the GPU."""
        k, e, base = self.slot_expert.numel(), self.expert_slot.numel(), self._step
        slot_expert, lastuse, expert_slot = [0] * k, [0] * k, [-1] * e
        for rank, (expert, slot) in enumerate(policy.resident.items(), start=1):
            slot_expert[slot] = expert
            lastuse[slot] = base + rank
            expert_slot[expert] = slot
        flat = slot_expert + lastuse + [base + k] + expert_slot
        splits = [k, k, 1, e]
        states = [self.slot_expert, self.slot_lastuse, self.step, self.expert_slot]
        if self.expert_row is not None:
            if expert_row is None or len(expert_row) != e:
                raise RuntimeError(
                    "Paged experts (exclusive): store_from requires expert_row of length E"
                )
            flat.extend(expert_row)
            splits.append(e)
            states.append(self.expert_row)
        host = torch.tensor(flat, dtype=torch.int32)
        if self.step.is_cuda:
            host = host.pin_memory()
        host = host.to(self.step.device, non_blocking=True)
        for state, new in zip(states, host.split(splits)):
            state.copy_(new)
