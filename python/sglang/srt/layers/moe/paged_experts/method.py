"""The fused-MoE method that wires paged experts into a ``FusedMoE`` layer."""

from __future__ import annotations

import functools
import logging
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import is_dataclass, replace
from types import SimpleNamespace
from typing import Optional

import torch

from sglang.srt.configs.load_config import LoadFormat
from sglang.srt.layers.moe.paged_experts import expert_cache, precopy
from sglang.srt.layers.moe.paged_experts.disk_tier import (
    TieredExpertStore,
    fill_file,
    host_rows,
    tier_cache,
)
from sglang.srt.layers.moe.paged_experts.executor import DeviceExecutor, EagerExecutor
from sglang.srt.layers.moe.paged_experts.expert_cache import ExpertCache, fill_store
from sglang.srt.layers.moe.paged_experts.formats import (
    FORMATS,
    ExpertFormat,
    PostLoad,
    build_exclusive_store,
    expert_params,
    format_for,
)
from sglang.srt.layers.moe.paged_experts.residency import DeviceResidency, LRUPolicy
from sglang.srt.layers.moe.paged_experts.runners import (
    check_runs_its_runner,
    contract_for,
    runner_config,
    runner_of,
)
from sglang.srt.layers.moe.paged_experts.store import (
    ExclusiveHostExpertStore,
    ExpertLoads,
    accelerator_type,
    exclusive_enabled,
)
from sglang.srt.layers.moe.topk import TopKOutputChecker
from sglang.srt.layers.parameter import BasevLLMParameter
from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
    cuda_graph_fully_disabled,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.runtime_context import (
    get_exec,
    get_lora,
    get_model,
    get_parallel,
    get_spec,
    process_model_config,
)

logger = logging.getLogger(__name__)


def _memory_saver_adapter():
    from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

    try:
        enable = bool(get_exec().features.enable_memory_saver)
    except Exception:
        enable = False
    return TorchMemorySaverAdapter.create(enable=enable)


def _weights_cpu_backup_enabled() -> bool:
    try:
        return bool(get_exec().features.enable_weights_cpu_backup)
    except Exception:
        return False


_SUPPRESS_PAGED_EXPERTS: ContextVar[bool] = ContextVar(
    "_suppress_paged_experts", default=False
)


def paged_experts_suppressed() -> bool:
    return _SUPPRESS_PAGED_EXPERTS.get()


@contextmanager
def suppress_paged_experts():
    token = _SUPPRESS_PAGED_EXPERTS.set(True)
    try:
        yield
    finally:
        _SUPPRESS_PAGED_EXPERTS.reset(token)


class PagedExpertsMoEMethod(FusedMoEMethodBase, torch.nn.Module):
    """Wraps a fused-MoE method so it runs over a K-slot GPU table paged from host memory.

    An ``nn.Module`` like the methods it wraps, so it can replace one as a layer's child."""

    def __init__(
        self,
        base_method,
        expert_format: ExpertFormat,
        num_experts: int,
        num_resident: int,
        graphs: bool = False,
        auto_size: bool = False,
        keep_host_store: bool = False,
        ep_size: int = 1,
        ep_start: int = 0,
    ):
        torch.nn.Module.__init__(self)
        self.base_method = base_method
        self.format = expert_format
        self.num_experts = num_experts
        self.num_resident = num_resident
        self.ep_size = int(ep_size)
        self.ep_start = int(ep_start)
        self.ep_end = self.ep_start + self.num_experts
        self.host_rows = (
            num_experts  # experts in pinned host rows: fewer on the disk tier
        )
        # --paged-experts-num-resident auto: built with K = top_k; the model runner sizes K once
        # the KV cache is allocated (sizing.ExpertSlotSizing).
        self.auto_size = auto_size
        self._slot_pool = None  # holds the K = top_k tables until sizing frees them
        self.checkpoint_params = ()  # found once the base method has created them
        self.contract = None  # follows from the runner the base method builds
        self.loads = None  # the checkpoint's loads, until the post-load step
        self.store = None  # built by the post-load step
        self.executor = None  # built once the store holds the paged layout
        # Some steps may run inside a CUDA graph: decide one-wave steps on the device, so
        # the graph can capture them.
        self.graphs = graphs
        self.device_executor = None
        self.routed_scaling_factor = 1.0
        self._fully_resident = False
        self._keep_host_store = keep_host_store
        self._exclusive_requested = exclusive_enabled() and not keep_host_store

    @property
    def fuse_routed_scaling_factor_in_topk(self) -> bool:
        """Combining runners (e.g. FlashInfer CUTLASS MXFP4) do not rescale in
        ``CombiningContract.finish()``, so propagate the base method's request to fuse
        ``routed_scaling_factor`` in ``TopK``. Non-combining runners (Triton, Marlin)
        keep ``False`` so ``contract.finish()`` applies ``routed_scaling_factor`` once."""
        return bool(
            self.contract is not None
            and self.contract.combines
            and getattr(self.base_method, "fuse_routed_scaling_factor_in_topk", False)
        )

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra,
    ):
        # The GPU table has K rows. The loader below sends all E experts to the host store,
        # so the native expert-id remap never sees ids >= K.
        self._set_num_slots(layer, self.num_resident)
        # What a step's working memory follows from (``RunnerContract.prefill_bytes``).
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size_per_partition
        self.params_dtype = params_dtype
        self.native_loader = extra.get("weight_loader")
        adapter = _memory_saver_adapter()
        if adapter.enabled:
            from sglang.srt.constants import GPU_MEMORY_TYPE_PAGED_EXPERTS

            # Under auto_size, these K = top_k slot tables are temporary and freed during
            # sizing.py; keep them outside torch_memory_saver. Under fixed K, place the
            # permanent slot tables under GPU_MEMORY_TYPE_PAGED_EXPERTS (backed up by
            # PagedExpertsSleepManager instead of unbounded RAM).
            with adapter.disable():
                inner_ctx = (
                    nullcontext()
                    if self.auto_size
                    else adapter.region(
                        GPU_MEMORY_TYPE_PAGED_EXPERTS, enable_cpu_backup=False
                    )
                )
                with inner_ctx:
                    self.base_method.create_weights(
                        layer=layer,
                        num_experts=self.num_resident,
                        hidden_size=hidden_size,
                        intermediate_size_per_partition=intermediate_size_per_partition,
                        params_dtype=params_dtype,
                        **extra,
                    )
        else:
            self.base_method.create_weights(
                layer=layer,
                num_experts=self.num_resident,
                hidden_size=hidden_size,
                intermediate_size_per_partition=intermediate_size_per_partition,
                params_dtype=params_dtype,
                **extra,
            )
        # The loader follows the base method's weight layout, as it would without paging.
        layer.weight_load_method = self.base_method
        layer._derived_weight_cache_error = (
            "Online weight updates are not supported with --enable-paged-experts: "
            "experts already on the GPU would keep the old weights."
        )
        for name in self.format.freed:
            setattr(layer, name, None)
        self.checkpoint_params = expert_params(layer, self.num_resident)
        for name in self.checkpoint_params:
            param = getattr(layer, name)
            loader = self._make_host_loader(layer=layer, name=name)
            if isinstance(param, BasevLLMParameter):
                param._weight_loader = loader  # behind a read-only property
            else:
                param.weight_loader = loader

    def _make_host_loader(self, layer, name):
        def load_row(param, loaded_weight, weight_name, shard_id, dest) -> None:
            # Reuse the native per-expert loader (sharding, w1/w3 placement, scale layout)
            # on a one-row tensor, so host rows have exactly the native GPU layout. The row
            # carries the parameter's loader tags (e.g. ``quant_method``).
            row = torch.nn.Parameter(dest, requires_grad=False)
            row.__dict__.update(param.__dict__)
            layer._weight_loader_impl(
                param=row,
                loaded_weight=loaded_weight,
                weight_name=weight_name,
                shard_id=shard_id,
                expert_id=0,
            )

        def weight_loader(param, loaded_weight, weight_name, shard_id, *rest, **kwargs):
            loads = self.loads
            expert_id = kwargs.get("expert_id", rest[0] if rest else None)
            if expert_id is None:
                # A stacked checkpoint tensor (e.g. gpt-oss) holds every expert at once: the
                # call goes as made to the layer's native loader, on a table of every expert.
                stacked = torch.nn.Parameter(self._table(name), requires_grad=False)
                stacked.__dict__.update(param.__dict__)
                self.native_loader(
                    stacked, loaded_weight, weight_name, shard_id, *rest, **kwargs
                )
                return
            eid = int(expert_id)
            if self.ep_size > 1:
                if eid < self.ep_start or eid >= self.ep_end:
                    return
                eid -= self.ep_start
            write = functools.partial(
                load_row, param, loaded_weight, weight_name, shard_id
            )
            if _can_defer(loaded_weight) and loads.defer(
                eid, name, write, loaded_weight
            ):
                return
            write(self._table(name)[eid : eid + 1])

        return weight_loader

    def _table(self, name):
        if self.tiered:
            _cannot_tier(
                "a load cannot wait as a view of the mapped checkpoint (a stacked tensor, a "
                "tensor torch allocated or a streamed buffer)"
            )
        return self.loads.table[name]

    def create_moe_runner(self, layer, moe_runner_config):
        self.moe_runner_config = moe_runner_config  # rebuilt with the final K
        # The base method picks the runner backend while building it, and the contract
        # follows from the backend: built with the shared config, and once more only if the
        # contract needs its own (e.g. a combining runner that rejects ``no_combine``).
        self.contract = None
        self._create_runner(layer)
        self.contract = contract_for(self.runner)
        self.contract.check_layer(layer, self.format)
        check_runs_its_runner(self.base_method)
        self.contract.validate(get_exec())
        if (
            self.contract.runner_config(moe_runner_config, self.num_resident)
            is not None
        ):
            self._create_runner(layer)
        self.routed_scaling_factor = moe_runner_config.routed_scaling_factor or 1.0
        # Loads wait as views of the mapped checkpoint: the post-load step replays them K
        # experts at a time.
        self.loads = ExpertLoads(
            layer,
            self.checkpoint_params,
            self.num_experts,
            self.num_resident,
            wait=_loads_mapped_files(),
        )
        self.host_rows = _host_rows(
            self.loads.rows_like,
            self.num_experts,
            self.num_resident,
            getattr(layer, "layer_id", None),
        )
        if self.tiered and accelerator_type() != "cuda":
            raise RuntimeError(
                "Paged experts: the disk tier registers its host rows with CUDA, not "
                f"available on {accelerator_type()}; raise --paged-experts-host-memory-gb "
                "so that every expert fits in host memory"
            )
        if self.tiered and not self.loads.waiting:
            _cannot_tier("the checkpoint is not loaded as mapped safetensors files")

    @property
    def tiered(self) -> bool:
        """Whether the layer is on the disk tier."""
        return self.host_rows < self.num_experts

    @property
    def max_resident(self) -> int:
        """At most this many slots: every expert untiered, ``disk_tier.max_slots`` on the
        disk tier."""
        if self.tiered:
            from sglang.srt.layers.moe.paged_experts import disk_tier

            return disk_tier.max_slots(self.host_rows)
        return self.host_rows

    def _expert_cache(self, layer) -> Optional[ExpertCache]:
        """The layer's expert cache entry, once its checkpoint files are loaded: for a layer
        of more than K experts, with --paged-experts-enable-disk."""
        if self.num_experts <= self.num_resident:
            return None
        rows = self.loads.rows_like
        if not get_exec().moe.paged_experts_enable_disk:
            expert_cache.hint_disk(layer, rows, self.num_experts, self.contract.repacks)
            return None
        return ExpertCache.for_layer(
            layer,
            self.format,
            self.runner,
            self.base_method,
            rows,
            self.num_experts,
            self.contract.repacks,
        )

    def process_weights_after_loading(self, layer):
        step = PostLoad(
            layer,
            self.base_method,
            self.loads,
            self.contract.repacks,
            self.format.unpaged,
        )
        cache = self._expert_cache(layer)
        if self.tiered:
            # Every expert in the cache file, R of them in host rows.
            cache = tier_cache(
                cache, self.loads.rows_like, self.num_experts, self.host_rows
            )
            views = fill_file(step, cache, _router_top_k(layer))
            step.finish(SimpleNamespace(host=views))
            self.store = TieredExpertStore(
                step.rows_like, self.num_experts, self.host_rows, cache
            )
        elif (
            not self.auto_size
            and self._exclusive_requested
            and cache is None
            and self.num_resident < self.num_experts
        ):
            # Fixed K with exclusive mode: populate the E - K pinned host rows directly
            # and leave experts 0..K-1 on the GPU layer without staging all E experts on host.
            self.store = build_exclusive_store(step, self.num_resident, pin=True)
        else:
            width = _router_top_k(layer)
            # In auto_size + exclusive mode, stage the temporary E-row store in unpinned
            # host RAM during load_model(), then shrink layer-by-layer to E - K pinned rows
            # inside materialize() before FlashInfer autotune and CUDA graph capture.
            stage_unpinned = (
                self.auto_size and self._exclusive_requested and cache is None
            )
            self.store = fill_store(step, cache, width, pin=not stage_unpinned)
            step.finish(self.store)
        self.loads.drop()  # the checkpoint views the loads held
        self.loads = None
        if not self.auto_size:
            self._build(layer)
            return
        # Sizing frees the K = top_k tables. In a pool of their own, that gives their memory
        # back; between the weights, it would leave holes the slots cannot use. The executors
        # are built once, for the final K (``materialize``).
        device = getattr(layer, next(iter(self.store.host))).device
        adapter = _memory_saver_adapter()
        with adapter.disable() if adapter.enabled else nullcontext():
            slab, self._slot_pool = pooled_empty(
                _slot_table_bytes(self, self.num_resident), device
            )
        self._place(layer, self.num_resident, slab, 0)

    def release_slots(self, layer) -> None:
        """Free the slot tables; the host store holds every expert."""
        for name in self.store.host:
            param = getattr(layer, name)
            param.data = param.data.new_empty((0, *param.shape[1:]))
        self._slot_pool = None

    def materialize(self, layer, num_resident: int, slab, offset: int) -> int:
        """Lay the slot tables for ``num_resident`` experts out in ``slab`` from ``offset``
        and rebuild what depends on K; return the offset after them."""
        offset = self._place(layer, num_resident, slab, offset)
        self.num_resident = num_resident
        self._set_num_slots(layer, num_resident)
        self.contract.resize(layer, num_resident)
        self._create_runner(layer)
        adapter = _memory_saver_adapter()
        if adapter.enabled:
            from sglang.srt.constants import GPU_MEMORY_TYPE_WEIGHTS

            # Keep DeviceResidency and gather pointer tables inside WEIGHTS so they
            # are backed up & restored at identical CUDA VMM virtual addresses.
            with adapter.region(
                GPU_MEMORY_TYPE_WEIGHTS,
                enable_cpu_backup=_weights_cpu_backup_enabled(),
            ):
                self._build(layer)
        else:
            self._build(layer)
        return offset

    def _set_num_slots(self, layer, num_slots: int) -> None:
        layer.num_local_experts = num_slots
        layer._num_local_routed = layer._num_global_routed = num_slots

    def _create_runner(self, layer) -> None:
        """The base runner for the current K, configured by the contract once it is known."""
        config = None
        if self.contract is not None:
            config = self.contract.runner_config(
                self.moe_runner_config, self.num_resident
            )
        if config is None:
            config = runner_config(self.moe_runner_config, self.num_resident)
        if self.ep_size > 1 and is_dataclass(config):
            config = replace(
                config,
                num_experts=self.num_resident,
                num_local_experts=self.num_resident,
                ep_size_override=1,
                ep_rank_override=0,
            )
        self.base_method.create_moe_runner(layer=layer, moe_runner_config=config)
        self.runner = runner_of(self.base_method, layer)

    def _place(self, layer, num_resident: int, slab, offset: int) -> int:
        """Point the slot tables at ``slab`` from ``offset`` and fill them with experts
        0..K-1 from the host store (as the post-load step leaves them)."""
        for name, host in self.store.host.items():
            param = getattr(layer, name)
            nbytes = num_resident * _row_bytes(host)
            table = slab[offset : offset + nbytes].view(host.dtype)
            param.data = table.view(num_resident, *host.shape[1:])
            if not self.tiered:
                param.data.copy_(host[:num_resident])
            offset += -(-nbytes // _ALIGN) * _ALIGN
        if self.tiered:  # the host rows hold other experts: read 0..K-1 from the file
            self.store.fill_slots(layer, num_resident)
        return offset

    def _build(self, layer):
        """The executors and, with CUDA graphs, the device residency, for the final K."""
        if (
            self.num_resident == self.num_experts
            and not self.tiered
            and not self._keep_host_store
        ):
            # Every expert is permanently resident in slot e == expert e: bypass
            # paging kernels and release the pinned host copy to save host RAM.
            self._fully_resident = True
            self.store = None
            self.policy = None
            self.device_executor = None
            self.executor = None
            return
        if (
            self._exclusive_requested
            and not self.tiered
            and not self.store.is_exclusive
        ):
            old_store = self.store
            self.store = ExclusiveHostExpertStore.from_full_store(
                old_store,
                num_resident=self.num_resident,
                num_experts=self.num_experts,
                pin=True,
            )
            del old_store
        self._fully_resident = False
        self.policy = LRUPolicy(self.num_resident)
        self.store.bind(layer, device_planned=self.graphs)
        residency = None
        if self.graphs:
            residency = DeviceResidency(
                num_experts=self.num_experts,
                num_slots=self.num_resident,
                device=getattr(layer, next(iter(self.store.host))).device,
                exclusive=self.store.is_exclusive,
            )
            self.device_executor = DeviceExecutor(
                base_method=self.format.runner_method(self.base_method),
                store=self.store,
                residency=residency,
                contract=self.contract,
                routed_scaling_factor=self.routed_scaling_factor,
                ep_size=self.ep_size,
                ep_start=self.ep_start,
            )
        self.executor = EagerExecutor(
            base_method=self.format.runner_method(self.base_method),
            store=self.store,
            policy=self.policy,
            contract=self.contract,
            num_experts=self.num_experts,
            routed_scaling_factor=self.routed_scaling_factor,
            device_residency=residency,
            ep_size=self.ep_size,
            ep_start=self.ep_start,
        )

    def apply(self, layer, dispatch_output):
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        if self._fully_resident:
            if self.ep_size > 1 and getattr(
                getattr(layer, "dispatcher", None), "skip_local_expert_mapping", False
            ):
                topk_output = dispatch_output.topk_output
                local_ids = topk_output.topk_ids - self.ep_start
                valid_local = (local_ids >= 0) & (local_ids < self.num_experts)
                outside = (
                    self.num_resident
                    if getattr(self.contract, "drops_outside", False)
                    else 0
                )
                mapped_ids = torch.where(
                    valid_local,
                    local_ids,
                    torch.full_like(local_ids, outside),
                )
                mapped_w = torch.where(
                    valid_local,
                    topk_output.topk_weights,
                    torch.zeros_like(topk_output.topk_weights),
                )
                dispatch_output = dispatch_output._replace(
                    topk_output=topk_output._replace(
                        topk_ids=mapped_ids, topk_weights=mapped_w
                    )
                )
            out = self.format.runner_method(self.base_method).apply(
                layer=layer, dispatch_output=dispatch_output
            )
            if self.contract.combines:
                return out
            return StandardCombineInput(
                hidden_states=self.contract.finish(
                    merged=out.hidden_states,
                    hidden_states=dispatch_output.hidden_states,
                    routed_scaling_factor=self.routed_scaling_factor,
                )
            )

        # Decided from shapes alone, so a captured graph always takes the same path.
        topk_output = dispatch_output.topk_output
        if (
            self.device_executor is not None
            and self.device_executor.precopy_next is not None
        ):
            precopy.maybe_log()  # the pre-copy counters, from eager steps
        if (
            self.device_executor is not None
            and topk_output.topk_ids.numel() <= self.num_resident
            # A breakable graph cannot replay for a disk read: those steps run as a break.
            and not (self.tiered and is_in_breakable_cuda_graph())
        ):
            return self.device_executor.run(
                layer=layer, dispatch_output=dispatch_output
            )
        if is_in_breakable_cuda_graph():
            # The host-planned waves run as an eager break between graph segments.
            assert (
                TopKOutputChecker.format_is_standard(topk_output)
                and dispatch_output.hidden_states_scale is None
                and dispatch_output.hidden_states_pre_quant is None
            ), (
                "Paged experts: breakable CUDA graphs need standard, unquantized MoE inputs"
            )
            out = torch.empty_like(dispatch_output.hidden_states)
            self._run_eager_into(
                layer,
                dispatch_output.hidden_states,
                topk_output.topk_weights,
                topk_output.topk_ids,
                topk_output.router_logits,
                out,
            )
            return StandardCombineInput(hidden_states=out)
        return self.executor.run(layer=layer, dispatch_output=dispatch_output)

    def _run_eager_into_impl(
        self, layer, hidden_states, topk_weights, topk_ids, router_logits, out
    ) -> None:
        # Flat tensors in, output buffer filled in place: a break replays with the tensors it
        # was captured with, rebuilt into the dispatch output here.
        from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        dispatch_output = StandardDispatchOutput(
            hidden_states=hidden_states,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                router_logits=router_logits,
            ),
        )
        out.copy_(
            self.executor.run(
                layer=layer, dispatch_output=dispatch_output
            ).hidden_states
        )

    _run_eager_into = eager_on_graph(True)(_run_eager_into_impl)


# The slot tables of all layers share one allocation under auto; each starts at this alignment.
_ALIGN = 256


def _row_bytes(host: torch.Tensor) -> int:
    """One expert's row of a host-store tensor."""
    return host[0].numel() * host.element_size()


def _slot_table_bytes(method, num_resident: int) -> int:
    """A layer's slot tables for ``num_resident`` experts, each padded to ``_ALIGN``."""
    return sum(
        -(-num_resident * _row_bytes(h) // _ALIGN) * _ALIGN
        for h in method.store.host.values()
    )


def pooled_empty(nbytes: int, device: torch.device):
    """``(uint8 tensor, pool)``: on CUDA the tensor lives in a memory pool of its own, whose
    segments go back to the driver once both are dropped (``None`` pool elsewhere)."""
    if device.type != "cuda":
        return torch.empty(nbytes, dtype=torch.uint8, device=device), None
    pool = torch.cuda.MemPool()
    with torch.cuda.use_mem_pool(pool):
        return torch.empty(nbytes, dtype=torch.uint8, device=device), pool


def make_for_layer(layer, base_method) -> PagedExpertsMoEMethod:
    expert_format = format_for(layer, base_method)
    check_paged_experts_compat(layer=layer, expert_format=expert_format)
    num_experts = layer.num_local_experts
    ep_size = getattr(layer, "moe_ep_size", 1)
    ep_start = (
        getattr(layer, "_expert_storage_rank", 0)
        * getattr(layer, "_num_local_routed", num_experts)
        if ep_size > 1
        else 0
    )
    requested = _requested_num_resident()  # None: auto
    num_resident = min(
        requested if requested is not None else _router_top_k(layer), num_experts
    )
    if requested is not None and check_cuda_graph_backend(Phase.DECODE, Backend.FULL):
        # NEXTN target verify and draft extend capture a full chain per request.
        # The decision to use the device executor is based on routed entries,
        # even when multiple entries would ultimately select the same expert.
        spec = get_spec()
        width = spec.speculative_num_draft_tokens if spec.speculative_algorithm else 1
        dp_scale = getattr(get_parallel(), "attn_dp_size", 1)
        entries = _router_top_k(layer) * width * dp_scale
        if num_resident < entries:
            raise RuntimeError(
                f"Paged experts: a full decode graph needs at least {entries} expert "
                f"slots for one request, but this layer has {num_resident}. Reduce "
                "the draft width or disable decode CUDA graphs."
            )
        _cap_decode_capture_batch_sizes(num_resident // entries)
    return PagedExpertsMoEMethod(
        base_method=base_method,
        expert_format=expert_format,
        num_experts=num_experts,
        num_resident=num_resident,
        graphs=not cuda_graph_fully_disabled(),
        auto_size=requested is None,
        keep_host_store=bool(
            get_spec().speculative_algorithm
            and get_spec().speculative_algorithm != "DSPARK"
        ),
        ep_size=ep_size,
        ep_start=ep_start,
    )


def _requested_num_resident() -> Optional[int]:
    """--paged-experts-num-resident: a count, or None for auto (also the string 'auto', which
    a Python caller may pass: the CLI parser does not run on it)."""
    requested = get_exec().moe.paged_experts_num_resident
    return None if requested == "auto" else requested


def _cap_decode_capture_batch_sizes(max_bs: int) -> None:
    """With full decode graphs, which cannot break out for host-planned waves, capture only
    batch sizes whose routed entries fit the K slots (``max_bs``, at least 1), the steps the
    device executor serves; larger batches run without a graph. The cap itself is captured,
    so batches up to it pad to a graph. It only ever lowers the sizes: the smallest cap of
    any layer wins."""
    if not check_cuda_graph_backend(Phase.DECODE, Backend.FULL):
        return
    decode = get_exec().graph.cuda_graph_config.decode
    if not decode.bs:
        return
    cap = min(max(1, max_bs), max(decode.bs))
    capture_bs = sorted({bs for bs in decode.bs if bs <= cap} | {cap})
    if capture_bs != list(decode.bs):
        logger.info(
            "Paged experts: decode CUDA graphs captured at batch sizes %s (bounded by resident slots)",
            capture_bs,
        )
    decode.bs = capture_bs
    decode.max_bs = cap


def check_paged_experts_compat(layer, expert_format) -> None:
    """Raise if the server or layer configuration is outside what paged experts supports;
    ``expert_format`` is None when no format handles the layer's quantization method."""

    from sglang.srt.configs.model_config import is_qwen4_exp

    problems = []
    num_resident = _requested_num_resident()
    parallel = get_parallel()
    ep_size = getattr(parallel, "ep_size", 1)
    moe_tp_size = getattr(
        parallel, "moe_tp_size", parallel.tp_size // max(ep_size, 1)
    )
    if moe_tp_size > 1:
        problems.append(
            "intra-expert tensor parallelism (moe_tp_size > 1) is not supported; "
            "use --ep-size == --tp-size (with --attn-dp-size == --tp-size when attn_tp=1)"
        )
    if (parallel.pp_size > 1 or ep_size > 1) and (
        get_exec().moe.paged_experts_enable_disk
        or get_exec().moe.paged_experts_host_memory_gb is not None
    ):
        problems.append(
            "--paged-experts-enable-disk and --paged-experts-host-memory-gb are not "
            "supported with --pp-size > 1 or --ep-size > 1"
        )
    if get_exec().moe.enable_eplb:
        problems.append("--enable-eplb is not supported")
    spec = get_spec()
    if spec.speculative_algorithm == "DSPARK":
        if (spec.speculative_num_draft_tokens or 0) <= 0:
            problems.append("DSpark requires speculative_num_draft_tokens > 0")
    elif spec.speculative_algorithm:
        # NEXTN is normalized to EAGLE before either model is constructed.
        if not (
            is_qwen4_exp(process_model_config().hf_config)
            and spec.speculative_algorithm == "EAGLE"
            and spec.speculative_eagle_topk == 1
            and not spec.speculative_adaptive
            and not spec.enable_multi_layer_eagle
            and (spec.speculative_num_draft_tokens or 0) > 0
            and num_resident is not None
        ):
            problems.append(
                "speculative decoding requires built-in Qwen4 NEXTN with top-k 1, "
                "one draft layer, a fixed draft width and an explicit resident expert count"
            )
        model = get_model()
        # An explicit draft path can resolve to "main" while the target keeps None.
        draft_revision = spec.speculative_draft_model_revision or "main"
        if spec.speculative_draft_model_path != model.model_path or draft_revision != (
            model.revision or "main"
        ):
            problems.append(
                "speculative decoding requires the same checkpoint path and revision "
                "for the target and draft"
            )
    # Host-planned waves run as eager breaks in a breakable prefill graph; a full graph only
    # captures steps that fit one wave, which decode can be limited to and prefill cannot.
    if not (
        check_cuda_graph_backend(Phase.PREFILL, Backend.BREAKABLE)
        or check_cuda_graph_backend(Phase.PREFILL, Backend.DISABLED)
    ):
        problems.append(
            "prefill CUDA graphs must use the breakable backend or be disabled"
        )
    if not (
        check_cuda_graph_backend(Phase.DECODE, Backend.FULL)
        or check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED)
    ):
        problems.append("decode CUDA graphs must use the full backend or be disabled")
    load_format = _load_format()
    if load_format not in _LOAD_FORMATS:
        problems.append(
            f"--load-format {load_format} is not supported: {_refusal(load_format)}"
        )
    top_k = _router_top_k(layer)
    if num_resident is not None and num_resident < top_k:
        problems.append(
            f"--paged-experts-num-resident must be at least the router's top-k ({top_k})"
        )
    if num_resident is None:
        # These bind the slot tables before auto sizes them, or allocate them elsewhere.
        for flag, enabled in (
            ("--enable-lora", get_lora().enable_lora),
            ("--enable-nvidia-megakernel", get_exec().kernel.enable_nvidia_megakernel),
        ):
            if enabled:
                problems.append(
                    f"{flag} needs an explicit --paged-experts-num-resident, not auto"
                )
    if expert_format is None:
        problems.append(
            f"{type(layer.quant_method).__name__} experts are not supported; supported are "
            + ", ".join(fmt.label for fmt in FORMATS)
        )
    if get_exec().moe.enable_fused_moe_sum_all_reduce:
        problems.append(
            "--enable-fused-moe-sum-all-reduce is not supported: paged experts sums the "
            "top-k outputs itself"
        )
    if layer.num_fused_shared_experts:
        problems.append(
            "fused shared experts are not supported (--disable-shared-experts-fusion)"
        )
    if problems:
        raise RuntimeError("Paged experts: " + "; ".join(problems))


def register_fixed_k_sleep_manager(model) -> None:
    """Register fixed-K paged expert GPU slot tensors with PagedExpertsSleepManager."""
    from sglang.srt.layers.moe.paged_experts.sleep_spill import (
        register_paged_experts_sleep_manager,
    )

    layers = [
        m
        for m in model.modules()
        if isinstance(getattr(m, "quant_method", None), PagedExpertsMoEMethod)
        and not m.quant_method.auto_size
    ]
    if not layers:
        return
    slabs = []
    for layer in layers:
        meth = layer.quant_method
        if meth.store is not None:
            for name in meth.store.host:
                slabs.append(getattr(layer, name).data)
    if slabs:
        register_paged_experts_sleep_manager(model, layers, slabs)


def _router_top_k(layer) -> int:
    # Models that route through a separate TopK module (e.g. OLMoE) leave FusedMoE's unset.
    if layer.top_k is not None:
        return layer.top_k
    return process_model_config().hf_text_config.num_experts_per_tok


# Load formats whose loader fills the weights once, through model.load_weights (the host
# loader below), and then runs the post-load step: DefaultModelLoader's formats and the RunAI
# streamer's. The others bypass load_weights (dummy, sharded_state, presharded,
# remote_instance, ipc_cache; layered on the meta device; remote restores a key-value store's
# tensors), skip the post-load step (bitsandbytes), write the weights again (flash_rl), or are
# not known to fill them this way (jax, rdma, local_cached, private, expert_pack). GGUF's
# loader would, but its experts are GGUF-quantized, which no expert format pages.
_LOAD_FORMATS = tuple(
    f.value
    for f in (
        LoadFormat.AUTO,
        LoadFormat.SAFETENSORS,
        LoadFormat.PT,
        LoadFormat.NPCACHE,
        LoadFormat.MISTRAL,
        LoadFormat.FASTSAFETENSORS,
        LoadFormat.INSTANTTENSOR,
        LoadFormat.RUNAI_STREAMER,
    )
)
# Of those, the ones whose expert tensors are views of the mapped safetensors files (with
# mmap): their loads can wait without holding memory. Other loaders' tensors may be copies,
# GPU tensors or buffers reused for the next tensor (the RunAI streamer's).
_MAPPED_LOAD_FORMATS = tuple(
    f.value for f in (LoadFormat.AUTO, LoadFormat.SAFETENSORS, LoadFormat.MISTRAL)
)


def _refusal(load_format: str) -> str:
    """Why Paged Experts refuses ``load_format``."""
    if load_format == LoadFormat.DUMMY.value:
        return "Paged Experts needs the real weights"
    if load_format == LoadFormat.GGUF.value:
        return "Paged Experts does not support GGUF-quantized experts"
    return (
        "it loads the weights without Paged Experts' loader and post-load step "
        f"(supported: {', '.join(_LOAD_FORMATS)})"
    )


def _load_format() -> str:
    load_format = get_model().load_format
    return getattr(load_format, "value", load_format)


def _host_rows(rows_like, num_experts: int, num_resident: int, layer_id) -> int:
    """Experts the layer keeps in pinned host rows. Without --paged-experts-enable-disk and
    --paged-experts-host-memory-gb every expert, as without the disk tier: no budget is
    measured."""
    moe = get_exec().moe
    if not (
        moe.paged_experts_enable_disk or moe.paged_experts_host_memory_gb is not None
    ):
        return num_experts
    # NEXTN keeps a host backing copy even when every expert fits in GPU slots.
    if num_experts <= num_resident and not get_spec().speculative_algorithm:
        return num_experts
    return host_rows(
        rows_like,
        num_experts,
        num_resident,
        enabled=moe.paged_experts_enable_disk,
        layer_id=layer_id,
    )


def _cannot_tier(why: str):
    raise RuntimeError(
        "Paged experts: the disk tier builds each layer's file from a safetensors checkpoint "
        f"with a tensor per expert, read through mmap, but {why}; use --load-format auto, "
        "safetensors or mistral without --weight-loader-disable-mmap (a checkpoint that stacks "
        "all experts in one tensor, e.g. gpt-oss, cannot use the tier), or raise "
        "--paged-experts-host-memory-gb so that every expert fits"
    )


def _loads_mapped_files() -> bool:
    """Whether the checkpoint loads as views of mapped safetensors files, which a waiting
    load can keep without holding memory."""
    return (
        _load_format() in _MAPPED_LOAD_FORMATS
        and not get_model().weight_loader_disable_mmap
    )


def _can_defer(tensor) -> bool:
    """A view of a mapped file, as the safetensors loaders give: on the CPU, on a storage
    torch did not allocate (a copy, e.g. of a ``.bin`` checkpoint's tensor, would hold its
    memory while it waits)."""
    return tensor.device.type == "cpu" and not tensor.untyped_storage().resizable()
