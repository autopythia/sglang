"""Pipeline-parallel stage partitioning and cross-stage KV/index/candidate hand-off
for DeepSeek-V4.1.

DeepSeek-V4.1 shares compressed KV (``kv_source_layer_ids = [2, 8, 14, 20]``),
indexer top-k (``index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]``),
and candidate blocks (``candidate_source_layer_id = 20``) across layers:

- For ``pp_size == 2`` on 40 layers, splitting at layer 20 (``[0..19], [20..39]``)
  has zero cross-stage KV, index, or candidate sharing.
- For ``pp_size == 3`` on 40 layers, splitting at index sources ``14`` and ``28``
  (``[0..13], [14..27], [28..39]``) keeps Cut 1 clean and aligns Cut 2 on an
  index source so only layer 20's newly written ratio-1 compressed KV, FP4
  index-K, and candidate block IDs cross from Stage 1 to Stage 2 via
  ``PPProxyTensors`` into Stage 2's 1-layer shadow ratio-1 pool.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import BlockIds


def dsv41_pp_partition(config, pp_size: int) -> Optional[Tuple[int, ...]]:
    """Choose a balanced index-source-aligned PP partition for DeepSeek-V4.1.

    Returns ``None`` when ``pp_size <= 1``, when the model has no
    ``kv_source_layer_ids`` / ``index_source_layer_ids``, or when the user set
    ``SGLANG_PP_LAYER_PARTITION`` explicitly.
    """
    if pp_size <= 1:
        return None
    kv_sources = tuple(getattr(config, "kv_source_layer_ids", ()) or ())
    index_sources = tuple(getattr(config, "index_source_layer_ids", ()) or ())
    if not kv_sources or not index_sources:
        return None
    from sglang.srt.distributed.utils import get_pp_layer_partition

    if get_pp_layer_partition(pp_size) is not None:
        return None

    num_layers = int(config.num_hidden_layers)
    ratios = config.compress_ratios
    # A cut at layer c is valid if c starts a new index-reuse group (or is in a
    # ratio-0 SWA-only layer) and does not split a ratio-2 KV-sharing group.
    valid_cuts = [0]
    for c in range(1, num_layers):
        ratio = ratios[c]
        if ratio == 0:
            valid_cuts.append(c)
        elif ratio == 2:
            if c in kv_sources and c in index_sources:
                valid_cuts.append(c)
        elif ratio == 1:
            if c in index_sources:
                valid_cuts.append(c)
        else:
            valid_cuts.append(c)
    valid_cuts.append(num_layers)
    if len(valid_cuts) - 1 < pp_size:
        return None

    kv_source_set = set(kv_sources)
    n_pts = len(valid_cuts)

    # DP over (k stages, ending at cut index j): minimize
    # (max_stage_len, sum_sq_stage_len, num_cross_kv_cuts).
    # For 40L DeepSeek-V4.1:
    #   pp_size=2 -> (20, 20)     [0..19], [20..39]        (0 cross-KV cuts)
    #   pp_size=3 -> (14, 14, 12) [0..13], [14..27], [28..39] (1 cross-KV cut: L20)
    best = {}
    for j in range(1, n_pts):
        length = valid_cuts[j]
        best[(1, j)] = ((length, length * length, 0), 0)

    for k in range(2, pp_size + 1):
        for j in range(k, n_pts):
            best_val = None
            best_prev = -1
            for i in range(k - 1, j):
                prev_key = (k - 1, i)
                if prev_key not in best:
                    continue
                p_max, p_sq, p_cross = best[prev_key][0]
                cut = valid_cuts[i]
                length = valid_cuts[j] - cut
                cross = 1 if (ratios[cut] == 1 and cut not in kv_source_set) else 0
                cand = (max(p_max, length), p_sq + length * length, p_cross + cross)
                if best_val is None or cand < best_val:
                    best_val = cand
                    best_prev = i
            if best_val is not None:
                best[(k, j)] = (best_val, best_prev)

    if (pp_size, n_pts - 1) not in best:
        return None
    sizes: List[int] = []
    j = n_pts - 1
    for k in range(pp_size, 0, -1):
        i = best[(k, j)][1]
        sizes.append(valid_cuts[j] - valid_cuts[i])
        j = i
    return tuple(reversed(sizes))


def dsv41_stage_bounds(config, pp_size: int, pp_rank: int) -> Tuple[int, int]:
    """Return ``(start_layer, end_layer)`` for ``pp_rank`` matching ``make_pp_layers``."""
    from sglang.srt.distributed.utils import get_pp_indices

    return get_pp_indices(
        config.num_hidden_layers,
        pp_rank,
        pp_size,
        default_partition=dsv41_pp_partition(config, pp_size),
    )


def stage_cross_kv_source_layer(
    config, start_layer: int, end_layer: int
) -> Optional[int]:
    """Validate a DeepSeek-V4.1 PP stage and return its cross-stage KV source layer.

    Returns the single preceding ratio-1 KV source layer ``< start_layer`` that
    layers in ``[start_layer, end_layer)`` read from, or ``None`` if the stage
    owns all of its KV sources locally.
    """
    kv_sources = tuple(getattr(config, "kv_source_layer_ids", ()) or ())
    index_sources = tuple(getattr(config, "index_source_layer_ids", ()) or ())
    if not kv_sources or start_layer >= end_layer:
        return None
    ratios = config.compress_ratios

    if start_layer > 0 and ratios[start_layer] in (1, 2) and index_sources:
        if start_layer not in index_sources:
            raise ValueError(
                f"DeepSeek-V4.1 PP stage [{start_layer}, {end_layer}) starts at "
                f"layer {start_layer}, which is not in index_source_layer_ids "
                f"{list(index_sources)}. Align SGLANG_PP_LAYER_PARTITION cuts on "
                "index_source_layer_ids (e.g. 20,20 for PP=2 or 14,14,12 for PP=3)."
            )

    external_sources = set()
    for idx in range(start_layer, end_layer):
        ratio = ratios[idx]
        if ratio not in (1, 2):
            continue
        srcs = [l for l in kv_sources if l <= idx and ratios[l] == ratio]
        if not srcs:
            continue
        src = max(srcs)
        if src < start_layer:
            if ratio != 1:
                raise ValueError(
                    f"DeepSeek-V4.1 PP stage [{start_layer}, {end_layer}) splits "
                    f"ratio-{ratio} KV-sharing group owned by layer {src}; "
                    "only ratio-1 KV sources support cross-stage shadow forwarding. "
                    "Align SGLANG_PP_LAYER_PARTITION cuts on ratio-2 kv_source_layer_ids."
                )
            external_sources.add(src)

    if len(external_sources) > 1:
        raise ValueError(
            f"DeepSeek-V4.1 PP stage [{start_layer}, {end_layer}) requires multiple "
            f"cross-stage KV sources {sorted(external_sources)}; expected at most 1."
        )
    return next(iter(external_sources)) if external_sources else None


def resolve_ratio1_kv_bytes_per_token() -> int:
    """Per-token serialized byte width of the ratio-1 compressed KV cache."""
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
        resolve_compressed_kv_layout,
        select_dsv4_kv_layout,
    )

    main_layout, compressed_option = select_dsv4_kv_layout()
    ratio1_layout = resolve_compressed_kv_layout(main_layout, 1, compressed_option)
    return int(ratio1_layout.bytes_per_token)


def fp4_index_k_bytes_per_token(head_dim: int) -> int:
    """Per-token serialized byte width of a packed FP4 index-K row."""
    return head_dim // 2 + head_dim // 32


def _kv_page_views(
    kv_buf: torch.Tensor, page_size: int, kv_layout: KVLayout
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Zero-copy ``[num_pages, page_size, bytes]`` views into a paged KV buffer."""
    u8 = kv_buf.view(torch.uint8)
    num_pages, page_bytes = u8.shape
    data_stride, scale_base, scale_stride = kv_layout.row_addressing(page_size)
    data_view = u8.as_strided(
        (num_pages, page_size, kv_layout.data_bytes),
        (page_bytes, data_stride, 1),
    )
    scale_view = None
    if kv_layout.scale_bytes > 0:
        scale_view = u8[:, scale_base:].as_strided(
            (num_pages, page_size, kv_layout.scale_bytes),
            (page_bytes, scale_stride, 1),
        )
    return data_view, scale_view


def gather_kv_rows(
    kv_buf: torch.Tensor,
    loc: torch.Tensor,
    page_size: int,
    kv_layout: KVLayout,
) -> torch.Tensor:
    """Gather ``[T, bytes_per_token]`` uint8 KV rows at slots ``loc`` (CUDA-graph safe)."""
    data_view, scale_view = _kv_page_views(kv_buf, page_size, kv_layout)
    safe_loc = loc.clamp(min=0).to(torch.int64)
    page = safe_loc // page_size
    off = safe_loc - page * page_size
    data = data_view[page, off]
    if scale_view is None:
        return data.contiguous()
    scales = scale_view[page, off]
    return torch.cat([data, scales], dim=1)


def scatter_kv_rows(
    kv_buf: torch.Tensor,
    loc: torch.Tensor,
    rows: torch.Tensor,
    page_size: int,
    kv_layout: KVLayout,
) -> None:
    """Scatter ``[T, bytes_per_token]`` uint8 KV rows into ``kv_buf`` for ``loc > 0``."""
    data_view, scale_view = _kv_page_views(kv_buf, page_size, kv_layout)
    valid = loc > 0
    safe_loc = torch.where(valid, loc, torch.zeros_like(loc)).to(torch.int64)
    page = safe_loc // page_size
    off = safe_loc - page * page_size
    db = kv_layout.data_bytes
    cur_data = data_view[page, off]
    data_view[page, off] = torch.where(valid[:, None], rows[:, :db], cur_data)
    if scale_view is not None:
        sb = kv_layout.scale_bytes
        cur_scale = scale_view[page, off]
        scale_view[page, off] = torch.where(
            valid[:, None], rows[:, db : db + sb], cur_scale
        )


def _fp4_index_k_views(
    idx_buf: torch.Tensor, page_size: int, head_dim: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy ``[num_pages, page_size, bytes]`` views into a paged FP4 index-K pool."""
    u8 = idx_buf.view(torch.uint8)
    num_pages, page_bytes = u8.shape
    block = head_dim // 2
    sf_bytes = head_dim // 32
    payload_view = u8.as_strided(
        (num_pages, page_size, block), (page_bytes, block, 1)
    )
    scale_view = u8[:, page_size * block :].as_strided(
        (num_pages, page_size, sf_bytes), (page_bytes, sf_bytes, 1)
    )
    return payload_view, scale_view


def gather_fp4_index_k_rows(
    idx_buf: torch.Tensor,
    loc: torch.Tensor,
    page_size: int,
    head_dim: int,
) -> torch.Tensor:
    """Gather ``[T, head_dim//2 + head_dim//32]`` uint8 FP4 index-K rows at ``loc``."""
    payload_view, scale_view = _fp4_index_k_views(idx_buf, page_size, head_dim)
    safe_loc = loc.clamp(min=0).to(torch.int64)
    page = safe_loc // page_size
    off = safe_loc - page * page_size
    return torch.cat([payload_view[page, off], scale_view[page, off]], dim=1)


def scatter_fp4_index_k_rows(
    idx_buf: torch.Tensor,
    loc: torch.Tensor,
    rows: torch.Tensor,
    page_size: int,
    head_dim: int,
) -> None:
    """Scatter ``[T, head_dim//2 + head_dim//32]`` uint8 FP4 index-K rows for ``loc > 0``."""
    payload_view, scale_view = _fp4_index_k_views(idx_buf, page_size, head_dim)
    valid = loc > 0
    safe_loc = torch.where(valid, loc, torch.zeros_like(loc)).to(torch.int64)
    page = safe_loc // page_size
    off = safe_loc - page * page_size
    block = head_dim // 2
    sf_bytes = head_dim // 32
    cur_p = payload_view[page, off]
    payload_view[page, off] = torch.where(valid[:, None], rows[:, :block], cur_p)
    cur_s = scale_view[page, off]
    scale_view[page, off] = torch.where(
        valid[:, None], rows[:, block : block + sf_bytes], cur_s
    )


def pack_candidate_blocks(
    published: Optional[BlockIds],
    num_tokens: int,
    topk_blocks: int,
    device: torch.device,
) -> torch.Tensor:
    """Pack ``BlockIds.blocks`` into a fixed-width ``[T, topk_blocks]`` int32 tensor."""
    out = torch.full((num_tokens, topk_blocks), -1, dtype=torch.int32, device=device)
    if (
        published is not None
        and isinstance(published, BlockIds)
        and published.blocks is not None
        and published.blocks.numel() > 0
    ):
        r = min(published.blocks.shape[0], num_tokens)
        w = min(published.blocks.shape[1], topk_blocks)
        out[:r, :w].copy_(published.blocks[:r, :w])
    return out


def unpack_candidate_blocks(
    cand_blocks: torch.Tensor, forward_batch
) -> BlockIds:
    """Rebuild ``BlockIds`` on a downstream PP stage from received ``cand_blocks``."""
    rows_per_request = None
    if (
        forward_batch.forward_mode.is_extend()
        and forward_batch.extend_seq_lens_cpu is not None
    ):
        rows_per_request = [int(n) for n in forward_batch.extend_seq_lens_cpu]
    return BlockIds(
        blocks=cand_blocks,
        rows_per_request=rows_per_request,
        decode_mask=None,
    )
