from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, List

import numpy as np
import tqdm

from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.entrypoints.warmups.unlimited_ocr_v2 import unlimited_ocr_v2_warmup
from sglang.srt.managers.io_struct import GenerateReqInput

if TYPE_CHECKING:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

logger = logging.getLogger(__file__)

_warmup_registry = {"unlimited_ocr_v2": unlimited_ocr_v2_warmup}
# Warmups that only send generate requests, which Rust-server mode runs through
# its listener (`rust_server.warmups`); the others need the TokenizerManager.
_rust_server_warmups = set()


def warmup(name: str, *, rust_server: bool = False):
    def decorator(fn):
        _warmup_registry[name] = fn
        if rust_server:
            _rust_server_warmups.add(name)
        else:
            _rust_server_warmups.discard(name)
        return fn

    return decorator


async def execute_warmups(
    disaggregation_mode: str,
    warmup_names: List[str],
    tokenizer_manager: TokenizerManager,
):
    for warmup_name in warmup_names:
        if warmup_name not in _warmup_registry:
            logger.warning(f"Could not find custom warmup {warmup_name}")
            continue
        logger.info(f"Running warmup {warmup_name}")
        await _warmup_registry[warmup_name](disaggregation_mode, tokenizer_manager)


@warmup("whisper_autodetect")
async def whisper_autodetect(
    disaggregation_mode: str, tokenizer_manager: TokenizerManager
):
    """Pre-compile the xgrammar FSM for both Whisper auto-detect regexes.

    The first request that uses each structured-generation regex incurs a
    ~15-20s compilation cost. xgrammar caches compiled grammars by the
    exact regex string, so we warm both the notimestamps and timestamps
    variants here — otherwise the first ``language=None +
    timestamp_granularities`` request would still pay the full spike.
    """
    # A short silent audio encoded as base64 WAV (0.1s, 16kHz, mono) —
    # soundfile produces the WAV header + PCM data from a list of floats.
    import base64
    import io

    import soundfile as sf

    from sglang.srt.entrypoints.openai.transcription_adapters.whisper import (
        FUSED_AUTODETECT_FLAG,
        WHISPER_AUTODETECT_REGEX,
        WHISPER_AUTODETECT_TS_REGEX,
    )

    sr, dur = 16000, 0.1
    n = int(sr * dur)
    buf = io.BytesIO()
    sf.write(buf, [0.0] * n, sr, format="WAV")
    audio_b64 = base64.b64encode(buf.getvalue()).decode()
    audio_data_uri = f"data:audio/wav;base64,{audio_b64}"

    for variant_name, regex in (
        ("notimestamps", WHISPER_AUTODETECT_REGEX),
        ("timestamps", WHISPER_AUTODETECT_TS_REGEX),
    ):
        logger.info(
            "Compiling Whisper auto-detect regex FSM (%s, one-time, ~15-20s)...",
            variant_name,
        )
        req = GenerateReqInput(
            text="",
            audio_data=audio_data_uri,
            sampling_params={
                "max_new_tokens": 4,
                "temperature": 0,
                "regex": regex,
                "skip_special_tokens": False,
                "spaces_between_special_tokens": False,
                FUSED_AUTODETECT_FLAG: True,
            },
            modalities=["audio"],
        )
        # PD prefill servers assert req.bootstrap_room is not None in the
        # default follow_bootstrap_room scheduler; the fake values match
        # what the voice_chat warmup uses for the same reason.
        if disaggregation_mode != "null":
            req.bootstrap_room = 0
            req.bootstrap_host = FAKE_BOOTSTRAP_HOST
        # Drain the generator so the FSM is fully installed and any
        # downstream exception surfaces instead of being swallowed after
        # the first yield.
        async for _ in tokenizer_manager.generate_request(req, None):
            pass
    logger.info("Whisper auto-detect regex FSMs compiled.")


@warmup("voice_chat", rust_server=True)
async def voice_chat(disaggregation_mode: str, tokenizer_manager: TokenizerManager):
    # this warms up the fused_moe triton kernels and caches them
    # if we don't do this we break real time inference for voice chat
    for i in tqdm.trange(1, 512):
        size = i * 4
        generate_req_input = GenerateReqInput(
            input_ids=(np.random.randint(2**16, size=[size])).tolist(),
            sampling_params={
                "max_new_tokens": 30,
                "temperature": 0.8,
                "stop_token_ids": [1],
                "min_p": 0.0,
            },
        )
        if disaggregation_mode != "null":
            generate_req_input.bootstrap_room = 0
            generate_req_input.bootstrap_host = FAKE_BOOTSTRAP_HOST

        await tokenizer_manager.generate_request(generate_req_input, None).__anext__()


@warmup("dsv41", rust_server=True)
async def dsv41(disaggregation_mode: str, tokenizer_manager: TokenizerManager):
    """Pre-compile DeepSeek-V4.1-Flash long-prefill, sparse-indexer, chunked-prefill,
    cached-continuation, and sampled decode/DSpark JIT kernels before /health is up.

    The built-in general warmup only sends a tiny (~7-193 token) greedy prompt, which
    misses chunked prefill (M=8192 > _SM120_INDEXER_M_CHUNK=4096), EagerExecutor
    multi-wave MoE prefill, c128 compression, candidate-block radix top-k (> 32768
    tokens), cached-prefix extend, and sampled (T=1.0) decode/verify paths — causing a
    1-2 minute JIT stall on the first real long request.
    """
    model_cfg = getattr(tokenizer_manager, "model_config", None)
    ctx_len = int(getattr(model_cfg, "context_length", 0) or 131072)
    vocab_size = int(getattr(model_cfg, "vocab_size", 0) or 65536)
    hi = max(256, min(vocab_size - 100, 65536))
    lo = min(100, hi - 1)
    # > 32768 (= 2048 candidate blocks * 16) and > 4 chunks of 8192 so sparse prefill,
    # _radix_select_candidate_ids, c128 compression, and multi-chunk EagerExecutor all run.
    warm_len = min(36864, max(512, ctx_len - 1024))
    cont_len = min(512, max(64, ctx_len - warm_len - 32))
    try:
        from sglang.srt.runtime_context import get_parallel

        dp_ranks = max(1, int(getattr(get_parallel(), "num_dp_ranks", 1) or 1))
    except Exception:
        dp_ranks = 1

    async def _run_req(input_ids: List[int]) -> None:
        req = GenerateReqInput(
            input_ids=input_ids,
            sampling_params={
                "max_new_tokens": 8,
                "temperature": 1.0,
                "top_p": 1.0,
            },
        )
        if disaggregation_mode != "null":
            req.bootstrap_room = 0
            req.bootstrap_host = FAKE_BOOTSTRAP_HOST
        async for _ in tokenizer_manager.generate_request(req, None):
            pass

    logger.info(
        "Running dsv41 warmup (cold=%d tok + cached continuation +%d tok, dp_ranks=%d)...",
        warm_len,
        cont_len,
        dp_ranks,
    )
    rng = np.random.default_rng(0)
    prefixes = [
        rng.integers(lo, hi, size=warm_len, dtype=np.int64).tolist()
        for _ in range(dp_ranks)
    ]
    # 1. Cold multi-chunk sparse prefill + sampled decode/DSpark verify
    await asyncio.gather(*(_run_req(p) for p in prefixes))
    # 2. Cached-prefix continuation extend + sampled decode/DSpark verify
    conts = [
        p + rng.integers(lo, hi, size=cont_len, dtype=np.int64).tolist()
        for p in prefixes
    ]
    await asyncio.gather(*(_run_req(c) for c in conts))
    # 3. Flush warmup tokens so the server starts with an empty KV cache
    if hasattr(tokenizer_manager, "flush_cache"):
        try:
            await tokenizer_manager.flush_cache()
        except Exception as exc:
            logger.warning("dsv41 warmup: flush_cache failed (%s)", exc)
    logger.info("dsv41 warmup completed.")


@warmup("prefill_shapes", rust_server=True)
async def prefill_shapes(disaggregation_mode: str, tokenizer_manager: TokenizerManager):
    """Warmup Triton kernels across a wide range of prefill seq_lens (up to 32K).

    Uses power-of-2 sizes plus intermediate points to cover the shape space
    that fused_moe, attention extend, and other Triton kernels may encounter.
    """
    page_size = 64
    sizes = set()
    base = 64
    while base <= 32768:
        sizes.add(base)
        mid = base * 3 // 2
        mid = (mid + page_size - 1) // page_size * page_size
        if mid <= 32768:
            sizes.add(mid)
        base *= 2
    sizes = sorted(sizes)

    for size in tqdm.tqdm(sizes, desc="Warmup prefill shapes (up to 32K)"):
        generate_req_input = GenerateReqInput(
            input_ids=(np.random.randint(2**16, size=[size])).tolist(),
            sampling_params={
                "max_new_tokens": 1,
                "temperature": 0.0,
            },
        )
        if disaggregation_mode != "null":
            generate_req_input.bootstrap_room = 0
            generate_req_input.bootstrap_host = FAKE_BOOTSTRAP_HOST

        await tokenizer_manager.generate_request(generate_req_input, None).__anext__()
