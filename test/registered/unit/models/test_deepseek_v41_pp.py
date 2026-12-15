"""Unit tests for DeepSeek-V4.1 PP=2 / PP=3 partitioning, shadow pools, and hand-off."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4.candidate_blocks import candidate_block_mask
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.layers.attention.dsv4.pp_shadow_kv import (
    dsv41_pp_partition,
    dsv41_stage_bounds,
    fp4_index_k_bytes_per_token,
    gather_fp4_index_k_rows,
    gather_kv_rows,
    pack_candidate_blocks,
    scatter_fp4_index_k_rows,
    scatter_kv_rows,
    stage_cross_kv_source_layer,
    unpack_candidate_blocks,
)
from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import BlockIds
from sglang.srt.mem_cache.deepseek_v4_memory_pool import collect_sources_by_ratio
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.buffers import allocate_pp_proxy_tensors
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def _dsv41_config():
    return SimpleNamespace(
        model_type="deepseek_v41",
        num_hidden_layers=40,
        compress_ratios=[0, 0] + [2] * 18 + [1] * 20,
        kv_source_layer_ids=[2, 8, 14, 20],
        index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
        candidate_source_layer_id=20,
        candidate_topk_blocks=2048,
        index_head_dim=128,
        hc_mult=4,
        hc_pre_from_prev_sublayer=True,
    )


class TestDeepSeekV41PP(unittest.TestCase):
    def test_default_partitions_pp2_pp3_pp4(self):
        cfg = _dsv41_config()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_PP_LAYER_PARTITION", None)
            self.assertEqual(dsv41_pp_partition(cfg, 2), (20, 20))
            self.assertEqual(dsv41_pp_partition(cfg, 3), (14, 14, 12))
            p4 = dsv41_pp_partition(cfg, 4)
            self.assertEqual(sum(p4), 40)
            self.assertLessEqual(max(p4), 12)

            # PP=2 bounds & zero cross-stage KV
            self.assertEqual(dsv41_stage_bounds(cfg, 2, 0), (0, 20))
            self.assertEqual(dsv41_stage_bounds(cfg, 2, 1), (20, 40))
            self.assertIsNone(stage_cross_kv_source_layer(cfg, 0, 20))
            self.assertIsNone(stage_cross_kv_source_layer(cfg, 20, 40))

            # PP=3 bounds & L20 shadow on Stage 2 only
            self.assertEqual(dsv41_stage_bounds(cfg, 3, 0), (0, 14))
            self.assertEqual(dsv41_stage_bounds(cfg, 3, 1), (14, 28))
            self.assertEqual(dsv41_stage_bounds(cfg, 3, 2), (28, 40))
            self.assertIsNone(stage_cross_kv_source_layer(cfg, 0, 14))
            self.assertIsNone(stage_cross_kv_source_layer(cfg, 14, 28))
            self.assertEqual(stage_cross_kv_source_layer(cfg, 28, 40), 20)

    def test_invalid_cuts_rejected(self):
        cfg = _dsv41_config()
        # Splitting inside an index-reuse group (layer 26 is not in index_source_layer_ids)
        with self.assertRaises(ValueError):
            stage_cross_kv_source_layer(cfg, 26, 40)
        # Splitting a ratio-2 KV group (layer 5)
        with self.assertRaises(ValueError):
            stage_cross_kv_source_layer(cfg, 5, 14)

    def test_collect_sources_by_ratio_pp2_and_pp3(self):
        cfg = _dsv41_config()
        self.assertEqual(
            collect_sources_by_ratio(cfg.compress_ratios, cfg.kv_source_layer_ids, range(0, 20)),
            {2: [2, 8, 14]},
        )
        self.assertEqual(
            collect_sources_by_ratio(cfg.compress_ratios, cfg.kv_source_layer_ids, range(20, 40)),
            {1: [20]},
        )
        self.assertEqual(
            collect_sources_by_ratio(cfg.compress_ratios, cfg.kv_source_layer_ids, range(0, 14)),
            {2: [2, 8]},
        )
        self.assertEqual(
            collect_sources_by_ratio(cfg.compress_ratios, cfg.kv_source_layer_ids, range(14, 28)),
            {1: [20], 2: [14]},
        )
        # Stage 2 of PP=3 allocates 1 shadow ratio-1 pool for layer 20
        self.assertEqual(
            collect_sources_by_ratio(cfg.compress_ratios, cfg.kv_source_layer_ids, range(28, 40)),
            {1: [20]},
        )

    def test_kv_gather_scatter_roundtrip_all_layouts(self):
        page_size = 64
        num_pages = 4
        loc = torch.tensor([0, -1, 1, 63, 64, 129, 255], dtype=torch.int32)
        for layout in (
            KVLayout.V4,
            KVLayout.V41,
            KVLayout.V41_NEW,
            KVLayout.V41_FP4,
            KVLayout.V41_FP4_NEW,
            KVLayout.UNIFORM_FP8,
        ):
            with self.subTest(layout=layout):
                page_bytes = layout.page_bytes(page_size)
                src = torch.randint(0, 256, (num_pages, page_bytes), dtype=torch.uint8)
                dst = torch.zeros_like(src)
                # Put a sentinel in slot 0 of dst to verify loc <= 0 never overwrites it
                dst[0, : layout.data_bytes] = 77
                rows = gather_kv_rows(src, loc, page_size, layout)
                self.assertEqual(rows.shape, (len(loc), layout.bytes_per_token))
                scatter_kv_rows(dst, loc, rows, page_size, layout)
                # Slot 0 must remain untouched
                self.assertTrue((dst[0, : layout.data_bytes] == 77).all())
                # Every valid slot (loc > 0) must match src bit-for-bit
                valid_loc = loc[loc > 0]
                torch.testing.assert_close(
                    gather_kv_rows(dst, valid_loc, page_size, layout),
                    gather_kv_rows(src, valid_loc, page_size, layout),
                )

    def test_fp4_index_k_gather_scatter_roundtrip(self):
        page_size = 64
        head_dim = 128
        row_bytes = fp4_index_k_bytes_per_token(head_dim)
        self.assertEqual(row_bytes, 68)
        page_bytes = page_size * row_bytes
        src = torch.randint(-128, 128, (4, page_bytes), dtype=torch.int8)
        dst = torch.zeros_like(src)
        dst.view(torch.uint8)[0, :64] = 99
        loc = torch.tensor([-1, 0, 5, 63, 64, 190], dtype=torch.int32)
        rows = gather_fp4_index_k_rows(src, loc, page_size, head_dim)
        self.assertEqual(rows.shape, (len(loc), row_bytes))
        scatter_fp4_index_k_rows(dst, loc, rows, page_size, head_dim)
        self.assertTrue((dst.view(torch.uint8)[0, :64] == 99).all())
        valid_loc = loc[loc > 0]
        torch.testing.assert_close(
            gather_fp4_index_k_rows(dst, valid_loc, page_size, head_dim),
            gather_fp4_index_k_rows(src, valid_loc, page_size, head_dim),
        )

    def test_candidate_blocks_pack_unpack_and_mask_parity(self):
        raw = torch.tensor([[0, 3, 5, -1], [1, 2, -1, -1]], dtype=torch.int32)
        pub = BlockIds(blocks=raw, rows_per_request=[1, 1])
        packed = pack_candidate_blocks(pub, num_tokens=2, topk_blocks=16, device=raw.device)
        self.assertEqual(packed.shape, (2, 16))
        fb = SimpleNamespace(forward_mode=ForwardMode.DECODE, extend_seq_lens_cpu=None)
        unpacked = unpack_candidate_blocks(packed, fb)
        self.assertIsNone(unpacked.decode_mask)
        # Mask computed from fixed-width -1-padded blocks must match raw blocks exactly
        torch.testing.assert_close(
            candidate_block_mask(unpacked.blocks, width=64, block_size=8),
            candidate_block_mask(raw, width=64, block_size=8),
        )

    def test_allocate_pp_proxy_extra_specs(self):
        bufs = allocate_pp_proxy_tensors(
            max_num_tokens=8,
            max_hidden_tokens=8,
            hidden_size=5120,
            dtype=torch.bfloat16,
            hc_hidden_size=20480,
            pp_proxy_extra_specs={
                "hc_pre": ((4,), torch.float32),
                "dsv4_kv_src": ((528,), torch.uint8),
                "dsv4_idx_k_src": ((68,), torch.uint8),
                "dsv4_cand_blocks": ((2048,), torch.int32),
            },
        )
        self.assertEqual(bufs["hidden_states"].shape, (8, 20480))
        self.assertEqual(bufs["hc_pre"].shape, (8, 4))
        self.assertEqual(bufs["hc_pre"].dtype, torch.float32)
        self.assertEqual(bufs["dsv4_kv_src"].shape, (8, 528))
        self.assertEqual(bufs["dsv4_idx_k_src"].shape, (8, 68))
        self.assertEqual(bufs["dsv4_cand_blocks"].shape, (8, 2048))
        self.assertNotIn("residual", bufs)

    def test_pp_spec_relay_dspark_chain_lifecycle(self):
        from sglang.srt.speculative.pp_spec_relay import PPSpecRelayInput

        t1 = torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23]], dtype=torch.int64)
        r1 = PPSpecRelayInput(rids=["a", "b"], tokens=t1)
        r2 = PPSpecRelayInput.degenerate(
            rids=["c"], bonus_tokens=torch.tensor([30]), num_draft_tokens=4
        )
        r1.merge_batch(r2)
        self.assertEqual(r1.rids, ["a", "b", "c"])
        self.assertEqual(tuple(r1.tokens.shape), (3, 4))
        self.assertIsNone(r1.parents)
        r_rel = PPSpecRelayInput(
            rids=["b", "a"],
            tokens=torch.tensor([[200, 201, 202, 203], [100, 101, 102, 103]]),
        )
        r1.adopt(r_rel)
        self.assertEqual(r1.tokens[0].tolist(), [100, 101, 102, 103])
        self.assertEqual(r1.tokens[1].tolist(), [200, 201, 202, 203])
        self.assertEqual(r1.tokens[2].tolist(), [30, 0, 0, 0])
        r_re = r1.reindex(["c", "a"])
        self.assertEqual(r_re.rids, ["c", "a"])
        self.assertEqual(r_re.tokens[0, 0].item(), 30)
        self.assertEqual(r_re.tokens[1, 0].item(), 100)
        r1.filter_batch(torch.tensor([0, 2]), new_indices_cpu=[0, 2])
        self.assertEqual(r1.rids, ["a", "c"])
        self.assertEqual(tuple(r1.tokens.shape), (2, 4))

    def test_dflash_prepare_buffers_generic_device_no_growth(self):
        from sglang.srt.speculative.dflash_info_v2 import ensure_dflash_prepare_buffers

        holder = SimpleNamespace(
            _prepare_batch_seq_lens_cpu_buf=None,
            _prepare_cur_kv_lens_cpu_buf=None,
            _prepare_nxt_kv_lens_cpu_buf=None,
            _prepare_cur_kv_lens_gpu_buf=None,
            _prepare_nxt_kv_lens_gpu_buf=None,
        )
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        ensure_dflash_prepare_buffers(holder, 1, dev)
        first_cap = holder._prepare_cur_kv_lens_gpu_buf.numel()
        for _ in range(30):
            ensure_dflash_prepare_buffers(holder, 1, dev)
        self.assertEqual(holder._prepare_cur_kv_lens_gpu_buf.numel(), first_cap)


if __name__ == "__main__":
    unittest.main()
