"""Unit tests for paged-experts sleep/wake backup (ram, hybrid, disk, nvme_cache,
host-store offload) and auto-sizing + --enable-memory-saver compatibility."""

from __future__ import annotations

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.moe.paged_experts import sleep_spill
from sglang.srt.layers.moe.paged_experts.method import check_paged_experts_compat
from sglang.srt.layers.moe.paged_experts.sleep_spill import (
    PagedExpertsSleepManager,
    read_file_into_host_bytes,
    write_host_bytes_to_file,
)
from sglang.srt.layers.moe.paged_experts.store import ExclusiveHostExpertStore


def _make_fake_layer(num_experts: int, num_resident: int, row_dim: int, device: str):
    """Build a minimal fake paged MoE layer with ExclusiveHostExpertStore + GPU slab."""
    rows = {
        "w13_weight": ((row_dim, 16), torch.uint8),
        "w2_weight": ((row_dim // 2, 16), torch.uint8),
    }
    pin = device == "cuda"
    store = ExclusiveHostExpertStore(
        rows, num_resident=num_resident, num_experts=num_experts, pin=pin
    )
    # Fill distinct deterministic bytes for every expert 0..E-1
    full_ref = {}
    for name, (shape, dtype) in rows.items():
        gen = torch.Generator(device="cpu").manual_seed(1234 + len(name))
        full_ref[name] = torch.randint(
            0, 256, (num_experts, *shape), dtype=dtype, generator=gen
        )

    # Simulate a non-trivial swapped residency state: slots hold a permuted subset!
    perm = list(range(num_experts))
    perm[0], perm[num_resident] = perm[num_resident], perm[0]
    perm[1], perm[num_resident + 1] = perm[num_resident + 1], perm[1]
    slot_experts = perm[:num_resident]
    host_experts = perm[num_resident:]

    store.expert_row = [-1] * num_experts
    for r, eid in enumerate(host_experts):
        store.expert_row[eid] = r
        for name in rows:
            store.host[name][r].copy_(full_ref[name][eid])

    total_bytes = sum(
        num_resident * full_ref[n][0].numel() * full_ref[n].element_size()
        for n in rows
    )
    slab = torch.empty(total_bytes, dtype=torch.uint8, device=device)
    layer = SimpleNamespace(layer_name="model.layers.0.mlp.experts")
    off = 0
    for name, (shape, dtype) in rows.items():
        nb = num_resident * full_ref[name][0].numel() * full_ref[name].element_size()
        t = slab[off : off + nb].view(dtype).view(num_resident, *shape)
        for s, eid in enumerate(slot_experts):
            t[s].copy_(full_ref[name][eid])
        setattr(layer, name, torch.nn.Parameter(t, requires_grad=False))
        off += nb

    residency = SimpleNamespace(
        slot_expert=torch.tensor(slot_experts, dtype=torch.int32, device=device)
    )
    meth = SimpleNamespace(
        num_experts=num_experts,
        num_resident=num_resident,
        store=store,
        _fully_resident=False,
        device_executor=SimpleNamespace(residency=residency),
        policy=SimpleNamespace(slot_expert=list(slot_experts)),
    )
    layer.quant_method = meth
    return layer, slab, full_ref, slot_experts, host_experts


class TestSleepSpill(unittest.TestCase):
    def _run_slab_roundtrip(self, mode: str, device: str, ram_budget: int = 0):
        layer, slab, full_ref, slot_experts, _ = _make_fake_layer(
            num_experts=12, num_resident=8, row_dim=32, device=device
        )
        orig = slab.detach().cpu().clone()
        mgr = PagedExpertsSleepManager([layer], [slab])
        with tempfile.TemporaryDirectory() as tmpdir:
            env = {
                "SGLANG_SLEEP_EXPERT_BACKUP": mode,
                "SGLANG_SLEEP_PARAMS_CACHE_DIR": tmpdir,
                "SGLANG_SLEEP_RAM_RESERVE_GB": "0",
            }
            with (
                patch.dict(os.environ, env, clear=False),
                patch.object(sleep_spill, "default_spill_dir", return_value=tmpdir),
                patch.object(
                    sleep_spill,
                    "compute_local_ram_budget_bytes",
                    return_value=ram_budget,
                ),
                patch.object(sleep_spill, "_CHUNK_BYTES", 4096),
            ):
                mgr.before_pause()
                # Simulate GPU VMM unmap + fresh zeroed/garbage pages on resume
                slab.fill_(0x5A)
                self.assertFalse(torch.equal(slab.detach().cpu(), orig))
                mgr.after_resume()
                self.assertTrue(torch.equal(slab.detach().cpu(), orig))
                for s, eid in enumerate(slot_experts):
                    self.assertTrue(
                        torch.equal(
                            layer.w13_weight.data[s].cpu(), full_ref["w13_weight"][eid]
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            layer.w2_weight.data[s].cpu(), full_ref["w2_weight"][eid]
                        )
                    )

    def test_ram_hybrid_disk_roundtrip_cpu(self):
        self._run_slab_roundtrip("ram", "cpu", ram_budget=1 << 30)
        self._run_slab_roundtrip("hybrid", "cpu", ram_budget=8192)
        self._run_slab_roundtrip("disk", "cpu", ram_budget=0)

    def test_nvme_cache_two_cycles_and_host_store_offload(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        layer, slab, full_ref, slot_experts, host_experts = _make_fake_layer(
            num_experts=12, num_resident=8, row_dim=32, device=device
        )
        orig_slab = slab.detach().cpu().clone()
        mgr = PagedExpertsSleepManager([layer], [slab])
        with tempfile.TemporaryDirectory() as tmpdir:
            env = {
                "SGLANG_SLEEP_EXPERT_BACKUP": "nvme_cache",
                "SGLANG_SLEEP_PARAMS_CACHE_DIR": tmpdir,
            }
            with patch.dict(os.environ, env, clear=False):
                # Cycle 1: populates persistent NVMe cache
                mgr.before_pause()
                self.assertIsNotNone(mgr._cache_bin_path)
                self.assertTrue(os.path.isfile(mgr._cache_bin_path))
                mtime_1 = os.stat(mgr._cache_bin_path).st_mtime_ns
                if device == "cuda":
                    freed = mgr.offload_host_stores()
                    self.assertGreater(freed, 0)
                slab.fill_(0xAB)
                if device == "cuda":
                    mgr.restore_host_stores()
                mgr.after_resume()
                self.assertTrue(torch.equal(slab.detach().cpu(), orig_slab))
                for r, eid in enumerate(host_experts):
                    self.assertTrue(
                        torch.equal(
                            layer.quant_method.store.host["w13_weight"][r],
                            full_ref["w13_weight"][eid],
                        )
                    )

                # Cycle 2: cache hit -> 0 B written (file mtime unchanged)
                mgr.before_pause()
                mtime_2 = os.stat(mgr._cache_bin_path).st_mtime_ns
                self.assertEqual(mtime_1, mtime_2)
                slab.zero_()
                mgr.after_resume()
                self.assertTrue(torch.equal(slab.detach().cpu(), orig_slab))

    def test_auto_policy_selection(self):
        layer, slab, _, _, _ = _make_fake_layer(12, 8, 32, "cpu")
        mgr = PagedExpertsSleepManager([layer], [slab])
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Plenty of RAM -> ram
            with (
                patch.dict(
                    os.environ,
                    {
                        "SGLANG_SLEEP_EXPERT_BACKUP": "auto",
                        "SGLANG_SLEEP_PARAMS_CACHE_DIR": "",
                    },
                ),
                patch.object(
                    sleep_spill,
                    "compute_local_ram_budget_bytes",
                    return_value=mgr.total_bytes * 2,
                ),
            ):
                mode, budget = mgr._choose_policy()
                self.assertEqual(mode, "ram")
                self.assertEqual(budget, mgr.total_bytes)

            # 2. Tight RAM + params cache dir set -> nvme_cache
            with (
                patch.dict(
                    os.environ,
                    {
                        "SGLANG_SLEEP_EXPERT_BACKUP": "auto",
                        "SGLANG_SLEEP_PARAMS_CACHE_DIR": tmpdir,
                    },
                ),
                patch.object(
                    sleep_spill,
                    "compute_local_ram_budget_bytes",
                    return_value=4096,
                ),
                patch.object(sleep_spill, "_FREE_DISK_MARGIN", 0),
            ):
                mode, _ = mgr._choose_policy()
                self.assertEqual(mode, "nvme_cache")

            # 3. Tight RAM + no params cache dir -> hybrid
            with (
                patch.dict(
                    os.environ,
                    {
                        "SGLANG_SLEEP_EXPERT_BACKUP": "auto",
                        "SGLANG_SLEEP_PARAMS_CACHE_DIR": "",
                    },
                ),
                patch.object(
                    sleep_spill,
                    "compute_local_ram_budget_bytes",
                    return_value=4096,
                ),
                patch.object(sleep_spill, "default_spill_dir", return_value=tmpdir),
                patch.object(sleep_spill, "_FREE_DISK_MARGIN", 0),
            ):
                mode, budget = mgr._choose_policy()
                self.assertEqual(mode, "hybrid")
                self.assertEqual(budget, 4096)

    def test_host_bytes_file_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "engram.bin")
            src = torch.randint(0, 256, (1 << 20,), dtype=torch.uint8)
            dst = torch.zeros_like(src)
            write_host_bytes_to_file(path, src, workers=2)
            read_file_into_host_bytes(path, dst, workers=2)
            self.assertTrue(torch.equal(src, dst))

    def test_auto_resident_allows_enable_memory_saver(self):
        method = "sglang.srt.layers.moe.paged_experts.method."
        layer = SimpleNamespace(
            top_k=6, num_local_experts=384, num_fused_shared_experts=0
        )
        moe = SimpleNamespace(
            enable_eplb=False,
            enable_fused_moe_sum_all_reduce=False,
            paged_experts_num_resident="auto",
            paged_experts_enable_disk=False,
            paged_experts_host_memory_gb=None,
        )
        features = SimpleNamespace(enable_memory_saver=True)
        kernel = SimpleNamespace(enable_nvidia_megakernel=False)
        lora = SimpleNamespace(enable_lora=False)
        with (
            patch(
                method + "get_parallel",
                return_value=SimpleNamespace(
                    tp_size=1, ep_size=1, moe_tp_size=1, pp_size=3, dp_size=1
                ),
            ),
            patch(
                method + "get_exec",
                return_value=SimpleNamespace(moe=moe, features=features, kernel=kernel),
            ),
            patch(method + "get_lora", return_value=lora),
            patch(method + "_load_format", return_value="auto"),
            patch(
                method + "get_spec",
                return_value=SimpleNamespace(speculative_algorithm=None),
            ),
            patch(method + "check_cuda_graph_backend", return_value=True),
        ):
            check_paged_experts_compat(layer=layer, expert_format=object())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_ram_hybrid_disk_roundtrip_cuda(self):
        self._run_slab_roundtrip("ram", "cuda", ram_budget=1 << 30)
        self._run_slab_roundtrip("hybrid", "cuda", ram_budget=8192)
        self._run_slab_roundtrip("disk", "cuda", ram_budget=0)


if __name__ == "__main__":
    unittest.main()
