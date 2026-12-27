"""Tests for the trainer fast path, mortal83 rollout support, and ported perf features."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.train_dnn_ppo import _ppo_terms_core, _write_json_atomic
from src.agents.dnn import m46_native as _m46
from src.agents.dnn.rust_rollout import (
    _m46_first_mask,
    _m46_second_mask,
    _m46_to_native,
    collect_rust,
    widen_planes,
)
from src.agents.dnn.stream_rollout import StreamActor, WeightMailbox, warmup_actor


class DummyM83Net(nn.Module):
    """Minimal mortal83 net with output-only masking (for m46_one_forward tests)."""
    action_space = "mortal83"
    action_dim = 83
    encoder_variant = "v3r"
    output_only_mask = True

    def __init__(self, n_planes: int = 56, n_scalars: int = 29, bias_riichi: bool = False):
        super().__init__()
        self.proj = nn.Linear(n_planes * 34 + n_scalars, 83)
        self.val = nn.Linear(n_planes * 34 + n_scalars, 1)
        if bias_riichi:
            with torch.no_grad():
                self.proj.weight.zero_()
                self.proj.bias.zero_()
                self.proj.bias[37] = 5.0  # strongly prefer declaring riichi when legal
                self.proj.bias[46:83] = 1.0

    def _feat(self, p, s):
        return torch.cat([p.reshape(p.shape[0], -1).float(), s.float()], dim=1)

    def forward_with_value(self, p, s, mask):
        f = self._feat(p, s)
        logits = self.proj(f).masked_fill(~mask, float("-inf"))
        v = self.val(f).squeeze(-1)
        return logits, v

    def forward(self, p, s, mask):
        return self.forward_with_value(p, s, mask)[0]

    def act(self, p, s, mask, temperature=1.0, check=False):
        logits = self.forward(p, s, mask)
        if temperature <= 0:
            idx = logits.argmax(dim=1)
            lp = torch.log_softmax(logits, dim=1).gather(1, idx[:, None]).squeeze(1)
        else:
            logb = torch.log_softmax(logits / temperature, dim=1)
            idx = torch.multinomial(logb.exp(), 1).squeeze(1)
            lp = logb.gather(1, idx[:, None]).squeeze(1)
        return idx, lp


class TestAtomicJson(unittest.TestCase):
    def test_write_json_atomic(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "train_log.json")
            _write_json_atomic(p, [{"iter": 1, "games": 256}], indent=1)
            self.assertTrue(os.path.exists(p))
            self.assertFalse(os.path.exists(p + ".tmp"))
            with open(p) as f:
                self.assertEqual(json.load(f), [{"iter": 1, "games": 256}])


class TestSyncUpdateParity(unittest.TestCase):
    def _make_batch(self, n, d, dev):
        g = torch.Generator(device=dev).manual_seed(1234)
        mask = torch.rand(n, d, device=dev, generator=g) > 0.5
        mask[:, 0] = True
        logits = torch.randn(n, d, device=dev, generator=g).masked_fill(~mask, float("-inf"))
        v = torch.randn(n, device=dev, generator=g)
        acts = torch.zeros(n, dtype=torch.long, device=dev)
        old_lp = torch.log_softmax(logits, 1).gather(1, acts[:, None]).squeeze(1) - 0.05
        adv = torch.randn(n, device=dev, generator=g)
        rets = torch.randn(n, device=dev, generator=g)
        return logits, v, acts, old_lp, adv, rets, mask

    def test_grad_accum_equivalence(self):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for n in (16, 17):  # even and odd
            torch.manual_seed(7)
            m1 = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 46)).to(dev)
            m2 = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 46)).to(dev)
            m2.load_state_dict(m1.state_dict())
            x = torch.randn(n, 12, device=dev)
            mask = torch.rand(n, 46, device=dev) > 0.4
            mask[:, 0] = True
            acts = torch.zeros(n, dtype=torch.long, device=dev)
            old_lp = torch.full((n,), -1.5, device=dev)
            adv = torch.randn(n, device=dev)
            rets = torch.randn(n, device=dev)

            # grad_accum = 1
            lg1 = m1(x).masked_fill(~mask, float("-inf"))
            v1 = lg1[:, 0] * 0.1
            pg1, vl1, en1, kl1 = _ppo_terms_core(lg1, v1, acts, old_lp, adv, rets, 0.2)
            loss1 = pg1 + 0.5 * vl1 - 0.03 * en1
            loss1.backward()

            # grad_accum = 2 (weighted by len(u)/n)
            idx = torch.arange(n, device=dev)
            pg2 = vl2 = en2 = kl2 = 0.0
            for u in torch.tensor_split(idx, 2):
                w = len(u) / n
                lg = m2(x[u]).masked_fill(~mask[u], float("-inf"))
                v = lg[:, 0] * 0.1
                p, vl, en, kl = _ppo_terms_core(lg, v, acts[u], old_lp[u], adv[u], rets[u], 0.2)
                ((p + 0.5 * vl - 0.03 * en) * w).backward()
                pg2 += float(p.detach()) * w
                vl2 += float(vl.detach()) * w
                en2 += float(en.detach()) * w
                kl2 += float(kl.detach()) * w

            self.assertAlmostEqual(float(pg1.detach()), pg2, places=5)
            self.assertAlmostEqual(float(vl1.detach()), vl2, places=5)
            self.assertAlmostEqual(float(en1.detach()), en2, places=5)
            self.assertAlmostEqual(float(kl1.detach()), kl2, places=5)
            for p1, p2 in zip(m1.parameters(), m2.parameters()):
                self.assertLess((p1.grad - p2.grad).abs().max().item(), 1e-5)

    def test_uint8_pack_equivalence(self):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        arr_u8 = torch.randint(0, 21, (32, 56, 34), dtype=torch.uint8, device=dev)
        w1 = widen_planes(arr_u8)
        w2 = widen_planes(arr_u8[:16])
        self.assertTrue(torch.equal(w1[:16], w2))
        self.assertEqual(w1.dtype, torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fused_adam_parity_and_resume(self):
        torch.manual_seed(0)
        m1 = nn.Linear(16, 8).cuda()
        m2 = nn.Linear(16, 8).cuda()
        m2.load_state_dict(m1.state_dict())
        o1 = torch.optim.Adam(m1.parameters(), lr=1e-3, fused=False)
        o2 = torch.optim.Adam(m2.parameters(), lr=1e-3, fused=True)
        for _ in range(3):
            x = torch.randn(4, 16, device="cuda")
            (m1(x) ** 2).sum().backward()
            (m2(x) ** 2).sum().backward()
            o1.step(); o2.step()
            o1.zero_grad(set_to_none=True); o2.zero_grad(set_to_none=True)
        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            self.assertLess((p1 - p2).abs().max().item(), 1e-6)
        # Resume cross-compatibility
        m3 = nn.Linear(16, 8).cuda()
        o3 = torch.optim.Adam(m3.parameters(), lr=1e-3, fused=True)
        o3.load_state_dict(o1.state_dict())
        m4 = nn.Linear(16, 8).cuda()
        o4 = torch.optim.Adam(m4.parameters(), lr=1e-3, fused=False)
        o4.load_state_dict(o2.state_dict())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_compiled_ppo_loss_masked_grads(self):
        dev = torch.device("cuda")
        compiled = torch.compile(_ppo_terms_core, dynamic=True)
        for dt in (torch.float32, torch.bfloat16):
            lg, v, acts, old_lp, adv, rets, mask = self._make_batch(64, 83, dev)
            # Reconstruct leaf logits so masked_fill grad behaves cleanly
            l_base_e = torch.randn(64, 83, device=dev, dtype=dt, requires_grad=True)
            l_base_c = l_base_e.detach().clone().requires_grad_(True)
            v_e = v.detach().clone().requires_grad_(True)
            v_c = v.detach().clone().requires_grad_(True)
            pg_e, vl_e, en_e, kl_e = _ppo_terms_core(
                l_base_e.masked_fill(~mask, float("-inf")), v_e, acts, old_lp, adv, rets, 0.2)
            (pg_e + 0.5 * vl_e - 0.03 * en_e).backward()
            pg_c, vl_c, en_c, kl_c = compiled(
                l_base_c.masked_fill(~mask, float("-inf")), v_c, acts, old_lp, adv, rets, 0.2)
            (pg_c + 0.5 * vl_c - 0.03 * en_c).backward()
            self.assertTrue(torch.isfinite(l_base_c.grad).all())
            self.assertTrue(torch.isfinite(v_c.grad).all())
            self.assertLess((pg_e - pg_c).abs().item(), 1e-4)
            self.assertLess((vl_e - vl_c).abs().item(), 1e-4)
            self.assertLess((en_e - en_c).abs().item(), 1e-4)
            self.assertLess((kl_e - kl_c).abs().item(), 1e-4)
            self.assertLess((l_base_e.grad - l_base_c.grad).abs().max().item(), 1e-3)
            self.assertLess((v_e.grad - v_c.grad).abs().max().item(), 1e-4)


class TestMortal83Rollout(unittest.TestCase):
    def test_m83_masks_and_to_native_roundtrip(self):
        # Construct native masks with plain discard, riichi (plain & red5), and multi-kan
        M = np.zeros((3, 374), dtype=bool)
        called = np.array([-1, -1, -1], dtype=np.int64)
        # Row 0: plain discard 0m, 5m(red)
        M[0, _m46.DISCARD * 34 + 0] = True
        M[0, _m46.DISCARD0 * 34 + 4] = True
        # Row 1: riichi with plain 2m and red 5p (slot 13 -> red index 35 -> m83 slot 81)
        M[1, _m46.RIICHI * 34 + 1] = True
        M[1, _m46.RIICHI0 * 34 + 13] = True
        # Row 2: two kans (3m=2, 7s=24)
        M[2, _m46.KAN * 34 + 2] = True
        M[2, _m46.KAN * 34 + 24] = True

        M1 = _m46_first_mask(_m46, M, called, 83)
        self.assertEqual(M1.shape, (3, 83))
        self.assertFalse(M1[:, 46:].any())
        self.assertTrue(M1[0, 0] and M1[0, 34])
        self.assertTrue(M1[1, 37])
        self.assertTrue(M1[2, 42])

        s1 = np.array([0, 37, 42], dtype=np.int64)
        mode = _m46.follow_up_mode(s1, M)
        fu = np.nonzero(mode)[0]
        M2 = _m46_second_mask(_m46, M[fu], mode[fu], 83)
        self.assertEqual(M2.shape, (2, 83))
        # Row 1 (RIICHI_MODE): 0..45 False, 46+1=47 True, 46+35=81 True
        self.assertFalse(M2[0, :46].any())
        self.assertTrue(M2[0, 47])
        self.assertTrue(M2[0, 81])
        # Row 2 (KAN_MODE): 2 True, 24 True, 34..82 False
        self.assertTrue(M2[1, 2] and M2[1, 24])
        self.assertFalse(M2[1, 34:].any())

        # Round-trip to_native with red-5 riichi (slot 81 -> 35 -> RIICHI0*34 + 13)
        s2_a = np.array([-1, 81, 24], dtype=np.int64)
        nat_a = _m46_to_native(_m46, s1, s2_a, M, called, 83)
        nat_b = _m46.to_native(s1, np.array([-1, 35, 24], dtype=np.int64), M, called)
        self.assertTrue(np.array_equal(nat_a, nat_b))

    def test_collect_rust_m83_and_one_forward(self):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        net = DummyM83Net(bias_riichi=True).to(dev).eval()
        seeds = [900_000 + i for i in range(64)]
        for one_fwd in (False, True):
            torch.manual_seed(42)
            eps, res = collect_rust(
                net, len(seeds),
                {"games_per_worker": 64, "temperature": 1.0, "gamma": 0.995,
                 "m46_one_forward": one_fwd, "rollout_values": True},
                workers=1, seeds=seeds, device=dev,
            )
            self.assertEqual(len(res), 64)
            self.assertGreater(len(eps), 0)
            for e in eps:
                self.assertEqual(e["mask"].shape[1], 83)
                acts = e["actions"]
                mask = e["mask"]
                self.assertTrue(mask[np.arange(len(acts)), acts].all())
                self.assertEqual(len(e["values"]), len(acts))
                # Every riichi declaration row must be followed by a step-2 riichi slot in 46..82
                ri_rows = np.nonzero(acts == 37)[0]
                for ri in ri_rows:
                    self.assertLess(ri + 1, len(acts))
                    self.assertGreaterEqual(int(acts[ri + 1]), 46)
                    self.assertLess(int(acts[ri + 1]), 83)
                    self.assertFalse(mask[ri + 1, :46].any())
            self.assertGreater(collect_rust.last_m46["second_steps"], 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_stream_actor_m83_smoke(self):
        actor = DummyM83Net(bias_riichi=True).cuda().eval()
        lparams = list(actor.parameters()) + list(actor.buffers())
        mb = WeightMailbox(lparams)
        cfg = {"games_per_worker": 16, "temperature": 0.5, "gamma": 0.995,
               "m46_one_forward": True, "rollout_values": True, "bf16_rollout": False}
        sa = StreamActor(actor, mb, lambda: dict(cfg), dup_k=4, games_per_iter=16,
                         first_iter=1, k=16, chunk_games=8, block_games=16,
                         gamma=0.995, device="cuda", queue_size=2)
        sa.warmup(56, 29)
        sa.start()
        try:
            item = sa.get()
            self.assertEqual(item["n_games"], 8)
            self.assertTrue(all(e["mask"].shape[1] == 83 for e in item["episodes"]))
            mb.publish(lparams)
        finally:
            sa.stop()
            sa.join(timeout=15)


class TestTrainerCLISmoke(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cli_sync_async_stream(self):
        py = sys.executable
        base = [
            py, "scripts/train_dnn_ppo.py",
            "--arch", "convformer_m_v3r_m46", "--engine", "rust",
            "--workers", "1", "--games_per_worker", "64",
            "--dup_k", "4", "--games_per_iter", "64", "--total_games", "128",
            "--batch", "1024", "--grad_accum", "2", "--ppo_epochs", "1",
            "--gae_lambda", "0.95", "--rollout_values", "--m46_one_forward",
            "--bf16_rollout", "--amp_update", "--fast_trunk", "--compile_loss",
            "--fused_adam", "--uint8_pack", "--milestones", "128",
        ]
        for mode, extra in (
            ("sync", []),
            ("async", ["--async_rollout"]),
            ("stream", ["--stream_rollout", "--stream_chunk_games", "64", "--stream_block_games", "128"]),
        ):
            with tempfile.TemporaryDirectory() as d:
                cmd = base + ["--exp_dir", d] + extra
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                self.assertEqual(proc.returncode, 0, f"{mode} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
                log_path = os.path.join(d, "train_log.json")
                self.assertTrue(os.path.exists(log_path), f"{mode} missing train_log.json")
                with open(log_path) as f:
                    rows = json.load(f)
                self.assertGreaterEqual(len(rows), 1)
                self.assertFalse(os.path.exists(log_path + ".tmp"))

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9),
                         "Ada SM 8.9+ required for FP8")
    def test_cli_fp8_matched_and_guard(self):
        py = sys.executable
        base = [
            py, "scripts/train_dnn_ppo.py",
            "--arch", "convformer_m_v3r_m46", "--engine", "rust",
            "--workers", "1", "--games_per_worker", "64",
            "--dup_k", "4", "--games_per_iter", "128", "--total_games", "256",
            "--batch", "256", "--grad_accum", "1", "--ppo_epochs", "1",
            "--gae_lambda", "0.95", "--rollout_values", "--m46_one_forward",
            "--fast_trunk", "--compile", "--compile_loss", "--fused_adam", "--uint8_pack",
            "--fp8", "--ckpt_every", "99999",
        ]
        # Guard: mismatched precision must fail cleanly
        with tempfile.TemporaryDirectory() as d:
            p_no_bf = subprocess.run(base + ["--exp_dir", d, "--amp_update"], capture_output=True, text=True, timeout=60)
            self.assertNotEqual(p_no_bf.returncode, 0)
            p_no_amp = subprocess.run(base + ["--exp_dir", d, "--bf16_rollout"], capture_output=True, text=True, timeout=60)
            self.assertNotEqual(p_no_amp.returncode, 0)
        # Matched FP8+FP8 across sync, async, stream
        for mode, extra in (
            ("sync", []),
            ("async", ["--async_rollout"]),
            ("stream", ["--stream_rollout", "--stream_chunk_games", "64", "--stream_block_games", "256"]),
        ):
            with tempfile.TemporaryDirectory() as d:
                cmd = base + ["--exp_dir", d, "--bf16_rollout", "--amp_update"] + extra
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
                self.assertEqual(proc.returncode, 0, f"fp8 {mode} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
                self.assertIn("FP8 (delayed)", proc.stdout)
                import re
                _m = re.search(r"'go_max':\s*([0-9.eE+-]+)", proc.stdout)
                self.assertIsNotNone(_m, f"Missing go_max in stdout:\n{proc.stdout}")
                self.assertGreater(float(_m.group(1)), 0.0, f"Initial FP8 go_max must be > 0:\n{proc.stdout}")
                rows = json.load(open(os.path.join(d, "train_log.json")))
                self.assertGreaterEqual(len(rows), 1)
                for r in rows:
                    self.assertTrue(np.isfinite(r["approx_kl"]) and r["approx_kl"] < 0.05)

    def test_cli_cpu_threads_cap(self):
        with tempfile.TemporaryDirectory() as d:
            cmd = [
                sys.executable, "scripts/train_dnn_ppo.py",
                "--arch", "convformer_m_v3r_m46", "--engine", "rust",
                "--workers", "1", "--games_per_worker", "32",
                "--dup_k", "4", "--games_per_iter", "32", "--total_games", "32",
                "--batch", "256", "--ppo_epochs", "1", "--cpu_threads", "4",
                "--ckpt_every", "99999", "--exp_dir", d,
            ]
            env = dict(os.environ)
            env["RAYON_NUM_THREADS"] = "24"
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertIn("cpus=4 ", proc.stdout)
            self.assertIn("RAYON_NUM_THREADS=4", proc.stdout)


if __name__ == "__main__":
    unittest.main()
