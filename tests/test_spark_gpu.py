"""Small GB10 checks using synthetic tensors only, without loading a workflow."""
import tempfile
from types import SimpleNamespace
import unittest

import torch

from backend import ada_fp8 as fast, allow_pinned_memory, auto_accel, clip_attention, grouped, weights
from backend.attention import attention_with_sinks
from backend.magi2 import apply_rope

DEVICE = torch.device("cuda:0")


def packed(rows, width, *prefix):
    data = torch.randint(-128, 128, (*prefix, rows, width // 2), dtype=torch.int8, device=DEVICE)
    scale = torch.full((*prefix, rows), .01, device=DEVICE)
    return data, scale


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (12, 1), "GB10")
class SparkKernels(unittest.TestCase):
    def setUp(self):
        torch.cuda.manual_seed(42)

    def test_pageable_staging_and_group_table(self):
        self.assertFalse(allow_pinned_memory(DEVICE))
        stage = weights.PinnedStaging()
        self.addCleanup(stage.clear)
        stream = torch.cuda.Stream(device=DEVICE)
        with tempfile.TemporaryFile() as f:
            f.write(bytes(range(128)))
            f.flush()
            data = torch.zeros(16, dtype=torch.uint8)
            for start in (4, 32, 51):
                out, event = stage.stage_to([[data]], DEVICE, stream,
                                            file_specs=[[("test", start, 16)]], fds={"test": f.fileno()})
                event.synchronize()
                self.assertEqual(out[0][0].tolist(), list(range(start, start + 16)))
        self.assertTrue(all(not buf.is_pinned() for buf in stage._slabs))
        self.assertEqual(grouped.prepare_groups([3, 5]).device_table(DEVICE).tolist(), [[0, 3, 0], [3, 8, 1]])

    def test_dense_entry(self):
        if "dense FP8" not in fast.prepare(DEVICE):
            self.skipTest("dense FP8 disabled by probe or environment")
        data = packed(512, 512)
        matrix = SimpleNamespace(fmt="convrot_w4a4", shape=(512, 512), read=lambda a, b: data)
        x = torch.randn(17, 512, device=DEVICE, dtype=torch.bfloat16)
        with fast.step_counts(DEVICE) as counts:
            w = fast.dense_weight(matrix, 0, 512, DEVICE)
            self.assertIsNotNone(w)
            y = fast.linear(x, w)
        self.assertEqual(counts, {"dense FP8": 1})
        ref = x.float() @ weights.unpack(matrix.fmt, data).float().T
        self.assertLess(((y.float() - ref).norm(dim=1) / ref.norm(dim=1)).max().item(), .05)

    def test_moe_entry(self):
        if "MoE FP8" not in fast.prepare(DEVICE):
            self.skipTest("MoE FP8 disabled by probe or environment")
        x = torch.randn(16, 512, device=DEVICE, dtype=torch.bfloat16)
        gate = SimpleNamespace(fmt="convrot_w4a4", shape=(2, 4096, 512))
        down = SimpleNamespace(fmt=gate.fmt, shape=(2, 512, 2048))
        self.assertFalse(fast.can_group(x, gate, down, False))
        self.assertTrue(fast.can_group(x, gate, down, True))
        idx = torch.arange(16, device=DEVICE)
        acc = torch.zeros_like(x, dtype=torch.float32)
        with fast.step_counts(DEVICE) as counts:
            head = fast.rotate_fp8_rows(x)
            self.assertIsNotNone(head)
            ok = fast.expert_chunk(head, packed(4096, 512, 2), packed(512, 2048, 2),
                                   grouped.prepare_groups([7, 9]), idx, torch.ones(16, device=DEVICE), acc)
        self.assertTrue(ok)
        self.assertEqual(counts, {"MoE FP8": 1})
        self.assertTrue(acc.isfinite().all() and acc.abs().max() > 0)

    def test_qk_entry(self):
        if "QK-RoPE" not in fast.prepare(DEVICE):
            self.skipTest("QK-RoPE disabled by probe or environment")
        raw = torch.randn(17, 10240, device=DEVICE, dtype=torch.bfloat16)
        norm = SimpleNamespace(eps=1e-6, num_modality=1, weight=torch.ones(128, device=DEVICE))
        layer = SimpleNamespace(num_heads_q=64, num_heads_kv=8, head_dim=128, q_norm=norm, k_norm=norm,
                                linear_qkv=SimpleNamespace(matrix=SimpleNamespace(fmt="convrot_w4a4")))
        angles = torch.randn(17, 48, device=DEVICE)
        rope = torch.cat((angles.sin(), angles.cos()), -1)
        q, k, v = [raw.new_empty((17, h, 128)) for h in (64, 8, 8)]
        with fast.step_counts(DEVICE) as counts:
            self.assertTrue(fast.fast_qk_norm_rope(raw, layer, 0, rope, None, 0, q, k, v))
        self.assertEqual(counts, {"QK-RoPE": 1})
        qr, kr, vr = raw.split((8192, 1024, 1024), -1)
        for src, result in ((qr, q), (kr, k)):
            ref = src.float().view_as(result)
            ref = apply_rope(ref * torch.rsqrt(ref.square().mean(-1, keepdim=True) + norm.eps), rope)
            self.assertLess(((result.float() - ref).norm() / ref.float().norm()).item(), .001)
        self.assertTrue(torch.equal(v, vr.view_as(v)))

    def test_attention(self):
        mode = auto_accel.linked_attention(DEVICE, 12288, 3, sage=True, sol=True)
        q, k, v = [torch.randn(512, h, 128, device=DEVICE, dtype=torch.bfloat16) for h in (2, 1, 1)]
        sinks = torch.zeros(2, device=DEVICE)
        outputs = [attention_with_sinks(q, k, v, sinks, 512)]
        if "sage" in mode:
            op = clip_attention.kernel(mode.removesuffix("_sol"), DEVICE)
            outputs.append(clip_attention.sage_group(op, q, k, v, sinks))
        if "sol" in mode:
            op = clip_attention.kernel("sol", DEVICE)
            self.assertGreater(clip_attention.extra_bytes("sol", 512, 2, DEVICE), 0)
            outputs.append(clip_attention.sol_group(op, q, k, v, sinks, torch.arange(512, device=DEVICE), 384, .8))
        for result in outputs:
            self.assertEqual((result.shape, result.dtype, result.device), (q.shape, q.dtype, q.device))
            self.assertTrue(result.isfinite().all())
        if mode == "native":
            self.skipTest("native passed, no optional attention backend")
