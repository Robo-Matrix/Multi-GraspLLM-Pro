"""Run with GRASP_HILBERT_TRITON=1 python -m unittest discover -s tests."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from graspllm.model.grasp_modules import VLADiTBlock
from graspllm.model.pointbert.misc import fps
from graspllm.model.utonia.model import SerializedAttention
from graspllm.model.utonia.serialization import hilbert
from graspllm.model.utonia.structure import Point
from graspllm.train.grasp_trainer import GraspLLMTrainer


class GraspComputeTests(unittest.TestCase):
    def test_geometry_keeps_input_precision(self):
        trainer = object.__new__(GraspLLMTrainer)
        trainer.args = SimpleNamespace(device=torch.device("cpu"))
        trainer.is_deepspeed_enabled = True
        trainer.accelerator = SimpleNamespace(state=SimpleNamespace(
            deepspeed_plugin=SimpleNamespace(hf_ds_config=SimpleNamespace(dtype=lambda: torch.bfloat16))
        ))
        pc = torch.randn(2, 32, 6)
        pose = torch.randn(9)
        batch = trainer._prepare_input(dict(point_clouds=pc, grasp_poses=[pose, None], labels=torch.arange(2)))
        torch.testing.assert_close(batch["point_clouds"], pc, rtol=0, atol=0)
        torch.testing.assert_close(batch["grasp_poses"][0], pose, rtol=0, atol=0)
        self.assertIsNone(batch["grasp_poses"][1])
        self.assertEqual(batch["labels"].dtype, torch.long)

    def test_serialization_padding(self):
        # Short, partial and exact patches in a single batch.
        point = Point(offset=torch.tensor([2, 7, 15]))
        pad, unpad, cu = SerializedAttention.get_padding_and_inverse(SimpleNamespace(patch_size=4), point)
        self.assertEqual(pad.tolist(), list(range(7)) + [3, 4, 5] + list(range(7, 15)))
        self.assertEqual(cu.tolist(), [0, 2, 6, 10, 14, 18])
        self.assertEqual(cu.dtype, torch.int32)
        self.assertTrue(torch.equal(pad[unpad], torch.arange(15)))

    def test_shared_kv_matches_repeated_context(self):
        torch.manual_seed(123)
        block = VLADiTBlock(32, 4, 64, is_cross=True)
        b, r = 3, 4
        x = torch.randn(b * r, 7, 32, requires_grad=True)
        t = torch.randn(b * r, 32, requires_grad=True)
        context = torch.randn(b, 11, 32, requires_grad=True)
        mask = torch.arange(11)[None, :] >= torch.arange(b)[:, None]
        target = torch.randn_like(x)
        inputs = (x, t, context, *block.parameters())
        ref = block(x, t, context.repeat(r, 1, 1), mask.repeat(r, 1))
        out = block(x, t, context, mask)
        torch.testing.assert_close(out, ref)
        for a, b_grad in zip(torch.autograd.grad(out, inputs, target), torch.autograd.grad(ref, inputs, target)):
            torch.testing.assert_close(a, b_grad, rtol=1e-4, atol=2e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.no_grad()
    def test_fps_graph_replay(self):
        for seed in range(3):
            xyz = torch.randn(4, 1024, 6, device="cuda")[..., :3]
            with patch.dict(os.environ, GRASP_FPS_GRAPH="0"):
                torch.cuda.manual_seed(seed)
                ref = fps(xyz, 64)
                rng = torch.cuda.get_rng_state()
            with patch.dict(os.environ, GRASP_FPS_GRAPH="1"):
                torch.cuda.manual_seed(seed)
                self.assertTrue(torch.equal(fps(xyz, 64), ref))
                self.assertTrue(torch.equal(torch.cuda.get_rng_state(), rng))

    @unittest.skipUnless(torch.cuda.is_available() and hilbert._hilbert3d_kernel is not None,
                         "requires CUDA and GRASP_HILBERT_TRITON=1")
    def test_hilbert_integer_codes(self):
        for depth in range(1, 17):
            for dtype in (torch.int32, torch.int64):
                coords = torch.randint(0, 1 << depth, (513, 4), device="cuda", dtype=dtype)[:, 1:]
                with patch.object(hilbert, "_hilbert3d_kernel", None):
                    ref = hilbert.encode(coords, 3, depth)
                self.assertTrue(torch.equal(hilbert.encode(coords, 3, depth), ref))
