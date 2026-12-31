"""Weight-free compatibility checks. No server, workflow, model or network required."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from backend import ada_fp8 as fast, auto_accel, clip_attention, local_runtime, memory, weights
import download
import isolated_encode

ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device("cuda:0")


class Registration(unittest.TestCase):
    def test_empty_models_and_example_interfaces(self):
        spec = importlib.util.spec_from_file_location("wf_test", ROOT / "__init__.py")
        plugin = importlib.util.module_from_spec(spec)
        with tempfile.TemporaryDirectory() as tmp:
            paths = SimpleNamespace(models_dir=tmp, get_folder_paths=lambda name: [],
                                    get_filename_list=lambda name: [])
            with patch.dict(sys.modules, {spec.name: plugin, "folder_paths": paths}):
                spec.loader.exec_module(plugin)
                classes = plugin.NODE_CLASS_MAPPINGS
                self.assertEqual(len(classes), 11)
                self.assertEqual(classes.keys(), plugin.NODE_DISPLAY_NAME_MAPPINGS.keys())
                inputs = {name: cls.INPUT_TYPES() for name, cls in classes.items()}
                graph = json.loads((ROOT / "example_workflows/WF-MAGI2.json").read_text("utf-8"))
                nodes = [n for n in graph["nodes"] if n["type"].startswith("WFMAGI2")]
                self.assertEqual(len(nodes), 8)
                for node in nodes:
                    name = node["type"]
                    sockets = inputs[name]["required"] | inputs[name].get("optional", {})
                    for item in node.get("inputs", []):
                        self.assertEqual(sockets[item["name"]][0], item["type"])
                    for i, item in enumerate(node.get("outputs", [])):
                        self.assertEqual(classes[name].RETURN_TYPES[i], item["type"])
        for file in ("wf_magi2.js", "graph.js", "controls.js", "materials.js", "wf.css"):
            self.assertTrue((ROOT / plugin.WEB_DIRECTORY / file).is_file())

    @unittest.skipUnless(sys.platform == "linux", "Linux symlinks")
    def test_sibling_checkout_and_link_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            app = Path(tmp) / "ComfyUI"
            link = app / "custom_nodes" / repo.name
            link.parent.mkdir(parents=True)
            link.symlink_to(repo, target_is_directory=True)
            for entry in (repo, link):
                with patch.object(download, "__file__", str(entry / "download.py")):
                    self.assertEqual(download.default_models_dir(), app / "models/magi2")

    @unittest.skipUnless(local_runtime.linux_arm64(), "Linux ARM64 wheel selection")
    def test_bad_wheel_and_missing_package(self):
        with self.assertRaises(ImportError):
            local_runtime.check_linux_wheels(["tokenizers-0.23.1-cp310-abi3-win_amd64.whl"])
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, XDG_CACHE_HOME=tmp):
            vendor = Path(tmp) / "vendor"
            vendor.mkdir()
            (vendor / "wheels.json").write_bytes((ROOT / "vendor/wheels.json").read_bytes())
            with patch.object(local_runtime, "VENDOR", vendor):
                with self.assertRaisesRegex(ImportError, "fetch_wheels.py"):
                    local_runtime.private_site(local_runtime.LINUX_TEXT)
                name = next(iter(json.loads((vendor / "wheels.json").read_text())[local_runtime.LINUX_TEXT]))
                (vendor / name).write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "Damaged"):
                    local_runtime.private_site(local_runtime.LINUX_TEXT)
            self.assertFalse(list(Path(tmp).rglob(".complete")))

    def test_worker_rejects_incompatible_versions(self):
        for versions, bad in ((["4.57.6"], "transformers"), (["5.17.0", "0.18.0"], "gguf")):
            with patch.dict(os.environ), patch.object(sys, "path", sys.path.copy()), \
                 patch.object(local_runtime, "windows_x64", return_value=False), \
                 patch.object(local_runtime, "private_site", return_value=ROOT), \
                 patch("importlib.metadata.version", side_effect=versions):
                with self.assertRaisesRegex(RuntimeError, bad):
                    isolated_encode._worker_runtime()


class SharedMemory(unittest.TestCase):
    def test_joint_budget_and_user_limits(self):
        # 94 GiB minus 26 for host/IO and 8 for activations leaves 60.
        for ram, vram in ((-1, -1), (48, 48), (0, -1), (-1, 0), (0, 0), (10, 20)):
            with self.subTest(ram=ram, vram=vram):
                options = memory.requested_limits(ram=ram, vram=vram)
                plan = memory.fit_limits(options, 1024, 94, 94, shared=True)
                self.assertLessEqual(plan.ram_cache_gb + plan.vram_cache_gb, 60)
                self.assertLessEqual(plan.ram_cache_gb, options.ram_cache_gb)
                self.assertLessEqual(plan.vram_cache_gb, options.vram_cache_gb)
                if ram == vram == 48:
                    self.assertEqual((plan.ram_cache_gb, plan.vram_cache_gb), (12, 48))
        normal = memory.fit_limits(memory.requested_limits(ram=48, vram=48), 1024, 94, 94)
        self.assertEqual((normal.ram_cache_gb, normal.vram_cache_gb), (48, 48))

    def test_low_memory_and_allocator_cap(self):
        options = memory.requested_limits()
        low = memory.fit_limits(options, 80000, 10, 95, shared=True)
        self.assertEqual((low.ram_cache_gb, low.vram_cache_gb), (0, 0))
        cap = memory.fit_limits(options, 1024, 94, 16, shared=True)
        self.assertLessEqual(cap.vram_cache_gb, 8)
        self.assertLessEqual(cap.ram_cache_gb + cap.vram_cache_gb, 60)

    @patch.object(memory, "integrated_cuda", return_value=True)
    @patch.object(memory, "turing", return_value=False)
    @patch.object(torch.cuda, "is_available", return_value=False)
    @patch.object(memory, "_cuda_headroom", return_value=64 * weights._GIB)
    def test_retained_and_tiles(self, *_):
        session = Mock()
        session.retained_gib.return_value = (10, 20)
        session.retained_budget.return_value = (48, 48)
        options = memory.requested_limits()
        with patch.object(memory, "_available_ram", return_value=64 * weights._GIB):
            plan = memory.plan_clip(options, 1024, DEVICE, session)
            # 64 free + 30 retained - 26 host - 8 activations - 4 retained margin.
            self.assertEqual(plan.vram_cache_gb + plan.ram_cache_gb, 56)
            tiled = memory.plan_clip(memory.replace(options, residual_offload=True), 32768, DEVICE)
            self.assertEqual(tiled.vram_cache_gb, 0)
            self.assertLess(tiled.ram_cache_gb, 64 - 26 - 8)
        with patch.object(memory, "_available_ram", return_value=weights._GIB):
            with self.assertRaises(MemoryError):
                memory.plan_clip(memory.replace(options, residual_offload=True), 32768, DEVICE)

    def test_pressure_stops_cache_growth(self):
        with patch.object(weights, "integrated_cuda", return_value=True), \
             patch.object(weights, "_cuda_headroom", return_value=80 * weights._GIB), \
             patch.object(weights, "_host_headroom", return_value=0):
            cache = weights.HostCache(8, 8, DEVICE)
            tensor = torch.empty(2**20, dtype=torch.uint8)
            self.assertIs(cache.get(Mock(get_tensor=lambda k: tensor), "key"), tensor)
            self.assertTrue(cache.frozen)
            self.assertEqual(cache.used_gib(), (0, 0))

    @unittest.skipUnless(sys.platform == "linux", "Linux I/O")
    def test_linux_io(self):
        with tempfile.TemporaryFile() as f:
            f.write(bytes(range(64)))
            f.flush()
            buf = torch.empty(17, dtype=torch.uint8)
            weights._pread_exact(f.fileno(), buf.data_ptr(), buf.nbytes, 5)
            self.assertEqual(buf.tolist(), list(range(5, 22)))
            with self.assertRaises(OSError):
                weights._pread_exact(f.fileno(), buf.data_ptr(), buf.nbytes, 60)
        for io in ("auto", "nvme_dynamic"):
            with auto_accel.clip_options(weights.Swap(), DEVICE, (1, 8, 8), 64, 3, False, False,
                                         expert_io=io, expand_cache=True, attention_mode="nodes",
                                         tile_720p=False) as options:
                self.assertEqual(options.expert_stats.io.mode, "standard")
                self.assertFalse(options.expert_stats.io.enabled)


class ConvRotProbe(unittest.TestCase):
    def setUp(self):
        fast._supported.cache_clear()
        self.addCleanup(fast._supported.cache_clear)
        self.enterContext(patch.dict(os.environ, WF_MAGI2_ADA_FP8="1"))
        self.arch = self.enterContext(patch.object(fast, "_arch", return_value=(12, 1)))
        self.run = self.enterContext(patch.object(subprocess, "run"))
        self.enterContext(patch.object(fast, "triton", SimpleNamespace(__version__="test")))
        self.enterContext(patch.object(fast, "tl", SimpleNamespace(float8e4nv=True), create=True))

    def result(self, **kw):
        data = dict(arch=[12, 1], device=0, torch=str(torch.__version__), triton="test",
                    passed={"dense FP8": .01, "QK-RoPE": .0001}, failed={"MoE FP8": "ValueError"})
        data.update(kw)
        self.run.return_value = subprocess.CompletedProcess([], 0, json.dumps(data).encode(), b"")

    def test_partial_result_and_once_per_device(self):
        self.result()
        self.assertTrue(fast.enabled(DEVICE, "dense FP8"))
        self.assertTrue(fast.enabled(DEVICE, "QK-RoPE"))
        self.assertFalse(fast.enabled(DEVICE, "MoE FP8"))
        self.run.assert_called_once()
        self.assertFalse(fast.enabled(torch.device("cuda:1"), "dense FP8"))
        self.assertEqual(self.run.call_count, 2)

    def test_fail_closed(self):
        for kwargs in (dict(arch=[12, 0]), dict(device=1), dict(torch="wrong"), dict(triton="wrong"),
                       dict(failed={}), dict(failed={"dense FP8": "conflict", "MoE FP8": "bad"})):
            self.result(**kwargs)
            with self.assertRaises(RuntimeError):
                fast._probe_blackwell(DEVICE)
        self.run.return_value = subprocess.CompletedProcess([], -11, b"", b"crashed")
        self.assertFalse(fast.prepare(DEVICE))
        for err in (subprocess.TimeoutExpired("check", 120), OSError("exit")):
            fast._supported.cache_clear()
            self.run.side_effect = err
            self.assertFalse(fast.prepare(DEVICE))

    def test_off_and_other_architectures(self):
        with patch.dict(os.environ, WF_MAGI2_ADA_FP8="0"):
            self.assertFalse(fast.prepare(DEVICE))
        self.assertIsNone(fast.dense_weight(SimpleNamespace(fmt="bf16"), 0, 512, DEVICE))
        self.arch.return_value = (8, 9)
        self.assertEqual(fast.prepare(DEVICE), fast._FEATURES)
        self.run.assert_not_called()
        fast._supported.cache_clear()
        self.arch.return_value = (12, 0)
        self.result(arch=[12, 0])
        self.assertTrue(fast.enabled(DEVICE, "dense FP8"))

    def test_linux_lazy_probe_without_windows_reader(self):
        self.result()
        for retained in (False, True):
            with auto_accel.clip_options(weights.Swap(), DEVICE, (1, 8, 8), 64, 3, False, retained,
                                         expert_io="standard", expand_cache=False, attention_mode="native",
                                         tile_720p=False) as options:
                if not retained:
                    self.assertFalse(options.expert_stats.io.enabled)
                    self.run.assert_not_called()
                else:
                    self.assertIsNone(options.expert_stats)
                self.assertTrue(fast.enabled(DEVICE, "QK-RoPE"))
                self.assertFalse(fast.enabled(DEVICE, "MoE FP8"))
        self.run.assert_called_once()

    def test_runtime_failure_is_local_to_one_feature(self):
        self.result(failed={}, passed=dict.fromkeys(fast._FEATURES, .0001))
        with patch.object(fast, "_DISABLED", set()):
            fast._disable(DEVICE, "MoE FP8", ValueError("test"))
            self.assertFalse(fast.enabled(DEVICE, "MoE FP8"))
            self.assertTrue(fast.enabled(DEVICE, "dense FP8"))
            with self.assertRaisesRegex(RuntimeError, "illegal memory access"):
                fast._disable(DEVICE, "dense FP8", RuntimeError("CUDA error: illegal memory access"))


class Attention(unittest.TestCase):
    def test_selection(self):
        def available(mode, device):
            if mode == "sol":
                return lambda: None
            raise ImportError("SAGE missing")
        def select(tokens, steps):
            return auto_accel.linked_attention(DEVICE, tokens, steps, sage=True, sol=True)
        with patch.object(auto_accel, "fast_arch", return_value="sm121"), \
             patch.object(clip_attention, "kernel", side_effect=available) as op:
            self.assertEqual(select(12287, 3), "native")
            op.assert_not_called()
            self.assertEqual(select(12288, 2), "native")
            self.assertEqual(select(12288, 3), "sol")
            op.side_effect = ImportError("missing")
            self.assertEqual(select(12288, 3), "native")
            op.side_effect = RuntimeError("CUDA error: device-side assert triggered")
            with self.assertRaisesRegex(RuntimeError, "device-side assert"):
                select(12288, 3)

    def test_sol_runs_only_in_middle(self):
        attention = clip_attention.ClipAttention("sol", (1, 1, 1), False, 3)
        q = torch.zeros(1, 64, 8)
        k = v = torch.zeros(1, 8, 8)
        attention.order = torch.tensor([0])
        attention.video = 1
        ready = attention._ready
        with patch.object(clip_attention, "sol_group", side_effect=lambda op, x, *a: x + 1), \
             patch.object(clip_attention, "attention_with_sinks", side_effect=lambda x, *a, **kw: x), \
             patch.object(attention, "_ready", side_effect=lambda *a: attention.step == 2 or ready(*a)):
            for step in (1, 2, 3):
                attention.begin_step()
                y = attention(q.clone(), k, v, torch.zeros(64), 1)
                self.assertTrue((y == int(step == 2)).all())
        self.assertEqual((attention.used, attention.dense), (1, 2))

    def test_cached_or_lora_selects_native(self):
        for retained, lora in ((True, None), (False, object())):
            swap = weights.Swap(sage_fp8=True, sol=True, dmd2=lora)
            with auto_accel.clip_options(swap, DEVICE, (1, 8, 8), 12288, 3, False, retained,
                                         expert_io="auto", expand_cache=True, attention_mode="nodes",
                                         tile_720p=False) as options:
                self.assertIsNone(options.attention_fn)
                self.assertTrue(options.fast_grouped_mm)

    def test_partial_fallback_and_device_fault(self):
        att = clip_attention.ClipAttention("sage_fp8", (1, 1, 1), False, 3)
        q = torch.zeros(2, 64, 8)
        k = v = torch.zeros(2, 8, 8)
        with patch.object(att, "_ready", return_value=True), \
             patch.object(clip_attention, "sage_group", side_effect=[torch.ones(2, 8, 8), ImportError()]), \
             patch.object(clip_attention, "attention_with_sinks", side_effect=lambda q, *a: q + 2) as native:
            out = att(q, k, v, torch.zeros(64), 2)
            self.assertTrue((out[:, :8] == 1).all())
            self.assertTrue((out[:, 8:] == 2).all())
            self.assertEqual(native.call_count, 7)
        with patch.object(att, "_ready", side_effect=RuntimeError("CUDA error: illegal memory access")):
            with self.assertRaisesRegex(RuntimeError, "illegal memory access"):
                att(q, k, v, torch.zeros(64), 2)
