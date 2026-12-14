# -*- coding: utf-8 -*-
"""線F26 訓練更新四輪：bool/壞預設超參數、AWR/health/抽樣、
checkpoint episode 先驗證（皆探測重現，base Step244）。"""
import contextlib, math, os, sys, tempfile, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard",
           "rapidocr_onnxruntime"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
if "torch" not in sys.modules:
    _t = types.ModuleType("torch"); _nn = types.ModuleType("torch.nn")
    class _M:
        def __call__(self, *a, **k): raise NotImplementedError
        def to(self, d): return self
        def eval(self): return self
        def parameters(self): return []
    class _L:
        def __init__(self, *a, **k): pass
        def __call__(self, x): return x
    _nn.Module = _M; _nn.Sequential = _L; _nn.Linear = _L
    _nn.LayerNorm = _L; _nn.GELU = _L; _nn.Tanh = _L
    _f = types.ModuleType("torch.nn.functional")
    _f.gelu = lambda x: x; _f.softmax = lambda x, dim=-1: x
    _f.log_softmax = lambda x, dim=-1: x
    _f.mse_loss = lambda a, b: 0.0
    _nn.functional = _f; _t.nn = _nn; _t.Tensor = object
    _t.device = lambda n: n
    _t.cuda = types.SimpleNamespace(is_available=lambda: False)
    _t.no_grad = contextlib.nullcontext
    _t.from_numpy = lambda a: a
    _t.tensor = lambda a, device=None: a
    _t.optim = types.SimpleNamespace(AdamW=lambda *a, **k:
        types.SimpleNamespace(zero_grad=lambda: None,
                              step=lambda: None))
    _t.load = lambda *a, **k: {}; _t.save = lambda *a, **k: None
    sys.modules.setdefault("torch", _t)
    sys.modules.setdefault("torch.nn", _nn)
    sys.modules.setdefault("torch.nn.functional", _f)
_qw = types.ModuleType("PyQt6.QtWidgets")
_qw.QApplication = object; _qw.QWidget = object
_q = types.ModuleType("PyQt6"); _q.QtWidgets = _qw
sys.modules.setdefault("PyQt6", _q)
sys.modules.setdefault("PyQt6.QtWidgets", _qw)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "sv_ai_v2"))
import numpy as np  # noqa: E402
import shared_model as sm  # noqa: E402
from anti_overfit import (clamp_dropout, clamp_weight_decay,  # noqa
                          holdout_opponent_indices,
                          validation_interval)
import module_4_brain as brain  # noqa: E402


class TestF26(unittest.TestCase):
    def test_bool_lr_not_max(self):
        self.assertEqual(sm.sanitize_lr(True), sm.SANDBOX_LR)
        self.assertEqual(sm.sanitize_lr(0, default=True),
                         sm.SANDBOX_LR)
        self.assertEqual(brain.sanitize_lr(True), brain.DEFAULT_LR)
        for bad in (float("nan"), "x", -1, True):
            self.assertEqual(brain.sanitize_lr(0, default=bad),
                             brain.DEFAULT_LR, bad)
        self.assertEqual(brain.sanitize_lr(0, default=5),
                         brain.MAX_LR)
        self.assertEqual(brain.sanitize_lr(1e-3), 1e-3)

    def test_planned_steps_bool_batch(self):
        # 原 batch=True -> 1 -> steps 封頂 64 重播舊 buffer
        self.assertEqual(sm.planned_train_steps(512, True), 4)
        self.assertEqual(sm.planned_train_steps(True, 128), 0)
        self.assertEqual(sm.planned_train_steps(512, 128), 4)

    def test_awr_bad_advantages_uniform(self):
        for bad in (["a", "b"], "abc", [True, False]):
            w, ess = sm.awr_weights(bad)
            self.assertTrue(np.allclose(w, 1.0), bad)
            self.assertAlmostEqual(ess, 1.0)
        w, _ = sm.awr_weights([1, -1], beta=True, w_max=True)
        w2, _ = sm.awr_weights([1, -1])
        self.assertTrue(np.allclose(w, w2))

    def test_health_bool_not_healthy(self):
        h = sm.training_health(
            {"entropy": True, "param_delta": True,
             "awr_ess": True}, value_ev=True)
        self.assertFalse(h["ok"])
        self.assertGreaterEqual(len(h["alerts"]), 3)
        h2 = sm.training_health({"entropy": 1.0,
                                 "param_delta": 0.1}, value_ev=0.5)
        self.assertTrue(h2["ok"], h2)

    def test_weighted_sample_bad_inputs(self):
        self.assertEqual(sm.weighted_sample_indices("abc", 2), [])
        self.assertEqual(sm.weighted_sample_indices({"a": 1}, 1), [])
        self.assertEqual(sm.weighted_sample_indices(123, 1), [])
        self.assertEqual(sm.weighted_sample_indices([1, 1], True), [])
        class R:
            def __init__(self, v): self.v = v
            def random(self): return self.v
        for v in ("x", None, float("nan"), -0.5, 2.0, True):
            idx = sm.weighted_sample_indices([2, 2, 2], 2, rng=R(v))
            self.assertEqual(len(idx), 2, v)

    def test_anti_overfit_bool_and_bad(self):
        self.assertEqual(clamp_dropout(True), 0.10)
        self.assertEqual(clamp_weight_decay(True), 1e-4)
        self.assertEqual(clamp_dropout(0.2), 0.2)
        self.assertEqual(validation_interval(400, True), 50)
        self.assertEqual(validation_interval(400, float("inf")), 50)
        self.assertEqual(validation_interval(float("nan")), 5)
        self.assertEqual(validation_interval("x"), 5)
        self.assertEqual(holdout_opponent_indices("x"), [])
        self.assertEqual(len(holdout_opponent_indices(10, True)), 2)

    def test_brain_schedule_bool(self):
        # min_ratio=True 原衰減全失效
        self.assertLess(brain.lr_for_episode(
            1e-3, 100, 100, min_ratio=True), 2e-4)
        model = types.SimpleNamespace(parameters=lambda: [])
        seen = []
        brain.clip_gradients(model, False,
                             clip_fn=lambda p, m: seen.append(m))
        self.assertEqual(seen, [brain.GRAD_CLIP_NORM])
        seen.clear()
        self.assertIsNone(brain.clip_gradients(
            model, 0, clip_fn=lambda p, m: seen.append(m)))
        self.assertEqual(seen, [])

    def test_checkpoint_episode_validated_first(self):
        loaded = []
        model = types.SimpleNamespace(
            state_dict=lambda: {"w": 1},
            load_state_dict=lambda s: loaded.append(s))
        opt = types.SimpleNamespace(
            state_dict=lambda: {"lr": 1},
            load_state_dict=lambda s: loaded.append(s))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.pt")
            ckpt = brain.checkpoint_path(path)
            open(ckpt, "w").close()
            orig_load = brain.torch.load
            try:
                for bad_ep in ("x", -3, True, float("nan"), None):
                    loaded.clear()
                    brain.torch.load = lambda *a, **k: {
                        "model": {"w": 2}, "optimizer": {"lr": 2},
                        "episode": bad_ep}
                    # _state_dict_mismatch 需真 tensor shape；
                    # 以 stub 繞過形狀比對只驗 episode 路徑
                    orig_mm = brain._state_dict_mismatch
                    brain._state_dict_mismatch = lambda m, s: None
                    try:
                        self.assertEqual(
                            brain.load_checkpoint(model, opt, path), 0)
                    finally:
                        brain._state_dict_mismatch = orig_mm
                    self.assertEqual(loaded, [], bad_ep)
                brain.torch.load = lambda *a, **k: {
                    "model": {"w": 2}, "optimizer": None,
                    "episode": 7}
                orig_mm = brain._state_dict_mismatch
                brain._state_dict_mismatch = lambda m, s: None
                try:
                    self.assertEqual(
                        brain.load_checkpoint(model, opt, path), 7)
                finally:
                    brain._state_dict_mismatch = orig_mm
            finally:
                brain.torch.load = orig_load

    def test_save_checkpoint_bad_episode_no_write(self):
        model = types.SimpleNamespace(state_dict=lambda: {"w": 1})
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.pt")
            for bad in (True, -1, "x", 1.5):
                with self.assertRaises(ValueError):
                    brain.save_checkpoint(model, None, bad, path)
                self.assertFalse(os.path.exists(path), bad)
            saved = []
            orig_save = brain.torch.save
            def _fake_save(payload, tmp):
                saved.append(tmp)
                with open(tmp, "w") as fh:
                    fh.write("x")
            brain.torch.save = _fake_save
            try:
                brain.save_checkpoint(model, None, 3, path)
            finally:
                brain.torch.save = orig_save
            self.assertTrue(os.path.exists(path))
            self.assertTrue(os.path.exists(
                brain.checkpoint_path(path)))
            # tmp 已清理（唯一名不殘留）
            self.assertEqual(
                [f for f in os.listdir(d) if ".tmp" in f], [])


if __name__ == "__main__":
    unittest.main()
