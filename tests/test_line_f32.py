# -*- coding: utf-8 -*-
"""線F32 訓練更新六輪：np.bool_/字串數字嚴格型別、
計數上限（皆探測重現，base Step250）。"""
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


import anti_overfit as ao  # noqa: E402

NB = np.bool_(True)


class TestF32(unittest.TestCase):
    def test_lr_npbool_and_string(self):
        # 原 np.bool_(True) 繞過 bool 守衛變 MAX_LR
        self.assertEqual(sm.sanitize_lr(NB), sm.SANDBOX_LR)
        self.assertEqual(sm.sanitize_lr("0.001"), sm.SANDBOX_LR)
        self.assertEqual(sm.sanitize_lr(0.001), 0.001)
        self.assertEqual(brain.sanitize_lr(NB), brain.DEFAULT_LR)
        self.assertEqual(brain.sanitize_lr("0.001"),
                         brain.DEFAULT_LR)

    def test_planned_and_schedules_strict(self):
        # 原 batch=np.bool_ 變 1 使 steps 封頂 64 重播
        self.assertEqual(sm.planned_train_steps(512, NB), 4)
        self.assertEqual(sm.planned_train_steps("512", 128), 0)
        self.assertEqual(sm.guard_strength("5000"), 1.0)
        self.assertEqual(sm.guard_strength(5000), 0.71875)  # 線KY255下限退火
        self.assertEqual(sm.entropy_coef("5000"), 0.015)
        self.assertEqual(sm.explore_rate("5000"), 0.15)
        self.assertEqual(
            sm.model_batch_size_for_workers(True, batch_size=True),
            64)
        self.assertEqual(sm.model_batch_size_for_workers(8), 64)

    def test_awr_health_weighted_strict(self):
        _w, ess = sm.awr_weights([1, -1], beta=NB)
        _w2, ess2 = sm.awr_weights([1, -1])
        self.assertAlmostEqual(ess, ess2)
        self.assertFalse(sm.training_health({"entropy": NB})["ok"])
        self.assertTrue(sm.training_health({"entropy": 1.0})["ok"])
        rng = types.SimpleNamespace(random=lambda: 0.5)
        # 字串權重以 0 計：[0,1] 抽中 1；原解析 [100,1] 抽中 0
        self.assertEqual(
            sm.weighted_sample_indices(["100", 1], 1, rng=rng),
            [1])
        self.assertEqual(sm.weighted_sample_indices([1, 1], NB), [])

    def test_anti_overfit_strict_and_caps(self):
        self.assertEqual(ao.clamp_dropout(NB), 0.10)
        self.assertEqual(ao.clamp_weight_decay(NB), 1e-4)
        self.assertEqual(ao.clamp_dropout("0.2"), 0.10)
        self.assertEqual(
            ao.validation_interval(1000, val_every=1e308), 10 ** 9)
        self.assertEqual(
            ao.validation_interval(1000, val_every=NB), 125)
        self.assertEqual(ao.holdout_opponent_indices(10 ** 9), [])
        self.assertEqual(
            ao.holdout_opponent_indices(10, fraction=NB), [0, 5])
        e = ao.EarlyStopper(patience=1e308, min_delta=NB,
                            enabled="false")
        self.assertEqual(e.patience, 1000)
        self.assertEqual(e.min_delta, 0.02)
        self.assertFalse(e.enabled)
        # 原 np.bool_ 勝率捏造 100% 最佳紀錄
        r = ao.EarlyStopper().update(10, NB)
        self.assertFalse(r["is_best"])
        self.assertIsNone(r["best_winrate"])
        r = ao.EarlyStopper().update(10, "0.9")
        self.assertFalse(r["is_best"])

    def test_brain_update_helpers_strict(self):
        self.assertEqual(brain.gradient_updates_for_episode(80, NB),
                         10)  # 回退 auto，非 explicit=1
        self.assertEqual(brain.gradient_updates_for_episode(80, "4"),
                         10)
        self.assertEqual(brain.gradient_updates_for_episode(80, 4), 4)
        seen = []
        brain.clip_gradients(
            types.SimpleNamespace(parameters=lambda: []),
            max_norm=NB,
            clip_fn=lambda params, norm: seen.append(norm))
        self.assertEqual(seen, [brain.GRAD_CLIP_NORM])
        # min_ratio=np.bool_ 原變 1.0 衰減全失效
        lr_end = brain.lr_for_episode(1e-3, 100, 100, min_ratio=NB)
        self.assertAlmostEqual(lr_end, 1e-4)
        self.assertEqual(brain.temperature_for_step("40"), 1.0)
        self.assertAlmostEqual(brain.unvisited_q(NB, NB), -0.2)

    def test_checkpoint_episode_strict(self):
        model = types.SimpleNamespace(state_dict=lambda: {})
        for bad in (NB, "10", 10 ** 400, 1e308, -1, 1.5):
            with self.assertRaises(ValueError):
                brain.save_checkpoint(model, None, bad,
                                      weights_path="/tmp/x.pt")


if __name__ == "__main__":
    unittest.main()
