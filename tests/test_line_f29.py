# -*- coding: utf-8 -*-
"""線F29 訓練更新五輪：防過擬合超參數/早停、guard/rng、
train state 非有限、進度格式（皆探測重現，base Step246）。"""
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


class TestF29(unittest.TestCase):
    def test_clamp_inf_defaults(self):
        for bad in (float("inf"), float("-inf")):
            self.assertEqual(ao.clamp_dropout(bad),
                             ao.DEFAULT_DROPOUT_RATE)
            self.assertEqual(ao.clamp_weight_decay(bad),
                             ao.DEFAULT_WEIGHT_DECAY)
        self.assertEqual(ao.clamp_dropout(9), 0.5)
        self.assertEqual(ao.clamp_weight_decay(9), 0.1)

    def test_early_stopper_bad_hyperparams(self):
        for bad in ("x", float("inf"), True, None):
            s = ao.EarlyStopper(patience=bad, min_delta=bad)
            self.assertEqual(s.patience,
                             ao.DEFAULT_EARLY_STOP_PATIENCE, bad)
            self.assertEqual(s.min_delta,
                             ao.DEFAULT_EARLY_STOP_MIN_DELTA, bad)
        s = ao.EarlyStopper(patience=2, min_delta=0.05)
        self.assertEqual((s.patience, s.min_delta), (2, 0.05))

    def test_early_stopper_bad_update_not_counted(self):
        s = ao.EarlyStopper()
        for ep, wr in ((10, True), ("x", 0.5),
                       (float("inf"), 0.5), (-1, 0.5)):
            d = s.update(ep, wr)
            self.assertFalse(d["is_best"], (ep, wr))
        self.assertEqual(s.validations, 0)
        self.assertIsNone(s.best_winrate)
        d = s.update(10, 0.6)
        self.assertTrue(d["is_best"])
        self.assertEqual(s.validations, 1)

    def test_validation_summary_bad_records(self):
        for bad in ("abc", [1, 2], {"a": 1}, 123):
            d = ao.summarize_validation(bad)
            self.assertEqual(d["games"], 0, bad)
            self.assertIsNone(d["winrate"], bad)
        d = ao.summarize_validation([
            {"result": True, "current_is_first": True,
             "steps": True},
            {"result": 1, "current_is_first": True,
             "steps": 10}])
        self.assertEqual((d["wins"], d["draws"]), (1, 1))
        self.assertEqual(d["avg_steps"], 10.0)
        self.assertEqual(ao.opponent_diversity("123")
                         ["total_games"], 0)
        self.assertEqual(ao.opponent_diversity([True, True])
                         ["total_games"], 0)
        self.assertEqual(ao.opponent_diversity([10, 10])
                         ["effective_opponents"], 2.0)

    def test_overfit_indicators_bad_inputs(self):
        d = ao.overfit_indicators(train_winrate="x",
                                  validation="x",
                                  diversity="x",
                                  shaping_cap=float("nan"))
        self.assertEqual(d["risk"], "unknown")
        self.assertIsNone(d["generalization_gap"])
        self.assertIsNone(d["diversity"])
        self.assertIsNone(d["shaping_cap"])
        text = ao.format_anti_overfit_summary({
            "indicators": "x", "validation": "x",
            "diversity": "x", "shaping_cap": "x",
            "weight_decay": 1e-4, "dropout_rate": 0.1})
        self.assertIn("防過擬合", text)

    def test_guard_bad_defaults_full(self):
        logits = [0.0] * 246; logits[158] = 10.0
        mask = [1] * 246
        for bad in ("x", None, True, float("nan")):
            self.assertNotEqual(
                sm.choose_model_action(logits, mask, guard=bad),
                158, bad)
            pi = sm.training_pi(logits, mask, guard=bad)
            self.assertLessEqual(float(pi[158]), 0.051, bad)
        self.assertEqual(
            sm.choose_model_action(logits, mask, guard=0.0), 158)
        self.assertEqual(sm.meaningful_actions(None), [])
        self.assertEqual(sm.meaningful_actions("111"), [])

    def test_sample_bad_rng_falls_back_argmax(self):
        logits = [0.0] * 246; logits[3] = 5.0
        mask = [1] * 246
        class BadRandom:
            def random(self): return "x"
            def choices(self, *a, **k): raise RuntimeError("boom")
        class BadChoices:
            def random(self): return 0.0
            def choices(self, *a, **k): return [9999]
        for rng in (BadRandom(), BadChoices()):
            self.assertEqual(sm.sample_model_action(
                logits, mask, guard=0, explore=1.0, rng=rng), 3)
        # explore=True 不恆探索：壞 rng 仍退 argmax
        self.assertEqual(sm.sample_model_action(
            logits, mask, guard=0, explore=True,
            rng=BadRandom()), 3)

    def test_sync_cr_retention_bad_default(self):
        with tempfile.TemporaryDirectory() as d:
            for bad in ("x", None, True, float("inf")):
                info = sm.sync_sandbox_after_training(
                    base_dir=d, cr_retention=bad)
                self.assertEqual(info["cr_retention"], 0.5, bad)
                self.assertFalse(info["ok"], bad)

    def test_save_train_state_rejects_nonfinite(self):
        with tempfile.TemporaryDirectory() as d:
            sm.save_train_state({"total_steps": 7}, base_dir=d)
            with self.assertRaises(ValueError):
                sm.save_train_state(
                    {"total_steps": float("nan")}, base_dir=d)
            # 舊檔保留不被非法 JSON 覆寫
            self.assertEqual(
                sm.load_train_state(base_dir=d)["total_steps"], 7)

    def test_format_train_progress_bad_inputs(self):
        line = brain.format_train_progress(
            float("nan"), 100, float("inf"), 10)
        self.assertNotIn("nan", line)
        self.assertNotIn("inf", line)
        line = brain.format_train_progress("x", 100, 10, 10)
        self.assertIn("0/100", line)
        line = brain.format_train_progress(2, 5, 120.0, 300,
                                           steps=45)
        self.assertIn("2/5", line)
        self.assertIn("45 步", line)

    def test_param_delta_guard_in_source(self):
        # 無 torch：沙盒訓練 param_delta 非有限中止不寫入
        # 以源碼斷言驗證，待實機 log。
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "shared_model.py")
        with open(path, encoding="utf-8") as f:
            src = f.read()
        self.assertIn("參數變化非有限值，中止不寫入權重", src)
        self.assertLess(src.index("參數變化非有限值"),
                        src.index("torch.save(model.state_dict()"))


if __name__ == "__main__":
    unittest.main()
