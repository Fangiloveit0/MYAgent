# -*- coding: utf-8 -*-
"""線B31 自我對局四輪：入口參數正規化/早停局數/平行驗證（探測重現）。"""
import contextlib, inspect, math, os, sys, types, unittest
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
        types.SimpleNamespace(zero_grad=lambda: None, step=lambda: None))
    _t.load = lambda *a, **k: {}; _t.save = lambda *a, **k: None
    sys.modules.setdefault("torch", _t)
    sys.modules.setdefault("torch.nn", _nn)
    sys.modules.setdefault("torch.nn.functional", _f)
_qw = types.ModuleType("PyQt6.QtWidgets")
_qw.QApplication = object; _qw.QWidget = object
_q = types.ModuleType("PyQt6"); _q.QtWidgets = _qw
sys.modules.setdefault("PyQt6", _q)
sys.modules.setdefault("PyQt6.QtWidgets", _qw)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np  # noqa
import parallel_training as pt  # noqa
import module_4_brain as brain  # noqa
from module_4_brain import (  # noqa
    _normalize_count, _normalize_fraction, _normalize_seed)


class TestB31(unittest.TestCase):
    def test_seed_normalize(self):
        # 原 seed="x"/1.5/NaN 在 np.random.seed 崩潰整輪；
        # bool 原當 seed=1 捏造可重現性。
        for bad in ("x", 1.5, float("nan"), float("inf"), True, None):
            self.assertIsNone(_normalize_seed(bad), bad)
        self.assertEqual(_normalize_seed(42), 42)
        self.assertEqual(_normalize_seed(-7), -7)
        self.assertEqual(_normalize_seed(42.0), 42)
        self.assertEqual(_normalize_seed(np.int64(9)), 9)

    def test_count_fraction_normalize(self):
        # 原 eval_games 壞值訓練完成後 int() 崩潰、sims/
        # val_games 天文數字永不結束、fraction NaN 夾成 0.5。
        self.assertEqual(_normalize_count("x", 0, 0, 10000), 0)
        self.assertEqual(_normalize_count(float("nan"), 30, 1, 10000), 30)
        self.assertEqual(_normalize_count(True, 30, 1, 10000), 30)
        self.assertEqual(_normalize_count(10 ** 9, 32, 1, 4096), 4096)
        self.assertEqual(_normalize_count(-5, 32, 1, 4096), 1)
        self.assertEqual(_normalize_count(30.0, 0, 0, 10000), 30)
        for bad in (float("nan"), float("inf"), True, "0.25", None):
            self.assertEqual(_normalize_fraction(bad), 0.25, bad)
        self.assertEqual(_normalize_fraction(0.9), 0.5)
        self.assertEqual(_normalize_fraction(-1), 0.0)
        self.assertEqual(_normalize_fraction(0.1), 0.1)

    def test_early_stop_done_episodes_static(self):
        # 原早停 ep<episodes 仍回報完成 episodes 局；無 torch
        # 無法實跑整輪，以源碼斷言實際局數路徑（同 B28 先例）。
        src = inspect.getsource(brain.train_offline_v2)
        self.assertIn("_early_stop_flag[0])\n                      else episodes", src)
        self.assertIn('"early_stopped": bool(_early_stop_flag[0])', src)
        self.assertIn("model._early_stopped", src)
        self.assertIn("episodes=start_episode + _done_episodes", src)
        self.assertIn("seed = _normalize_seed(seed)", src)
        self.assertIn("sandbox_buffer_fraction = _normalize_fraction(", src)

    def test_collector_workers_guard(self):
        # 原 workers="x"/Inf int() 崩潰、100 直接建 100 程序。
        self.assertEqual(pt.ParallelCollector("x").workers, 1)
        self.assertEqual(pt.ParallelCollector(float("inf")).workers, 1)
        self.assertEqual(pt.ParallelCollector(True).workers, 1)
        self.assertEqual(pt.ParallelCollector(100).workers, pt.MAX_WORKERS)
        self.assertEqual(pt.ParallelCollector(2).workers, 2)
        self.assertEqual(
            pt.ParallelCollector(2, initargs="ab")._initargs, ("ab",))
        with self.assertRaises(ValueError):
            pt.ParallelCollector(1).collect("ab", lambda t: t)
        with self.assertRaises(ValueError):
            pt.ParallelCollector(1).collect([{"episode": 1}], None)
        self.assertEqual(pt.episodes_per_second(True, 1), 0.0)
        self.assertEqual(pt.resolve_worker_count(True, cpu_count=8), 1)

    def test_validate_strict_types(self):
        state = ([0] * 32, [[0] * 24] * 9,
                 [[0] * 24] * 5, [[0] * 24] * 5)
        good = {"episode": 1, "winner": 0, "steps": 1,
                "samples": [(state, [1] + [0] * 245, 0.5)]}
        self.assertEqual(pt.validate_episode_result(good), [])
        # 原 episode 負值/winner 0.0/steps 0.0 全放行
        bad = pt.validate_episode_result(
            {"episode": -5, "winner": 0.0, "steps": 0.0, "samples": []})
        self.assertEqual(len(bad), 3, bad)
        # 原 pi bool/target 字串鑄型放行進 buffer
        bad = pt.validate_episode_result(
            {"episode": 1, "winner": 0, "steps": 1,
             "samples": [(state, [True] + [False] * 245, "0.5")]})
        self.assertTrue(any("pi 非數值" in p for p in bad), bad)
        bad = pt.validate_episode_result(
            {"episode": 1, "winner": 0, "steps": 1,
             "samples": [(state, [1] + [0] * 245, "0.5")]})
        self.assertTrue(any("target 不是數值" in p for p in bad), bad)
        # ragged 陣列原驗證本身崩潰，改回問題清單
        bad = pt.validate_episode_result(
            {"episode": 1, "winner": 0, "steps": 1,
             "samples": [(state, [[1], [1, 2]], 0.5)]})
        self.assertTrue(any("pi 非數值" in p for p in bad), bad)


if __name__ == "__main__":
    unittest.main()
