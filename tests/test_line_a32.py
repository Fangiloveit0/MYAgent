# -*- coding: utf-8 -*-
"""線A32 setup_all 流程守衛：train/bench/reset 假成功（探測重現）。"""
import contextlib, math, os, sys, types, unittest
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
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import reset_model_state as rms  # noqa
from module_4_brain import train_offline_v2  # noqa


class TestA32(unittest.TestCase):
    def test_train_bad_episodes_no_side_effect(self):
        # 原 episodes<=0 空跑印完成、不存權重，setup_all 誤判成功
        for bad in (0, -1, True, 1.5, "10", None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                train_offline_v2(None, episodes=bad)
        with self.assertRaises(ValueError):
            train_offline_v2(None, episodes=10, checkpoint_every=0)

    def test_reset_main_active_weights_guard(self):
        orig = rms.reset_model_state
        try:
            rms.reset_model_state = lambda base_dir=None: {
                "ok": True, "active_weights_removed": False,
                "backups": {}, "sandbox": {}, "ladder": {}}
            self.assertEqual(rms.main([]), 1)
            rms.reset_model_state = lambda base_dir=None: {
                "ok": True, "active_weights_removed": True,
                "backups": {}, "sandbox": {"status": "reset"},
                "ladder": {"status": "reset"}}
            self.assertEqual(rms.main([]), 0)
        finally:
            rms.reset_model_state = orig

    def test_format_reset_summary_missing_keys(self):
        text = rms.format_reset_summary(
            {"backups": {}, "sandbox": {"status": "reset"},
             "ladder": {"status": "reset"}})
        self.assertIn("1500", text)

    def test_setup_exit_guards_static(self):
        root = os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2")
        main_src = open(os.path.join(root, "main.py"),
                        encoding="utf-8").read()
        self.assertIn('_bench.get("real") is None', main_src)
        self.assertIn('getattr(_model, "_train_ok", None) is False',
                      main_src)
        cp_src = open(os.path.join(root, "control_panel.py"),
                      encoding="utf-8").read()
        self.assertIn('getattr(_model, "_train_ok", None) is False',
                      cp_src)
        brain_src = open(os.path.join(root, "module_4_brain.py"),
                         encoding="utf-8").read()
        self.assertIn("model._train_ok = False", brain_src)


if __name__ == "__main__":
    unittest.main()
