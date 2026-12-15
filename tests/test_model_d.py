# -*- coding: utf-8 -*-
"""模型線D：舊權重維度不符拒載不假載入、原子存檔。"""
import copy, math, os, sys, tempfile, types, unittest
from numbers import Real
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = open(os.path.join(ROOT, "sv_ai_v2", "module_4_brain.py"),
           encoding="utf-8").read()


def _load_funcs(state):
    seg = SRC[SRC.index("def _state_dict_mismatch"):
              SRC.index("def format_train_progress")]
    seg += SRC[SRC.index("def checkpoint_path"):
               SRC.index("def prev_weights_path")]
    # 線BK255：save/load_checkpoint 依賴 _strict_float，
    # 原抽取段缺失使本測試在乾淨 base 即 NameError。
    seg += SRC[SRC.index("def _strict_float"):
               SRC.index("def sanitize_lr")]
    torch = types.SimpleNamespace(
        load=lambda *a, **k: state,
        save=lambda payload, path: open(path, "wb").write(b"x"))
    ns = {"os": os, "copy": copy, "torch": torch, "np": np,
          "math": math, "Real": Real,
          "MODEL_WEIGHTS_PATH": "unused.pt"}
    exec(seg, ns)
    return ns


class _Model:
    def __init__(self):
        self._state = {"a": np.zeros((2, 3)), "b": np.zeros(4)}
    def state_dict(self):
        return {k: v.copy() for k, v in self._state.items()}
    def load_state_dict(self, state):
        self._state = {k: v.copy() for k, v in state.items()}


class TestModelD(unittest.TestCase):
    def test_partial_old_weights_rejected_unchanged(self):
        old = {"a": np.ones((2, 3))}  # 缺 b：舊架構
        ns = _load_funcs(old)
        m = _Model()
        with tempfile.NamedTemporaryFile(delete=False) as f:
            path = f.name
        try:
            self.assertFalse(ns["_load_weights"](m, path, "cpu"))
            self.assertEqual(float(m._state["a"].sum()), 0.0)
        finally:
            os.unlink(path)

    def test_shape_mismatch_rejected_exact_ok(self):
        m = _Model()
        bad = {"a": np.ones((3, 2)), "b": np.ones(4)}
        self.assertIsNotNone(_load_funcs(bad)[
            "_state_dict_mismatch"](m, bad))
        good = {"a": np.ones((2, 3)), "b": np.ones(4)}
        ns = _load_funcs(good)
        self.assertIsNone(ns["_state_dict_mismatch"](m, good))
        with tempfile.NamedTemporaryFile(delete=False) as f:
            path = f.name
        try:
            self.assertTrue(ns["_load_weights"](m, path, "cpu"))
            self.assertEqual(float(m._state["a"].sum()), 6.0)
        finally:
            os.unlink(path)

    def test_checkpoint_mismatch_and_atomic_save(self):
        ckpt = {"model": {"a": np.ones((9, 9))}, "episode": 7}
        ns = _load_funcs(ckpt)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "w.pt")
            open(path + ".checkpoint.pt", "wb").write(b"x")
            self.assertEqual(
                ns["load_checkpoint"](_Model(), None, path), 0)
            ns["save_checkpoint"](_Model(), None, 3, path)
            self.assertTrue(os.path.exists(path))
            self.assertFalse(os.path.exists(path + ".tmp"))


if __name__ == "__main__":
    unittest.main()
