# -*- coding: utf-8 -*-
"""線BB255：checkpoint/權重載入稽核。

- _state_dict_mismatch 加 dtype 與有限值（NaN/Inf）檢查，
  拒載且模型不變（load_state_dict 原靜默轉型/吞 NaN）。
- _load_weights 移除 TypeError 時退回預設 pickle 的不安全
  torch.load 回退，只用 weights_only=True。
- load_state_dict 寫入中途失敗以備份還原，不留混雜權重。
此環境無 torch，比照 test_model_d 抽段 + 假 torch 執行。
"""
import copy, math, os, sys, tempfile, types, unittest
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = open(os.path.join(ROOT, "sv_ai_v2", "module_4_brain.py"),
           encoding="utf-8").read()


def _load_funcs(load_impl):
    seg = SRC[SRC.index("def _state_dict_mismatch"):
              SRC.index("def format_train_progress")]
    seg += SRC[SRC.index("def checkpoint_path"):
               SRC.index("def prev_weights_path")]
    torch = types.SimpleNamespace(
        load=load_impl,
        save=lambda payload, path: open(path, "wb").write(b"x"))
    ns = {"os": os, "copy": copy, "math": math, "torch": torch,
          "MODEL_WEIGHTS_PATH": "unused.pt",
          "_strict_float": lambda v: float(v)
          if isinstance(v, (int, float))
          and not isinstance(v, bool) else None}
    exec(seg, ns)
    return ns


def _state_loader(state, calls=None):
    def load(path, map_location=None, weights_only=False):
        if calls is not None:
            calls.append(weights_only)
        return state
    return load


class _Model:
    """float32 參數 + int64 buffer，模擬真模型 state_dict。"""

    def __init__(self):
        self._state = {
            "w": np.zeros((2, 3), dtype=np.float32),
            "n": np.zeros((), dtype=np.int64),
        }

    def state_dict(self):
        return {k: v.copy() for k, v in self._state.items()}

    def load_state_dict(self, state):
        self._state = {k: v.copy() for k, v in state.items()}


def _good(**over):
    state = {"w": np.ones((2, 3), dtype=np.float32),
             "n": np.array(5, dtype=np.int64)}
    state.update(over)
    return state


class _TmpFile:
    def __enter__(self):
        fd, self.path = tempfile.mkstemp()
        os.close(fd)
        return self.path

    def __exit__(self, *exc):
        os.unlink(self.path)


class TestMismatchDtypeFinite(unittest.TestCase):
    def test_dtype_mismatch_rejected_unchanged(self):
        for bad_w in (np.ones((2, 3), dtype=np.float64),
                      np.ones((2, 3), dtype=np.int64),
                      np.ones((2, 3), dtype=bool),
                      [[1.0] * 3] * 2):
            state = _good(w=bad_w)
            ns = _load_funcs(_state_loader(state))
            m = _Model()
            self.assertIsNotNone(
                ns["_state_dict_mismatch"](m, state), bad_w)
            with _TmpFile() as path:
                self.assertFalse(ns["_load_weights"](m, path, "cpu"))
            self.assertEqual(float(m._state["w"].sum()), 0.0)
            self.assertEqual(int(m._state["n"]), 0)

    def test_nonfinite_rejected_unchanged(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            w = np.ones((2, 3), dtype=np.float32)
            w[1, 2] = bad
            state = _good(w=w)
            ns = _load_funcs(_state_loader(state))
            m = _Model()
            msg = ns["_state_dict_mismatch"](m, state)
            self.assertIsNotNone(msg, bad)
            self.assertIn("非有限值 1", msg)
            with _TmpFile() as path:
                self.assertFalse(ns["_load_weights"](m, path, "cpu"))
            self.assertEqual(float(m._state["w"].sum()), 0.0)

    def test_finite_exact_dtype_ok(self):
        state = _good()
        calls = []
        ns = _load_funcs(_state_loader(state, calls))
        m = _Model()
        self.assertIsNone(ns["_state_dict_mismatch"](m, state))
        with _TmpFile() as path:
            self.assertTrue(ns["_load_weights"](m, path, "cpu"))
        self.assertEqual(calls, [True])  # 只用 weights_only
        self.assertEqual(float(m._state["w"].sum()), 6.0)
        self.assertEqual(int(m._state["n"]), 5)

    def test_checkpoint_nonfinite_rejected(self):
        w = np.ones((2, 3), dtype=np.float32)
        w[0, 0] = float("nan")
        ckpt = {"model": _good(w=w), "episode": 7}
        ns = _load_funcs(_state_loader(ckpt))
        m = _Model()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "w.pt")
            open(path + ".checkpoint.pt", "wb").write(b"x")
            self.assertEqual(ns["load_checkpoint"](m, None, path), 0)
        self.assertEqual(float(m._state["w"].sum()), 0.0)


class TestUnsafeFallbackRemoved(unittest.TestCase):
    def test_typeerror_no_pickle_retry(self):
        calls = []

        def old_torch_load(path, map_location=None, **kwargs):
            calls.append(kwargs)
            if "weights_only" in kwargs:
                raise TypeError(
                    "load() got an unexpected keyword argument "
                    "'weights_only'")
            return _good()  # 不安全回退若存在會載入成功

        ns = _load_funcs(old_torch_load)
        m = _Model()
        with _TmpFile() as path:
            self.assertFalse(ns["_load_weights"](m, path, "cpu"))
        self.assertEqual(calls, [{"weights_only": True}])
        self.assertEqual(float(m._state["w"].sum()), 0.0)

    def test_no_unsafe_load_in_source(self):
        seg = SRC[SRC.index("def _load_weights"):
                  SRC.index("def format_train_progress")]
        self.assertEqual(seg.count("torch.load"), 1)
        self.assertIn("weights_only=True", seg)


class TestBackupRestore(unittest.TestCase):
    def test_partial_write_failure_restores_backup(self):
        class FlakyModel(_Model):
            def __init__(self):
                super().__init__()
                self._state["w"][:] = 3.0
                self._state["n"] = np.array(9, dtype=np.int64)
                self.calls = 0

            def load_state_dict(self, state):
                self.calls += 1
                if self.calls == 1:
                    # 模擬寫入一半才失敗：先污染再拋錯
                    self._state["w"][:] = 99.0
                    self._state["n"] = np.array(99, dtype=np.int64)
                    raise RuntimeError("mid-write failure")
                super().load_state_dict(state)

        ns = _load_funcs(_state_loader(_good()))
        m = FlakyModel()
        with _TmpFile() as path:
            self.assertFalse(ns["_load_weights"](m, path, "cpu"))
        self.assertEqual(m.calls, 2)  # 載入 + 備份還原
        self.assertEqual(float(m._state["w"].sum()), 18.0)
        self.assertEqual(int(m._state["n"]), 9)


if __name__ == "__main__":
    unittest.main()
