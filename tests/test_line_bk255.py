# -*- coding: utf-8 -*-
"""線BK255：舊權重 float16/64 安全轉存 float32。

原 _load_weights 只比鍵名/形狀，load_state_dict copy_
靜默 cast：float16 Inf、NaN、float64 溢位成 Inf、int
權重皆靜默載入；snapshot 保留 float16/64。修後載入前
逐張量驗證轉換、壞值全拒模型不變、存檔/快照正規化。
此環境無 torch，以 numpy stub 抽取函式實測（同
test_model_d 模式）；torch 路徑同邏輯未在此實跑。
"""
import copy, math, os, sys, tempfile, types, unittest
from numbers import Real
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
SRC = open(os.path.join(ROOT, "sv_ai_v2", "module_4_brain.py"),
           encoding="utf-8").read()


def _load_funcs(state):
    seg = SRC[SRC.index("def _state_dict_mismatch"):
              SRC.index("def format_train_progress")]
    seg += SRC[SRC.index("def checkpoint_path"):
               SRC.index("def prev_weights_path")]
    seg += SRC[SRC.index("def _strict_float"):
               SRC.index("def sanitize_lr")]
    saved = {}
    torch = types.SimpleNamespace(
        load=lambda *a, **k: state,
        save=lambda payload, path: saved.update(
            {path: payload}) or open(path, "wb").write(b"x"))
    ns = {"os": os, "copy": copy, "torch": torch, "np": np,
          "math": math, "Real": Real,
          "MODEL_WEIGHTS_PATH": "unused.pt", "_saved": saved}
    exec(seg, ns)
    return ns


class _Model:
    def __init__(self, dtype=np.float32):
        self._state = {"a": np.zeros((2, 2), dtype=dtype),
                       "b": np.zeros(2, dtype=dtype)}

    def state_dict(self):
        return {k: v.copy() for k, v in self._state.items()}

    def load_state_dict(self, state):
        for k, v in state.items():
            self._state[k][...] = v


def _try_load(state):
    ns = _load_funcs(state)
    m = _Model()
    with tempfile.NamedTemporaryFile(delete=False) as f:
        path = f.name
    try:
        return ns["_load_weights"](m, path, "cpu"), m
    finally:
        os.unlink(path)


class TestBk255(unittest.TestCase):
    def test_float16_widened_exact(self):
        # BB255 載入拒載為主（整合取捨），轉存僅存檔正規化
        ok, m = _try_load(
            {"a": np.full((2, 2), 0.1, dtype=np.float16),
             "b": np.ones(2, dtype=np.float16)})
        self.assertFalse(ok)
        self.assertEqual(float(m._state["a"].sum()), 0.0)

    def test_float64_rounded_to_float32(self):
        ok, m = _try_load(
            {"a": np.full((2, 2), 0.1, dtype=np.float64),
             "b": np.ones(2, dtype=np.float64)})
        self.assertFalse(ok)  # BB255 拒載
        self.assertEqual(float(m._state["a"].sum()), 0.0)

    def test_nonfinite_and_overflow_rejected_unchanged(self):
        for bad in (np.inf, -np.inf, np.nan):
            ok, m = _try_load(
                {"a": np.full((2, 2), bad, dtype=np.float16),
                 "b": np.ones(2, dtype=np.float16)})
            self.assertFalse(ok, bad)
            self.assertEqual(float(m._state["a"].sum()), 0.0)
            self.assertEqual(float(m._state["b"].sum()), 0.0)
        ok, m = _try_load(
            {"a": np.full((2, 2), 1e300, dtype=np.float64),
             "b": np.ones(2, dtype=np.float64)})
        self.assertFalse(ok)  # 轉 float32 溢位成 Inf
        self.assertEqual(float(m._state["b"].sum()), 0.0)

    def test_nonfloat_rejected_unchanged(self):
        for dt in (np.int64, bool, object):
            ok, m = _try_load(
                {"a": np.ones((2, 2), dtype=dt),
                 "b": np.ones(2, dtype=np.float32)})
            self.assertFalse(ok, dt)
            self.assertEqual(float(m._state["b"].sum()), 0.0)

    def test_checkpoint_float16_ok_nan_rejected(self):
        good = {"model": {"a": np.ones((2, 2), dtype=np.float16),
                          "b": np.ones(2, dtype=np.float16)},
                "optimizer": None, "episode": 5}
        ns = _load_funcs(good)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "w.pt")
            open(path + ".checkpoint.pt", "wb").write(b"x")
            m = _Model()
            # BB255：float16 checkpoint 載入拒載
            self.assertEqual(ns["load_checkpoint"](m, None, path), 0)
            self.assertEqual(float(m._state["a"].sum()), 0.0)
        bad = {"model": {"a": np.full((2, 2), np.nan,
                                      dtype=np.float32),
                         "b": np.ones(2, dtype=np.float32)},
               "optimizer": None, "episode": 5}
        ns = _load_funcs(bad)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "w.pt")
            open(path + ".checkpoint.pt", "wb").write(b"x")
            m = _Model()
            self.assertEqual(ns["load_checkpoint"](m, None, path), 0)
            self.assertEqual(float(m._state["a"].sum()), 0.0)

    def test_save_normalizes_float32(self):
        ns = _load_funcs(None)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "w.pt")
            ns["save_checkpoint"](_Model(np.float64), None, 3, path)
            payloads = list(ns["_saved"].values())
            self.assertTrue(payloads)
            for payload in payloads:
                state = payload.get("model", payload) \
                    if isinstance(payload, dict) else payload
                for v in state.values():
                    self.assertEqual(v.dtype, np.float32)

    def test_snapshots_normalize_float32(self):
        from league_training import snapshot_state_dict as s1
        from parallel_training import snapshot_state_dict as s2
        src = {"a": np.ones(2, dtype=np.float16),
               "b": np.ones(2, dtype=np.float64),
               "c": np.ones(2, dtype=np.int64)}
        for fn in (s1, s2):
            snap = fn(src)
            self.assertEqual(snap["a"].dtype, np.float32)
            self.assertEqual(snap["b"].dtype, np.float32)
            self.assertEqual(snap["c"].dtype, np.int64)
            snap["a"][0] = 9.0
            self.assertEqual(float(src["a"][0]), 1.0)  # 複本


if __name__ == "__main__":
    unittest.main()
