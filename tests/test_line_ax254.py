# -*- coding: utf-8 -*-
"""線AX254 buffer/AWR 稽核：AWR 封頂、buffer dtype、
cumulative 嚴格型別（base Step252）。"""
import json, os, sys, tempfile, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
import numpy as np  # noqa
import shared_model as sm  # noqa


def _arrays(n=2):
    a = {"g": np.zeros((n, 32), np.float16),
         "hand": np.zeros((n, 9, 24), np.float16),
         "my_b": np.zeros((n, 5, 24), np.float16),
         "opp_b": np.zeros((n, 5, 24), np.float16),
         "pi": np.zeros((n, 246), np.float16),
         "target": np.zeros(n, np.float32),
         "act": np.zeros(n, np.int16)}
    a["pi"][:, 0] = 1
    return a


class TestAX254(unittest.TestCase):
    def test_awr_wmax_cap_after_normalize(self):
        # 極端集中：正規化原突破封頂（beta=0.01 max 127.9）
        a = np.zeros(128); a[0] = 10
        for beta in (0.5, 0.1, 0.01):
            w, ess = sm.awr_weights(a, beta=beta)
            self.assertLessEqual(float(w.max()), sm.AWR_W_MAX)
            self.assertTrue(0.0 < ess <= 1.0)
        w, _ = sm.awr_weights([3.0, -3, 0, 1], w_max=0.5)
        self.assertLessEqual(float(w.max()), 0.5)
        # 一般情境不變：均勻 advantage 權重全 1、ESS=1
        w, ess = sm.awr_weights([0.0, 0.0, 0.0])
        self.assertEqual([float(x) for x in w], [1.0, 1.0, 1.0])
        self.assertEqual(ess, 1.0)

    def test_buffer_dtype_strict(self):
        self.assertTrue(sm._validate_arrays(_arrays()))
        bad = []
        a = _arrays(); a["act"] = np.array([True, False]); bad.append(a)
        a = _arrays(); a["act"] = np.array([1.5, 2.0]); bad.append(a)
        a = _arrays(); a["target"] = np.array(["0.5", "-0.5"])
        bad.append(a)
        a = _arrays(); a["pi"] = np.eye(2, 246, dtype=bool)
        bad.append(a)
        a = _arrays()
        pi = np.zeros((2, 246), complex); pi[:, 0] = 1 + 5j
        a["pi"] = pi; bad.append(a)
        for a in bad:
            self.assertFalse(sm._validate_arrays(a))
        # load 路徑同擋（手改 npz 不得繞過寫入端守衛）
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "b.npz")
            a = _arrays(); a["act"] = np.array([True, False])
            np.savez(p, meta=np.asarray(json.dumps(
                {"schema": sm.BUFFER_SCHEMA})), **a)
            self.assertIsNone(sm.load_buffer_arrays(path=p))

    def test_cumulative_strict(self):
        for bad in (True, "999999", 1e30, float("nan"), -5, None):
            self.assertEqual(sm._sanitize_cumulative(bad, 7), 7, bad)
        self.assertEqual(sm._sanitize_cumulative(123, 7), 123)
        self.assertEqual(sm._sanitize_cumulative(2.9, 7), 2)


if __name__ == "__main__":
    unittest.main()
