# -*- coding: utf-8 -*-
"""線C17 buffer 二輪：metadata 保留欄位、值域驗證、
形狀精確、相對路徑、cap、損壞覆寫警示、meta 正規化。"""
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


def _sample(target=0.5, pi_sum=1.0, gval=0.0):
    pi = np.zeros(246, np.float32); pi[0] = pi_sum
    return ((np.full(32, gval, np.float32),
             np.zeros((9, 24), np.float32),
             np.zeros((5, 24), np.float32),
             np.zeros((5, 24), np.float32)), pi, target)


class TestC17(unittest.TestCase):
    def test_metadata_cannot_override_reserved(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "b.npz")
            info = sm.append_training_samples(
                [_sample()], path=p,
                metadata={"schema": 999,
                          "cumulative_added": 10 ** 9,
                          "samples": 777, "source": "x"})
            self.assertTrue(info["ok"])
            loaded = sm.load_buffer_arrays(path=p)
            self.assertIsNotNone(loaded)
            _a, meta = loaded
            self.assertEqual(meta["schema"], sm.BUFFER_SCHEMA)
            self.assertEqual(meta["cumulative_added"], 1)
            self.assertEqual(meta["samples"], 1)
            self.assertEqual(meta["source"], "x")

    def test_value_range_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            for i, kw in enumerate(({"target": 1e30},
                                    {"target": -2.0},
                                    {"pi_sum": 100.0},
                                    {"pi_sum": 0.5},
                                    {"gval": 60000.0})):
                p = os.path.join(d, f"b{i}.npz")
                info = sm.append_training_samples(
                    [_sample(**kw)], path=p)
                self.assertFalse(info["ok"], kw)
                self.assertFalse(os.path.exists(p))

    def test_exact_shapes_and_nonempty(self):
        arr = sm._samples_to_arrays([_sample(), _sample()])
        arr["target"] = arr["target"].reshape(2, 1)
        self.assertFalse(sm._validate_arrays(arr))
        empty = {k: v[:0] for k, v in
                 sm._samples_to_arrays([_sample()]).items()}
        self.assertFalse(sm._validate_arrays(empty))

    def test_relative_path_and_cap_zero(self):
        with tempfile.TemporaryDirectory() as d:
            cwd = os.getcwd()
            try:
                os.chdir(d)
                info = sm.append_training_samples(
                    [_sample()] * 3, path="rel.npz",
                    max_samples=0)
            finally:
                os.chdir(cwd)
            self.assertTrue(info["ok"], info)
            self.assertEqual(info["total"], 1)

    def test_corrupt_existing_warns_and_meta_sanitized(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "b.npz")
            with open(p, "wb") as f:
                f.write(b"garbage")
            info = sm.append_training_samples([_sample()],
                                              path=p)
            self.assertTrue(info["ok"])
            self.assertTrue(info["warning"])
            arrays, _m = sm.load_buffer_arrays(path=p)
            np.savez(p, meta=np.asarray(json.dumps(
                {"schema": sm.BUFFER_SCHEMA,
                 "cumulative_added": "abc"})), **arrays)
            _a, meta = sm.load_buffer_arrays(path=p)
            self.assertEqual(meta["cumulative_added"], 1)
            info2 = sm.append_training_samples([_sample()],
                                               path=p)
            self.assertTrue(info2["ok"], info2)
            _a, meta2 = sm.load_buffer_arrays(path=p)
            self.assertEqual(meta2["cumulative_added"], 2)

    def test_load_limit_sanitized(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "b.npz")
            sm.append_training_samples([_sample()] * 3, path=p)
            samples, info = sm.load_training_samples(
                path=p, limit="abc")
            self.assertEqual(len(samples), 3)
            samples, _ = sm.load_training_samples(
                path=p, limit=float("nan"))
            self.assertEqual(len(samples), 3)


if __name__ == "__main__":
    unittest.main()
