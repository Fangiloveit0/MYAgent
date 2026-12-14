# -*- coding: utf-8 -*-
"""線B26 buffer 三輪：壞 max_samples/metadata 不遺失樣本、
schema 嚴格、dtype 正規化、cumulative 下限、rng/limit 防呆。"""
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


def _sample(target=0.5):
    pi = np.zeros(246, np.float32); pi[0] = 1.0
    return ((np.zeros(32, np.float32),
             np.zeros((9, 24), np.float32),
             np.zeros((5, 24), np.float32),
             np.zeros((5, 24), np.float32)), pi, target)


class TestB26(unittest.TestCase):
    def test_bad_max_samples_fallback_and_clamp(self):
        with tempfile.TemporaryDirectory() as d:
            for i, cap in enumerate((float("nan"), float("inf"),
                                     "abc", 10 ** 30)):
                p = os.path.join(d, f"b{i}.npz")
                info = sm.append_training_samples(
                    [_sample()] * 3, path=p, max_samples=cap)
                self.assertTrue(info["ok"], (cap, info))
                self.assertEqual(info["total"], 3)

    def test_bad_metadata_does_not_lose_samples(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "b.npz")
            info = sm.append_training_samples(
                [_sample()], path=p,
                metadata={"source": "x", "bad": {1, 2},
                          "np": np.int64(3), b"k": 1})
            self.assertTrue(info["ok"], info)
            self.assertTrue(info["warning"])
            _a, meta = sm.load_buffer_arrays(path=p)
            self.assertEqual(meta["source"], "x")
            self.assertEqual(meta["np"], 3)
            self.assertNotIn("bad", meta)
            info2 = sm.append_training_samples(
                [_sample()], path=os.path.join(d, "c.npz"),
                metadata=[1, 2])
            self.assertTrue(info2["ok"], info2)
            self.assertTrue(info2["warning"])

    def test_schema_strict_and_dtype_normalized(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "b.npz")
            sm.append_training_samples([_sample()], path=p)
            arrays, _m = sm.load_buffer_arrays(path=p)
            for sch in (2.9, "2", True):
                q = os.path.join(d, "s.npz")
                np.savez(q, meta=np.asarray(json.dumps(
                    {"schema": sch})), **arrays)
                self.assertIsNone(sm.load_buffer_arrays(path=q), sch)
            q = os.path.join(d, "dt.npz")
            np.savez(q, meta=np.asarray(json.dumps(
                {"schema": sm.BUFFER_SCHEMA,
                 "cumulative_added": 0})),
                **{k: v.astype(np.float64)
                   for k, v in arrays.items()})
            loaded, meta = sm.load_buffer_arrays(path=q)
            self.assertEqual(loaded["pi"].dtype, np.float16)
            self.assertEqual(loaded["target"].dtype, np.float32)
            # cumulative 不得小於現存樣本，append 後不落後
            self.assertEqual(meta["cumulative_added"], 1)
            sm.append_training_samples([_sample()], path=q)
            _a, meta2 = sm.load_buffer_arrays(path=q)
            self.assertEqual(meta2["cumulative_added"], 2)
            self.assertEqual(_a["pi"].dtype, np.float16)

    def test_rng_and_limit_guards(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "b.npz")
            sm.append_training_samples([_sample()] * 5, path=p)
            samples, _ = sm.load_training_samples(
                path=p, limit=2, rng=object())
            self.assertEqual(len(samples), 2)
            samples, _ = sm.load_training_samples(path=p, limit=-5)
            self.assertEqual(len(samples), 5)
            samples, _ = sm.load_training_samples(path=p, limit=0)
            self.assertEqual(len(samples), 0)
            self.assertEqual(
                len(sm.weighted_sample_indices([1, 1, 1], 2,
                                               rng=object())), 2)

    def test_samples_guard_and_empty_corrupt_warning(self):
        with tempfile.TemporaryDirectory() as d:
            info = sm.append_training_samples(
                5, path=os.path.join(d, "x.npz"))
            self.assertFalse(info["ok"])
            p = os.path.join(d, "corr.npz")
            with open(p, "wb") as f:
                f.write(b"garbage")
            info = sm.append_training_samples([], path=p)
            self.assertTrue(info["ok"])
            self.assertEqual(info["total"], 0)
            self.assertTrue(info["warning"])


if __name__ == "__main__":
    unittest.main()
