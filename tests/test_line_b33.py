import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np  # noqa: E402
import shared_model as sm  # noqa: E402


def _sample(act=5):
    pi = np.zeros(246, np.float32)
    pi[act] = 1
    return ((np.zeros(32, np.float32), np.zeros((9, 24), np.float32),
             np.zeros((5, 24), np.float32),
             np.zeros((5, 24), np.float32)), pi, 0.5, act)


class TestLineB33(unittest.TestCase):
    def test_cap_bool_str_and_retained_count(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "b.npz")
            info = sm.append_training_samples(
                [_sample()] * 5, path=p, max_samples=True)
            self.assertTrue(info["ok"])
            self.assertEqual(info["total"], 5)  # 原 cap=1 只剩 1
            info = sm.append_training_samples(
                [_sample()] * 100, path=p, max_samples=1)
            self.assertEqual(info["added"], 1)  # 原 added=100
            self.assertIn("超過上限", info["warning"])
            _a, meta = sm.load_buffer_arrays(path=p)
            # cumulative 只計保留：5+1，原灌水 105
            self.assertEqual(meta["cumulative_added"], 6)
            self.assertFalse(sm.append_training_samples(
                "abc", path=p)["ok"])
            self.assertFalse(sm.append_training_samples(
                {1: _sample()}, path=p)["ok"])

    def test_oversize_buffer_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "b.npz")
            n = sm.BUFFER_MAX_SAMPLES + 1
            pi = np.zeros((n, 246), np.float16)
            pi[:, 5] = 1
            np.savez(p, meta=np.asarray(json.dumps({"schema": 2})),
                     g=np.zeros((n, 32), np.float16),
                     hand=np.zeros((n, 9, 24), np.float16),
                     my_b=np.zeros((n, 5, 24), np.float16),
                     opp_b=np.zeros((n, 5, 24), np.float16),
                     pi=pi, target=np.zeros(n, np.float32),
                     act=np.full(n, 5, np.int16))
            self.assertIsNone(sm.load_buffer_arrays(path=p))

    def test_rng_shuffle_corruption_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "b.npz")
            sm.append_training_samples([_sample()] * 10, path=p)

            def mk(fn):
                return type("R", (), {"shuffle": lambda s, x: fn(x)})()
            bad = [
                mk(lambda x: (_ for _ in ()).throw(RuntimeError("boom"))),
                mk(lambda x: x.__setitem__(slice(None), [999] * len(x))),
                mk(lambda x: x.__setitem__(slice(None), [0] * len(x))),
                mk(lambda x: x.__setitem__(slice(None), ["a"] * len(x))),
                mk(lambda x: x.__delitem__(slice(2, None))),
            ]
            for rng in bad:
                samples, info = sm.load_training_samples(
                    path=p, limit=3, rng=rng)
                self.assertEqual(len(samples), 3)
                self.assertEqual(info["loaded"], 3)

    def test_limit_bool_str_unlimited(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "b.npz")
            sm.append_training_samples([_sample()] * 4, path=p)
            for limit in (True, "2"):
                samples, _i = sm.load_training_samples(
                    path=p, limit=limit)
                self.assertEqual(len(samples), 4)

    def test_metadata_size_cap(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "b.npz")
            info = sm.append_training_samples(
                [_sample()], path=p,
                metadata={"big": "A" * 1000000, "ok": "x"})
            self.assertTrue(info["ok"])
            self.assertIn("超量", info["warning"])
            _a, meta = sm.load_buffer_arrays(path=p)
            self.assertNotIn("big", meta)
            self.assertEqual(meta["ok"], "x")
            self.assertLess(os.path.getsize(p), 100000)


if __name__ == "__main__":
    unittest.main()
