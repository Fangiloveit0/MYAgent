# -*- coding: utf-8 -*-
"""Step364 SV_BENCH_SEED 旋鈕（新 seed 複驗）。

固定考卷 BENCH_SEED 跨臂重用有 winner's curse，贏家
確認須換新 seed 區塊。env 未設/壞值回退預設、顯式
seed 優先；對照評估與直接對打輸出須印實際 seed，
判讀截圖可核對。
"""
import os
import sys
import types
import unittest
from unittest import mock

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)


class TestBenchSeedKnob(unittest.TestCase):
    def test_default_unchanged(self):
        import model_progress as mp
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SV_BENCH_SEED", None)
            self.assertEqual(mp.bench_seed(), 20261215)
            self.assertEqual(mp.BENCH_SEED, 20261215)

    def test_env_override(self):
        import model_progress as mp
        with mock.patch.dict(
                os.environ, {"SV_BENCH_SEED": "20261221"}):
            self.assertEqual(mp.bench_seed(), 20261221)

    def test_bad_values_fall_back(self):
        import model_progress as mp
        for bad in ("abc", "-1", "1.5", "", "  "):
            with mock.patch.dict(
                    os.environ, {"SV_BENCH_SEED": bad}):
                self.assertEqual(mp.bench_seed(), 20261215, bad)

    def test_zero_allowed(self):
        import model_progress as mp
        with mock.patch.dict(os.environ, {"SV_BENCH_SEED": "0"}):
            self.assertEqual(mp.bench_seed(), 0)


def _rec(seed, wr):
    opp = {"winrate": wr, "ci_low": wr - 0.05,
           "ci_high": wr + 0.05,
           "first": {"winrate": wr},
           "second": {"winrate": wr},
           "outcomes": []}
    return {"ok": True, "seed": seed, "train_total_steps": 1,
            "opponents": {"heuristic": dict(opp),
                          "snapshot": dict(opp),
                          "random": dict(opp)},
            "model": {"path": "/x/a.pt", "fingerprint": "aaaa"},
            "snapshot": {"path": "/x/029.pt",
                         "fingerprint": "cccc"},
            "notes": []}


class TestSeedInOutput(unittest.TestCase):
    def test_compare_eval_prints_seed(self):
        from parallel_arms import format_compare_eval
        text = format_compare_eval(
            _rec(20261221, 0.49), _rec(20261221, 0.53),
            {"knob_label": "k"})
        self.assertIn("bench seed=20261221", text)
        self.assertNotIn("不一致", text)

    def test_compare_eval_seed_mismatch_warns(self):
        from parallel_arms import format_compare_eval
        text = format_compare_eval(
            _rec(20261215, 0.49), _rec(20261221, 0.53),
            {"knob_label": "k"})
        self.assertIn("B 臂 seed=20261221", text)
        self.assertIn("非配對設計", text)

    def test_head_to_head_uses_env_seed(self):
        # run_head_to_head seed=None 時吃 env，並印在輸出
        import parallel_arms as pa
        import model_progress as mp
        captured = {}

        def fake_run(**kwargs):
            captured.update(kwargs)
            return {"ok": True, "seed": kwargs.get("seed"),
                    "deck_names": ["d"],
                    "opponents": {"snapshot": {"outcomes": [
                        {"g": 0, "outcome": "win",
                         "model_first": True, "model_deck": 0,
                         "opp_deck": 0},
                        {"g": 1, "outcome": "win",
                         "model_first": False, "model_deck": 0,
                         "opp_deck": 0}]}}}

        import tempfile
        with tempfile.TemporaryDirectory() as td:
            a = os.path.join(td, "a.pt")
            b = os.path.join(td, "b.pt")
            for path in (a, b):
                with open(path, "wb") as f:
                    f.write(b"x")
            with mock.patch.dict(
                    os.environ, {"SV_BENCH_SEED": "20261221"}), \
                    mock.patch.object(
                        mp, "run_model_progress", fake_run):
                result = pa.run_head_to_head(
                    base_dir=td, games=2, a_weights=a,
                    b_weights=b, save=False)
        self.assertTrue(result["ok"], result)
        self.assertEqual(captured.get("seed"), 20261221)
        self.assertIn("seed 20261221", result["text"])


if __name__ == "__main__":
    unittest.main()
