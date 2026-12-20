# -*- coding: utf-8 -*-
"""線KO255：模型訓練進度驗證（UI 第5頁固定基準評估）。

後端 model_progress：固定 seed、14 套輪替配對交換先後手、
vs 隨機/啟發式/凍結快照、勝率/和局率/均回合/先後攻、
歷史存檔比對上次、判讀進步/停滯/退步。無 torch 以假模型
（啟發式 policy 冒充模型）+ synthetic 牌組驗證管線。
"""
import os
import random
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)

import model_progress as mp  # noqa: E402


def _decks(n=4):
    import invariant_audit as ia
    named = ia.load_synthetic_decks()[:n]
    return [d[1] for d in named], [d[0] for d in named]


def _factories():
    from evolution import make_heuristic_greedy_policy
    from train_eval import make_random_policy
    heuristic = make_heuristic_greedy_policy()
    return {
        "random": lambda s: make_random_policy(
            random.Random(s ^ 0x5EED)),
        "heuristic": lambda s: heuristic,
    }


class TestPairingAndCI(unittest.TestCase):
    def test_pairing_swaps_seats_same_pair(self):
        i0, j0, first0 = mp.benchmark_pairing(0, 14)
        i1, j1, first1 = mp.benchmark_pairing(1, 14)
        self.assertEqual((i0, j0), (i1, j1))
        self.assertTrue(first0)
        self.assertFalse(first1)

    def test_pairing_covers_decks_and_never_self(self):
        seen = set()
        for g in range(2 * 14 * 13):
            i, j, _ = mp.benchmark_pairing(g, 14)
            self.assertNotEqual(i, j)
            seen.add(i)
        self.assertEqual(seen, set(range(14)))

    def test_wilson_ci(self):
        lo, hi = mp.wilson_ci(150, 0, 200)
        self.assertLess(lo, 0.75)
        self.assertGreater(hi, 0.75)
        self.assertGreater(lo, 0.5)
        self.assertEqual(mp.wilson_ci(0, 0, 0), (None, None))

    def test_dedupe_decks_limit_14(self):
        named = [(f"arch{i % 3}/var{i}", [1]) for i in range(20)]
        decks, names = mp._dedupe_decks(named)
        self.assertEqual(len(decks), 3)
        named = [(f"arch{i}", [1]) for i in range(20)]
        decks, _ = mp._dedupe_decks(named)
        self.assertEqual(len(decks), 14)


class TestVerdict(unittest.TestCase):
    def _rec(self, composite, fp="aaa", snap=None):
        rec = {"composite": composite,
               "model": {"fingerprint": fp}, "opponents": {}}
        if snap:
            rec["opponents"]["snapshot"] = snap
        return rec

    def test_baseline_first(self):
        v = mp.verdict_for(self._rec(0.6), None)
        self.assertEqual(v["verdict"], "baseline")

    def test_progress_stagnant_regress_by_delta(self):
        prev = self._rec(0.60, fp="old")
        self.assertEqual(
            mp.verdict_for(self._rec(0.65), prev)["verdict"],
            "progress")
        self.assertEqual(
            mp.verdict_for(self._rec(0.61), prev)["verdict"],
            "stagnant")
        self.assertEqual(
            mp.verdict_for(self._rec(0.55), prev)["verdict"],
            "regress")

    def test_same_fingerprint_stagnant(self):
        prev = self._rec(0.60, fp="same")
        v = mp.verdict_for(self._rec(0.70, fp="same"), prev)
        self.assertEqual(v["verdict"], "stagnant")
        self.assertIn("指紋", v["reason"])

    def test_snapshot_ci_decides(self):
        prev = self._rec(0.60, fp="old")
        snap = {"ci_low": 0.55, "ci_high": 0.70}
        v = mp.verdict_for(self._rec(0.60, snap=snap), prev)
        self.assertEqual(v["verdict"], "progress")
        snap = {"ci_low": 0.30, "ci_high": 0.45}
        v = mp.verdict_for(self._rec(0.60, snap=snap), prev)
        self.assertEqual(v["verdict"], "regress")


class TestRunPipeline(unittest.TestCase):
    def test_fake_model_run_and_history(self):
        from evolution import make_heuristic_greedy_policy
        decks, names = _decks(4)
        with tempfile.TemporaryDirectory() as tmp:
            rec = mp.run_model_progress(
                base_dir=tmp, games=20, decks=decks,
                deck_names=names,
                model_policy=make_heuristic_greedy_policy(),
                opponent_factories=_factories())
            self.assertTrue(rec["ok"], rec)
            self.assertEqual(rec["deck_count"], 4)
            for key in ("random", "heuristic"):
                entry = rec["opponents"][key]
                self.assertEqual(entry["games"], 20)
                self.assertEqual(
                    entry["wins"] + entry["losses"]
                    + entry["draws"], 20)
                self.assertIsNotNone(entry["avg_turns"])
                self.assertEqual(
                    entry["first"]["games"]
                    + entry["second"]["games"], 20)
            # 啟發式冒充模型 vs 隨機應明顯佔優
            self.assertGreater(
                rec["opponents"]["random"]["winrate"], 0.5)
            self.assertIsNotNone(rec["composite"])
            self.assertEqual(rec["verdict"]["verdict"], "baseline")
            # 無快照明示
            self.assertTrue(any("快照" in n for n in rec["notes"]))
            history = mp.load_history(tmp)
            self.assertEqual(len(history), 1)
            # 第二次：與上次比對（同指紋 None 不觸發停滯捷徑）
            rec2 = mp.run_model_progress(
                base_dir=tmp, games=20, decks=decks,
                deck_names=names,
                model_policy=make_heuristic_greedy_policy(),
                opponent_factories=_factories())
            self.assertEqual(len(mp.load_history(tmp)), 2)
            self.assertIsNotNone(rec2["previous_composite"])
            # 固定 seed 可重現：同條件勝率一致
            self.assertEqual(rec["composite"], rec2["composite"])

    def test_snapshot_opponent_included(self):
        from evolution import make_heuristic_greedy_policy
        decks, names = _decks(2)
        with tempfile.TemporaryDirectory() as tmp:
            rec = mp.run_model_progress(
                base_dir=tmp, games=10, decks=decks,
                deck_names=names,
                model_policy=make_heuristic_greedy_policy(),
                opponent_factories=_factories(),
                snapshot_policy=make_heuristic_greedy_policy())
            self.assertIn("snapshot", rec["opponents"])
            self.assertEqual(
                rec["opponents"]["snapshot"]["games"], 10)

    def test_no_decks_fails_explicitly(self):
        rec = mp.run_model_progress(
            decks=[], model_policy=lambda e, p: 158,
            opponent_factories=_factories(), save=False)
        self.assertFalse(rec["ok"])
        self.assertIn("無可用牌組", rec["error"])

    def test_format_outputs(self):
        text = mp.format_progress_history([])
        self.assertIn("尚無", text)
        rec = {"ok": True, "time": "2026-12-15 18:00:00",
               "seed": mp.BENCH_SEED, "games_per_opponent": 200,
               "deck_count": 14, "composite": 0.62,
               "previous_composite": 0.58,
               "previous_time": "2026-12-14 18:00:00",
               "model": {"path": "data/sv_eval_model_v2.pt",
                         "mtime_str": "2026-12-15 17:00:00",
                         "fingerprint": "abc123"},
               "buffer": {"samples": 8192,
                          "cumulative_added": 65536},
               "train_total_steps": 12345, "elapsed_sec": 60.0,
               "verdict": {"verdict": "progress",
                           "reason": "進度分較上次 +4.0pp"},
               "opponents": {"random": {
                   "wins": 160, "losses": 40, "draws": 0,
                   "winrate": 0.8, "ci_low": 0.74, "ci_high": 0.85,
                   "draw_rate": 0.0, "avg_turns": 9.5,
                   "first": {"winrate": 0.82},
                   "second": {"winrate": 0.78}}},
               "notes": []}
        text = mp.format_progress_record(rec)
        self.assertIn("判讀：進步", text)
        self.assertIn("buffer 樣本：8192", text)
        hist = mp.format_progress_history([rec, rec])
        self.assertIn("進度分趨勢", hist)


class TestFreezeAndContext(unittest.TestCase):
    def test_freeze_without_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = mp.freeze_snapshot(base_dir=tmp)
            self.assertFalse(result["ok"])
            self.assertIn("尚無", result["error"])

    def test_freeze_and_find_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = os.path.join(tmp, "data")
            os.makedirs(data)
            with open(os.path.join(data, "sv_eval_model_v2.pt"),
                      "wb") as f:
                f.write(b"fake-weights")
            result = mp.freeze_snapshot(base_dir=tmp)
            self.assertTrue(result["ok"], result)
            self.assertTrue(os.path.isfile(result["path"]))
            snap = mp.find_snapshot(base_dir=tmp)
            self.assertIsNotNone(snap)
            self.assertEqual(snap["path"], result["path"])
            ctx = mp.collect_context(base_dir=tmp)
            self.assertTrue(ctx["model"]["exists"])
            self.assertIsNotNone(ctx["model"]["fingerprint"])
            self.assertIsNone(ctx["buffer"]["samples"])


class TestUIAdapter(unittest.TestCase):
    def test_control_panel_wrappers(self):
        import control_panel as cp
        self.assertEqual(cp.MODEL_PROGRESS_DEFAULT_GAMES, 200)
        self.assertIn(200, cp.MODEL_PROGRESS_GAME_OPTIONS)
        # 局數白名單外退預設
        seen = {}

        def runner(base_dir=None, games=None,
                   progress_callback=None):
            seen["games"] = games
            return {"ok": True}

        cp.run_model_progress_for_ui(games=999, runner=runner)
        self.assertEqual(seen["games"], 200)
        cp.run_model_progress_for_ui(games=100, runner=runner)
        self.assertEqual(seen["games"], 100)
        rows = cp.model_progress_table_rows({
            "ok": True, "opponents": {"random": {
                "wins": 1, "losses": 2, "draws": 3,
                "winrate": 0.5, "ci_low": 0.4, "ci_high": 0.6,
                "draw_rate": 0.5, "avg_turns": 10,
                "first": {"winrate": 0.6},
                "second": {"winrate": 0.4}}}})
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(rows[0]), 8)
        self.assertEqual(rows[0][1], "1-2-3")
        self.assertEqual(cp.model_progress_table_rows(
            {"ok": False}), [])


if __name__ == "__main__":
    unittest.main()
