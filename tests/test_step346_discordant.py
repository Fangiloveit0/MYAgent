# -*- coding: utf-8 -*-
"""Step346：雙臂對照評估 discordant m＋逐局 outcome 落檔。

配對前提實查：對照評估兩臂同 BENCH_SEED/games/快照/牌組
順序，pairing 與 game_seed 只由局號決定，逐局 (對手,g)
對齊即真配對。缺逐局/配對鍵不一致明示無法計算。
"""
import json
import math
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


def _outcomes(results, seed0=1000):
    return [{"g": g, "game_seed": seed0 + g,
             "model_deck": g % 14, "opp_deck": (g + 1) % 14,
             "model_first": g % 2 == 0, "outcome": r,
             "turns": 9} for g, r in enumerate(results)]


def _record(results, opp="heuristic", **kw):
    rec = {"ok": True, "seed": 20261215,
           "deck_names": [f"牌組{i}" for i in range(14)],
           "train_total_steps": 61712,
           "opponents": {opp: {"winrate": 0.5,
                               "outcomes": _outcomes(results)}}}
    rec.update(kw)
    return rec


class TestDiscordantStats(unittest.TestCase):
    def test_counts_and_paired_diff(self):
        from parallel_arms import discordant_stats
        # A: 勝勝敗敗和勝敗和 ; B: 敗勝勝敗勝勝和和
        a = _record(["win", "win", "lose", "lose",
                     "draw", "win", "lose", "draw"])
        b = _record(["lose", "win", "win", "lose",
                     "win", "win", "draw", "draw"])
        st = discordant_stats(a, b)["heuristic"]
        self.assertEqual(st["n"], 8)
        self.assertEqual(st["b"], 1)   # A勝B敗：第0局
        self.assertEqual(st["c"], 1)   # A敗B勝：第2局
        self.assertEqual(st["m"], 2)
        self.assertEqual(st["draw_disc"], 2)  # 第4、6局
        # 分差 B-A: -1,0,+1,0,+0.5,0,+0.5,0 -> mean 0.125
        self.assertAlmostEqual(st["paired_diff"], 0.125)
        self.assertLess(st["ci_low"], st["paired_diff"])
        self.assertGreater(st["ci_high"], st["paired_diff"])
        self.assertAlmostEqual(st["z"], 0.0)

    def test_z_sign_and_magnitude(self):
        from parallel_arms import discordant_stats
        a = _record(["lose"] * 9 + ["win"])
        b = _record(["win"] * 9 + ["lose"])
        st = discordant_stats(a, b)["heuristic"]
        self.assertEqual((st["b"], st["c"], st["m"]), (1, 9, 10))
        self.assertAlmostEqual(st["z"], 8 / math.sqrt(10),
                               places=3)

    def test_missing_outcomes_explicit(self):
        from parallel_arms import (discordant_stats,
                                   format_discordant_lines)
        a = {"opponents": {"heuristic": {"winrate": 0.4}}}
        b = _record(["win", "lose"])
        st = discordant_stats(a, b)["heuristic"]
        self.assertIn("缺失", st["error"])
        text = "\n".join(format_discordant_lines(a, b))
        self.assertIn("無法計算", text)

    def test_misaligned_pair_key_refused(self):
        from parallel_arms import discordant_stats
        a = _record(["win", "lose"])
        b = _record(["lose", "win"])
        b["opponents"]["heuristic"]["outcomes"][1][
            "game_seed"] += 1
        st = discordant_stats(a, b)["heuristic"]
        self.assertIn("配對鍵不一致", st["error"])

    def test_unequal_games_refused(self):
        from parallel_arms import discordant_stats
        st = discordant_stats(_record(["win"]),
                              _record(["win", "lose"]))
        self.assertIn("局數不一致", st["heuristic"]["error"])


class TestFormatAndSave(unittest.TestCase):
    def test_format_compare_shows_m(self):
        from parallel_arms import format_compare_eval
        a = _record(["win", "lose", "lose"])
        b = _record(["lose", "win", "win"])
        for rec in (a, b):
            rec["opponents"]["heuristic"].update(
                {"ci_low": 0.1, "ci_high": 0.9,
                 "first": {"winrate": 0.5},
                 "second": {"winrate": 0.5}})
        text = format_compare_eval(a, b,
                                   {"knob_label": "覆蓋率×2"})
        self.assertIn("discordant m=3", text)
        self.assertIn("A勝B敗 b=1", text)
        self.assertIn("A敗B勝 c=2", text)
        self.assertIn("配對差（啟發式）：B−A +33.3pp", text)

    def test_format_shows_anchor_identity_and_notes(self):
        from parallel_arms import format_compare_eval
        snap = {"path": "/x/model_backups/027_anchor.pt",
                "fingerprint": "abcdef0123456789"}
        a = _record(["win"], snapshot=dict(snap),
                    model={"path": "/x/027_anchor.pt",
                           "fingerprint": "abcdef0123456789"},
                    notes=["鏡像警告範例"])
        b = _record(["lose"], snapshot=dict(snap),
                    model={"path": "/y/b.pt",
                           "fingerprint": "9999888877776666"},
                    notes=["鏡像警告範例"])
        text = format_compare_eval(a, b, {"knob_label": "k"})
        self.assertIn("快照錨：027_anchor.pt（fp abcdef012345）",
                      text)
        self.assertIn("A 臂主體與快照錨同權重（鏡像）", text)
        self.assertNotIn("B 臂主體與快照錨同權重", text)
        self.assertEqual(text.count("註：鏡像警告範例"), 1)

    def test_save_outcomes_jsonl_append(self):
        from parallel_arms import save_compare_eval_outcomes
        a = _record(["win", "lose"])
        b = _record(["lose", "win"])
        with tempfile.TemporaryDirectory() as tmp:
            path, rows = save_compare_eval_outcomes(
                tmp, a, b, {"knob_label": "覆蓋率×2"},
                now=1766000000)
            self.assertEqual(rows, 4)
            path2, rows2 = save_compare_eval_outcomes(
                tmp, a, b, {"knob_label": "覆蓋率×2"},
                now=1766003600)
            self.assertEqual((path2, rows2), (path, 4))
            with open(path, encoding="utf-8") as f:
                lines = [json.loads(x) for x in f if x.strip()]
            self.assertEqual(len(lines), 8)
            row = lines[0]
            for key in ("eval_id", "arm", "opponent",
                        "pair_key", "g", "game_seed",
                        "bench_seed", "model_deck_name",
                        "opp_deck_name", "model_first",
                        "outcome", "turns"):
                self.assertIn(key, row)
            self.assertEqual(row["pair_key"], "heuristic:0")
            self.assertEqual(lines[2]["arm"], "B")
            self.assertEqual(lines[2]["knob_label"], "覆蓋率×2")
            # 同 pair_key 兩臂 game_seed/先後攻一致（配對）
            self.assertEqual(lines[0]["game_seed"],
                             lines[2]["game_seed"])
            self.assertEqual(lines[0]["model_first"],
                             lines[2]["model_first"])

    def test_save_no_outcomes_no_file(self):
        from parallel_arms import save_compare_eval_outcomes
        with tempfile.TemporaryDirectory() as tmp:
            path, rows = save_compare_eval_outcomes(
                tmp, {"opponents": {}}, {"opponents": {}})
            self.assertEqual(rows, 0)
            self.assertFalse(os.path.exists(path))


class TestCollectOutcomesPipeline(unittest.TestCase):
    def test_run_collects_and_history_strips(self):
        import invariant_audit as ia
        import model_progress as mp
        from evolution import make_heuristic_greedy_policy
        from train_eval import make_random_policy
        named = ia.load_synthetic_decks()[:4]
        decks = [d[1] for d in named]
        names = [d[0] for d in named]
        heuristic = make_heuristic_greedy_policy()
        factories = {
            "random": lambda s: make_random_policy(
                random.Random(s ^ 0x5EED)),
            "heuristic": lambda s: heuristic,
        }
        with tempfile.TemporaryDirectory() as tmp:
            rec = mp.run_model_progress(
                base_dir=tmp, games=10, decks=decks,
                deck_names=names, model_policy=heuristic,
                opponent_factories=factories,
                collect_outcomes=True)
            self.assertTrue(rec["ok"], rec)
            for key in ("random", "heuristic"):
                out = rec["opponents"][key]["outcomes"]
                self.assertEqual(len(out), 10)
                self.assertEqual([r["g"] for r in out],
                                 list(range(10)))
                for r in out:
                    self.assertIn(r["outcome"],
                                  ("win", "lose", "draw"))
                    i, j, first = mp.benchmark_pairing(
                        r["g"], len(decks))
                    self.assertEqual(
                        (r["model_deck"], r["opp_deck"],
                         r["model_first"]), (i, j, first))
            # 兩對手共用同一 game_seed 序列（paired）
            self.assertEqual(
                [r["game_seed"] for r in
                 rec["opponents"]["random"]["outcomes"]],
                [r["game_seed"] for r in
                 rec["opponents"]["heuristic"]["outcomes"]])
            # 歷史檔不存逐局
            history = mp.load_history(tmp)
            self.assertEqual(len(history), 1)
            for entry in history[0]["opponents"].values():
                self.assertNotIn("outcomes", entry)
            # 預設不收集（行為不變）
            rec2 = mp.run_model_progress(
                base_dir=tmp, games=4, decks=decks,
                deck_names=names, model_policy=heuristic,
                opponent_factories=factories, save=False)
            for entry in rec2["opponents"].values():
                self.assertNotIn("outcomes", entry)


if __name__ == "__main__":
    unittest.main()


class TestMaskedPaired(unittest.TestCase):
    def test_masked_paired_lines_and_save(self):
        from parallel_arms import (format_compare_eval,
                                   save_compare_eval_outcomes)
        a = _record(["win", "lose", "win", "lose"])
        b = _record(["win", "win", "win", "lose"])
        masked = _record(["lose", "lose", "win", "lose"])
        for rec, wr in ((a, .5), (b, .75), (masked, .25)):
            rec["opponents"]["heuristic"]["winrate"] = wr
        text = format_compare_eval(a, b, b_masked_record=masked)
        self.assertIn("B-masked−A -25.0pp", text)
        self.assertIn("B−B-masked +50.0pp", text)
        self.assertIn("discordant m=1", text)
        with tempfile.TemporaryDirectory() as td:
            _path, rows = save_compare_eval_outcomes(
                td, a, b, b_masked_record=masked)
            self.assertEqual(rows, 12)
            with open(_path, encoding="utf-8") as f:
                arms = [json.loads(x)["arm"] for x in f]
            self.assertEqual(arms.count("B-masked"), 4)
