"""Step69 測試：每職業 AI 上限 100（共 700 名）+ 效能保護。

Nai CPU 47% 不吃壓力，想每職業調到 100。覆蓋：上限
40->100（後端/UI/CLI 文案）、700 名族群建立與指紋
不重複、配對視窗化（2100 局賽程完整/每名 6 局/
CR 接近）、存檔差異記錄（700 名不存完整牌組、緊湊
JSON、載入還原）、淘汰上限依名額比例、UI 自動刷新
狀態未變更跳過重建。
執行：python3 tests/test_step69.py（在 step69/ 目錄下）
"""
import json
import os
import random
import sys
import tempfile
import types
import unittest
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.dirname(__file__))

for _name in ("cv2", "httpx", "imagehash"):
    sys.modules.setdefault(_name, types.ModuleType(_name))

import ladder_sandbox as ls  # noqa: E402
from test_step59 import make_db_and_pool  # noqa: E402


class TestCap100(unittest.TestCase):
    def test_parse_up_to_100(self):
        self.assertEqual(ls.MAX_AGENTS_PER_CLASS, 100)
        self.assertEqual(ls.parse_agents_per_class(100), 100)
        self.assertEqual(ls.parse_agents_per_class("100"), 100)
        self.assertEqual(ls.parse_agents_per_class(None), 10)
        for bad in (0, 101, -1, "abc", 2.5, True):
            with self.assertRaises(ValueError):
                ls.parse_agents_per_class(bad)
        self.assertIn("1-100", ls.SANDBOX_HINT)
        self.assertIn("700", ls.SANDBOX_HINT)

    def test_ui_and_cli_wiring(self):
        with open(os.path.join(SRC, "control_panel.py"),
                  encoding="utf-8") as f:
            panel_src = f.read()
        self.assertIn("SANDBOX_AGENTS_PER_CLASS_RANGE = (1, 100)",
                      panel_src)
        self.assertNotIn("1-40", panel_src)
        with open(os.path.join(SRC, "main.py"),
                  encoding="utf-8") as f:
            main_src = f.read()
        self.assertIn("範圍 1-100", main_src)
        self.assertNotIn("範圍 1-40", main_src)


class TestSevenHundredAgents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db, cls.pool = make_db_and_pool()
        cls.state, cls.info = ls.create_sandbox_state(
            cls.db, meta_pool=cls.pool, agents_per_class=100,
            rng=random.Random(1))

    def test_roster_700_unique_fingerprints(self):
        self.assertEqual(ls.roster_counts(self.state),
                         {cid: 100 for cid in range(1, 8)})
        self.assertEqual(len(self.state["agents"]), 700)
        fps = [a["fingerprint"] for a in self.state["agents"]]
        self.assertEqual(len(set(fps)), 700)
        names = [a["name"] for a in self.state["agents"]]
        self.assertEqual(len(set(names)), 700)
        self.assertTrue(all(
            len(a["deck_ids"]) == 40
            for a in self.state["agents"]))
        self.assertEqual(self.info["warnings"], [])

    def test_resize_40_to_100_keeps_existing(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, agents_per_class=40,
            rng=random.Random(1))
        keep_ids = {a["id"] for a in state["agents"]}
        info = ls.resize_roster(
            state, db, meta_pool=pool, agents_per_class=100,
            rng=random.Random(2))
        self.assertEqual(len(info["added"]), 420)
        self.assertEqual(ls.roster_counts(state),
                         {cid: 100 for cid in range(1, 8)})
        self.assertTrue(keep_ids <=
                        {a["id"] for a in state["agents"]})
        fps = [a["fingerprint"] for a in state["agents"]]
        self.assertEqual(len(set(fps)), 700)

    def test_schedule_2100_games_windowed_pairing(self):
        rng = random.Random(2)
        agents = [dict(a) for a in self.state["agents"]]
        for agent in agents:
            agent["cr"] = 1500 + rng.gauss(0, 150)
        schedule = ls.schedule_round(
            agents, 6, rng=random.Random(3))
        self.assertEqual(len(schedule), 2100)
        counts = Counter()
        for game in schedule:
            self.assertNotEqual(game["a_id"], game["b_id"])
            counts[game["a_id"]] += 1
            counts[game["b_id"]] += 1
        self.assertEqual(set(counts.values()), {6})
        # 視窗配對仍應 CR 接近：平均 CR 差遠小於隨機配對
        by_id = {a["id"]: a for a in agents}
        diffs = [abs(by_id[g["a_id"]]["cr"]
                     - by_id[g["b_id"]]["cr"])
                 for g in schedule]
        self.assertLess(sum(diffs) / len(diffs), 60.0)

    def test_small_pairing_unchanged_exact(self):
        agents = [{"id": f"a{i}", "cr": 1500 + i * 10,
                   "archetype": "x"} for i in range(10)]
        pairs, byes = ls.pair_agents(
            agents, rng=random.Random(1),
            recent_pairs=[("a9", "a8")])
        self.assertEqual(len(pairs), 5)
        self.assertEqual(byes, [])
        seen = [a["id"] for pair in pairs for a in pair]
        self.assertEqual(sorted(seen),
                         [f"a{i}" for i in range(10)])

    def test_save_diff_only_compact_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = ls.save_state(self.state, tmp)
            with open(path, encoding="utf-8") as f:
                raw_text = f.read()
            raw = json.loads(raw_text)
            # 差異記錄：700 名皆不存完整 40 張，基準只存一份組
            self.assertEqual(
                sum(1 for a in raw["agents"]
                    if "deck_ids" in a), 0)
            self.assertLessEqual(len(raw["baselines"]), 20)
            self.assertTrue(all(
                a.get("deck_diff") is not None
                for a in raw["agents"]))
            # 緊湊 JSON：無逐鍵換行 indent
            self.assertNotIn("\n", raw_text.strip())
            loaded = ls.load_state(tmp)
            self.assertEqual(len(loaded["agents"]), 700)
            self.assertTrue(all(
                len(a["deck_ids"]) == 40
                for a in loaded["agents"]))
            self.assertEqual(
                {a["fingerprint"] for a in loaded["agents"]},
                {a["fingerprint"] for a in self.state["agents"]})
            # 存檔不破壞記憶體狀態（deck_ids 仍在）
            self.assertTrue(all(
                len(a["deck_ids"]) == 40
                for a in self.state["agents"]))


class TestEliminationScaling(unittest.TestCase):
    def test_default_max_eliminations(self):
        self.assertEqual(ls.default_max_eliminations(10), 3)
        self.assertEqual(ls.default_max_eliminations(40), 4)
        self.assertEqual(ls.default_max_eliminations(100), 10)
        self.assertEqual(ls.default_max_eliminations(1), 3)
        self.assertEqual(ls.default_max_eliminations(None), 3)

    def test_eliminate_uses_scaled_cap_by_default(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, agents_per_class=100,
            rng=random.Random(1))
        # 精靈全員低 CR 且打滿定位期：預設上限 10 名
        for agent in state["agents"]:
            if agent["class_id"] == 1:
                agent["cr"] = 1400.0
                agent["games"] = 30
        outcome = ls.eliminate_and_refill(
            state, db, meta_pool=pool, agents_per_class=100,
            rng=random.Random(2))
        forest_out = [e for e in outcome["eliminated"]
                      if e["class_id"] == 1]
        self.assertEqual(len(forest_out), 10)
        self.assertEqual(ls.roster_counts(state),
                         {cid: 100 for cid in range(1, 8)})


class TestAutoRefreshSkip(unittest.TestCase):
    def test_skip_if_unchanged_wiring(self):
        with open(os.path.join(SRC, "control_panel.py"),
                  encoding="utf-8") as f:
            src = f.read()
        self.assertIn("skip_if_unchanged=True", src)
        self.assertIn("_sandbox_state_signature", src)
        self.assertIn("setUpdatesEnabled(False)", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
