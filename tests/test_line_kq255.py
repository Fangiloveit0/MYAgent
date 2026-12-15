"""線KQ255：主流牌組專用訓練環境。

一般（主流+變體演化）/主流專用（僅14套主流代表、
無變體生成/無淘汰、獨立狀態檔、樣本照入 buffer、
CR 照常統計）。兩種模型用第5頁固定 seed 比對。
"""
import json
import os
import random
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
import ladder_sandbox as ls  # noqa: E402

SRC = open(os.path.join(ROOT, "sv_ai_v2", "control_panel.py"),
           encoding="utf-8").read()


def deck(start):
    return [str(start + i) for i in range(40)]


class _DB:
    pass


def make_db():
    db = _DB()
    db.cards = {}
    for cid in range(7):
        for i in range(300):
            key = str((cid + 1) * 1000 + i)
            db.cards[key] = {
                "class_id": cid + 1, "is_include_rotation": True,
                "name": key, "cost": 1, "deck_enabled_num": 3}
    return db


# 7 職業 x 2 套主流 = 14 套，每套另帶 1 個變體
META = [{"name": f"Meta{c}-{j}", "slug": f"m{c}_{j}",
         "class_id": c, "deck_ids": deck(c * 1000 + j * 100),
         "prior": 1.0,
         "variants": [{"name": "v1",
                       "deck_ids": deck(c * 1000 + 50 + j * 100),
                       "weight": 1}]}
        for c in range(1, 8) for j in range(2)]


class TestLineKQ255(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.base, "data", "decks"))
        self.db = make_db()

    def test_parse_mode(self):
        self.assertEqual(ls.parse_sandbox_mode("meta_only"),
                         "meta_only")
        self.assertEqual(
            ls.parse_sandbox_mode("主流專用（僅14套主流）"),
            "meta_only")
        self.assertEqual(ls.parse_sandbox_mode("general"),
                         "general")
        self.assertEqual(ls.parse_sandbox_mode(None), "general")
        self.assertEqual(ls.parse_sandbox_mode("未知模式"),
                         "general")
        self.assertIn("主流專用", ls.sandbox_mode_label("meta_only"))

    def test_meta_only_roster_only_14_representatives(self):
        # 匯入牌組與變體都不進主流專用；每職業20名分給2套=每套10副本共140
        path = os.path.join(self.base, "data", "decks", "匯入.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"name": "匯入牌組",
                       "deck_ids": deck(2100)}, f)
        state, _info = ls.create_sandbox_state(
            self.db, meta_pool=META, agents_per_class=20,
            base_dir=self.base, sandbox_mode="meta_only")
        self.assertEqual(len(state["agents"]), 140)
        self.assertEqual({a["origin"] for a in state["agents"]},
                         {"representative"})
        self.assertEqual(
            {a["slug"] for a in state["agents"]},
            {f"m{c}_{j}" for c in range(1, 8) for j in range(2)})
        self.assertEqual(state["sandbox_mode"], "meta_only")

    def test_general_roster_still_has_variants(self):
        state, _info = ls.create_sandbox_state(
            self.db, meta_pool=META, agents_per_class=4,
            base_dir=self.base)
        self.assertEqual(len(state["agents"]), 28)
        self.assertTrue(any(a["origin"] != "representative"
                            for a in state["agents"]))

    def test_meta_only_prunes_polluted_roster(self):
        state, _ = ls.create_sandbox_state(
            self.db, meta_pool=META, agents_per_class=4,
            base_dir=self.base)
        self.assertEqual(len(state["agents"]), 28)
        info = ls.ensure_roster(
            state, self.db, meta_pool=META, base_dir=self.base,
            agents_per_class=2, sandbox_mode="meta_only")
        self.assertEqual(len(state["agents"]), 14)
        self.assertTrue(info["pruned"])
        self.assertTrue(all(
            a["origin"] == "representative"
            for a in state["agents"]))

    def test_meta_only_no_elimination_cr_kept(self):
        state, _ = ls.create_sandbox_state(
            self.db, meta_pool=META, agents_per_class=2,
            base_dir=self.base, sandbox_mode="meta_only")
        for agent in state["agents"]:
            agent["cr"] = 1000.0
            agent["games"] = 100
        outcome = ls.eliminate_and_refill(
            state, self.db, meta_pool=META, base_dir=self.base,
            agents_per_class=2, sandbox_mode="meta_only")
        self.assertEqual(outcome["eliminated"], [])
        self.assertEqual(len(state["agents"]), 14)

    def test_meta_only_round_and_separate_state_file(self):
        logs = []
        result = ls.run_sandbox(
            db=self.db, meta_pool=META, hours=0, max_rounds=2,
            games_per_agent=2, agents_per_class=20,
            base_dir=self.base, seed=7,
            play_fn=lambda a, b, first, seed: 1,
            log_callback=logs.append, sandbox_mode="meta_only",
            policy_mode="heuristic", collect_training=False)
        self.assertTrue(result["ok"], result.get("error"))
        self.assertEqual(result["sandbox_mode"], "meta_only")
        self.assertEqual(result["eliminated_total"], 0)
        self.assertEqual(len(result["state"]["agents"]), 140)
        self.assertTrue(any("主流專用" in m for m in logs))
        # 獨立狀態檔：一般模式檔案未被建立/污染
        self.assertTrue(os.path.exists(
            ls.state_path(self.base, "meta_only")))
        self.assertFalse(os.path.exists(ls.state_path(self.base)))
        loaded = ls.load_state(self.base, "meta_only")
        self.assertEqual(loaded["sandbox_mode"], "meta_only")
        self.assertEqual(loaded["round"], 2)
        self.assertTrue(all(a["games"] > 0
                            for a in loaded["agents"]))
        # 一般模式讀不到主流專用狀態
        self.assertIsNone(ls.load_state(self.base))

    def test_ui_wiring(self):
        for text in ("訓練環境", "_sandbox_mode_selector",
                     "_selected_sandbox_mode", "sandbox_mode_widget",
                     "主流專用（僅14套主流）",
                     "一般（主流+變體演化）",
                     "sandbox_mode=sandbox_mode"):
            self.assertIn(text, SRC)
        import control_panel as cp
        clean = cp.sanitize_sandbox_params(
            {"sandbox_mode": "meta_only"})
        self.assertEqual(clean["sandbox_mode"],
                         "主流專用（僅14套主流）")
        clean = cp.sanitize_sandbox_params(
            {"sandbox_mode": "亂寫"})
        self.assertEqual(clean["sandbox_mode"],
                         "一般（主流+變體演化）")


if __name__ == "__main__":
    unittest.main()
