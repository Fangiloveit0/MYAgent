"""Step63 測試：起始 CR 改 1500（Nai 要求）。

覆蓋：ladder_cr / ladder_sandbox 起始 CR 與淘汰門檻同步
1500、段位整體上移 500（起始仍黃金）、舊版狀態（起始
1000）載入時整體 +500 遷移且只遷移一次、新狀態不誤加、
UI/CLI 文案同步 CR<1500。
執行：python3 tests/test_step63.py（在 step63/ 目錄下）
"""
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)

import ladder_cr as lc  # noqa: E402
import ladder_sandbox as ls  # noqa: E402


class TestInitialCR1500(unittest.TestCase):
    def test_constants_and_tiers(self):
        self.assertEqual(lc.INITIAL_CR, 1500.0)
        self.assertEqual(ls.INITIAL_CR, 1500.0)
        self.assertEqual(ls.ELIMINATION_CR, 1500.0)
        # 起始仍落在黃金，段位整體上移 500
        self.assertEqual(lc.tier_of(1500), "-")
        self.assertEqual(lc.tier_of(1299), "-")
        self.assertEqual(lc.tier_of(1599), "-")
        self.assertEqual(lc.tier_of(1600), "-")
        self.assertEqual(lc.tier_of(1649), "-")
        # Step65 高段改名 Epic/Ultimate/Legend
        self.assertEqual(lc.tier_of(1650), "Epic")
        self.assertEqual(lc.tier_of(1750), "Ultimate")
        self.assertEqual(lc.tier_of(1850), "Legend")
        self.assertEqual(lc.k_factor(2200, 100), 16.0)
        self.assertIn("1500", lc.LADDER_HINT)
        self.assertIn("CR 跌破 1500", ls.SANDBOX_HINT)

    def test_new_states_start_at_1500(self):
        self.assertEqual(lc.default_state()["model_cr"], 1500.0)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(lc.load_state(tmp)["model_cr"], 1500.0)
        state = ls.default_state()
        self.assertEqual(state["cr_scale_version"],
                         ls.CR_SCALE_VERSION)

    def test_legacy_ladder_state_migrates_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = lc.state_path(tmp)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            legacy = {"model_cr": 1050.0, "model_games": 10,
                      "model_wins": 6, "model_losses": 4,
                      "model_draws": 0,
                      "opponents": {"甲": {"cr": 950.0, "games": 10,
                                           "wins": 4, "losses": 6,
                                           "draws": 0}},
                      "history": [{"cr_before": 1000.0,
                                   "cr_after": 1050.0,
                                   "delta": 50.0, "games": 10,
                                   "tier": "-"}]}
            with open(path, "w", encoding="utf-8") as f:
                json.dump(legacy, f)
            loaded = lc.load_state(tmp)
            self.assertEqual(loaded["model_cr"], 1550.0)
            self.assertEqual(loaded["opponents"]["甲"]["cr"], 1450.0)
            self.assertEqual(loaded["history"][0]["cr_after"], 1550.0)
            # 存回後再載入不重複 +500
            lc.save_state(loaded, tmp)
            self.assertEqual(lc.load_state(tmp)["model_cr"], 1550.0)

    def test_legacy_sandbox_state_migrates_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = ls.state_path(tmp)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            legacy = ls.default_state()
            legacy.pop("cr_scale_version", None)
            legacy["agents"] = [
                {"id": "a1", "name": "舊AI", "cr": 980.0,
                 "games": 40, "class_id": 2, "deck_ids": []},
                {"id": "a2", "name": "強AI", "cr": 1200.0,
                 "games": 40, "class_id": 2, "deck_ids": []}]
            legacy["eliminated"] = [{"name": "淘汰者", "cr": 900.0}]
            with open(path, "w", encoding="utf-8") as f:
                json.dump(legacy, f)
            loaded = ls.load_state(tmp)
            crs = {a["id"]: a["cr"] for a in loaded["agents"]}
            # 980 -> 1480 仍低於新門檻 1500（相對位置不變），
            # 不會因門檻上移被整批誤刪到更低
            self.assertEqual(crs, {"a1": 1480.0, "a2": 1700.0})
            self.assertEqual(loaded["eliminated"][0]["cr"], 1400.0)
            ls.save_state(loaded, tmp)
            again = ls.load_state(tmp)
            self.assertEqual(
                {a["id"]: a["cr"] for a in again["agents"]}, crs)

    def test_ui_and_cli_copy_synced(self):
        for name in ("control_panel.py", "main.py"):
            with open(os.path.join(SRC, name),
                      encoding="utf-8") as f:
                text = f.read()
            self.assertIn("CR<1500", text, name)
            self.assertNotIn("CR<1000", text, name)


if __name__ == "__main__":
    unittest.main()
