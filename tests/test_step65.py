"""Step65 測試：CR 段位改名（Nai 定義）。

覆蓋：Epic>=1650/Ultimate>=1750/Legend>=1850、以下
青銅/白銀/黃金保留、Beyond 須 CR>=1850 且全體前 5%
（ceil 名額、同分並列、無全體資料不判定）、next_tier、
沙盒排行榜/職業篩選以全體判定、冠軍展示、ladder
summary/record_matches、UI 文案。
執行：python3 tests/test_step65.py（在 step65/ 目錄下）
"""
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)

import ladder_cr as lc  # noqa: E402
import ladder_sandbox as ls  # noqa: E402


def _agents(crs):
    return [{"id": f"a{i}", "name": f"AI{i}", "cr": float(cr),
             "games": 40, "wins": 20, "losses": 20, "draws": 0,
             "class_id": (i % 7) + 1, "deck_ids": []}
            for i, cr in enumerate(crs)]


class TestTierNames(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(lc.tier_of(1299), "-")
        self.assertEqual(lc.tier_of(1300), "-")
        self.assertEqual(lc.tier_of(1499), "-")
        self.assertEqual(lc.tier_of(1500), "-")
        self.assertEqual(lc.tier_of(1599), "-")
        self.assertEqual(lc.tier_of(1600), "-")
        self.assertEqual(lc.tier_of(1649), "-")
        self.assertEqual(lc.tier_of(1649), "-")
        self.assertEqual(lc.tier_of(1650), "Epic")
        self.assertEqual(lc.tier_of(1749), "Epic")
        self.assertEqual(lc.tier_of(1750), "Ultimate")
        self.assertEqual(lc.tier_of(1849), "Ultimate")
        self.assertEqual(lc.tier_of(1850), "Legend")
        self.assertEqual(lc.tier_of(3000), "Legend")

    def test_beyond_needs_top5_and_1850(self):
        # 70 名前 5% = ceil(3.5)=4 名
        pop = [2000, 1950, 1900, 1860, 1855] + [1500] * 65
        self.assertEqual(lc.beyond_cutoff(pop), 1860.0)
        self.assertEqual(lc.tier_of(2000, pop), "Beyond")
        self.assertEqual(lc.tier_of(1860, pop), "Beyond")
        # 第 5 名雖 >=1850 但不在前 5% -> Legend
        self.assertEqual(lc.tier_of(1855, pop), "Legend")
        # 前 5% 但 <1850 -> 不 Beyond
        pop2 = [1840] + [1500] * 69
        self.assertEqual(lc.tier_of(1840, pop2), "Ultimate")
        # 無全體資料不判定
        self.assertFalse(lc.is_beyond(3000))
        self.assertIsNone(lc.beyond_cutoff([]))

    def test_beyond_ties_included(self):
        pop = [1900] * 6 + [1500] * 64
        self.assertEqual(lc.tier_of(1900, pop), "Beyond")

    def test_next_tier(self):
        self.assertEqual(lc.next_tier(1600), ("Epic", 50.0))
        self.assertEqual(lc.next_tier(1700), ("Ultimate", 50.0))
        self.assertEqual(lc.next_tier(1800), ("Legend", 50.0))
        self.assertEqual(lc.next_tier(1900), ("Beyond", None))
        pop = [2000, 1950, 1900, 1860, 1855] + [1500] * 65
        self.assertEqual(lc.next_tier(1855, pop), ("Beyond", 5.0))
        self.assertEqual(lc.next_tier(2000, pop), (None, 0.0))

    def test_k_factor_legend(self):
        self.assertEqual(lc.k_factor(1850, 100), 16.0)
        self.assertEqual(lc.k_factor(1849, 100), 24.0)
        self.assertIn("Beyond", lc.LADDER_HINT)
        self.assertIn("Beyond", ls.SANDBOX_HINT)


class TestSandboxBeyond(unittest.TestCase):
    def test_leaderboard_and_class_filter(self):
        crs = [2000, 1950, 1900, 1860, 1855] + [1500] * 65
        state = {"round": 3, "total_games": 420,
                 "agents": _agents(crs), "eliminated": []}
        rows = ls.leaderboard(state)
        self.assertEqual([r["tier"] for r in rows[:5]],
                         ["Beyond"] * 4 + ["Legend"])
        # 職業篩選仍以全體前 5% 判定（a4 class5 第5名 Legend）
        class_rows = ls.leaderboard(state, class_id=5)
        top = class_rows[0]
        self.assertEqual(top["name"], "AI4")
        self.assertEqual(top["tier"], "Legend")
        text = ls.format_leaderboard(state)
        self.assertIn("Beyond", text)

    def test_champion_shows_beyond(self):
        crs = [2000] + [1500] * 69
        state = {"agents": _agents(crs)}
        champions = ls.class_champions(state)
        self.assertEqual(champions[0]["tier"], "Beyond")
        self.assertIn("Beyond",
                      ls.format_class_champions(state))


class TestLadderSummaryBeyond(unittest.TestCase):
    def test_summary_and_record(self):
        state = lc.default_state()
        state["model_cr"] = 2000.0
        state["opponents"] = {
            f"opp{i}": {"cr": 1500.0, "games": 40, "wins": 0,
                        "losses": 0, "draws": 0}
            for i in range(69)}
        text = lc.format_ladder_summary(state)
        self.assertIn("Beyond", text)
        self.assertIn("已達最高段位", text)
        rows = lc.ranked_opponents(state)
        self.assertTrue(all(r["tier"] == "-" for r in rows))
        change = lc.record_matches(state, {"opp0": {"wins": 1}})
        self.assertEqual(change["tier_after"], "Beyond")


class TestUIText(unittest.TestCase):
    def test_control_panel_hint(self):
        with open(os.path.join(SRC, "control_panel.py"),
                  encoding="utf-8") as f:
            src = f.read()
        self.assertIn("Epic 1650/Ultimate 1750/Legend 1850", src)
        self.assertIn("全體前 5% 為 Beyond", src)
        self.assertNotIn("青銅→宗師", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
