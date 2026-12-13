"""Step58 測試：變體換牌明細 / 睡眠持續訓練 / 天梯 CR。

覆蓋：deck_diff_detail（費用/張數變化/中文名優先/費用
曲線）、format_deck_diff（移除/加入逐卡明示）、UI 演進
結果顯示換牌明細、ladder_cr（段位/Elo 期望/零和更新/
K 係數/配對權重多樣性下限/紀錄與持久化/天梯榜）、
targeted 訓練 CR 整合（配對排序/CR 更新/顯示）、
overnight（循環輪次/時長上限/停止/連續失敗停/checkpoint
續跑/單輪失敗不崩/摘要顯示）、UI 睡眠訓練入口與提示。
執行：python3 tests/test_step58.py（在 step58/ 目錄下）
"""
import json
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)

import ladder_cr as lc  # noqa: E402
import overnight_training as ov  # noqa: E402

IDS = [str(10000000 + i) for i in range(40)]
CARDS = {cid: {"name": f"卡{i}", "name_ja": f"カード{i}",
               "cost": 1 + i % 8, "class_id": 2, "type": 1,
               "atk": 2, "hp": 2}
         for i, cid in enumerate(IDS)}
CARDS["20000001"] = {"name": "新卡A", "cost": 3, "class_id": 2,
                     "type": 1, "atk": 3, "hp": 3}
CARDS["20000002"] = {"name": "新卡B", "cost": 7, "class_id": 2,
                     "type": 1, "atk": 7, "hp": 7}
DB = types.SimpleNamespace(cards=CARDS)


class TestDeckDiffPresentation(unittest.TestCase):
    def test_diff_detail_counts_cost_curve(self):
        from evolution import deck_diff_detail
        base = IDS[:]
        variant = IDS[:-2] + ["20000001", "20000001"]
        diff = deck_diff_detail(base, variant, DB)
        self.assertEqual(diff["diff_count"], 2)
        added = diff["added"][0]
        self.assertEqual(added["name"], "新卡A")  # 中文名優先
        self.assertEqual(added["cost"], 3)
        self.assertEqual(added["base_count"], 0)
        self.assertEqual(added["variant_count"], 2)
        self.assertEqual(len(diff["removed"]), 2)
        self.assertIn(3, diff["cost_curve_after"])

    def test_format_deck_diff_explicit(self):
        from evolution import deck_diff_detail, format_deck_diff
        variant = IDS[:-1] + ["20000002"]
        text = format_deck_diff(
            deck_diff_detail(IDS, variant, DB), base_name="我的皇家")
        self.assertIn("共換 1 張", text)
        self.assertIn("移除：", text)
        self.assertIn("加入：", text)
        self.assertIn("+ 7費 新卡B ×1", text)
        self.assertIn("我的皇家 0 張 -> 變體 1 張", text)
        self.assertIn("費用曲線", text)

    def test_format_deck_diff_identical(self):
        from evolution import deck_diff_detail, format_deck_diff
        text = format_deck_diff(deck_diff_detail(IDS, IDS, DB))
        self.assertIn("完全相同", text)

    def test_ui_result_shows_diff(self):
        import control_panel as cp
        outcome = {"ok": True, "parent_name": "皇家_20261212",
                   "parent_count": 40, "message": "變體演進完成",
                   "result": {
                       "original_winrate": 0.5,
                       "best_variant": {
                           "winrate": 0.731, "diff_count": 4,
                           "saved_path": "x/evolved.txt",
                           "diff": {
                               "added": [{"card_id": "20000001",
                                          "count": 2, "name": "新卡A",
                                          "cost": 3, "base_count": 0,
                                          "variant_count": 2}],
                               "removed": [{"card_id": IDS[0],
                                            "count": 2, "name": "卡0",
                                            "cost": 1, "base_count": 2,
                                            "variant_count": 0}],
                               "diff_count": 2}},
                       "history": [{"generation": 0,
                                    "best_winrate": 0.692}]}}
        text = cp.format_variant_evolution_result(outcome)
        self.assertIn("換牌明細", text)
        self.assertIn("新卡A", text)
        self.assertIn("卡0", text)


class TestLadderCR(unittest.TestCase):
    def test_tiers(self):
        self.assertEqual(lc.tier_of(500), "-")
        self.assertEqual(lc.tier_of(1500), "-")
        self.assertEqual(lc.tier_of(1600), "-")
        self.assertEqual(lc.tier_of(1649), "-")
        # Step65 段位改名：Epic/Ultimate/Legend/Beyond
        self.assertEqual(lc.tier_of(1650), "Epic")
        self.assertEqual(lc.tier_of(1750), "Ultimate")
        self.assertEqual(lc.tier_of(2150), "Legend")
        self.assertEqual(lc.tier_of(2500), "Legend")
        name, gap = lc.next_tier(1600)
        self.assertEqual((name, gap), ("Epic", 50.0))
        self.assertEqual(lc.next_tier(2400), ("Beyond", None))

    def test_expected_and_zero_sum(self):
        self.assertAlmostEqual(lc.expected_score(1000, 1000), 0.5)
        self.assertGreater(lc.expected_score(1400, 1000), 0.9)
        # Step118：基礎±15+分差調整封頂10
        new_a, new_b, delta = lc.update_cr(1000, 1400, 1.0)
        self.assertEqual(delta, 25.0)  # 低分贏最多 +25
        self.assertAlmostEqual(new_a - 1000, -(new_b - 1400),
                               places=1)
        _, _, delta2 = lc.update_cr(1400, 1000, 1.0)
        self.assertEqual(delta2, 5.0)  # 高分贏最少 +5

    def test_k_factor(self):
        self.assertEqual(lc.k_factor(1000, 0), 40.0)
        self.assertEqual(lc.k_factor(1000, 100), 24.0)
        self.assertEqual(lc.k_factor(2200, 100), 16.0)

    def test_matchmaking_weights(self):
        weights = lc.matchmaking_weights(
            1000, [1000, 1200, 1800, 600])
        self.assertEqual(len(weights), 4)
        self.assertAlmostEqual(sum(weights), 1.0, places=4)
        self.assertEqual(max(weights), weights[0])  # 同段最高
        self.assertGreater(weights[2], 0)  # 多樣性下限不為零

    def test_record_and_persist(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = lc.load_state(tmp)
            self.assertEqual(state["model_cr"], 1500.0)
            change = lc.record_matches(state, {
                "線索皇家": {"wins": 2, "losses": 0, "draws": 0},
                "跳費龍": {"wins": 0, "losses": 2, "draws": 0}})
            self.assertEqual(change["games"], 4)
            self.assertEqual(state["model_games"], 4)
            lc.save_state(state, tmp)
            loaded = lc.load_state(tmp)
            self.assertEqual(loaded["model_cr"], state["model_cr"])
            self.assertIn("線索皇家", loaded["opponents"])
            rows = lc.ranked_opponents(loaded)
            self.assertEqual(rows[0]["name"], "跳費龍")  # 贏模型升分
            text = lc.format_ladder_summary(loaded, change=change)
            self.assertIn("天梯 CR", text)
            self.assertIn("本輪 CR 變化", text)


class TestTargetedLadderIntegration(unittest.TestCase):
    def test_targeted_updates_cr(self):
        import targeted_training as tt
        entries = [{"name": "對手甲", "archetype": "甲",
                    "slug": "a", "deck_ids": IDS, "weight": 1.0},
                   {"name": "對手乙", "archetype": "乙",
                    "slug": "b", "deck_ids": IDS, "weight": 1.0}]
        orig_entries = tt.opponent_entries
        tt.opponent_entries = lambda db, p=None: (entries, [])
        try:
            with tempfile.TemporaryDirectory() as tmp:
                def evaluate(main_ids, db, ents):
                    return {"winrate": 0.75, "games": 4, "wins": 3,
                            "losses": 1, "draws": 0,
                            "per_opponent": {
                                "對手甲": {"name": "對手甲",
                                           "games": 2, "wins": 2,
                                           "losses": 0, "draws": 0,
                                           "winrate": 1.0},
                                "對手乙": {"name": "對手乙",
                                           "games": 2, "wins": 1,
                                           "losses": 1, "draws": 0,
                                           "winrate": 0.5}},
                            "warnings": []}
                result = tt.run_targeted_training(
                    IDS, main_name="皇家", db=DB, episodes=10,
                    base_dir=tmp, evaluate_fn=evaluate,
                    train_fn=lambda *a, **k: {"ok": True})
                self.assertTrue(result["ok"], result.get("error"))
                self.assertIsNotNone(result["ladder"])
                self.assertEqual(result["ladder"]["games"], 4)
                self.assertGreater(result["ladder"]["delta"], 0)
                self.assertIsNotNone(result["matchmaking"])
                text = tt.format_targeted_result(result)
                self.assertIn("天梯 CR", text)
                state = lc.load_state(tmp)
                self.assertEqual(state["model_games"], 4)
        finally:
            tt.opponent_entries = orig_entries


class TestOvernight(unittest.TestCase):
    def _run(self, tmp, train_fn, evolve_fn=None, **kwargs):
        clock = [0.0]
        tick = kwargs.pop("tick", 60.0)

        def tick_clock():
            clock[0] += tick
            return clock[0]
        return ov.run_overnight(
            IDS, main_name="皇家", hours=kwargs.pop("hours", 1.0),
            episodes_per_round=200, base_dir=tmp,
            train_round_fn=train_fn,
            evolve_round_fn=evolve_fn or (
                lambda r: {"ok": True, "best_winrate": 0.7,
                           "saved_path": "x.txt"}),
            clock=tick_clock, **kwargs)

    def test_cycles_and_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run(
                tmp, lambda r: {"ok": True, "episodes": 200,
                                "cr": 1510.0, "tier": "-"},
                max_rounds=3)
            self.assertTrue(result["ok"])
            self.assertEqual(result["rounds_run"], 3)
            self.assertEqual(result["episodes_run"], 600)
            state = ov.load_state(tmp)
            self.assertEqual(state["rounds_completed"], 3)
            self.assertEqual(state["total_episodes"], 600)
            self.assertEqual(state["best_variant_winrate"], 0.7)
            self.assertTrue(os.path.exists(ov.log_path(tmp)))
            # 續跑：輪數累計不重頭
            result2 = self._run(
                tmp, lambda r: {"ok": True, "episodes": 200},
                max_rounds=1)
            self.assertEqual(
                result2["round_history"][0]["round"], 4)
            text = ov.format_overnight_summary(result2)
            self.assertIn("睡眠持續訓練", text)
            self.assertIn("累計", text)

    def test_time_limit_and_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run(
                tmp, lambda r: {"ok": True, "episodes": 200},
                hours=0.01, tick=3600.0)
            self.assertIn("時長上限", result["stop_reason"])
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run(
                tmp, lambda r: {"ok": True, "episodes": 200},
                should_stop=lambda: True)
            self.assertEqual(result["rounds_run"], 0)
            self.assertIn("使用者停止", result["stop_reason"])

    def test_consecutive_failures_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run(
                tmp, lambda r: {"ok": False, "error": "boom"},
                max_rounds=50)
            self.assertEqual(result["rounds_run"], 3)
            self.assertIn("連續", result["stop_reason"])
            self.assertFalse(result["ok"])

    def test_single_failure_recovers(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = [0]

            def flaky(round_no):
                calls[0] += 1
                if calls[0] == 1:
                    raise RuntimeError("暫時失敗")
                return {"ok": True, "episodes": 200}
            result = self._run(tmp, flaky, max_rounds=3)
            self.assertTrue(result["ok"])
            self.assertEqual(result["rounds_run"], 3)

    def test_invalid_deck(self):
        result = ov.run_overnight(["1", "2"], hours=1)
        self.assertFalse(result["ok"])
        self.assertIn("40", result["error"])


class TestUIWiring(unittest.TestCase):
    def test_overnight_and_hints_present(self):
        with open(os.path.join(SRC, "control_panel.py"),
                  encoding="utf-8") as f:
            src = f.read()
        self.assertIn("啟動睡眠持續訓練", src)
        self.assertIn("永不睡眠", src)
        self.assertIn("換掉 1-3 張牌", src)
        self.assertIn("天梯 CR", src)
        self.assertIn("start_overnight_training", src)

    def test_cli_overnight(self):
        with open(os.path.join(SRC, "main.py"),
                  encoding="utf-8") as f:
            src = f.read()
        self.assertIn("--overnight", src)
        self.assertIn("--hours", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
