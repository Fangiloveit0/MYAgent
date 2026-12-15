# -*- coding: utf-8 -*-
"""Step74 子任務C：靜默誤解析修正回歸測試。

涵蓋 10 類問題：否則/反之、選擇模式、條件遺失（雙條件/
以下 metric/敵方空手）、未知觸發、替代形態無數字、X 依
數量錯邊/運算、捨棄 filter、隨機目標/敵方召喚/回自己
手牌/進化後、branch partial 標記、防禦驗證器。原則：
能正確解析者驗證語意，無法者驗證 needs_llm +
unsupported/partial 抑制，絕不靜默。
執行：python3 tests/test_step74a.py（在 step74/ 目錄下）
"""
import os
import sys
import types
import unittest

try:
    import pydantic  # noqa: F401
except ModuleNotFoundError:
    _stub = types.ModuleType("pydantic")
    _stub.BaseModel = object
    _stub.Field = lambda *a, **k: None
    sys.modules["pydantic"] = _stub

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

from compile_effects_llm import compile_with_local_heuristic as C  # noqa: E402


def acts(result):
    return [a for br in result["branches"] for a in br["actions"]]


class TestElseSplit(unittest.TestCase):
    def test_comma_else_inverts(self):
        r = C("入場曲 若自己的生命值為10以下，抽2張牌，"
              "否則回復自己的主戰者3點生命。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(len(r["branches"]), 2)
        self.assertEqual(r["branches"][0]["condition_op"], "<=")
        self.assertEqual(r["branches"][1]["condition_op"], ">")
        self.assertEqual(r["branches"][1]["condition_metric"], "my_hp")
        self.assertEqual(
            [a["action_type"] for a in r["branches"][0]["actions"]],
            ["draw"])
        self.assertEqual(
            [a["action_type"] for a in r["branches"][1]["actions"]],
            ["heal"])

    def test_fanzhi_inverts(self):
        r = C("入場曲 若自己的生命值為10以下，抽2張牌；"
              "反之，回復自己的主戰者3點生命。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(len(r["branches"]), 2)
        self.assertEqual(r["branches"][1]["condition_op"], ">")


class TestChooseModes(unittest.TestCase):
    def test_choose_one_item_comma_list(self):
        r = C("入場曲 選擇1項：抽2張牌、給予敵方主戰者3點傷害。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(len(r["branches"]), 2)
        self.assertTrue(all(br["choose_group"] == 1
                            for br in r["branches"]))
        self.assertEqual(sorted(a["action_type"] for a in acts(r)),
                         ["dmg_face", "draw"])

    def test_choose_from_below_period_list(self):
        r = C("入場曲 從以下效果中選擇1個發動：抽2張牌。"
              "給予敵方主戰者3點傷害。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(len(r["branches"]), 2)
        self.assertTrue(all(br["choose_group"] > 0
                            for br in r["branches"]))

    def test_choose_two_flagged_partial(self):
        # 線AO254：任選2項以 choose_pick=2 建模，不再標
        # partial/needs_llm（sim 逐項選取執行）
        for text in ("入場曲 任選2項：抽2張牌、"
                     "給予敵方主戰者3點傷害、回復自己的主戰者3點生命。",
                     "入場曲 選擇2項：抽2張牌、"
                     "給予敵方主戰者3點傷害、回復自己的主戰者3點生命。"):
            r = C(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual(len(r["branches"]), 3, text)
            self.assertTrue(all(br["choose_group"] > 0
                                for br in r["branches"]), text)
            self.assertTrue(all(br.get("choose_pick") == 2
                                for br in r["branches"]), text)
            self.assertFalse(any(br.get("partial")
                                 for br in r["branches"]), text)


class TestConditions(unittest.TestCase):
    def test_double_threshold_suppressed(self):
        r = C("入場曲 若自己的生命值為10以下且手牌為5張以上，抽2張牌。")
        self.assertTrue(r["needs_llm"])
        self.assertEqual(r["branches"][0]["condition_type"],
                         "unsupported")
        self.assertTrue(r["branches"][0].get("partial"))

    def test_combo_plus_threshold_suppressed(self):
        r = C("入場曲 連擊_2：若自己的生命值為10以下，抽2張牌。")
        self.assertTrue(r["needs_llm"])
        self.assertEqual(r["branches"][0]["condition_type"],
                         "unsupported")

    def test_below_metrics_without_ruo(self):
        cases = [
            ("入場曲 敵方手牌為3張以下時，抽2張牌。", "opp_hand", 3),
            ("入場曲 敵方從者為2個以下時，抽2張牌。", "opp_board", 2),
            ("入場曲 自己場上從者為2個以下時，抽2張牌。", "my_board", 2),
            ("入場曲 敵方墓地為5張以下時，抽2張牌。",
             "opp_graveyard", 5),
            ("入場曲 自己墓地為5張以下時，抽2張牌。",
             "my_graveyard", 5),
        ]
        for text, metric, val in cases:
            r = C(text)
            self.assertFalse(r["needs_llm"], text)
            br = r["branches"][0]
            self.assertEqual(br["condition_type"], "threshold", text)
            self.assertEqual(br["condition_metric"], metric, text)
            self.assertEqual(br["condition_threshold"], val, text)
            self.assertEqual(br["condition_op"], "<=", text)

    def test_opp_empty_hand_not_my_hand(self):
        r = C("入場曲 若敵方手牌為0張，抽2張牌。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(r["branches"][0]["condition_metric"],
                         "opp_hand")
        self.assertEqual(r["branches"][0]["condition_op"], "==")


class TestUnknownTriggers(unittest.TestCase):
    def test_unknown_triggers_unsupported(self):
        for text in ("敵方從者被破壞時，抽1張牌。",
                     # 線BZ255：使用護符時已建模（card_played+
                     # event_filter amulet），移出未知清單
                     "護符被破壞時，抽1張牌。",
                     "捨棄手牌時，抽1張牌。",
                     "此從者攻擊後，抽1張牌。",
                     "對戰開始時，抽1張牌。"):
            r = C(text)
            self.assertTrue(r["needs_llm"], text)
            self.assertEqual(r["branches"][0]["trigger"],
                             "unsupported", text)
            self.assertTrue(r["branches"][0].get("partial"), text)

    def test_trigger_prefix_residue_unsupported(self):
        for text in ("敵方抽牌時，給予敵方主戰者1點傷害。",
                     "敵方主戰者受到傷害時，抽1張牌。",
                     "每個玩家的回合結束時，抽1張牌。"):
            r = C(text)
            self.assertTrue(r["needs_llm"], text)
            self.assertEqual(r["branches"][0]["trigger"],
                             "unsupported", text)


class TestAltFormsNoNumber(unittest.TestCase):
    def test_no_number_suppressed(self):
        for text in ("激奏：抽2張牌。",
                     "結晶：召喚1個2/2的騎士。",
                     "爆能強化：給予敵方主戰者3點傷害。"):
            r = C(text)
            self.assertTrue(r["needs_llm"], text)
            self.assertEqual(r["branches"][0]["condition_type"],
                             "unsupported", text)
            self.assertTrue(r["branches"][0].get("partial"), text)


class TestValueSource(unittest.TestCase):
    def test_opp_amulet_count(self):
        r = C("入場曲 給予敵方主戰者X點傷害。X為敵方場上護符數量。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(acts(r)[0]["value_source"],
                         "opp_amulet_count")

    def test_opp_max_pp_flagged_not_my(self):
        r = C("入場曲 給予敵方主戰者X點傷害。X為敵方PP最大值。")
        self.assertTrue(r["needs_llm"])
        self.assertNotIn("max_pp",
                         [a.get("value_source") for a in acts(r)])

    def test_sum_is_all_board(self):
        r = C("入場曲 給予敵方主戰者X點傷害。"
              "X為自己的場上從者數量與敵方場上從者數量的合計。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(acts(r)[0]["value_source"], "all_board_count")

    def test_multiplier_kept(self):
        r = C("入場曲 給予敵方主戰者X點傷害。"
              "X為自己的場上從者數量的2倍。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(acts(r)[0]["value"], 2)
        self.assertEqual(acts(r)[0]["value_source"], "my_board_count")

    def test_offset_flagged(self):
        r = C("入場曲 給予敵方主戰者X點傷害。"
              "X為自己的場上從者數量加2。")
        self.assertTrue(r["needs_llm"])


class TestDiscardFilter(unittest.TestCase):
    def test_highest_cost_suppresses_benefit(self):
        r = C("入場曲 捨棄手牌中費用最高的卡片，抽2張牌。")
        self.assertTrue(r["needs_llm"])
        self.assertEqual(r["branches"][0]["condition_type"],
                         "unsupported")
        self.assertTrue(r["branches"][0].get("partial"))
        self.assertIn("discard_hand",
                      [a["action_type"] for a in acts(r)])

    def test_discard_spell_card(self):
        r = C("入場曲 捨棄1張法術卡，抽2張牌。")
        self.assertFalse(r["needs_llm"])
        disc = [a for a in acts(r)
                if a["action_type"] == "discard_hand"]
        self.assertEqual(len(disc), 1)
        self.assertEqual(disc[0].get("filter_type"), "spell")
        self.assertIn("draw", [a["action_type"] for a in acts(r)])


class TestRandomAndSideTargets(unittest.TestCase):
    def test_random_keyword_not_self(self):
        r = C("入場曲 給予隨機1個敵方從者【守護】。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(acts(r)[0]["action_type"], "gain_keyword")
        self.assertEqual(acts(r)[0]["target"], "random_opp_follower")

    def test_random_buff_not_chosen_or_all(self):
        for text in ("入場曲 給予隨機1個自己的從者+2/+2。",
                     "入場曲 隨機自己的從者獲得+2/+2。"):
            r = C(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual(len(acts(r)), 1, text)
            self.assertEqual(acts(r)[0]["target"],
                             "random_my_follower", text)

    def test_opp_summon_side(self):
        r = C("入場曲 使敵方召喚1個2/2的騎士。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(acts(r)[0]["action_type"], "summon_follower")
        self.assertEqual(acts(r)[0].get("side"), "opp")

    def test_bounce_opp_to_my_hand_flagged(self):
        r = C("入場曲 將1個敵方從者返回自己的手牌。")
        self.assertTrue(r["needs_llm"])
        self.assertTrue(r["branches"][0].get("partial"))

    def test_evolve_after_is_trigger_not_active_evolve(self):
        r = C("此從者進化後，獲得【疾馳】。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(r["branches"][0]["trigger"], "evolve")
        self.assertNotIn("evolve_follower",
                         [a["action_type"] for a in acts(r)])
        self.assertEqual(acts(r)[0]["keyword"], "storm")


class TestPartialAndValidator(unittest.TestCase):
    def test_choose_group_partial_propagates(self):
        r = C("入場曲 選擇1項：抽2張牌、"
              "進行某種完全未知的神秘儀式。")
        self.assertTrue(r["needs_llm"])
        self.assertTrue(r["branches"])
        self.assertTrue(all(br.get("partial")
                            for br in r["branches"]))

    def test_exact_branch_has_no_partial(self):
        r = C("入場曲 抽2張牌。")
        self.assertFalse(r["needs_llm"])
        self.assertNotIn("partial", r["branches"][0])

    def test_long_unparsed_forced_needs_llm(self):
        text = "連擊_2。" * 10
        self.assertGreater(len(text), 40)
        r = C(text)
        self.assertEqual(r["branches"], [])
        self.assertTrue(r["needs_llm"])
        self.assertTrue(r["unparsed_segments"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
