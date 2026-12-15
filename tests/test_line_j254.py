# -*- coding: utf-8 -*-
"""線J254：具名生成卡有效費用 vs 印刷費用。

generated_cost（消費變為 N）原由呼叫端覆寫 cost，印刷費用
遺失；改保留 cost=印刷、差額走 cost_reduction。嵌入身材
（secondary/hp_value）原跳過 token 表查費用，落入 1 費佔位。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa


def _env():
    env = SVHeadlessEnv([], [], seed=254)
    env.hands = [[], []]; env.boards = [[], []]; env.decks = [[], []]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]
    return env


class TestGeneratedCost(unittest.TestCase):
    def test_embedded_stats_keeps_token_printed_cost(self):
        # 絢爛的創造物印刷 3 費（token_stats 90071160），
        # 門扉銜接者生成動作只帶身材 2/2+疾馳。
        env = _env()
        gen = env._generated_card(
            {"token_name": "絢爛的創造物", "value": 1,
             "secondary_value": 2, "hp_value": 2, "keyword": "storm"})
        self.assertEqual((gen["cost"], env._effective_cost(gen)), (3, 3))
        env.hands[0] = [gen]
        self.assertTrue(env.step(0))
        self.assertEqual(env.cur_pp[0], 7)

    def test_orca_printed_cost_two(self):
        # 滄海虎鯨印刷 2 費（掌海精靈/閃亮之音 filter_cost=2），
        # 波搖花紋章生成動作已補齊費用欄位。
        env = _env()
        gen = env._generated_card(
            {"token_name": "滄海虎鯨", "value": 1, "source": "generated",
             "filter_type": "follower", "filter_cost": 2,
             "generated_cost": 2, "secondary_value": 2, "hp_value": 2,
             "keyword": "rush"})
        self.assertEqual((gen["cost"], env._effective_cost(gen)), (2, 2))
        self.assertNotIn("cost_reduction", gen)

    def test_discount_keeps_printed_cost(self):
        # 授予天刀印刷 4 費、生成版消費變 2（reading_notes）。
        env = _env()
        src = {"name": "授予天刀", "type": "spell", "cost": 4,
               "atk": 0, "hp": 0,
               "effects_v2": {"target_mode": "none", "keywords": [],
                              "branches": []}}
        gen = env._generated_card(
            {"token_name": "授予天刀", "value": 1,
             "generated_cost": 2, "source": "generated"}, src)
        self.assertEqual(gen["cost"], 4)
        self.assertEqual(gen["cost_reduction"], 2)
        self.assertEqual(env._effective_cost(gen), 2)
        env.hands[0] = [gen]
        self.assertTrue(env.step(0))
        self.assertEqual(env.cur_pp[0], 8)

    def test_self_cost_reads_effective_not_printed(self):
        # 焚盡之緣印刷 3、生成版變 1；self_cost 須讀有效
        # 費用 1，否則 1 費版再生成形成無限鏈。
        env = _env()
        src = {"name": "焚盡之緣", "type": "spell", "cost": 3,
               "atk": 0, "hp": 0,
               "effects_v2": {"target_mode": "none", "keywords": [],
                              "branches": []}}
        gen = env._generated_card(
            {"token_name": "焚盡之緣", "value": 1,
             "generated_cost": 1, "source": "generated"}, src)
        self.assertEqual((gen["cost"], env._effective_cost(gen)), (3, 1))
        self.assertEqual(env._metric("self_cost", 0, gen), 1)

    def test_loot_zero_cost_keeps_original_cost_metric(self):
        # 黃金短劍印刷 1 費法術、生成版變 0；打出不進場，
        # 原始消費 metric 仍須以印刷 1 費計。
        env = _env()
        gen = env._generated_card(
            {"token_name": "黃金短劍", "value": 1,
             "generated_cost": 0, "source": "generated"})
        self.assertEqual((gen["cost"], env._effective_cost(gen)), (1, 0))
        env.hands[0] = [gen]
        self.assertTrue(env.step(0))
        self.assertEqual(env.cur_pp[0], 10)
        self.assertEqual(env.boards[0], [])
        self.assertEqual(gen["type"], "spell")

    def test_generated_cost_above_unknown_printed(self):
        # 返照紋章生成：印刷費用 repo 內未知，generated_cost=2
        # 維持為 cost，不捏造印刷費用/減費。
        env = _env()
        gen = env._generated_card(
            {"token_name": "返照的赤紅‧德萊克＆亞瑞札特", "value": 1,
             "generated_cost": 2, "source": "generated",
             "filter_type": "follower"})
        self.assertEqual((gen["cost"], env._effective_cost(gen)), (2, 2))
        self.assertNotIn("cost_reduction", gen)

    def test_add_to_deck_discount_preserved(self):
        env = _env()
        card = {"name": "來源", "type": "follower", "cost": 5,
                "effects_v2": {"branches": [{
                    "trigger": "fanfare", "condition_type": "none",
                    "actions": [{
                        "action_type": "add_to_deck", "value": 1,
                        "token_name": "測試衍生物",
                        "filter_type": "follower", "filter_cost": 5,
                        "generated_cost": 2}]}]}}
        env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(len(env.decks[0]), 1)
        gen = env.decks[0][0]
        self.assertEqual((gen["cost"], env._effective_cost(gen)), (5, 2))


if __name__ == "__main__":
    unittest.main()
