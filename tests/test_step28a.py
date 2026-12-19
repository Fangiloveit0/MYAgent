"""Step28A 測試：Gemini 審查 Step26/27 採納修正 + 不採納證據。

執行：python3 tests/test_step28a.py（在 step28/ 目錄下）
"""
import os
import sys
import types
import unittest

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))
for _m in ("cv2", "httpx", "imagehash", "rapidocr_onnxruntime"):
    sys.modules.setdefault(_m, types.ModuleType(_m))
try:
    import pydantic  # noqa: F401
except ModuleNotFoundError:
    _stub = types.ModuleType("pydantic")

    class _BM:
        def __init__(self, **k):
            self.__dict__.update(k)

        def model_dump(self):
            return dict(self.__dict__)

    _stub.BaseModel = _BM
    _stub.Field = lambda default=None, default_factory=None, \
        description="": default_factory() if default_factory else default
    sys.modules["pydantic"] = _stub

import numpy as np  # noqa: E402

from compile_effects_llm import _filter_cost_kwargs  # noqa: E402
from config import ACTION_SIZE, GLOBAL_DIM  # noqa: E402
from curriculum import weighted_pair_indices  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from token_stats import build_token_stat_map, lookup_token  # noqa: E402
from train_eval import is_regression, regression_decision  # noqa: E402


def card(name="c", cost=1, atk=2, hp=2, ctype="follower",
         keywords=None, target="none", branches=None):
    c = {"id": name, "name": name, "type": ctype, "cost": cost,
         "atk": atk, "hp": hp, "target": target,
         "keywords": keywords or [], "effects": {}}
    if branches is not None:
        c["effects_v2"] = {"target_mode": target, "keywords": [],
                           "is_earth_sigil": False,
                           "branches": branches}
    return c


def branch(actions, **kw):
    br = {"trigger": "fanfare", "condition_type": "none",
          "condition_threshold": 0, "choose_group": 0,
          "actions": actions}
    br.update(kw)
    return br


def env_with(hand, my_board=(), opp_board=()):
    env = SVHeadlessEnv([card(f"d{i}") for i in range(10)],
                        [card(f"e{i}") for i in range(10)], seed=1)
    env.hands[0] = list(hand)
    env.boards[0] = list(my_board)
    env.boards[1] = list(opp_board)
    env.cur_pp[0] = 10
    return env


class TestGeminiAdopted(unittest.TestCase):
    def test_card_data_none_mask_no_crash(self):
        # Gemini #1 部分：手刻 Follower card_data=None 不使 mask 崩潰
        spell = card("s", ctype="spell", target="opp_follower",
                     branches=[branch([{
                         "action_type": "destroy_opp_follower",
                         "target": "chosen_opp_follower",
                         "filter_cost_max": 3}])])
        foe = Follower(card("foe", cost=2))
        foe.card_data = None
        env = env_with([spell], opp_board=[foe])
        mask = env.get_legal_mask()
        self.assertEqual(mask[2], 1.0)  # 費用以 0 計，<=3 可選

    def test_temp_storm_rush_expire(self):
        # Gemini #2：暫時 storm/rush 到期清除
        f = Follower(card(keywords=[]))
        f.apply_keyword("storm", "until_end_of_turn")
        self.assertTrue(f.can_face and f.can_attack)
        f.remove_temp_effects()
        self.assertFalse(f.can_face)
        self.assertFalse(f.can_attack)
        g = Follower(card(keywords=[]))
        g.apply_keyword("rush", "until_end_of_turn")
        g.remove_temp_effects()
        self.assertFalse(g.can_attack)

    def test_innate_keyword_preserved_on_temp_expire(self):
        f = Follower(card(keywords=["ward", "storm"]),
                     summon_sick=False)
        f.apply_keyword("ward", "until_end_of_turn")
        f.apply_keyword("storm", "until_end_of_turn")
        f.remove_temp_effects()
        self.assertTrue(f.ward)
        self.assertTrue(f.can_face)

    def test_heal_legacy_does_not_drop_cost_constraint(self):
        # Gemini #4：heal target=""（回復主戰者）不丟棄費用約束
        spell = card("s", ctype="spell", target="my_follower",
                     branches=[branch([
                         {"action_type": "buff_ally",
                          "target": "chosen_my_follower",
                          "filter_cost_max": 3},
                         {"action_type": "heal", "value": 2,
                          "target": ""}])])
        ally_hi = Follower(card("hi", cost=5))
        ally_lo = Follower(card("lo", cost=2))
        env = env_with([spell], my_board=[ally_hi, ally_lo])
        mask = env.get_legal_mask()
        self.assertEqual(mask[8], 0.0)   # 5 費目標被過濾
        self.assertEqual(mask[9], 1.0)   # 2 費可選

    def test_fatigue_no_start_of_turn_flip(self):
        # Gemini #5：抽乾判負後不跑 start_of_turn 直傷翻盤
        bomb = card("bomb", branches=[branch(
            [{"action_type": "dmg_face", "value": 5,
              "target": "both_leaders"}], trigger="start_of_turn")])
        env = SVHeadlessEnv([card(f"d{i}") for i in range(10)],
                            [], seed=1)
        env.hp = [3, 20]
        env.boards[1] = [Follower(bomb, summon_sick=False)]
        self.assertTrue(env.step(158))
        self.assertTrue(env.done)
        self.assertEqual(env.hp[0], 3)    # 未被死者直傷
        self.assertEqual(env.winner, 0)   # 後手抽乾判負


class TestSelfCheck(unittest.TestCase):
    def test_choose_untargeted_alt_needs_condition(self):
        # choose 無目標選項條件未滿足時不開放無目標打出
        spell = card("s", ctype="spell", target="opp_follower",
                     branches=[
                         branch([{"action_type": "destroy_opp_follower",
                                  "target": "chosen_opp_follower",
                                  "filter_cost_max": 1}],
                                choose_group=1),
                         branch([{"action_type": "draw", "value": 1}],
                                choose_group=1,
                                condition_type="combo",
                                condition_threshold=99)])
        foe = Follower(card("foe", cost=5))
        env = env_with([spell], opp_board=[foe])
        mask = env.get_legal_mask()
        self.assertEqual(mask[0], 0.0)  # 無合法目標且 alt 不成立
        self.assertEqual(mask[2], 0.0)

    def test_cost_filter_dirty_values_and_reversed_range(self):
        ok = SVHeadlessEnv._cost_filter_ok
        self.assertTrue(ok({"filter_cost": None}, 3))
        self.assertTrue(ok({"filter_cost_max": "x"}, 3))
        self.assertTrue(ok({"filter_cost": True}, 3))
        self.assertTrue(ok({"filter_cost_min": 5,
                            "filter_cost_max": 3}, 4))
        self.assertFalse(ok({"filter_cost_min": 5,
                             "filter_cost_max": 3}, 6))
        self.assertEqual(_filter_cost_kwargs("費用為5至3的從者"),
                         {"filter_cost_min": 3, "filter_cost_max": 5})

    def test_token_stat_map_dirty_data(self):
        stat, amb = build_token_stat_map([
            {"name": "甲", "type": "follower", "atk": 1, "hp": 1},
            {"name": "乙", "type": "follower", "atk": 1, "hp": 0,
             "cost": 1},
            {"name": "丙", "type": "follower", "atk": 2, "hp": 2,
             "cost": 2, "keywords": "ward"},
            {"name": "丁", "type": "follower", "cost": 1},
        ])
        self.assertIsNone(stat["甲"]["cost"])  # 不臆測 0 費
        self.assertNotIn("乙", stat)
        self.assertNotIn("丁", stat)
        self.assertEqual(stat["丙"]["keywords"], ["ward"])
        hit = lookup_token("甲", {"「甲」": {"atk": 9, "hp": 9,
                                            "cost": 9,
                                            "keywords": []}})
        self.assertEqual(hit["atk"], 9)  # extra 鍵正規化命中


class TestRejectedEvidence(unittest.TestCase):
    def test_curriculum_no_self_play(self):
        # Gemini #6 不採納證據：share<=0.5 無自打、覆蓋均勻
        for n, w in [(14, 3), (4, 3), (4, 2), (14, 20)]:
            pairs = [weighted_pair_indices(t, n, 0, w)
                     for t in range(1000)]
            self.assertTrue(all(a != b for a, b in pairs))

    def test_regression_extend_semantics(self):
        # Gemini #7 不採納證據：extend 為明確中間態，呼叫端加跑
        self.assertEqual(regression_decision(
            {"games": 30, "winrate": 0.10}), "extend")
        self.assertFalse(is_regression({"games": 30,
                                        "winrate": 0.10}))
        self.assertTrue(is_regression({"games": 120,
                                       "winrate": 0.10}))

    def test_contract_shapes(self):
        self.assertEqual(ACTION_SIZE, 160)
        self.assertEqual(GLOBAL_DIM, 18)
        env = env_with([card("a")], my_board=[Follower(card("b"))])

        class DB:
            def card_to_feature_vector(self, c):
                return np.zeros(16, dtype=np.float32)

        g, hand, my_b, opp_b, _ids = env.encode_structured_state(DB())
        self.assertEqual(g.shape, (32,))
        self.assertEqual(hand.shape, (9, 24))
        self.assertEqual(my_b.shape, (5, 24))
        self.assertEqual(opp_b.shape, (5, 24))


if __name__ == "__main__":
    unittest.main(verbosity=2)
