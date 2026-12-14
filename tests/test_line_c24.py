# -*- coding: utf-8 -*-
"""線C24 compile增益四輪。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import _extract_actions  # noqa
from module_2_simulator import Follower, SVHeadlessEnv  # noqa


def _buffs(text):
    acts, _ = _extract_actions(text)
    return [(a["action_type"], a.get("value"), a.get("secondary_value"),
             a.get("target"), a.get("target_count"), a.get("side"))
            for a in acts if a["action_type"].startswith("buff")]


class TestC24(unittest.TestCase):
    def test_other_chosen_random_not_all(self):
        self.assertEqual(_buffs("給予1個其他自己的從者+2/+2。"),
            [("buff_follower", 2, 2, "chosen_other_my_follower", None, None)])
        self.assertEqual(_buffs("給予1個其他從者攻擊力+2、生命值+1。"),
            [("buff_follower", 2, 1, "chosen_other_any_follower", None, None)])
        self.assertEqual(_buffs("給予隨機1個其他自己的從者+2/+2。"),
            [("buff_follower", 2, 2, "random_other_my_follower", None, None)])
        self.assertEqual(_buffs("給予隨機2個其他從者+1/+1。"),
            [("buff_follower", 1, 1, "random_other_any_follower", 2, None)])
        self.assertEqual(_buffs("給予自己的其他從者+1/+1。"),
            [("buff_all_ally", 1, 1, "all_other_my_followers", None, None)])
        self.assertEqual(_buffs("給予其他所有從者攻擊力-1、生命值-1。"),
            [("buff_follower", -1, -1, "all_other_followers", None, None)])

    def test_side_prefix_chosen(self):
        self.assertEqual(_buffs("給予敵方的1個從者-2/-2。"),
            [("buff_follower", -2, -2, "chosen_opp_follower", None, None)])
        self.assertEqual(_buffs("給予我方的1個從者攻擊力+2。"),
            [("buff_ally", 2, 0, "chosen_my_follower", None, None)])
        self.assertEqual(_buffs("給予我方1個從者+2/+2。"),
            [("buff_ally", 2, 2, "chosen_my_follower", None, None)])
        self.assertEqual(_buffs("給予敵方的2個從者-1/-1。"),
            [("buff_follower", -1, -1, "chosen_opp_follower", 2, None)])
        self.assertEqual(_buffs("給予我方2個從者攻擊力+1、生命值+1。"),
            [("buff_ally", 1, 1, "chosen_my_follower", 2, None)])

    def test_hand_deck_no_double_count_and_dual(self):
        self.assertEqual(_buffs("給予手牌中全部從者卡+1/+1。"),
            [("buff_hand_follower", 1, 1, None, None, None)])
        self.assertEqual(_buffs("給予牌庫中全部從者卡+1/+1。"),
            [("buff_deck_followers", 1, 1, None, None, None)])
        self.assertEqual(
            _buffs("給予自己手牌中全部從者卡攻擊力+1、生命值+1。"),
            [("buff_hand_follower", 1, 1, None, None, None)])
        self.assertEqual(
            _buffs("給予牌庫中全部從者卡攻擊力+1與生命值+1。"),
            [("buff_deck_followers", 1, 1, None, None, None)])
        self.assertEqual(_buffs("給予隨機1張自己手牌中的從者卡+2/+2。"),
            [("buff_hand_follower_single", 2, 2, None, None, None)])
        self.assertEqual(
            _buffs("給予隨機1張敵方手牌中的從者卡攻擊力+2、生命值+1。"),
            [("buff_hand_follower_single", 2, 1, None, None, "opp")])
        self.assertEqual(_buffs("給予自己手牌中的2張從者卡+1/+1。"),
            [("buff_hand_follower", 1, 1, None, 2, None)])

    def test_dual_axis_variants(self):
        self.assertEqual(_buffs("此從者攻擊力與生命值各+2。"),
            [("buff_self", 2, 2, "self", None, None)])
        self.assertEqual(_buffs("此從者獲得攻擊力+2與生命值+2。"),
            [("buff_self", 2, 2, "self", None, None)])
        self.assertEqual(_buffs("給予自己的全體從者+1攻擊力與+1生命值。"),
            [("buff_all_ally", 1, 1, "all_my_followers", None, None)])
        self.assertEqual(_buffs("給予1個敵方從者-1攻擊力與-1生命值。"),
            [("buff_follower", -1, -1, "chosen_opp_follower", None, None)])
        self.assertEqual(_buffs("此從者攻擊力與生命值+2。"),
            [("buff_self", 2, 2, "self", None, None)])

    def test_cost_class_single_axis(self):
        acts, _ = _extract_actions("給予1個費用3以下的自己的從者攻擊力+2。")
        self.assertEqual(acts[0].get("filter_cost_max"), 3)
        acts, _ = _extract_actions("給予自己的全體夜魔從者攻擊力+1。")
        self.assertEqual((acts[0]["target"], acts[0].get("filter_class_id")),
                         ("all_my_followers", 5))

    def test_sim_random_other_any_excludes_self(self):
        env = SVHeadlessEnv([], [], seed=24)
        me = Follower({"name": "自身", "type": "follower", "cost": 2,
                       "atk": 2, "hp": 2, "effects_v2": {}})
        env.boards[0] = [me]
        env.boards[1] = []
        got = env._resolve_targets(
            {"action_type": "buff_follower",
             "target": "random_other_any_follower"},
            0, -1, -1, -1, me, None, "")
        self.assertEqual(got, [])
        foe = Follower({"name": "敵", "type": "follower", "cost": 2,
                        "atk": 2, "hp": 2, "effects_v2": {}})
        env.boards[1] = [foe]
        got = env._resolve_targets(
            {"action_type": "buff_follower",
             "target": "random_other_any_follower"},
            0, -1, -1, -1, me, None, "")
        self.assertEqual(got, [(1, foe)])


if __name__ == "__main__":
    unittest.main()
