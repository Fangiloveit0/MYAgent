# -*- coding: utf-8 -*-
"""指定捨棄優先棄 discarded 觸發卡（Nai 2026-12-19 回放）。

Face Dragon 回合3打出果斷的龍人指定棄1：手牌授予天刀（4費，
被棄且消費4時加2費天刀回手）與6費龍魂忌憚‧吉爾沃（4/4）
原犧牲分同為18，rng 誤棄吉爾沃。修復：discard_hand 路徑
對條件成立的 discarded 分支給優先分；洗回/變身不觸發
discarded 不給，條件不成立（天刀已降2費）亦不給。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _env(seed=7):
    env = SVHeadlessEnv([], [], seed=seed)
    env.hands = [[], []]; env.decks = [[], []]
    env.boards = [[], []]; env.active = 0; env.turn = 3
    env.cur_pp = [0, 0]; env.max_pp = [3, 2]
    return env


def _tento(cost_reduction=0):
    # 授予天刀 10641310 形狀：discarded 且 self_cost==4 回手2費
    return {"name": "授予天刀", "type": "spell", "cost": 4,
            "atk": 0, "hp": 0, "keywords": [],
            "cost_reduction": cost_reduction,
            "effects_v2": {"branches": [
                {"trigger": "discarded",
                 "condition_type": "threshold",
                 "condition_metric": "self_cost",
                 "condition_op": "==", "condition_threshold": 4,
                 "actions": [{"action_type": "add_to_hand",
                              "generated_cost": 2,
                              "source": "generated",
                              "token_name": "授予天刀", "value": 1}]},
                {"trigger": "fanfare",
                 "actions": [{"action_type": "buff_ally", "value": 2,
                              "secondary_value": 2,
                              "target": "chosen_my_follower"}]}],
                "keywords": [], "target_mode": "my_follower"}}


def _gilvor():
    return {"name": "龍魂忌憚‧吉爾沃", "type": "follower",
            "cost": 6, "atk": 4, "hp": 4, "keywords": [],
            "effects_v2": {"branches": [], "keywords": [],
                           "target_mode": "none"}}


class TestDiscardTriggerPriority(unittest.TestCase):
    def test_tento_vs_gilvor_picks_tento(self):
        # 回放原局面：原分同18，修復後捨棄必選天刀（多種子）
        for seed in range(20):
            env = _env(seed)
            env.hands[0] = [_tento(), _gilvor()]
            idx = env._pick_hand_sacrifice(
                0, [0, 1], for_discard=True)
            self.assertEqual(env.hands[0][idx]["name"], "授予天刀")

    def test_no_bonus_for_shuffle_or_transform(self):
        # 洗回/變身不觸發 discarded：分數維持原同分18/18
        env = _env()
        env.hands[0] = [_tento(), _gilvor()]
        self.assertEqual(env._hand_sacrifice_score(
            0, env.hands[0][0]), 18.0)
        self.assertEqual(env._hand_sacrifice_score(
            0, env.hands[0][1]), 18.0)

    def test_reduced_tento_no_bonus(self):
        # 天刀已降至2費：self_cost==4 不成立，棄掉不回手，
        # 不給優先分，改棄較卡手的吉爾沃
        env = _env()
        env.max_pp = [10, 9]
        env.hands[0] = [_tento(cost_reduction=2), _gilvor()]
        idx = env._pick_hand_sacrifice(0, [0, 1], for_discard=True)
        self.assertEqual(
            env.hands[0][idx]["name"], "龍魂忌憚‧吉爾沃")

    def test_unconditional_discarded_beats_dead_card(self):
        # 古老天刀形狀（無條件 discarded 召喚）優先於10費卡手卡
        env = _env()
        env.max_pp = [10, 9]
        old = {"name": "古老天刀‧沃拉萊", "type": "follower",
               "cost": 5, "atk": 3, "hp": 3, "keywords": [],
               "effects_v2": {"branches": [
                   {"trigger": "discarded",
                    "actions": [{"action_type": "summon_follower",
                                 "value": 1}]}],
                   "keywords": [], "target_mode": "none"}}
        dead = {"name": "十費大怪", "type": "follower", "cost": 10,
                "atk": 8, "hp": 8, "keywords": [],
                "effects_v2": {"branches": [], "keywords": [],
                               "target_mode": "none"}}
        env.hands[0] = [dead, old]
        idx = env._pick_hand_sacrifice(0, [0, 1], for_discard=True)
        self.assertEqual(env.hands[0][idx]["name"], "古老天刀‧沃拉萊")

    def test_end_to_end_discard_hand(self):
        # 果斷的龍人形狀 fanfare 指定棄1：棄天刀、2費副本回手、
        # 吉爾沃留手
        env = _env()
        env.hands[0] = [_tento(), _gilvor()]
        dragon = {"name": "果斷的龍人", "type": "follower",
                  "cost": 3, "atk": 2, "hp": 3, "keywords": [],
                  "effects_v2": {"branches": [
                      {"trigger": "fanfare",
                       "actions": [{"action_type": "discard_hand",
                                    "value": 1}]}],
                      "keywords": [], "target_mode": "none"}}
        env.execute_compiled_branches(dragon, trigger="fanfare",
                                      owner=0)
        names = [c["name"] for c in env.hands[0]]
        self.assertIn("龍魂忌憚‧吉爾沃", names)
        tento = [c for c in env.hands[0]
                 if c["name"] == "授予天刀"]
        self.assertEqual(len(tento), 1)
        self.assertEqual(env._effective_cost(tento[0]), 2)


if __name__ == "__main__":
    unittest.main()
