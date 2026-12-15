# -*- coding: utf-8 -*-
"""線AP254 增幅：X成長型累積/compile敵方手牌增幅/保留邊界。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa
from compile_effects_llm import compile_with_local_heuristic as C  # noqa

def _storm():
    return {"name": "暴風噴射", "type": "spell", "cost": 3,
            "effects_v2": {"target_mode": "opp_follower",
                           "branches": [{
                               "trigger": "fanfare",
                               "condition_type": "none",
                               "actions": [{
                                   "action_type": "dmg_follower",
                                   "base_value": 2, "value": 1,
                                   "value_source": "spellboost_count",
                                   "target": "chosen_opp_follower",
                                   "target_count": 1}]}]}}

class TestAP254(unittest.TestCase):
    def test_value_source_card_accumulates(self):
        env = SVHeadlessEnv([], [], seed=254)
        env.hands[0] = [_storm(), {"name": "普通", "type": "spell", "cost": 1}]
        env._apply_spellboost_to_hand(0, 3)
        self.assertEqual(env.hands[0][0].get("spellboost_count"), 3)
        self.assertNotIn("spellboost_count", env.hands[0][1])

    def test_compile_enemy_hand_spellboost_side(self):
        for text, side in (("入場曲：使敵方手牌中全部的卡片魔力增幅1次。", "opp"),
                           ("謝幕曲：使自己手牌中全部的卡片魔力增幅1次。", None)):
            r = C(text, "測試", "follower")
            acts = [a for b in r["branches"] for a in b["actions"]
                    if a["action_type"] == "spellboost_hand"]
            self.assertEqual([(a["value"], a.get("side")) for a in acts],
                             [(1, side)], text)

    def test_compile_both_hands_spellboost(self):
        r = C("入場曲：使雙方手牌中全部的卡片魔力增幅2次。", "測試", "follower")
        acts = [a for b in r["branches"] for a in b["actions"]
                if a["action_type"] == "spellboost_hand"]
        self.assertEqual(sorted((a["value"], a.get("side") or "my") for a in acts),
                         [(2, "my"), (2, "opp")])

    def test_zone_change_clears_count(self):
        env = SVHeadlessEnv([], [], seed=254)
        card = _storm(); card["spellboost_count"] = 4; card["cost_reduction"] = 2
        fresh = env._fresh_hand_copy(card, 0)
        self.assertNotIn("spellboost_count", fresh)
        self.assertNotIn("cost_reduction", fresh)
        self.assertEqual(card["spellboost_count"], 4)

if __name__ == "__main__":
    unittest.main()
