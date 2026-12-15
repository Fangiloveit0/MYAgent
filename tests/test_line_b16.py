# -*- coding: utf-8 -*-
"""線B16 compile 觸發句式：sim 已有 trigger 不誤 unsupported。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa

def trig(text):
    return [b.get("trigger") for b in C(text, "測試", "follower").get("branches", [])]

class TestB16(unittest.TestCase):
    def test_self_play(self):
        self.assertEqual(trig("自己使用法術時，抽1張牌。"), ["spell_played"])
        self.assertEqual(trig("自己使用卡片時，抽1張牌。"), ["card_played"])
        self.assertEqual(trig("敵方使用法術時，抽1張牌。"),
                         ["opp_spell_played"])  # BG255 已建模
    def test_leader_healed(self):
        self.assertEqual(trig("自己的主戰者回復生命時，抽1張牌。"), ["leader_healed"])
        self.assertEqual(trig("敵方主戰者回復生命時，抽1張牌。"), ["unsupported"])
    def test_vanished_and_attack(self):
        self.assertEqual(trig("自己的卡片在戰場上消失時，抽1張牌。"), ["ally_card_vanished"])
        self.assertEqual(trig("此卡在戰場上消失時，抽1張牌。"), ["banished"])
        self.assertEqual(trig("自己的從者攻擊時，抽1張牌。"), ["ally_attack"])
    def test_hand_triggers(self):
        self.assertEqual(trig("手牌中自己的回合結束時，抽1張牌。"), ["hand_end_of_turn"])
        self.assertEqual(trig("手牌中，自己的回合結束時，抽1張牌。"), ["hand_end_of_turn"])
        self.assertEqual(trig("手牌中自己的回合開始時，抽1張牌。"), ["hand_start_of_turn"])  # 線AT254 已建模
        self.assertEqual(trig("手牌中自己的從者進化時，抽1張牌。"), ["hand_ally_evolved"])
    def test_misc(self):
        self.assertEqual(trig("交戰時，抽1張牌。"), ["clash"])
        self.assertEqual(trig("此卡被捨棄時，抽1張牌。"), ["discarded"])
        self.assertEqual(trig("自己進行融合時，抽1張牌。"), ["fusion_performed"])
        self.assertEqual(trig("自己進行護符策動時，抽1張牌。"), ["amulet_act"])

if __name__ == "__main__":
    unittest.main()
