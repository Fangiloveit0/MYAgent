# -*- coding: utf-8 -*-
"""線G25 compile 觸發三輪：手牌觸發變體/對方同義詞/其他變體。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa

def trig(text):
    r = C(text, "測試", "follower")
    return [b.get("trigger") for b in r.get("branches", [])], r.get("needs_llm")

class TestG25(unittest.TestCase):
    def test_hand_variants(self):
        # 原誤歸場上 trigger（ally_evolved/end_of_turn/start_of_turn）
        self.assertEqual(trig("手牌中，當自己的從者進化時，抽1張牌。"),
                         (["hand_ally_evolved"], False))
        self.assertEqual(trig("手牌中，當自己的其他從者超進化時，抽1張牌。"),
                         (["hand_ally_super_evolved"], False))
        self.assertEqual(trig("手牌中：自己的回合結束時，抽1張牌。"),
                         (["hand_end_of_turn"], False))
        self.assertEqual(trig("手牌中，自己的回合開始時，抽1張牌。")[0],
                         ["hand_start_of_turn"])  # 線AT254 已建模
        self.assertEqual(trig("手牌中，當自己的從者進入戰場時，抽1張牌。"),
                         (["hand_ally_entered"], False))
        self.assertEqual(trig("手牌中，當自己使用卡片時，抽1張牌。"),
                         (["hand_card_played"], False))
        self.assertEqual(trig("手牌中，當自己進行護符策動時，抽1張牌。"),
                         (["hand_amulet_act"], False))
        # sim 無 hand spell/fusion 監視：安全抑制不誤歸場上
        self.assertEqual(trig("手牌中自己使用法術時，抽1張牌。")[0],
                         ["hand_spell_played"])  # 線AT254 已建模
        self.assertEqual(trig("手牌中，當自己進行融合時，抽1張牌。")[0],
                         ["unsupported"])
        self.assertEqual(trig("手牌中，敵方的回合結束時，抽1張牌。")[0],
                         ["hand_opp_end_of_turn"])  # BG255 已建模

    def test_duifang_synonym(self):
        # 原「對方回合結束時」誤歸自己 end_of_turn
        self.assertEqual(trig("對方回合結束時，抽1張牌。"),
                         (["opp_end_of_turn"], False))
        self.assertEqual(trig("對方的回合開始時，抽1張牌。"),
                         (["opp_start_of_turn"], False))

    def test_other_and_card_suffix(self):
        self.assertEqual(trig("自己的其他從者被破壞時，抽1張牌。"),
                         (["ally_follower_destroyed"], False))
        self.assertEqual(trig("敵方的其他護符被破壞時，抽1張牌。"),
                         (["opp_amulet_destroyed"], False))
        self.assertEqual(trig("敵方的從者卡被破壞時，抽1張牌。"),
                         (["opp_follower_destroyed"], False))
        self.assertEqual(trig("敵方的護符卡被破壞時，抽1張牌。"),
                         (["opp_amulet_destroyed"], False))
        self.assertEqual(trig("敵方的卡片在戰場上消失時，抽1張牌。"),
                         (["opp_card_vanished"], False))
        self.assertEqual(trig("敵方的從者進入戰場時，抽1張牌。"),
                         (["opp_follower_entered"], False))
        self.assertEqual(trig("敵方的其他從者進場時，抽1張牌。"),
                         (["opp_follower_entered"], False))

    def test_prefix_residue_not_needs_llm(self):
        # 當/每當/自身主語原殘留 fanfare 段誤標 needs_llm
        self.assertEqual(trig("當自己的從者被破壞時，抽1張牌。"),
                         (["ally_follower_destroyed"], False))
        self.assertEqual(trig("每當自己使用法術時，抽1張牌。"),
                         (["spell_played"], False))
        self.assertEqual(trig("每當自己的從者攻擊時，抽1張牌。"),
                         (["ally_attack"], False))
        self.assertEqual(trig("此從者進化時，抽1張牌。"),
                         (["evolve"], False))
        self.assertEqual(trig("此從者超進化時，抽1張牌。"),
                         (["super_evolve"], False))

if __name__ == "__main__":
    unittest.main()
