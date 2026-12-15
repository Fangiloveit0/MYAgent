# -*- coding: utf-8 -*-
"""線H32 compile 觸發七輪。

- 友方主語監視（被破壞/消失/進場/主戰者/使用/抽牌/融合）
  原誤 unsupported 漏發或殘渣誤標 needs_llm。
- 手牌中友方監視原誤歸場上 trigger（ally_evolved/
  card_played/end_of_turn）在場上誤發。
- 自己的/我方/友方護符・證據策動時原 unsupported，
  自己的證據護符策動時誤歸 fanfare 打出即發且不標
  needs_llm；友方發動土之秘術/魔力增幅同誤歸 fanfare。
- 每個自己的/敵方的回合原殘渣誤標 needs_llm；下一個
  回合原誤歸每回合 trigger 重複執行。
"""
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


class TestH32(unittest.TestCase):
    def test_ally_subject_watchers(self):
        cases = [
            ("友方從者被破壞時，抽1張牌。", "ally_follower_destroyed"),
            ("友方其他從者被破壞時，抽1張牌。", "ally_follower_destroyed"),
            ("友方護符被破壞時，抽1張牌。", "ally_amulet_destroyed"),
            ("友方從者消失時，抽1張牌。", "ally_card_vanished"),
            ("友方卡片消失時，抽1張牌。", "ally_card_vanished"),
            ("友方從者進入戰場時，抽1張牌。", "ally_follower_entered"),
            ("友方其他從者進場時，抽1張牌。", "ally_follower_entered"),
            ("友方從者入場時，抽1張牌。", "ally_follower_entered"),
            ("友方主戰者受到傷害時，抽1張牌。", "leader_damaged"),
            ("友方主戰者回復生命時，抽1張牌。", "leader_healed"),
            ("友方使用法術時，抽1張牌。", "spell_played"),
            ("友方使用卡片時，抽1張牌。", "card_played"),
            ("友方抽牌時，抽1張牌。", "card_drawn"),
            ("友方進行融合時，抽1張牌。", "fusion_performed"),
        ]
        for t, exp in cases:
            self.assertEqual(trig(t), ([exp], False), t)

    def test_hand_ally_watchers_not_field(self):
        cases = [
            ("手牌中友方從者進化時，抽1張牌。", "hand_ally_evolved"),
            ("手牌中，友方從者超進化時，抽1張牌。",
             "hand_ally_super_evolved"),
            ("手牌中友方其他從者進入戰場時，抽1張牌。",
             "hand_ally_entered"),
            ("手牌中友方使用卡片時，抽1張牌。", "hand_card_played"),
            ("手牌中友方回合結束時，抽1張牌。", "hand_end_of_turn"),
            ("手牌中友方的回合結束時，抽1張牌。", "hand_end_of_turn"),
            # 線AT254：手牌使用法術/回合開始監視已建模
            ("手牌中友方使用法術時，抽1張牌。", "hand_spell_played"),
            ("手牌中友方回合開始時，抽1張牌。", "hand_start_of_turn"),
        ]
        for t, exp in cases:
            self.assertEqual(trig(t), ([exp], False), t)
        for t in ("手牌中友方從者被破壞時，抽1張牌。",):
            self.assertEqual(trig(t), (["unsupported"], True), t)

    def test_amulet_evidence_act_subjects(self):
        cases = [
            ("自己的護符策動時，抽1張牌。", "amulet_act"),
            ("我方護符策動時，抽1張牌。", "amulet_act"),
            ("友方護符策動時，抽1張牌。", "amulet_act"),
            ("友方策動護符時，抽1張牌。", "amulet_act"),
            ("自己的證據護符策動時，抽1張牌。", "evidence_act"),
            ("友方證據護符策動時，抽1張牌。", "evidence_act"),
            ("手牌中自己的護符策動時，抽1張牌。", "hand_amulet_act"),
            ("手牌中友方證據護符策動時，抽1張牌。",
             "hand_evidence_act"),
            ("友方發動土之秘術時，抽1張牌。", "hand_earth_rite"),
            ("友方發動魔力增幅時，抽1張牌。", "hand_spellboost"),
        ]
        for t, exp in cases:
            self.assertEqual(trig(t), ([exp], False), t)
        for t in ("敵方護符策動時，抽1張牌。",
                  "敵方證據護符策動時，抽1張牌。"):
            self.assertEqual(trig(t), (["unsupported"], True), t)

    def test_each_and_next_turn(self):
        cases = [
            ("每個自己的回合開始時，抽1張牌。", "start_of_turn"),
            ("每個自己的回合結束時，抽1張牌。", "end_of_turn"),
            ("每個我方的回合開始時，抽1張牌。", "start_of_turn"),
            ("每個敵方的回合開始時，抽1張牌。", "opp_start_of_turn"),
            ("每個敵方的回合結束時，抽1張牌。", "opp_end_of_turn"),
        ]
        for t, exp in cases:
            self.assertEqual(trig(t), ([exp], False), t)
        for t in ("下一個自己的回合結束時，抽1張牌。",
                  "下一個敵方的回合開始時，抽1張牌。",
                  "下一個回合開始時，抽1張牌。",
                  "每個玩家的回合開始時，抽1張牌。"):
            self.assertEqual(trig(t), (["unsupported"], True), t)


if __name__ == "__main__":
    unittest.main()
