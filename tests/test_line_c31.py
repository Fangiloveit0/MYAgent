# -*- coding: utf-8 -*-
"""線C31 compile 觸發六輪。"""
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


class TestC31(unittest.TestCase):
    def test_any_each_player_watchers_suppressed(self):
        for t in ("任何從者攻擊時，抽1張牌。", "任一從者進化時，抽1張牌。",
                  "每位玩家抽牌時，抽1張牌。", "任一玩家使用法術時，抽1張牌。",
                  "每位玩家的回合開始時，抽1張牌。",
                  "雙方玩家抽牌時，抽1張牌。", "所有玩家使用卡片時，抽1張牌。",
                  "任何主戰者受到傷害時，抽1張牌。",
                  "任一護符被破壞時，抽1張牌。"):
            self.assertEqual(trig(t), (["unsupported"], True), t)
        self.assertEqual(trig("自己的從者攻擊時，抽1張牌。"),
                         (["ally_attack"], False))
        self.assertEqual(trig("此從者攻擊時，抽1張牌。"), (["strike"], False))

    def test_wofong_turn_and_vanish(self):
        self.assertEqual(trig("我方回合開始時，抽1張牌。"),
                         (["start_of_turn"], False))
        self.assertEqual(trig("我方的回合結束時，抽1張牌。"),
                         (["end_of_turn"], False))
        self.assertEqual(trig("我方從者消失時，抽1張牌。"),
                         (["ally_card_vanished"], False))
        self.assertEqual(trig("我方護符消失時，抽1張牌。"),
                         (["ally_card_vanished"], False))
        self.assertEqual(trig("敵方卡片消失時，抽1張牌。"),
                         (["opp_card_vanished"], False))

    def test_hand_vanish_destroy_suppressed(self):
        for t in ("手牌中自己的護符消失時，抽1張牌。",
                  "手牌中敵方護符消失時，抽1張牌。",
                  "手牌中我方從者被破壞時，抽1張牌。",
                  "手牌中我方護符被破壞時，抽1張牌。",
                  "手牌中，我方從者消失時，抽1張牌。"):
            self.assertEqual(trig(t), (["unsupported"], True), t)

    def test_spellboost_trigger(self):
        self.assertEqual(trig("【魔力增幅時】抽1張牌。"),
                         (["hand_spellboost"], False))
        self.assertEqual(trig("入場曲：抽1張牌。魔力增幅時，抽1張牌。"),
                         (["fanfare", "hand_spellboost"], False))
        self.assertEqual(trig("手牌中：魔力增幅時，抽1張牌。"),
                         (["hand_spellboost"], False))
        self.assertEqual(trig("自己發動魔力增幅時，抽1張牌。"),
                         (["hand_spellboost"], False))
        self.assertEqual(
            trig("手牌中：當我方發動魔力增幅時，抽1張牌。"),
            (["hand_spellboost"], False))
        self.assertEqual(trig("敵方發動魔力增幅時，抽1張牌。"),
                         (["unsupported"], True))
        self.assertEqual(trig("入場曲：抽1張擁有【魔力增幅時】的卡片。"),
                         (["fanfare"], False))

    def test_bare_fusion_suppressed(self):
        self.assertEqual(trig("【融合時】抽1張牌。"),
                         (["unsupported"], True))
        self.assertEqual(trig("入場曲：抽1張牌。融合時，抽1張牌。"),
                         (["fanfare", "unsupported"], True))
        self.assertEqual(trig("與此卡進行融合時，抽1張牌。"),
                         (["hand_fusion"], False))
        self.assertEqual(trig("自己進行融合時，抽1張牌。"),
                         (["fusion_performed"], False))


if __name__ == "__main__":
    unittest.main()
