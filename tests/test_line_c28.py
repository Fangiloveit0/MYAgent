# -*- coding: utf-8 -*-
"""線C28 compile 觸發五輪：雙方/我方被攻擊交戰受傷/手牌中場上
監視/我方土之秘術/下個回合，原誤歸自身或場上觸發執行。"""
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


class TestC28(unittest.TestCase):
    def test_both_sides_watchers_suppressed(self):
        # 原雙方從者攻擊->strike、進化->evolve、回合開始->
        # start_of_turn，needs_llm 仍在 sim 執行
        for t in ("雙方從者攻擊時，抽1張牌。", "每當雙方從者攻擊時，抽1張牌。",
                  "雙方從者進化時，抽1張牌。", "雙方從者超進化時，抽1張牌。",
                  "雙方使用法術時，抽1張牌。", "雙方使用卡片時，抽1張牌。",
                  "雙方主戰者受到傷害時，抽1張牌。",
                  "雙方主戰者回復生命時，抽1張牌。",
                  "雙方回合開始時，抽1張牌。", "雙方回合結束時，抽1張牌。"):
            self.assertEqual(trig(t), (["unsupported"], True), t)
        # 複合段原 needs_llm=False 靜默誤發
        self.assertEqual(
            trig("謝幕曲：抽1張牌。雙方從者攻擊時，抽1張牌。"),
            (["last_words", "unsupported"], True))

    def test_ally_attacked_clash_damaged_suppressed(self):
        # 我方版原誤歸自身 attacked/clash/follower_damaged
        for t in ("我方從者被攻擊時，抽1張牌。", "我方其他從者被攻擊時，抽1張牌。",
                  "我方從者交戰時，抽1張牌。", "我方從者受到傷害時，抽1張牌。",
                  "自己的從者被攻擊時，抽1張牌。",
                  "自己的其他從者受到傷害時，抽1張牌。",
                  "敵方從者被攻擊時，抽1張牌。"):
            self.assertEqual(trig(t), (["unsupported"], True), t)
        # 自身版不受影響
        self.assertEqual(trig("此從者被攻擊時，抽1張牌。"), (["attacked"], False))
        self.assertEqual(trig("此從者交戰時，抽1張牌。"), (["clash"], False))
        self.assertEqual(trig("此從者受到傷害時，抽1張牌。"),
                         (["follower_damaged"], False))
        self.assertEqual(trig("自己的從者攻擊時，抽1張牌。"),
                         (["ally_attack"], False))

    def test_hand_board_watchers_suppressed(self):
        # 原誤歸場上 trigger，卡在場上時誤發（手牌監視語意遺失）
        for t in ("手牌中自己的從者被破壞時，抽1張牌。",
                  "手牌中，當自己的從者被破壞時，抽1張牌。",
                  "手牌中自己的護符被破壞時，抽1張牌。",
                  "手牌中敵方的從者被破壞時，抽1張牌。",
                  "手牌中自己的從者消失時，抽1張牌。",
                  "手牌中自己的從者攻擊時，抽1張牌。",
                  "手牌中：自己的從者攻擊時，抽1張牌。",
                  "手牌中自己抽牌時，抽1張牌。",
                  "手牌中自己的主戰者受到傷害時，抽1張牌。",
                  "手牌中自己的主戰者回復生命時，抽1張牌。",
                  "手牌中敵方從者進化時，抽1張牌。",
                  "手牌中敵方從者進入戰場時，抽1張牌。"):
            self.assertEqual(trig(t), (["unsupported"], True), t)
        # 既有 hand trigger 不受影響
        self.assertEqual(trig("手牌中自己的從者進化時，抽1張牌。"),
                         (["hand_ally_evolved"], False))
        self.assertEqual(trig("手牌中自己的回合結束時，抽1張牌。"),
                         (["hand_end_of_turn"], False))

    def test_earth_rite_wofong_and_next_turn(self):
        # 我方土之秘術原誤歸 fanfare 且不標 needs_llm
        for t in ("我方發動土之秘術時，抽1張牌。",
                  "當我方發動土之秘術時，抽1張牌。",
                  "手牌中我方發動土之秘術時，抽1張牌。",
                  "手牌中：當我方發動土之秘術時，抽1張牌。",
                  "手牌中，當我方發動土之秘術時，抽1張牌。"):
            self.assertEqual(trig(t), (["hand_earth_rite"], False), t)
        # 下個回合原誤歸每回合 start/end_of_turn
        for t in ("下個自己的回合開始時，抽1張牌。",
                  "自己的下個回合開始時，抽1張牌。",
                  "敵方的下個回合開始時，抽1張牌。",
                  "下個回合開始時，抽1張牌。",
                  "下個回合結束時，抽1張牌。"):
            self.assertEqual(trig(t), (["unsupported"], True), t)
        self.assertEqual(trig("自己的回合開始時，抽1張牌。"),
                         (["start_of_turn"], False))
        self.assertEqual(
            trig("入場曲：抽1張牌。下個自己的回合開始時，抽1張牌。"),
            (["fanfare", "unsupported"], True))


if __name__ == "__main__":
    unittest.main()
