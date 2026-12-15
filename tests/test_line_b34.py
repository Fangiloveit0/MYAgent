# -*- coding: utf-8 -*-
"""線B34：legal mask 熱路徑優化行為等價測試。

優化：融合預篩、entities 快取、攻擊目標預算、策動單次掃描、
靜態快取鍵改 branches（clone 共享）、費用快速路徑、條件
無條件先回傳。以下鎖定優化前後應一致的 mask/費用結果。
"""
import os
import sys
import types
import unittest

for _name in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
              "pytesseract", "keyboard", "win32gui", "win32ui",
              "win32con"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
_pydantic = types.ModuleType("pydantic")
_pydantic.BaseModel = object
_pydantic.Field = lambda *args, **kwargs: None
sys.modules.setdefault("pydantic", _pydantic)
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name="卡", ctype="follower", cost=2, branches=None,
          target="none", **extra):
    card = {"id": name, "name": name, "type": ctype, "cost": cost,
            "atk": 3, "hp": 3, "keywords": [], "target": target,
            "effects_v2": {"target_mode": target, "keywords": [],
                           "branches": branches or []}}
    card.update(extra)
    return card


def _br(trigger, atype="draw", value=1, target="", **extra):
    br = {"trigger": trigger, "condition_type": "none",
          "condition_threshold": 0,
          "actions": [{"action_type": atype, "value": value,
                       "secondary_value": 0, "keyword": "",
                       "target": target}]}
    br.update(extra)
    return br


def _env():
    env = SVHeadlessEnv([], [], seed=34)
    mine = [Follower(_card(f"我{i}")) for i in range(3)]
    for f in mine:
        f.can_attack = True
        f.can_face = True
    opp = [Follower(_card(f"敵{i}")) for i in range(4)]
    opp[0].ward = True
    opp[1].ambush = True
    env.boards = [mine, opp]
    act_card = _card("策動護符", "amulet", 2,
                     [_br("act", "draw", 1, act_cost=1)])
    env.amulet_entities = [[{"card": act_card,
                              "countdown": None}], []]
    fusion = _card("融合卡", "follower", 4, [_br("hand_fusion")])
    fusion["effects_v2"]["fusion_target"] = "素材"
    env.hands = [[
        _card("指定法術", "spell", 2,
              [_br("fanfare", "damage", 3,
                   "chosen_opp_follower")],
              target="opp_follower"),
        _card("普通從者", "follower", 2, [_br("fanfare")]),
        fusion,
        _card("素材甲", "follower", 1),
        _card("素材乙", "spell", 1, [_br("fanfare")]),
        _card("高費", "follower", 9, [_br("fanfare")]),
    ], [_card(f"敵手{i}") for i in range(5)]]
    env.decks = [[_card(f"牌{i}") for i in range(15)],
                 [_card(f"敵牌{i}") for i in range(15)]]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    env.ep = [2, 2]
    env.sep = [2, 2]
    return env


class TestMaskEquivalence(unittest.TestCase):
    def test_fusion_slots_only_for_fusion_card(self):
        env = _env()
        mask = env.get_legal_mask()
        # 融合卡索引 2，素材索引 3/4（名稱含「素材」）
        self.assertEqual(mask[165 + 2 * 9 + 3], 1.0)
        self.assertEqual(mask[165 + 2 * 9 + 4], 1.0)
        self.assertEqual(mask[165 + 2 * 9 + 2], 0.0)
        # 非融合卡不產生融合槽
        self.assertEqual(mask[165:165 + 2 * 9].sum(), 0.0)
        self.assertEqual(mask[165 + 3 * 9:246].sum(), 0.0)

    def test_unusable_fusion_card_no_slots(self):
        env = _env()
        env.hands[0][2]["unusable"] = True
        mask = env.get_legal_mask()
        self.assertEqual(mask[165:246].sum(), 0.0)

    def test_engage_and_attack_and_evolve_slots(self):
        env = _env()
        mask = env.get_legal_mask()
        # 策動護符為合併實體索引 3（3 從者後）
        self.assertEqual(mask[160 + 3], 1.0)
        self.assertEqual(mask[160:163].sum(), 0.0)
        # 進化/超進化 3 格
        self.assertEqual(mask[117:120].sum(), 3.0)
        self.assertEqual(mask[122:125].sum(), 3.0)
        # 守護存在：不可打臉；可打守護（j=0），潛行（j=1）
        # 不可攻擊，其餘非守護被守護擋
        self.assertEqual(mask[127 + 0], 0.0)
        self.assertEqual(mask[127 + 1], 1.0)
        self.assertEqual(mask[127 + 2], 0.0)
        self.assertEqual(mask[127 + 3], 0.0)
        self.assertEqual(mask[158], 1.0)

    def test_engage_condition_unmet_not_legal(self):
        env = _env()
        br = env.amulet_entities[0][0]["card"][
            "effects_v2"]["branches"][0]
        br["condition_type"] = "combo"
        br["condition_threshold"] = 99
        mask = env.get_legal_mask()
        self.assertEqual(mask[160 + 3], 0.0)

    def test_clone_mask_identical(self):
        env = _env()
        mask = env.get_legal_mask()
        clone_mask = env.clone().get_legal_mask()
        self.assertTrue((mask == clone_mask).all())
        # 重複呼叫結果穩定（快取不污染）
        self.assertTrue((mask == env.get_legal_mask()).all())

    def test_board_over_five_truncated(self):
        env = _env()
        env.boards[0] = [Follower(_card(f"我{i}"))
                         for i in range(6)]
        for f in env.boards[0]:
            f.can_attack = True
            f.can_face = True
        mask = env.get_legal_mask()
        # 第 6 格進化不得溢位超進化槽：進化槽僅 5 格
        self.assertEqual(mask[117:122].sum(), 5.0)
        self.assertEqual(mask[122:127].sum(), 5.0)


class TestCostEquivalence(unittest.TestCase):
    def test_plain_and_reductions(self):
        env = _env()
        card = _card("甲", cost=5)
        self.assertEqual(env._effective_cost(card), 5)
        card["cost_reduction"] = 2
        card["cost_reduction_temp"] = 1
        card["cost_reduction_opp_temp"] = 1
        self.assertEqual(env._effective_cost(card), 1)
        card["_set_cost"] = 3
        self.assertEqual(env._effective_cost(card), 0)
        card2 = _card("乙", cost="x")
        self.assertEqual(env._effective_cost(card2), 0)

    def test_static_cost_reduce_and_set(self):
        env = _env()
        card = _card("甲", cost=5, branches=[
            _br("fanfare", "cost_reduce_self", 2)])
        self.assertEqual(env._effective_cost(card), 3)
        card2 = _card("乙", cost=5, branches=[
            _br("fanfare", "set_cost_self", 1),
            _br("fanfare", "cost_reduce_self", 1)])
        self.assertEqual(env._effective_cost(card2), 0)
        # clone 後靜態費用一致（branches 快取跨 clone）
        env.hands[0] = [card, card2]
        clone = env.clone()
        self.assertEqual(
            clone._effective_cost(clone.hands[0][0]), 3)
        self.assertEqual(
            clone._effective_cost(clone.hands[0][1]), 0)

    def test_normalized_type_variants(self):
        n = SVHeadlessEnv._normalized_card_type
        self.assertEqual(n({"type": "follower"}), "follower")
        self.assertEqual(n({"type": " Follower "}), "follower")
        self.assertEqual(n({"type": 1}), "follower")
        self.assertEqual(n({"type": 3}), "amulet")
        self.assertEqual(n({"type": 4.0}), "spell")
        self.assertEqual(n({"type": True}), "true")
        self.assertEqual(n({"type": "倒數護符"}), "amulet")
        self.assertEqual(n({}), "follower")
        self.assertEqual(n(None), "follower")


if __name__ == "__main__":
    unittest.main()
