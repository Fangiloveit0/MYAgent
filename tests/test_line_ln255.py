# -*- coding: utf-8 -*-
"""線LN255：融合規則定版+資源獎懲。

Nai 定版：一張卡一回合只能融合一次、融合只能自己回合。
截圖回合1痴迷才女同回合融合3張只剩自己。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np  # noqa
import shared_model as sm  # noqa
from module_2_simulator import SVHeadlessEnv  # noqa
from reward_system import fusion_assessment, value_target  # noqa


def _env(hand, pp=10, turn=1, active=0):
    e = SVHeadlessEnv([], [], seed=7)
    e.hands = [hand, []]; e.decks = [[], []]; e.boards = [[], []]
    e.active = active; e.turn = turn
    e.cur_pp = [pp, 10]; e.max_pp = [10, 10]; e.hp = [20, 20]
    return e


def _talent():
    return {"name": "痴迷的才女", "type": "follower", "cost": 5,
            "atk": 2, "hp": 3, "keywords": [],
            "effects_v2": {"branches": [{
                "trigger": "super_evolve",
                "condition_type": "threshold",
                "condition_metric": "fused_count",
                "condition_threshold": 1,
                "actions": [{"action_type": "gain_keyword",
                             "keyword": "drain"}]}],
                "keywords": [], "fusion_target": "卡片"}}


def _mat(name="素材", cost=5):
    return {"name": name, "type": "follower", "cost": cost,
            "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"branches": [{"trigger": "fanfare",
                                         "actions": []}]}}


class TestFusionOncePerTurn(unittest.TestCase):
    def test_same_card_second_fusion_masked_and_rejected(self):
        e = _env([_talent(), _mat("烏涅"), _mat("鋼鐵的小憩", 3),
                  _mat("琪可", 3)], pp=0)
        self.assertTrue(e._do_fusion(0, 0, 1))
        # 第二次：masking 無此卡融合動作、step 拒絕不消耗
        mask = e.get_legal_mask()
        self.assertFalse(any(mask[165 + j] > 0 for j in range(9)))
        hand_before = [c["name"] for c in e.hands[0]]
        self.assertFalse(e._do_fusion(0, 0, 1))
        self.assertFalse(e.step(165 + 1))  # 融合卡0素材1
        self.assertFalse(e.step(165 + 1, skip_validation=True))
        self.assertEqual([c["name"] for c in e.hands[0]], hand_before)
        self.assertEqual(e.hands[0][0]["fused_count"], 1)

    def test_next_own_turn_can_fuse_again(self):
        e = _env([_talent(), _mat("A"), _mat("B")], pp=0)
        self.assertTrue(e._do_fusion(0, 0, 1))
        e.active = 1  # 對手回合：非自己回合不可融
        self.assertFalse(e._fusion_legal(0, 0, 1))
        e.active = 0; e.turn += 1  # 下一自己回合
        self.assertTrue(e._do_fusion(0, 0, 1))
        self.assertEqual(e.hands[0][0]["fused_count"], 2)

    def test_non_own_turn_fusion_blocked(self):
        e = _env([_talent(), _mat()], pp=0, active=1)
        self.assertFalse(e._fusion_legal(0, 0, 1))
        self.assertFalse(e._do_fusion(0, 0, 1))
        self.assertEqual(len(e.hands[0]), 2)

    def test_same_name_different_instance_each_once(self):
        e = _env([_talent(), _talent(), _mat("A"), _mat("B")], pp=0)
        self.assertTrue(e._do_fusion(0, 0, 2))
        # 第二張才女（索引1）同回合仍可融一次
        self.assertTrue(e._fusion_legal(0, 1, 2))
        self.assertTrue(e._do_fusion(0, 1, 2))

    def test_effect_fuse_once_and_own_turn_only(self):
        card = {"name": "x", "type": "follower", "cost": 5,
                "atk": 4, "hp": 4, "keywords": [],
                "effects_v2": {"branches": [{
                    "trigger": "fanfare", "actions": [
                        {"action_type": "fuse", "value": 2}]}]}}
        e = _env([_mat("A", 3), _mat("B", 4), _mat("C", 2)])
        e.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(card["fused_count"], 2)  # 一次融2張
        # 同回合第二次效果融合不消耗
        e.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(len(e.hands[0]), 1)
        # 非自己回合效果融合不消耗
        card2 = dict(card); card2.pop("_fused_turn", None)
        card2.pop("fused_count", None)
        e.active = 1
        e.execute_compiled_branches(card2, trigger="fanfare", owner=0)
        self.assertEqual(len(e.hands[0]), 1)


class TestFusionResource(unittest.TestCase):
    def test_talent_expensive_material_wasteful(self):
        a = fusion_assessment(_talent(), _mat(), 4, 1, cur_pp=0)
        self.assertTrue(a["threshold_unlock"])
        self.assertTrue(a["wasteful"])
        self.assertLess(a["adjust"], -0.055)
        t2 = _talent(); t2["fused_count"] = 1
        b = fusion_assessment(t2, _mat(), 3, 1, cur_pp=0)
        self.assertFalse(b["threshold_unlock"])
        self.assertLessEqual(b["adjust"], a["adjust"])

    def test_sephie_paid_summon_not_masked_cheap_material(self):
        sephie = {"name": "瑟霏", "cost": 5, "atk": 2, "hp": 2,
                  "effects_v2": {"fusion_target": "卡片",
                                 "branches": [{
                                     "trigger": "hand_fusion",
                                     "actions": [
                                         {"action_type": "restore_pp",
                                          "value": -2},
                                         {"action_type":
                                          "summon_follower",
                                          "value": 2,
                                          "hp_value": 2}]}]}}
        cheap = {"name": "核", "cost": 1, "atk": 0, "hp": 0,
                 "type": "amulet", "keywords": []}
        a = fusion_assessment(sephie, cheap, 6, 5, cur_pp=5)
        self.assertFalse(a["wasteful"])
        # PP 不足付費段不發：無收益浪費
        b = fusion_assessment(sephie, _mat(), 5, 5, cur_pp=0)
        self.assertTrue(b["wasteful"])

    def test_wasteful_masking_and_meaningful(self):
        e = _env([_talent(), _mat("烏涅"), _mat("小憩", 3)], pp=0)
        mask = np.asarray(e.get_legal_mask(), dtype=float)
        waste = sm.wasteful_fusion_actions(e, 0, mask)
        self.assertIn(165 + 1, waste)
        masked = sm.mask_wasteful_fusions(e, 0, mask)
        self.assertEqual(masked[165 + 1], 0.0)
        self.assertEqual(mask[165 + 1], 1.0)  # 不改輸入
        # 僅融合可動時 guard 不逼融合，可結束回合
        only = np.zeros(246); only[158] = 1; only[200] = 1
        logits = np.zeros(246); logits[158] = 10
        self.assertEqual(
            sm.choose_model_action(logits, only, guard=1.0), 158)
        self.assertEqual(sm.meaningful_actions(only), [])

    def test_value_target_fusion_adjust_clamped(self):
        base = value_target(0, 0, 0.0, 10)
        self.assertLess(value_target(0, 0, 0.0, 10,
                                     fusion_adjust=-0.12), base)
        self.assertEqual(
            value_target(0, 0, 0.0, 10, fusion_adjust=-9),
            value_target(0, 0, 0.0, 10, fusion_adjust=-0.12))


if __name__ == "__main__":
    unittest.main()
