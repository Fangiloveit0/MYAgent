# -*- coding: utf-8 -*-
"""線C226：策動多分支成本只計條件滿足分支。

_engage_legal（線H12）以條件滿足分支計 PP/證據成本，
但 _try_act 原彙總全部 act 分支：未滿足分支的證據消耗
使合法策動在 step 內空轉（不扣 PP、不標記 acted，
可無限重選同一合法動作）。修正：_try_act 每輪以當下
條件滿足分支重算 act_cost/evidence_cost（可重複策動
逐輪重評，條件轉變後不沿用舊成本）。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa


def _env():
    e = SVHeadlessEnv([], [], seed=226)
    e.hands = [[], []]
    e.decks = [[{"name": "x", "type": "spell", "cost": 1}] * 20
               for _ in range(2)]
    e.boards = [[], []]; e.active = 0; e.turn = 5
    e.cur_pp = [10, 10]; e.max_pp = [10, 10]; e.hp = [10, 20]
    return e


def _evidence_amulet(branches):
    return {"name": "神域的物證", "type": "amulet", "cost": 1,
            "tribes": [21], "effects_v2": {"branches": branches}}


class TestLineC226(unittest.TestCase):
    def test_unmet_branch_evidence_cost_not_blocking(self):
        e = _env()
        card = _evidence_amulet([
            {"trigger": "act", "act_cost": 1,
             "condition_type": "faith", "condition_threshold": 99,
             "actions": [{"action_type": "gain_evidence", "value": -5},
                         {"action_type": "draw", "value": 1}]},
            {"trigger": "act", "act_cost": 1,
             "actions": [{"action_type": "heal", "value": 2}]},
        ])
        ent = e._enter_amulet_entity(0, card)
        ent["evidence"] = 1
        e._sync_evidence_count(0, force=True)
        self.assertEqual(e.get_legal_mask()[160], 1.0)
        self.assertTrue(e.step(160))
        self.assertEqual(e.hp[0], 12)          # 滿足分支照常發動
        self.assertEqual(e.cur_pp[0], 9)       # 策動費照扣
        self.assertEqual(e.evidence_count[0], 1)  # 未滿足分支不耗證據
        self.assertTrue(ent.get("acted_this_turn"))
        self.assertEqual(e.get_legal_mask()[160], 0.0)  # 不可空轉重選

    def test_met_branch_evidence_cost_still_enforced(self):
        # 對照：滿足分支的證據消耗仍須足額，耗盡破壞護符。
        e = _env(); e.faith_count[0] = 5
        card = _evidence_amulet([
            {"trigger": "act", "act_cost": 1,
             "condition_type": "faith", "condition_threshold": 5,
             "actions": [{"action_type": "gain_evidence", "value": -2},
                         {"action_type": "heal", "value": 2}]},
            {"trigger": "act", "act_cost": 1,
             "condition_type": "faith", "condition_threshold": 99,
             "actions": [{"action_type": "gain_evidence", "value": -5},
                         {"action_type": "heal", "value": 9}]},
        ])
        ent = e._enter_amulet_entity(0, card)
        ent["evidence"] = 2
        e._sync_evidence_count(0, force=True)
        self.assertEqual(e.get_legal_mask()[160], 1.0)
        self.assertTrue(e.step(160))
        self.assertEqual(e.hp[0], 12)
        self.assertEqual(e.evidence_count[0], 0)
        self.assertEqual(e.amulet_entities[0], [])

    def test_repeatable_reevaluates_cost_each_iteration(self):
        # 可重複策動：第一輪信仰分支耗證據2，第二輪該分支
        # 條件已不滿足，只剩無條件分支（證據成本0）應可續策。
        e = _env(); e.faith_count[0] = 1; e.cur_pp[0] = 2
        card = _evidence_amulet([
            {"trigger": "act", "act_cost": 1, "act_repeatable": True,
             "condition_type": "faith", "condition_threshold": 1,
             "actions": [{"action_type": "gain_faith", "value": -1},
                         {"action_type": "gain_evidence", "value": -2},
                         {"action_type": "heal", "value": 1}]},
            {"trigger": "act", "act_cost": 1, "act_repeatable": True,
             "actions": [{"action_type": "heal", "value": 1}]},
        ])
        ent = e._enter_amulet_entity(0, card)
        ent["evidence"] = 3
        e._sync_evidence_count(0, force=True)
        self.assertTrue(e.step(160))
        self.assertEqual(e.hp[0], 12)  # 第一輪兩分支各回復1
        self.assertEqual(e.get_legal_mask()[160], 1.0)  # 可重複
        self.assertTrue(e.step(160))
        self.assertEqual(e.hp[0], 13)  # 第二輪只剩無條件分支
        self.assertEqual(e.cur_pp[0], 0)
        self.assertEqual(e.evidence_count[0], 1)


if __name__ == "__main__":
    unittest.main()
