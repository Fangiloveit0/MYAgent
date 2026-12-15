# -*- coding: utf-8 -*-
"""線BT255：每2個計數減費 floor 除法承載。

原缺口：compile「每有2張…此卡費用-1」靜默變固定-1；
「費用-X，X為計數除以2」needs_llm；sim 靜態費用不讀
value_source。以 value_divisor 承載 floor(計數/2)*value。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
import compile_effects_llm as C  # noqa
from module_2_simulator import SVHeadlessEnv  # noqa


def acts(text):
    r = C.compile_with_local_heuristic(text)
    return r, [a for b in r.get("branches", [])
               for a in b.get("actions", [])]


def card(cost=6, branches=None):
    return {"id": "t", "name": "測試卡", "type": "follower",
            "cost": cost, "atk": 1, "hp": 1, "keywords": [],
            "effects_v2": {"target_mode": "none",
                           "branches": branches or []}}


class TestBT255(unittest.TestCase):
    def test_compile_per_two_self(self):
        r, a = acts("自己的墓地每有2張卡片，此卡費用-1")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(len(a), 1)
        self.assertEqual(
            (a[0]["action_type"], a[0]["value"],
             a[0].get("value_source"), a[0].get("value_divisor")),
            ("cost_reduce_self", 1, "my_graveyard", 2))

    def test_compile_x_divided_and_hand(self):
        r, a = acts("此卡費用-X，X為自己墓地卡片數量除以2")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(a[0].get("value_divisor"), 2)
        r, a = acts("每有2點證據，自己的手牌中所有法術卡費用-1")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(
            (a[0]["action_type"], a[0].get("filter_type"),
             a[0].get("value_source"), a[0].get("value_divisor")),
            ("cost_reduce_hand", "spell", "evidence_count", 2))

    def test_compile_unknown_count_needs_llm_not_fixed(self):
        r, a = acts("每有2個香蕉，此卡費用-1")
        self.assertTrue(r["needs_llm"])
        self.assertEqual(a, [])

    def test_static_cost_floor(self):
        env = SVHeadlessEnv()
        c = card(branches=[{"trigger": "fanfare", "actions": [{
            "action_type": "cost_reduce_self", "value": 1,
            "value_source": "my_graveyard", "value_divisor": 2}]}])
        for grave, want in ((0, 6), (1, 6), (2, 5), (3, 5),
                            (4, 4), (5, 4), (13, 0)):
            env.graveyard[env.active] = grave
            self.assertEqual(env._effective_cost(c), want, grave)

    def test_execute_hand_reduce_floor(self):
        env = SVHeadlessEnv()
        env.graveyard[0] = 5  # floor(5/2)=2
        env.hands[0] = [card(cost=4)]
        src = card(branches=[{"trigger": "fanfare", "actions": [{
            "action_type": "cost_reduce_hand", "value": 1,
            "value_source": "my_graveyard", "value_divisor": 2}]}])
        env.execute_compiled_branches(src, "fanfare", owner=0)
        self.assertEqual(env._effective_cost(env.hands[0][0]), 2)

    def test_validator_accepts_divisor(self):
        C.validate_override_effects({"branches": [{
            "trigger": "fanfare", "actions": [{
                "action_type": "cost_reduce_self", "value": 1,
                "value_source": "my_graveyard",
                "value_divisor": 2}]}]})


if __name__ == "__main__":
    unittest.main()
