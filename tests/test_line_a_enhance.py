# -*- coding: utf-8 -*-
"""線A：爆能強化多段選擇稽核。

- 多段只發最高可付段、差額只扣一次（既有行為鎖定）。
- 入場曲重發不重付爆能、未爆能不補發（本次修正）。
- 基礎段回復 PP 不使原本付不起的爆能段成立。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _env(pp=10):
    env = SVHeadlessEnv([], [], seed=7)
    env.hands = [[], []]
    env.decks = [[{"name": f"牌{i}", "type": "spell", "cost": 1,
                   "effects_v2": {"branches": []}}
                  for i in range(20)], []]
    env.boards = [[], []]; env.active = 0; env.turn = 7
    env.cur_pp = [pp, 10]; env.max_pp = [10, 10]
    return env


def _card(branches, cost=3):
    return {"name": "爆能卡", "type": "follower", "cost": cost,
            "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"branches": branches, "keywords": [],
                           "target_mode": "none"}}


def _enh(thr, n=1):
    return {"trigger": "fanfare", "condition_type": "enhance",
            "condition_threshold": thr,
            "actions": [{"action_type": "draw", "value": n}]}


class TestEnhanceLineA(unittest.TestCase):
    def test_multi_tier_highest_only_paid_once(self):
        env = _env(pp=5)  # 基礎費已付後剩5：7段差4可付、8段差5可付
        env.execute_compiled_branches(
            _card([_enh(7, 1), _enh(8, 2)]),
            trigger="fanfare", owner=0)
        self.assertEqual(len(env.hands[0]), 2)   # 只發8段
        self.assertEqual(env.cur_pp[0], 0)       # 差額5只扣一次

    def test_refire_does_not_repay(self):
        env = _env(pp=4)
        card = _card([_enh(7, 1),
                      {"trigger": "fanfare", "once_per_turn": True,
                       "actions": [
                           {"action_type": "trigger_fanfare"}]}])
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0)
        # 首發爆能段抽1 + 重發爆能段抽1，PP 只扣差額4一次
        self.assertEqual(len(env.hands[0]), 2)
        self.assertEqual(env.cur_pp[0], 0)

    def test_refire_no_enhance_no_catchup(self):
        env = _env(pp=0)
        card = _card([_enh(7, 1),
                      {"trigger": "fanfare", "once_per_turn": True,
                       "actions": [
                           {"action_type": "restore_pp", "value": 9},
                           {"action_type": "trigger_fanfare"}]}])
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0)
        # 打出時付不起爆能；回復後重發也不補發、不扣費
        self.assertEqual(len(env.hands[0]), 0)
        self.assertEqual(env.cur_pp[0], 9)

    def test_base_restore_does_not_enable_enhance(self):
        env = _env(pp=3)
        card = _card([
            {"trigger": "fanfare", "actions": [
                {"action_type": "restore_pp", "value": 2}]},
            _enh(7, 1)])
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0)
        self.assertEqual(len(env.hands[0]), 0)
        self.assertEqual(env.cur_pp[0], 5)


if __name__ == "__main__":
    unittest.main()
