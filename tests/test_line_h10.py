# -*- coding: utf-8 -*-
"""線H10：legal mask 合法動作完整性稽核。

修：fanfare 指定推導（mode 不一致/條件未滿足/任意從者）、
chosen_any/other 明確索引、場上超過 5 格槽位溢位。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _env():
    e = SVHeadlessEnv([], [], seed=10)
    e.hands = [[], []]; e.decks = [[], []]; e.boards = [[], []]
    e.active = 0; e.turn = 8; e.cur_pp = [10, 10]
    e.max_pp = [10, 10]; e.hp = [20, 20]
    return e


def _f(name, atk=2, hp=5, kw=()):
    return Follower({"name": name, "type": "follower", "cost": 2,
                     "atk": atk, "hp": hp, "keywords": list(kw),
                     "effects_v2": {"branches": [],
                                    "keywords": list(kw)}},
                    summon_sick=False)


def _slots(e):
    return [i for i in range(13) if e.get_legal_mask()[i]]


class TestLegalMaskH10(unittest.TestCase):
    def test_evolve_only_target_not_forced(self):
        # 指定只在進化段：打出不被迫指定敵方從者
        e = _env(); e.boards[1] = [_f("x")]
        e.hands[0] = [{"name": "s", "type": "follower", "cost": 2,
                       "atk": 2, "hp": 2, "target": "opp_follower",
                       "effects_v2": {
                           "target_mode": "opp_follower",
                           "branches": [
                               {"trigger": "fanfare", "actions": [
                                   {"action_type": "draw",
                                    "value": 1}]},
                               {"trigger": "evolve", "actions": [
                                   {"action_type": "destroy_follower",
                                    "target": "chosen_opp_follower"}]}]}}]
        self.assertEqual(_slots(e), [0])

    def test_none_mode_chosen_opp_derived(self):
        # mode=none 但 fanfare 指定敵從者（赤色奔流型）
        e = _env(); e.boards[1] = [_f("x"), _f("y")]
        e.hands[0] = [{"name": "s", "type": "spell", "cost": 1,
                       "effects_v2": {"target_mode": "none",
                                      "branches": [
                                          {"trigger": "fanfare",
                                           "actions": [
                                               {"action_type":
                                                "destroy_follower",
                                                "target":
                                                "chosen_opp_follower"}]}]}}]
        self.assertEqual(_slots(e), [2, 3])
        e.step(3)  # 指定第二隻
        self.assertEqual([f.name for f in e.boards[1]], ["x"])

    def test_any_follower_slots_and_execution(self):
        # 任意從者指定（誠心的盡小花型）：雙方槽位皆開，
        # 執行作用於所選我方從者而非啟發式敵方
        e = _env(); mine = _f("mine"); e.boards[0] = [mine]
        e.boards[1] = [_f("opp")]
        e.hands[0] = [{"name": "s", "type": "spell", "cost": 1,
                       "effects_v2": {"target_mode": "none",
                                      "branches": [
                                          {"trigger": "fanfare",
                                           "actions": [
                                               {"action_type":
                                                "buff_follower",
                                                "target":
                                                "chosen_any_follower",
                                                "value": 3}]}]}}]
        self.assertEqual(_slots(e), [2, 8])
        e.step(8)
        self.assertEqual(mine.atk, 5)
        self.assertEqual(e.boards[1][0].atk, 2)

    def test_condition_unmet_targeted_spell_playable(self):
        e = _env()
        e.hands[0] = [{"name": "s", "type": "spell", "cost": 1,
                       "target": "opp_follower",
                       "effects_v2": {"target_mode": "opp_follower",
                                      "branches": [
                                          {"trigger": "fanfare",
                                           "condition_type": "combo",
                                           "condition_threshold": 99,
                                           "actions": [
                                               {"action_type":
                                                "destroy_follower",
                                                "target":
                                                "chosen_opp_follower"}]}]}}]
        self.assertEqual(_slots(e), [0])

    def test_other_my_explicit_index(self):
        e = _env(); weak = _f("weak"); strong = _f("strong", atk=9)
        e.boards[0] = [weak, strong]
        card = {"name": "x", "type": "spell", "cost": 1,
                "effects_v2": {"branches": [
                    {"trigger": "fanfare", "actions": [
                        {"action_type": "buff_follower",
                         "target": "chosen_other_my_follower",
                         "value": 3}]}]}}
        e.execute_compiled_branches(card, trigger="fanfare",
                                    owner=0, chosen_my=0)
        self.assertEqual((weak.atk, strong.atk), (5, 9))

    def test_board_overflow_no_slot_corruption(self):
        e = _env()
        e.boards[0] = [_f(str(i)) for i in range(6)]
        e.boards[1] = [_f("x")]
        m = e.get_legal_mask()
        # 第 6 格不溢位：進化 117-121、超進化 122-126、
        # 攻擊至 152，Bonus PP 157 不被攻擊槽污染
        self.assertEqual([i for i in range(117, 127) if m[i]],
                         list(range(117, 127)))
        self.assertEqual(m[157], 0.0)
        self.assertEqual(
            [i for i in range(127, 157) if m[i]],
            [127, 128, 133, 134, 139, 140, 145, 146, 151, 152])


if __name__ == "__main__":
    unittest.main()
