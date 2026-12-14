# -*- coding: utf-8 -*-
"""線A9：攻擊次數/雙重攻擊預算稽核。

根源：額外攻擊恢復時 attacked_this_turn 被清除，多處
「恢復攻擊權」只看該旗標不看 attacks_used/attack_count，
預算耗盡後授予疾馳/進化可復活攻擊；反之移除/沉默後
再授予雙重攻擊因旗標已清除而遺失剩餘預算；奪取繼承
前控制者攻擊預算殘留。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa


def _env():
    e = SVHeadlessEnv([], [], seed=9)
    e.hands = [[], []]
    e.decks = [[{"name": "d", "type": "spell", "cost": 1}],
               [{"name": "d", "type": "spell", "cost": 1}]]
    e.boards = [[], []]; e.active = 0; e.turn = 5
    e.cur_pp = [10, 10]; e.max_pp = [10, 10]
    e.hp = [20, 20]; e.ep = [2, 2]; e.sep = [2, 2]
    return e


def _f(kw=(), sick=False):
    return Follower({"name": "x", "type": "follower", "cost": 2,
                     "atk": 2, "hp": 9, "keywords": list(kw),
                     "effects_v2": {"branches": [],
                                    "keywords": list(kw)}},
                    summon_sick=sick)


def _act(e, atype, target, **kw):
    a = {"action_type": atype, "target": target}; a.update(kw)
    e.execute_compiled_branches(
        {"name": "s", "effects_v2": {"branches": [{
            "trigger": "fanfare", "actions": [a]}]}},
        trigger="fanfare", owner=0, chosen_opp=0)


class TestA9(unittest.TestCase):
    def test_storm_after_budget_exhausted_no_revive(self):
        # 雙重攻擊打1次後被移除（預算1已耗盡），授予疾馳
        # 不得復活；沉默同例。
        for lose in ("remove", "silence"):
            e = _env(); a = _f(["double_attack"]); e.boards = [[a], []]
            e.step(127)
            if lose == "remove":
                a.remove_keyword("double_attack")
            else:
                a.silence()
            a.apply_keyword("storm")
            self.assertFalse(a.can_attack, lose)
            self.assertEqual(e.get_legal_mask()[127], 0.0, lose)

    def test_evolve_after_budget_exhausted_no_revive(self):
        e = _env(); a = _f(["double_attack"]); e.boards = [[a], []]
        e.step(127); a.remove_keyword("double_attack")
        e.step(117)  # 進化
        self.assertTrue(a.evolved)
        self.assertFalse(a.can_attack)
        self.assertEqual(e.get_legal_mask()[127], 0.0)

    def test_regain_double_restores_remaining_budget(self):
        # 移除/沉默後再授予雙重攻擊，剩餘1次須恢復。
        for lose in ("remove", "silence"):
            e = _env(); a = _f(["double_attack"]); e.boards = [[a], []]
            e.step(127)
            if lose == "remove":
                a.remove_keyword("double_attack")
            else:
                a.silence()
            a.apply_keyword("double_attack")
            self.assertTrue(a.can_attack, lose)
            e.step(127)
            self.assertEqual(e.hp[1], 16, lose)
            self.assertFalse(a.can_attack, lose)

    def test_steal_resets_attack_budget(self):
        # 奪取為新進場：不繼承前控制者已攻擊預算，授予
        # 雙重攻擊不得在奪取當回合攻擊；進化則如突進可攻。
        e = _env(); f = _f()
        f.attacks_used = 1; f.attacked_this_turn = True
        f.can_attack = False
        e.boards = [[], [f]]
        _act(e, "steal_follower", "chosen_opp_follower")
        self.assertEqual((f.attacks_used, f.entered_this_turn), (0, True))
        e.boards[1] = [_f()]
        _act(e, "gain_keyword", "chosen_my_follower",
             keyword="double_attack")
        self.assertFalse(f.can_attack)
        self.assertEqual(e.get_legal_mask()[128], 0.0)
        e.step(117)  # 進化恢復攻擊（不可打臉）
        self.assertTrue(f.can_attack)
        self.assertFalse(f.can_face)

    def test_normal_double_and_temp_expiry(self):
        # 正常路徑不回歸：疾馳雙重打臉2次；暫時雙重到期
        # 下回合只打1次。
        e = _env(); a = _f(["storm", "double_attack"], sick=True)
        e.boards = [[a], []]
        e.step(127); e.step(127)
        self.assertEqual(e.hp[1], 16)
        self.assertEqual(e.get_legal_mask()[127], 0.0)
        e = _env(); a = _f(); e.boards = [[a], []]
        a.apply_keyword("double_attack", "until_end_of_turn")
        e.step(127); e.step(127)
        self.assertEqual(e.hp[1], 16)
        e.step(158); e.step(158)
        self.assertEqual((a.double_attack, a.attack_count), (False, 1))
        e.step(127)
        self.assertFalse(a.can_attack)


if __name__ == "__main__":
    unittest.main()
