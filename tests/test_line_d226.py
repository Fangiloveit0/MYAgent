# -*- coding: utf-8 -*-
"""線D226：進化/變身/複製/奪取/沉默/關鍵字生命週期稽核。

修正前失敗：
1. _innate_attack_count 只被呼叫、未定義——移除雙重/三重攻擊、
   暫時雙重/三重到期皆 AttributeError 崩潰（test_line_a9 4 errors）。
2. 奪取為新進場（entered_this_turn/連携/進場登記），但無條件清
   攻擊權：疾馳/突進被奪後不可攻擊，與召喚/複製/變身新形態
   疾馳突進例外不一致。
3. 複製沉默者無條件清攻擊權：沉默後新授予的疾馳/突進（依
   silence() 明示仍生效）不跟隨複製體。
4. 暫時沉默到期還原快照不看沉默期間的失去：攻擊後潛行解除、
   沉默期間移除守護/雙重攻擊，到期皆被快照復活。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa


def _env():
    e = SVHeadlessEnv([], [], seed=226)
    e.hands = [[], []]
    e.decks = [[{"name": "d", "type": "spell", "cost": 1}],
               [{"name": "d", "type": "spell", "cost": 1}]]
    e.boards = [[], []]; e.active = 0; e.turn = 5
    e.cur_pp = [10, 10]; e.max_pp = [10, 10]
    e.hp = [20, 20]; e.ep = [2, 2]; e.sep = [2, 2]
    return e


def _f(kw=(), sick=False, **extra):
    c = {"name": "x", "type": "follower", "cost": 2, "atk": 2,
         "hp": 9, "keywords": list(kw),
         "effects_v2": {"branches": [], "keywords": list(kw)}}
    c.update(extra)
    return Follower(c, summon_sick=sick)


def _act(e, a):
    e.execute_compiled_branches(
        {"name": "s", "effects_v2": {"branches": [{
            "trigger": "fanfare", "actions": [a]}]}},
        trigger="fanfare", owner=0, chosen_opp=0, chosen_my=0)


class TestD226(unittest.TestCase):
    def test_remove_and_expire_multi_attack_no_crash(self):
        x = _f(["double_attack"])
        x.remove_keyword("double_attack")
        self.assertEqual((x.double_attack, x.attack_count),
                         (False, 1))
        x = _f(["double_attack", "triple_attack"])
        x.remove_keyword("triple_attack")
        self.assertEqual((x.triple_attack, x.attack_count),
                         (False, 2))
        # 暫時雙重到期：白板回 1，常駐 attack_count=2 者保留 2
        x = _f(); x.apply_keyword("double_attack",
                                  "until_end_of_turn")
        x.remove_temp_effects(own_turn_end=True)
        self.assertEqual((x.double_attack, x.attack_count),
                         (False, 1))
        x = _f(attack_count=2)
        x.apply_keyword("triple_attack", "until_end_of_turn")
        x.remove_temp_effects(own_turn_end=True)
        self.assertEqual((x.triple_attack, x.attack_count),
                         (False, 2))

    def test_steal_storm_rush_attack_rights(self):
        cases = []
        cases.append(("storm", _f(["storm"]), True, True))
        cases.append(("rush", _f(["rush"]), True, False))
        cases.append(("plain", _f(), False, False))
        x = _f(["storm"]); x.silence()
        cases.append(("silenced storm", x, False, False))
        x = _f(); x.silence(); x.apply_keyword("storm")
        cases.append(("silenced+grant storm", x, True, True))
        x = _f(["storm"]); x.remove_keyword("storm")
        cases.append(("storm removed", x, False, False))
        x = _f(); x.apply_keyword("rush", "until_end_of_turn")
        cases.append(("temp rush", x, True, False))
        for label, x, can, face in cases:
            e = _env(); e.boards = [[], [x]]
            _act(e, {"action_type": "steal_follower",
                     "target": "chosen_opp_follower"})
            self.assertEqual(e.boards[0], [x], label)
            self.assertEqual((x.can_attack, x.can_face),
                             (can, face), label)
            self.assertEqual(e.get_legal_mask()[127],
                             1.0 if face else 0.0, label)

    def test_copy_silenced_granted_storm_rush(self):
        cases = []
        x = _f(sick=True); x.silence(); x.apply_keyword("storm")
        cases.append(("silenced+grant storm", x, True, True))
        x = _f(sick=True); x.silence()
        x.apply_keyword("rush", "until_end_of_turn")
        cases.append(("silenced+temp rush", x, True, False))
        x = _f(["storm"], sick=True); x.silence()
        cases.append(("silenced innate storm", x, False, False))
        for label, x, can, face in cases:
            e = _env(); e.boards = [[x], []]
            _act(e, {"action_type": "copy_follower",
                     "target": "chosen_my_follower", "value": 1})
            self.assertEqual(len(e.boards[0]), 2, label)
            clone = e.boards[0][-1]
            self.assertEqual((clone.can_attack, clone.can_face),
                             (can, face), label)

    def test_temp_silence_restore_respects_losses(self):
        # 暫時沉默期間攻擊：潛行解除不因到期還原復活
        e = _env(); x = _f(["ambush"]); e.boards = [[x], []]
        x.silence("until_end_of_turn")
        e.step(127)
        self.assertEqual(e.hp[1], 18)
        x.remove_temp_effects(own_turn_end=True)
        self.assertFalse(x.silenced)
        self.assertFalse(x.ambush)
        # 沉默期間移除守護/雙重攻擊：到期不復活
        x = _f(["ward", "double_attack"])
        x.silence("until_end_of_turn")
        x.remove_keyword("ward"); x.remove_keyword("double_attack")
        x.remove_temp_effects(own_turn_end=True)
        self.assertFalse(x.ward)
        self.assertEqual((x.double_attack, x.attack_count),
                         (False, 1))
        # 無失去時正常還原（回歸）；移除後常駐再授予亦保留
        x = _f(["ward"]); x.silence("until_end_of_turn")
        x.remove_temp_effects(own_turn_end=True)
        self.assertTrue(x.ward)
        x = _f(["ward"]); x.silence("until_end_of_turn")
        x.remove_keyword("ward"); x.apply_keyword("ward")
        x.remove_temp_effects(own_turn_end=True)
        self.assertTrue(x.ward)


if __name__ == "__main__":
    unittest.main()
