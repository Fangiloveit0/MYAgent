# -*- coding: utf-8 -*-
"""Step203 大批：融合數字類型素材、必殺對抗能力破壞、失去
雙重攻擊、tutor 不同名、set_cost_self 不污染印刷費用。
（瑟霏融合付PP/指定/光紋已由 Step201 合併，不重複。）"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name, atk=2, hp=5, kw=None, **extra):
    d = {"name": name, "type": "follower", "cost": 2,
         "atk": atk, "hp": hp, "keywords": kw or []}
    d.update(extra)
    return d


def _env():
    env = SVHeadlessEnv([], [], seed=200)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]; env.active = 0
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]; env.turn = 5
    env.hp = [20, 20]
    return env


def _f(c):
    f = Follower(c, summon_sick=False)
    f.can_attack = True; f.can_face = True
    f.entered_this_turn = False
    return f


def _act(env, action, owner=0):
    src = {"name": "來源", "type": "spell", "cost": 1,
           "effects_v2": {"branches": [{
               "trigger": "fanfare", "actions": [action]}],
               "keywords": [], "target_mode": "none"}}
    env.execute_compiled_branches(src, trigger="fanfare", owner=owner)



class TestFusionNumericType(unittest.TestCase):
    def test_composite_numeric_amulet_ok(self):
        ok = SVHeadlessEnv._fusion_material_ok(
            "創造物‧護符卡", [],
            {"name": "神域的物證", "type": 2, "cost": 1,
             "tribes": [14]})
        self.assertTrue(ok)

    def test_composite_wrong_type_rejected(self):
        ok = SVHeadlessEnv._fusion_material_ok(
            "創造物‧護符卡", [],
            {"name": "神域的物證", "type": 1, "cost": 1,
             "tribes": [14]})
        self.assertFalse(ok)


class TestBaneVsCannotBeDestroyed(unittest.TestCase):
    def test_bane_attacker(self):
        env = _env()
        env.boards[0] = [_f(_card("必殺攻", 1, 5, ["bane"]))]
        env.boards[1] = [_f(_card(
            "抗破壞", 1, 10, [],
            cannot_be_destroyed_by_effects=True))]
        env.step(128)
        self.assertEqual([(f.name, f.hp) for f in env.boards[1]],
                         [("抗破壞", 9)])

    def test_bane_defender(self):
        env = _env()
        env.boards[0] = [_f(_card(
            "抗破壞攻", 1, 10, [],
            cannot_be_destroyed_by_effects=True))]
        env.boards[1] = [_f(_card("必殺守", 1, 10, ["bane"]))]
        env.step(128)
        self.assertEqual([(f.name, f.hp) for f in env.boards[0]],
                         [("抗破壞攻", 9)])

    def test_bane_still_destroys_normal(self):
        env = _env()
        env.boards[0] = [_f(_card("必殺攻", 1, 5, ["bane"]))]
        env.boards[1] = [_f(_card("一般", 1, 10))]
        env.step(128)
        self.assertEqual(env.boards[1], [])


class TestLoseDoubleAttack(unittest.TestCase):
    def _setup(self, kw):
        env = _env()
        a = _f(_card("多重", 2, 5, kw))
        env.boards[0] = [a]
        env.boards[1] = [_f(_card("守", 0, 20))]
        return env, a

    def test_remove_double_after_attack(self):
        env, a = self._setup(["double_attack"])
        env.step(128)
        a.remove_keyword("double_attack")
        self.assertFalse(a.can_attack)
        self.assertEqual(env.get_legal_mask()[128], 0.0)

    def test_silence_after_attack(self):
        env, a = self._setup(["double_attack"])
        env.step(128)
        a.silence()
        self.assertFalse(a.can_attack)
        self.assertEqual(env.get_legal_mask()[128], 0.0)

    def test_remove_triple_after_two_attacks(self):
        env, a = self._setup(["triple_attack"])
        env.step(128); env.step(128)
        a.remove_keyword("triple_attack")
        self.assertFalse(a.can_attack)

    def test_remove_double_before_attack_still_one(self):
        env, a = self._setup(["double_attack"])
        a.remove_keyword("double_attack")
        self.assertTrue(a.can_attack)
        env.step(128)
        self.assertFalse(a.can_attack)


class TestTutorDistinctName(unittest.TestCase):
    def test_distinct_name_no_duplicate(self):
        env = _env()
        env.decks[0] = [
            {"name": "A", "type": "spell", "cost": 1},
            {"name": "A", "type": "spell", "cost": 1}]
        _act(env, {"action_type": "tutor", "value": 2,
                   "distinct_name": True, "filter_cost": 1,
                   "filter_type": "spell"})
        self.assertEqual([c["name"] for c in env.hands[0]], ["A"])
        self.assertEqual(len(env.decks[0]), 1)

    def test_without_distinct_both(self):
        env = _env()
        env.decks[0] = [
            {"name": "A", "type": "spell", "cost": 1},
            {"name": "A", "type": "spell", "cost": 1}]
        _act(env, {"action_type": "tutor", "value": 2,
                   "filter_cost": 1, "filter_type": "spell"})
        self.assertEqual(len(env.hands[0]), 2)


class TestSetCostSelf(unittest.TestCase):
    def _card4(self):
        return {"name": "工兵", "type": "follower", "cost": 4,
                "atk": 3, "hp": 3, "keywords": [],
                "effects_v2": {"branches": [{
                    "trigger": "hand_ally_super_evolved",
                    "actions": [{"action_type": "set_cost_self",
                                 "value": 1}]}],
                    "keywords": [], "target_mode": "none"}}

    def test_printed_cost_kept_effective_set(self):
        env = _env()
        card = self._card4()
        env.hands[0] = [card]
        env.execute_compiled_branches(
            card, trigger="hand_ally_super_evolved", owner=0)
        self.assertEqual(card["cost"], 4)
        self.assertEqual(env._effective_cost(card), 1)

    def test_used_costs_records_printed_and_bounce_restores(self):
        env = _env()
        card = self._card4()
        env.hands[0] = [card]
        env.execute_compiled_branches(
            card, trigger="hand_ally_super_evolved", owner=0)
        env.step(0)  # 打出（付 1）
        self.assertEqual(env.cur_pp[0], 9)
        self.assertIn(4, env.used_costs[0])
        _act(env, {"action_type": "bounce_follower",
                   "target": "chosen_my_follower"})
        self.assertEqual(len(env.hands[0]), 1)
        self.assertEqual(env._effective_cost(env.hands[0][0]), 4)



class TestEngageActedSlots(unittest.TestCase):
    def test_turn_switch_with_follower_no_crash(self):
        # Step202 策動 acted_this_turn 漏 __slots__，
        # 回合切換重置時 AttributeError。
        env = _env()
        f = _f(_card("策動者", 2, 5))
        f.acted_this_turn = True
        env.boards[0] = [f]
        env.decks = [[_card("牌", 1, 1)] * 5,
                     [_card("牌", 1, 1)] * 5]
        env.step(158)  # 結束回合 -> 對方
        env.step(158)  # -> 回到自己，重置 acted
        self.assertFalse(f.acted_this_turn)
        self.assertTrue(f.clone().acted_this_turn is False)


if __name__ == "__main__":
    unittest.main()
