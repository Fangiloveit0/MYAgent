# -*- coding: utf-8 -*-
"""線R254：守護/攻擊限制與超進化保護互動稽核。

官方（Cygames WB 官網 battle 頁）：超進化【無敵】僅控制者
回合中傷害歸零且不被能力破壞；守護強制攻擊、潛行/威壓
抵銷守護（GameWith 守護頁）、光紋僅擋能力指定不擋攻擊。
修：戰鬥 0 傷仍消耗屏障（GameWith 屏障頁：0 傷亦算受到
傷害）；能力 0 傷不消耗，超進化無敵攔截時屏障保留。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name, kw=None, atk=3, hp=3, branches=None):
    kw = kw or []
    return {"name": name, "type": "follower", "cost": 3,
            "atk": atk, "hp": hp, "keywords": kw,
            "effects_v2": {"branches": branches or [],
                           "keywords": kw, "target_mode": "none"}}


def _fol(name, kw=None, atk=3, hp=3, sick=False, super_=False,
         branches=None):
    f = Follower(_card(name, kw, atk, hp, branches),
                 summon_sick=sick)
    if super_:
        f.super_evolved = True
        f.evolved = True
    return f


def _env(boards, active=0):
    e = SVHeadlessEnv([], [], seed=1)
    e.hands = [[], []]; e.decks = [[], []]
    e.active = active; e.turn = 8
    e.cur_pp = [10, 10]; e.max_pp = [10, 10]
    e.hp = [20, 20]; e.boards = boards
    e.ep = [2, 2]; e.sep = [2, 2]
    return e


class TestSuperWardInteraction(unittest.TestCase):
    def test_super_forced_into_bane_ward_no_damage_knockback(self):
        a = _fol("超", atk=5, hp=5, super_=True)
        d = _fol("守必", kw=["ward", "bane"], atk=4, hp=4)
        e = _env([[a], [d, _fol("普")]])
        m = e.get_legal_mask()
        self.assertEqual([int(m[127 + j]) for j in range(3)],
                         [0, 1, 0])
        self.assertTrue(e.step(128))
        self.assertEqual(a.hp, 5)
        self.assertEqual([x.name for x in e.boards[1]], ["普"])
        self.assertEqual(e.hp[1], 19)

    def test_super_defender_vulnerable_on_opp_turn(self):
        a = _fol("攻", atk=3, hp=3)
        d = _fol("超防", atk=4, hp=4, super_=True)
        e = _env([[a], [d]])
        self.assertTrue(e.step(128))
        self.assertEqual(d.hp, 1)
        self.assertEqual(e.boards[0], [])

    def test_bane_attacker_kills_super_defender(self):
        a = _fol("必攻", kw=["bane"], atk=1, hp=5)
        d = _fol("超防", atk=4, hp=9, super_=True)
        e = _env([[a], [d]])
        e.step(128)
        self.assertEqual(e.boards[1], [])

    def test_destroy_blocked_banish_allowed_own_turn(self):
        for atype, remains in (("destroy_follower", True),
                               ("banish_follower", False)):
            s = _fol("超", atk=5, hp=5, super_=True)
            e = _env([[s], []])
            spell = _card("術", branches=[{
                "trigger": "fanfare", "condition_type": "none",
                "actions": [{"action_type": atype,
                             "target": "chosen_opp_follower",
                             "value": 1}]}])
            e.execute_compiled_branches(
                spell, trigger="fanfare", owner=1, chosen_opp=0)
            self.assertEqual(bool(e.boards[0]), remains, atype)

    def test_aura_ward_still_blocks_and_attackable(self):
        e = _env([[_fol("攻")],
                  [_fol("光守", kw=["ward", "light_rune"]),
                   _fol("普")]])
        m = e.get_legal_mask()
        self.assertEqual([int(m[127 + j]) for j in range(3)],
                         [0, 1, 0])

    def test_must_be_targeted_does_not_override_ward(self):
        e = _env([[_fol("攻")],
                  [_fol("必指", kw=["must_be_targeted"]),
                   _fol("守", kw=["ward"])]])
        m = e.get_legal_mask()
        self.assertEqual([int(m[127 + j]) for j in range(3)],
                         [0, 0, 1])


class TestBarrierZeroCombatDamage(unittest.TestCase):
    def test_zero_atk_attacker_consumes_defender_barrier(self):
        a = _fol("0攻", atk=0, hp=5)
        d = _fol("障", kw=["barrier"], atk=0, hp=5)
        e = _env([[a], [d]])
        e.step(128)
        self.assertFalse(d.barrier)
        self.assertEqual(d.hp, 5)

    def test_zero_atk_defender_consumes_attacker_barrier(self):
        a = _fol("障攻", kw=["barrier"], atk=3, hp=5)
        d = _fol("0防", atk=0, hp=9)
        e = _env([[a], [d]])
        e.step(128)
        self.assertFalse(a.barrier)
        self.assertEqual(a.hp, 5)

    def test_ability_zero_damage_keeps_barrier(self):
        d = _fol("障", kw=["barrier"], atk=1, hp=5)
        e = _env([[], [d]])
        self.assertEqual(e._damage_follower(1, d, 0), 0)
        self.assertTrue(d.barrier)

    def test_super_attacker_barrier_preserved(self):
        a = _fol("超障", kw=["barrier"], atk=3, hp=5, super_=True)
        d = _fol("敵", atk=9, hp=9)
        e = _env([[a], [d]])
        e.step(128)
        self.assertEqual(a.hp, 5)
        self.assertTrue(a.barrier)


class TestAttackRights(unittest.TestCase):
    def test_sevo_summon_sick_rush_not_face(self):
        a = _fol("新", atk=3, hp=3, sick=True)
        e = _env([[a], [_fol("敵", atk=1, hp=9)]])
        self.assertTrue(e.step(122))
        self.assertEqual((a.atk, a.hp), (6, 6))
        m = e.get_legal_mask()
        self.assertEqual((int(m[127]), int(m[128])), (0, 1))

    def test_attacked_then_sevo_no_refresh(self):
        a = _fol("攻", atk=3, hp=3)
        e = _env([[a], [_fol("敵", atk=1, hp=9)]])
        e.step(127)
        self.assertEqual(e.hp[1], 17)
        self.assertTrue(e.step(122))
        m = e.get_legal_mask()
        self.assertEqual((int(m[127]), int(m[128])), (0, 0))


if __name__ == "__main__":
    unittest.main()
