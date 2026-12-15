# -*- coding: utf-8 -*-
"""線T254 必殺/吸血/疾馳/突進/守護授予與交戰、超進化保護。

官方規則（Cygames 官網 Battles）：超進化者於控制者回合
傷害歸零且不被能力破壞，不限超進化當回合。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import Follower, SVHeadlessEnv  # noqa


def _env():
    env = SVHeadlessEnv([], [], seed=254)
    env.hands = [[], []]; env.decks = [[], []]
    env.boards = [[], []]; env.active = 0; env.turn = 7
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [10, 20]
    return env


def _f(name, atk=2, hp=5, kw=()):
    return Follower({"name": name, "type": "follower", "cost": 2,
                     "atk": atk, "hp": hp, "keywords": list(kw),
                     "effects_v2": {"branches": [],
                                    "keywords": list(kw)}},
                    summon_sick=False)


def _super(f):
    f.super_evolved = True; f.super_traits_active = True
    f.evolved = True
    return f


class TestT254CompileGrant(unittest.TestCase):
    def test_side_before_count_chosen_not_self(self):
        for text, tgt, kw in (
                ("入場曲 給予自己的1個從者【疾馳】。",
                 "chosen_my_follower", "storm"),
                ("入場曲 使自己的1個從者獲得【必殺】。",
                 "chosen_my_follower", "bane"),
                ("入場曲 選擇自己的1個從者，給予其【吸血】。",
                 "chosen_my_follower", "drain"),
                ("入場曲 給予敵方的1個從者【守護】。",
                 "chosen_opp_follower", "ward"),
                ("入場曲 使敵方的1個從者獲得【守護】。",
                 "chosen_opp_follower", "ward"),
                ("入場曲 給予自己的其他1個從者【突進】。",
                 "chosen_other_my_follower", "rush")):
            r = C(text, "x", "follower")
            acts = [(a["action_type"], a["target"], a["keyword"])
                    for b in r["branches"] for a in b["actions"]]
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual(acts, [("gain_keyword", tgt, kw)], text)

    def test_buff_plus_keyword_kept(self):
        r = C("入場曲 給予自己的1個從者+2/+2與【疾馳】。",
              "x", "follower")
        acts = [(a["action_type"], a["target"], a.get("keyword"))
                for b in r["branches"] for a in b["actions"]]
        self.assertIn(("gain_keyword", "chosen_my_follower",
                       "storm"), acts)


class TestT254Combat(unittest.TestCase):
    def test_super_attacker_vs_bane_ward(self):
        env = _env()
        a = _super(_f("超", 5, 5))
        env.boards = [[a], [_f("必殺守護", 9, 3,
                               ["bane", "ward"])]]
        env.step(128)
        self.assertEqual(a.hp, 5)
        self.assertEqual(env.boards[1], [])
        self.assertEqual(env.hp[1], 19)

    def test_bane_vs_super_defender_opp_turn(self):
        env = _env()
        env.boards = [[_f("必", 1, 5, ["bane"])],
                      [_super(_f("超防", 3, 9))]]
        env.step(128)
        self.assertEqual(env.boards[1], [])

    def test_defender_drain_no_heal_vs_super(self):
        env = _env(); env.hp = [10, 10]
        a = _super(_f("超", 2, 9))
        env.boards = [[a], [_f("吸防", 5, 9, ["drain"])]]
        env.step(128)
        self.assertEqual(env.hp, [10, 10])
        self.assertEqual(a.hp, 9)

    def test_drain_vs_barrier_no_heal_bane_still_kills(self):
        env = _env()
        env.boards = [[_f("吸", 4, 5, ["drain"])],
                      [_f("障", 1, 9, ["barrier"])]]
        env.step(128)
        self.assertEqual(env.hp[0], 10)
        env = _env()
        env.boards = [[_f("必0", 0, 5, ["bane"])],
                      [_f("障", 1, 9, ["barrier"])]]
        env.step(128)
        self.assertEqual(env.boards[1], [])


if __name__ == "__main__":
    unittest.main()
