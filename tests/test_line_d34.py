# -*- coding: utf-8 -*-
"""線D34 compile召喚七輪：至目的地/和及並列/量詞/關鍵字前置/剛召喚增益進化。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import SVHeadlessEnv  # noqa


def acts(t, kind=None):
    return [a for b in C(t)["branches"] for a in b["actions"]
            if kind is None or a["action_type"] == kind]


class TestD34(unittest.TestCase):
    def test_zhi_destination_and_subject(self):
        for t in ("入場曲 召喚1個1/1的妖精至敵方場上。",
                  "入場曲 將1個1/1的妖精召喚至敵方戰場上。",
                  "入場曲 召喚1個「妖精」至敵方戰場上。",
                  "入場曲 敵方在自己的戰場上召喚1個1/1的妖精。"):
            a = acts(t, "summon_follower")
            self.assertEqual([(x["token_name"], x.get("side")) for x in a],
                             [("妖精", "opp")], t)
            self.assertFalse(C(t)["needs_llm"], t)

    def test_he_ji_parallel(self):
        a = acts("入場曲 召喚1個1/1的妖精和1個2/2的騎士。",
                 "summon_follower")
        self.assertEqual([(x["token_name"], x["value"]) for x in a],
                         [("妖精", 1), ("騎士", 2)])
        a = acts("入場曲 召喚1個1/1的妖精及1個2/2的騎士到敵方戰場上。",
                 "summon_follower")
        self.assertEqual([x.get("side") for x in a], [None, "opp"])
        for t in ("入場曲 召喚「妖精」和「騎士」各1個。",
                  "入場曲 召喚「妖精」、「騎士」各1個。",
                  "入場曲 召喚1個「妖精」和1個「騎士」。"):
            a = acts(t, "summon_follower")
            self.assertEqual([x["token_name"] for x in a],
                             ["妖精", "騎士"], t)

    def test_quantifier_and_keyword_position(self):
        a = acts("入場曲 召喚兩隻1/1的妖精。", "summon_follower")
        self.assertEqual(a[0]["secondary_value"], 2)
        for t in ("入場曲 召喚1名1/1的妖精。",
                  "入場曲 召喚出1個1/1的妖精。"):
            self.assertEqual(acts(t, "summon_follower")[0]["token_name"],
                             "妖精", t)
        for t in ("入場曲 召喚1個【守護】1/1的妖精。",
                  "入場曲 召喚1個1/1守護妖精。"):
            r = C(t)
            a = acts(t, "summon_follower")
            self.assertEqual((a[0]["token_name"], a[0].get("keyword")),
                             ("妖精", "ward"), t)
            self.assertNotIn("ward", r["keywords"], t)
        a = acts("入場曲 召喚1個1/1的守護騎士。", "summon_follower")
        self.assertEqual(a[0]["token_name"], "守護騎士")

    def test_just_summoned_buff_evolve(self):
        for t in ("入場曲 召喚1個1/1的妖精，並使其獲得+1/+1。",
                  "入場曲 召喚1個1/1的妖精並給予其+1/+1。"):
            a = acts(t, "buff_ally")
            self.assertEqual([(x["value"], x["secondary_value"],
                               x.get("target")) for x in a],
                             [(1, 1, "just_summoned")], t)
        a = acts("入場曲 召喚1個1/1的妖精並使其攻擊力+1。", "buff_ally")
        self.assertEqual([(x["value"], x["secondary_value"],
                           x.get("target")) for x in a],
                         [(1, 0, "just_summoned")])
        a = acts("入場曲 召喚1個1/1的妖精，使其攻擊力與生命值+1。",
                 "buff_ally")
        self.assertEqual([(x["value"], x["secondary_value"]) for x in a],
                         [(1, 1)])
        for t, kind in (("入場曲 召喚1個1/1的妖精並進化。",
                         "evolve_follower"),
                        ("入場曲 召喚1個1/1的妖精並超進化。",
                         "super_evolve_follower"),
                        ("入場曲 召喚1個1/1的妖精並進化它。",
                         "evolve_follower")):
            a = acts(t)
            self.assertEqual(a[0]["token_name"], "妖精", t)
            self.assertEqual(acts(t, kind)[0].get("target"),
                             "just_summoned", t)
        a = acts("入場曲 使1個自己的從者獲得+1/+1。", "buff_ally")
        self.assertEqual(a[0].get("target"), "chosen_my_follower")

    def test_fill_board_marked_and_sim_buff(self):
        r = C("入場曲 召喚1個1/1的妖精到滿場為止。")
        self.assertTrue(r["needs_llm"])
        self.assertEqual(acts("入場曲 召喚1個1/1的妖精到滿場為止。",
                              "summon_follower")[0]["token_name"], "妖精")
        env = SVHeadlessEnv([], [], seed=34)
        env.hands = [[], []]; env.boards = [[], []]; env.decks = [[], []]
        env.active = 0; env.cur_pp = [10, 10]
        env.max_pp = [10, 10]; env.turn = 5
        r = C("入場曲 召喚1個1/1的妖精並使其攻擊力+2。")
        src = {"name": "法術", "type": "spell", "cost": 3,
               "effects_v2": {"branches": r["branches"],
                              "keywords": [], "target_mode": "none"}}
        env.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual(len(env.boards[0]), 1)
        self.assertEqual(env.boards[0][0].atk, 3)


if __name__ == "__main__":
    unittest.main()
