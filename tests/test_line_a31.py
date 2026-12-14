# -*- coding: utf-8 -*-
"""線A31 compile召喚四輪：多具名/雙方變體/牌組具名雙計/拉怪落敵方場/召喚後進化。"""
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


class TestA31(unittest.TestCase):
    def test_multi_named(self):
        # 同名第二隻原以名稱去重靜默遺失
        a = acts("入場曲 召喚1個「妖精」與1個「妖精」。", "summon_follower")
        self.assertEqual([x["token_name"] for x in a], ["妖精", "妖精"])
        # 將X與Y召喚到／召喚X與Y各N個原全無解析
        a = acts("入場曲 將「妖精」與「妖精」召喚到敵方戰場上。",
                 "summon_follower")
        self.assertEqual([(x["token_name"], x.get("side")) for x in a],
                         [("妖精", "opp"), ("妖精", "opp")])
        a = acts("入場曲 召喚「妖精」與「妖精」各2個。", "summon_follower")
        self.assertEqual([x["secondary_value"] for x in a], [2, 2])
        a = acts("入場曲 將2個「妖精」與1個「妖精」召喚到戰場上。",
                 "summon_follower")
        self.assertEqual([x["secondary_value"] for x in a], [2, 1])
        # X與Y到敵方場上：第一隻原落自己場
        a = acts("入場曲 召喚1個「妖精」與1個「妖精」到敵方戰場上。",
                 "summon_follower")
        self.assertEqual([x.get("side") for x in a], ["opp", "opp"])

    def test_both_players_variants(self):
        for t in ("入場曲 每位玩家召喚1個1/1的妖精。",
                  "入場曲 每名玩家各召喚1個1/1的妖精。",
                  "入場曲 所有玩家各召喚1個1/1的妖精。",
                  "入場曲 雙方玩家召喚1個1/1的妖精。"):
            a = acts(t, "summon_follower")
            self.assertEqual([x.get("side") for x in a], [None, "opp"], t)
        # 雙方各從牌組召喚：敵方從自己牌組拉到自己場
        a = acts("入場曲 雙方各從牌組中召喚1個從者。", "summon_from_deck")
        self.assertEqual([(x.get("side"), x.get("target")) for x in a],
                         [(None, None), ("opp", "opp")])

    def test_deck_named_no_double(self):
        # 原 filter_name 遺失拉任意從者 + token 雙召喚
        for t, src in (("入場曲 從牌組中召喚1個「妖精」。", "deck"),
                       ("入場曲 從手牌中召喚1個「妖精」。", "hand")):
            a = acts(t)
            self.assertEqual(len(a), 1, t)
            self.assertEqual(a[0]["action_type"], "summon_from_deck")
            self.assertEqual(a[0].get("filter_name"), "妖精")
            self.assertEqual(a[0].get("source"), src)
        # 極值拉怪原過濾遺失靜默隨機，改明示 needs_llm
        self.assertTrue(C("入場曲 從牌組中召喚1個費用最高的從者。")
                        ["needs_llm"])

    def test_pull_to_enemy_board(self):
        a = acts("入場曲 從牌組中召喚1個從者到敵方戰場上。")
        self.assertEqual(len(a), 1)  # 原另生佔位 token 雙召喚
        self.assertEqual(a[0].get("target"), "opp")
        a = acts("入場曲 將手牌中的1個從者召喚到敵方戰場上。",
                 "summon_from_deck")
        self.assertEqual(a[0].get("target"), "opp")
        # sim：落敵方場、進場登記歸敵方
        env = SVHeadlessEnv([], [], seed=31)
        env.hands = [[], []]; env.boards = [[], []]
        env.decks = [[{"name": "妖精", "type": "follower", "cost": 1,
                       "atk": 1, "hp": 1, "keywords": []},
                      {"name": "巨像", "type": "follower", "cost": 2,
                       "atk": 2, "hp": 2, "keywords": []}], []]
        env.active = 0; env.cur_pp = [10, 10]
        env.max_pp = [10, 10]; env.turn = 5
        src = {"name": "法術", "type": "spell", "cost": 3,
               "effects_v2": {"branches": [{
                   "trigger": "fanfare", "actions": [{
                       "action_type": "summon_from_deck", "value": 1,
                       "source": "deck", "target": "opp",
                       "filter_type": "follower",
                       "filter_name": "妖精"}]}],
                   "keywords": [], "target_mode": "none"}}
        env.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual([f.name for f in env.boards[1]], ["妖精"])
        self.assertEqual(env.boards[0], [])
        self.assertEqual([c["name"] for c in env.decks[0]], ["巨像"])

    def test_summon_then_evolve(self):
        # 原進化靜默遺失且名稱污染「騎士並使其進化」
        for t, atype in (
                ("入場曲 召喚1個2/2的騎士並使其進化。", "evolve_follower"),
                ("入場曲 召喚1個2/2的騎士，使其進化。", "evolve_follower"),
                ("入場曲 召喚1個2/2的騎士並使其超進化。",
                 "super_evolve_follower")):
            a = acts(t)
            self.assertEqual(a[0]["token_name"], "騎士", t)
            self.assertIn((atype, "just_summoned"),
                          [(x["action_type"], x.get("target")) for x in a], t)
        # sim：剛召喚者進化 +2/+2
        env = SVHeadlessEnv([], [], seed=31)
        env.hands = [[], []]; env.boards = [[], []]; env.decks = [[], []]
        env.active = 0; env.cur_pp = [10, 10]
        env.max_pp = [10, 10]; env.turn = 5
        r = C("入場曲 召喚1個2/2的騎士並使其進化。")
        src = {"name": "法術", "type": "spell", "cost": 3,
               "effects_v2": {"branches": r["branches"],
                              "keywords": [], "target_mode": "none"}}
        env.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual(len(env.boards[0]), 1)
        self.assertEqual((env.boards[0][0].atk, env.boards[0][0].hp),
                         (4, 4))


if __name__ == "__main__":
    unittest.main()
