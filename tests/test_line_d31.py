# -*- coding: utf-8 -*-
"""線D31 compile召喚五輪：敵方主語/頓號並列/護符拉怪/剛召喚授予/名稱污染。"""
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


class TestD31(unittest.TestCase):
    def test_enemy_subject_and_destination(self):
        for t in ("入場曲 敵方召喚1個1/1的妖精。",
                  "入場曲 對手召喚1個「妖精」。"):
            a = acts(t, "summon_follower")
            self.assertEqual([x.get("side") for x in a], ["opp"], t)
        a = acts("入場曲 召喚1個1/1的妖精到我方戰場上。", "summon_follower")
        self.assertEqual(a[0]["token_name"], "妖精")
        a = acts("入場曲 召喚2個1/1的妖精與1個2/2的騎士到敵方戰場上。",
                 "summon_follower")
        # 身材並列目的地只套第二隻（g22 既定，勿改）
        self.assertEqual([x.get("side") for x in a], [None, "opp"])
        a = acts("入場曲 將1個1/1的妖精特殊召喚到戰場上。", "summon_follower")
        self.assertEqual(a[0]["token_name"], "妖精")
        a = acts("入場曲 召喚1個1/1的具有【守護】的妖精。", "summon_follower")
        self.assertEqual((a[0]["token_name"], a[0].get("keyword")),
                         ("妖精", "ward"))

    def test_dunhao_parallel(self):
        a = acts("入場曲 將1個「妖精」、1個「妖精」召喚到戰場上。",
                 "summon_follower")
        self.assertEqual(len(a), 2)
        a = acts("入場曲 召喚1個「妖精」、1個「妖精」。", "summon_follower")
        self.assertEqual(len(a), 2)
        a = acts("入場曲 召喚1個1/1的妖精、1個2/2的騎士。", "summon_follower")
        self.assertEqual([(x["token_name"], x["value"]) for x in a],
                         [("妖精", 1), ("騎士", 2)])

    def test_deck_amulet_pull(self):
        a = acts("入場曲 從牌組中召喚1個護符。", "summon_from_deck")
        self.assertEqual(a[0].get("filter_type"), "amulet")
        self.assertFalse(C("入場曲 從牌組中召喚1個倒數護符。")["needs_llm"])
        a = acts("入場曲 從牌組中召喚1個倒數護符。", "summon_from_deck")
        self.assertEqual(a[0].get("filter_type"), "countdown_amulet")
        a = acts("入場曲 將敵方牌組中的1個從者召喚到自己的戰場上。",
                 "summon_from_deck")
        self.assertEqual(a[0].get("side"), "opp")
        env = SVHeadlessEnv([], [], seed=31)
        env.hands = [[], []]; env.boards = [[], []]
        env.decks = [[{"name": "妖精", "type": "follower", "cost": 1,
                       "atk": 1, "hp": 1, "keywords": []},
                      {"name": "時計", "type": "amulet", "cost": 2,
                       "countdown": 3, "keywords": []},
                      {"name": "祭壇", "type": "amulet", "cost": 2,
                       "keywords": []}], []]
        env.active = 0; env.cur_pp = [10, 10]
        env.max_pp = [10, 10]; env.turn = 5
        src = {"name": "法術", "type": "spell", "cost": 3,
               "effects_v2": {"branches": [{
                   "trigger": "fanfare", "actions": [{
                       "action_type": "summon_from_deck", "value": 1,
                       "source": "deck",
                       "filter_type": "countdown_amulet"}]}],
                   "keywords": [], "target_mode": "none"}}
        env.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual(env.boards[0], [])
        self.assertEqual([(e["card"]["name"], e["countdown"])
                          for e in env.amulet_entities[0]], [("時計", 3)])
        self.assertEqual([c["name"] for c in env.decks[0]], ["妖精", "祭壇"])

    def test_just_summoned_grants(self):
        a = acts("入場曲 從牌組中召喚1個從者並使其進化。")
        self.assertEqual([(x["action_type"], x.get("target")) for x in a],
                         [("summon_from_deck", None),
                          ("evolve_follower", "just_summoned")])
        for t in ("入場曲 召喚1個1/1的妖精並給予其【守護】。",
                  "入場曲 召喚1個1/1的妖精，使其獲得【守護】。"):
            a = acts(t)
            self.assertEqual(a[0]["token_name"], "妖精", t)
            self.assertIn(("gain_keyword", "just_summoned", "ward"),
                          [(x["action_type"], x.get("target"),
                            x.get("keyword")) for x in a], t)
        env = SVHeadlessEnv([], [], seed=31)
        env.hands = [[], []]; env.boards = [[], []]; env.decks = [[], []]
        env.active = 0; env.cur_pp = [10, 10]
        env.max_pp = [10, 10]; env.turn = 5
        r = C("入場曲 召喚1個1/1的妖精並給予其【守護】。")
        src = {"name": "法術", "type": "spell", "cost": 3,
               "effects_v2": {"branches": r["branches"],
                              "keywords": [], "target_mode": "none"}}
        env.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual(len(env.boards[0]), 1)
        self.assertTrue(env.boards[0][0].ward)

    def test_unmodeled_marked(self):
        for t in ("入場曲 重複召喚1個1/1的妖精2次。",
                  "入場曲 召喚1個1/1並具有【守護】與【疾馳】的妖精。",
                  "入場曲 召喚1個已進化的2/2騎士。"):
            self.assertTrue(C(t)["needs_llm"], t)
        a = acts("入場曲 重複召喚1個1/1的妖精2次。", "summon_follower")
        self.assertEqual(a[0]["token_name"], "妖精")


if __name__ == "__main__":
    unittest.main()
