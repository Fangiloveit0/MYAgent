# -*- coding: utf-8 -*-
"""線G26 compile召喚三輪：雙方/拉怪後置數量與關鍵字/並召喚/將與/敵方前綴繼承。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from compile_effects_llm import compile_with_local_heuristic as C  # noqa


def acts(t, kind="summon_follower"):
    return [a for b in C(t)["branches"] for a in b["actions"]
            if a["action_type"] == kind]


class TestG26(unittest.TestCase):
    def test_both_sides_summon(self):
        for t in ("入場曲 雙方各召喚1個1/1的妖精。",
                  "入場曲 在雙方戰場上各召喚1個1/1的妖精。",
                  "入場曲 使雙方召喚1個「妖精」。"):
            a = acts(t)
            self.assertEqual([x.get("side") for x in a], [None, "opp"], t)
        a = acts("入場曲 雙方各召喚1個1/1的妖精與1個2/2的巨像。")
        self.assertEqual(len(a), 4)

    def test_deck_pull_count_after_and_keyword(self):
        a = acts("入場曲 從牌組中隨機召喚費用2以下的從者1個。",
                 "summon_from_deck")
        self.assertEqual(len(a), 1)
        self.assertEqual(a[0]["value"], 1)
        self.assertEqual(a[0].get("filter_cost_max"), 2)
        a = acts("入場曲 從牌組中召喚1個具有【守護】的從者。",
                 "summon_from_deck")
        self.assertEqual(a[0].get("filter_keyword"), "ward")

    def test_parallel_summon_not_merged(self):
        a = acts("入場曲 召喚1個2/2的妖精並召喚1個3/3的巨像。")
        self.assertEqual([x["token_name"] for x in a], ["妖精", "巨像"])

    def test_jiang_with_second_clean(self):
        a = acts("入場曲 將2個1/1的妖精與1個2/2的巨像召喚到敵方戰場上。")
        self.assertEqual([(x["token_name"], x.get("side")) for x in a],
                         [("妖精", "opp"), ("巨像", "opp")])

    def test_enemy_prefix_second_inherits(self):
        a = acts("入場曲 在敵方戰場上召喚1個1/1的妖精與1個2/2的巨像。")
        self.assertEqual([x.get("side") for x in a], ["opp", "opp"])
        a = acts("入場曲 在敵方戰場上召喚1個1/1的妖精"
                 "與1個2/2的巨像到自己的戰場上。")
        self.assertEqual([x.get("side") for x in a], ["opp", None])


if __name__ == "__main__":
    unittest.main()
