# -*- coding: utf-8 -*-
"""線CP255：骷髏/殭屍 token cht 名與官方 card_id 對應。

查證（2026-12-15）：官方 CardList API 全量掃描 1233 張，
90051110 スケルトン 0費1/1 tribes[6] is_token 無技能、
90051140 腐臭のゾンビ 3費2/2 tribes[6] 謝幕曲召喚複本；
WBArts 英文卡頁 Skeleton/Rotting Zombie 同值。cht 名
「骷髏士兵」「腐臭的殭屍」依 repo 覆寫 Step101
official_cht 筆記與召喚者卡文。官方無裸名骷髏/殭屍
獨立卡，裸名為語料簡稱。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa: E402
from token_stats import build_token_stat_map, lookup_token  # noqa: E402


def _env():
    env = SVHeadlessEnv([], [], seed=255)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]
    return env


def _summon(env, name, value, hp_value):
    src = {"name": "源", "type": "follower", "cost": 2,
           "atk": 2, "hp": 2, "keywords": [],
           "effects_v2": {"keywords": [], "branches": [{
               "trigger": "fanfare", "condition_type": "none",
               "actions": [{"action_type": "summon_follower",
                            "value": value, "hp_value": hp_value,
                            "secondary_value": 1, "side": "my",
                            "token_name": name}]}]}}
    env.execute_compiled_branches(src, trigger="fanfare", owner=0)
    return env.boards[0][-1]


class SkeletonZombieIdentityTest(unittest.TestCase):
    def test_lookup_official_entries(self):
        sk = lookup_token("骷髏士兵")
        self.assertEqual((sk["atk"], sk["hp"], sk["cost"],
                          sk["tribes"]), (1, 1, 0, [6]))
        zo = lookup_token("腐臭的殭屍")
        self.assertEqual((zo["atk"], zo["hp"], zo["cost"],
                          zo["tribes"]), (2, 2, 3, [6]))
        # 裸名簡稱費用/特徵對齊官方本體，不再 cost=None
        self.assertEqual(lookup_token("骷髏")["cost"], 0)
        self.assertEqual(lookup_token("殭屍")["cost"], 3)
        self.assertEqual(lookup_token("殭屍")["tribes"], [6])

    def test_summoned_skeleton_cost_and_traits(self):
        env = _env()
        f = _summon(env, "骷髏士兵", 1, 1)
        self.assertEqual(f.card_data.get("cost"), 0)
        self.assertEqual(f.card_data.get("tribes"), [6])
        self.assertTrue(env._trait_ok(f.card_data, "死者"))
        # 名稱含「士兵」子字串不得誤判士兵特徵（tribes 僅[6]）
        self.assertFalse(env._trait_ok(f.card_data, "士兵"))
        self.assertFalse(env._trait_ok(
            {"name": "骷髏士兵"}, "士兵"))
        # 真士兵（tribes[2]）不受影響
        self.assertTrue(env._trait_ok(
            {"name": "勇烈的士兵", "tribes": [2]}, "士兵"))

    def test_summoned_zombie_last_words_no_recursion(self):
        env = _env()
        f = _summon(env, "腐臭的殭屍", 2, 2)
        self.assertTrue(env._trait_ok(f.card_data, "死者"))
        f.hp = 0
        env._cleanup_dead_followers(0)
        # 謝幕曲召喚複本 1 張（此前被召喚複本無謝幕曲）
        self.assertEqual([x.name for x in env.boards[0]],
                         ["腐臭的殭屍"])
        env.boards[0][-1].hp = 0
        env._cleanup_dead_followers(0)
        # 複本已失去謝幕曲，不遞迴
        self.assertEqual(env.boards[0], [])

    def test_generated_cost_and_tribes(self):
        env = _env()
        g = env._generated_card({"token_name": "骷髏士兵"})
        self.assertEqual((g["cost"], g["atk"], g["hp"],
                          g["tribes"]), (0, 1, 1, [6]))
        g = env._generated_card({"token_name": "殭屍"})
        self.assertEqual((g["cost"], g["atk"], g["hp"],
                          g["tribes"]), (3, 2, 2, [6]))

    def test_pool_map_keeps_tribes(self):
        stat_map, ambiguous = build_token_stat_map([
            {"name": "骷髏士兵", "type": "follower", "atk": 1,
             "hp": 1, "cost": 0, "tribes": [6]}])
        self.assertEqual(ambiguous, [])
        self.assertEqual(stat_map["骷髏士兵"]["tribes"], [6])


if __name__ == "__main__":
    unittest.main()
