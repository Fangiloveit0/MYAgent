# -*- coding: utf-8 -*-
"""線H22：進化二輪（compile 句式/觸發標記/不能超進化）。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")


class _BM:
    def __init__(self, **k):
        for kk, v in k.items():
            setattr(self, kk, v)


_p.BaseModel = _BM
_p.Field = lambda default=None, **k: default
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import SVHeadlessEnv, Follower  # noqa


def acts(t):
    r = C(t)
    return r, [(b.get("trigger"), a["action_type"], a.get("target"),
                a.get("target_count"))
               for b in r["branches"] for a in b["actions"]]


class TestH22(unittest.TestCase):
    def test_multi_and_random_count(self):
        # 原 N>=2 未解析，同段有抽牌時進化靜默遺失不標 needs_llm
        r, a = acts("入場曲 使2個自己的從者進化，抽1張牌。")
        self.assertFalse(r["needs_llm"])
        self.assertIn(("fanfare", "evolve_follower",
                       "chosen_my_follower", 2), a)
        _, a = acts("入場曲 使隨機2個敵方從者超進化。")
        self.assertIn(("fanfare", "super_evolve_follower",
                       "random_opp_follower", 2), a)

    def test_all_word_orders(self):
        for t, tgt in (
                ("入場曲 使自己的從者全體超進化。", "all_my_followers"),
                ("入場曲 使全部自己的從者進化。", "all_my_followers"),
                ("入場曲 使自己的從者全部進化。", "all_my_followers"),
                ("入場曲 使全部從者進化。", "all_followers")):
            r, a = acts(t)
            self.assertFalse(r["needs_llm"], t)
            self.assertTrue(any(x[2] == tgt for x in a), t)

    def test_chosen_variants(self):
        _, a = acts("入場曲 使敵方1個從者進化。")
        self.assertIn(("fanfare", "evolve_follower",
                       "chosen_opp_follower", None), a)
        _, a = acts("入場曲 將1個自己的從者進化。")
        self.assertIn(("fanfare", "evolve_follower",
                       "chosen_my_follower", None), a)
        r = C("入場曲 使1個其他自己的從者進化。")
        act = r["branches"][0]["actions"][0]
        self.assertTrue(act.get("filter_other"))
        r = C("入場曲 使1個費用3以下的自己的從者進化。")
        act = r["branches"][0]["actions"][0]
        self.assertEqual(act.get("filter_cost_max"), 3)
        _, a = acts("入場曲 使1個未進化的敵方從者進化。")
        self.assertIn(("fanfare", "evolve_follower",
                       "chosen_opp_follower", None), a)

    def test_opp_evolved_trigger_marker(self):
        # 原「敵方的從者進化時」缺標記誤歸 unsupported
        r, a = acts("敵方的從者進化時，抽1張牌。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(a[0][0], "opp_evolved")
        _, a = acts("敵方的從者超進化時，抽1張牌。")
        self.assertEqual(a[0][0], "opp_super_evolved")

    def test_cannot_super_evolve_not_cannot_evolve(self):
        # 原「不能超進化」誤作不能進化，普通進化一併被擋
        r = C("不能超進化。")
        self.assertFalse(r["cannot_evolve"])
        self.assertTrue(r["needs_llm"])
        r = C("不能進化。")
        self.assertTrue(r["cannot_evolve"])
        self.assertFalse(r["needs_llm"])

    def test_sim_multi_evolve_and_opp_watcher(self):
        env = SVHeadlessEnv([], [], seed=22)
        env.boards = [[], []]
        env.hands = [[], []]
        env.decks = [[], [{"name": "d", "type": "spell", "cost": 1},
                           {"name": "d2", "type": "spell", "cost": 1}]]
        env.hp = [20, 20]
        mine = [Follower({"name": f"m{i}", "type": "follower",
                          "cost": 2, "atk": 2, "hp": 2,
                          "keywords": []}) for i in range(3)]
        env.boards[0] = mine
        # 敵方進化監視者（opp_evolved 分支抽牌）
        watcher = Follower({"name": "w", "type": "follower",
                            "cost": 2, "atk": 1, "hp": 1,
                            "keywords": [], "effects_v2": {
                                "branches": [{
                                    "trigger": "opp_evolved",
                                    "actions": [{
                                        "action_type": "draw",
                                        "value": 1}]}]}})
        env.boards[1] = [watcher]
        card = {"name": "x", "type": "spell", "cost": 1,
                "effects_v2": {"branches": [{
                    "trigger": "fanfare", "actions": [{
                        "action_type": "evolve_follower",
                        "target": "chosen_my_follower",
                        "target_count": 2}]}]}}
        env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(sum(1 for f in mine if f.evolved), 2)
        self.assertEqual(env.evolve_count[0], 2)
        # 敵方監視者收到 opp_evolved 抽到牌
        self.assertEqual(len(env.hands[1]), 2)


if __name__ == "__main__":
    unittest.main()
