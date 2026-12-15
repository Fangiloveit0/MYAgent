# -*- coding: utf-8 -*-
"""線H29：進化六輪（隨機前置/敵方的其他/指定將其/過濾全體/進化後增益）。"""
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
    return r, [a for b in r["branches"] for a in b["actions"]]


class TestH29(unittest.TestCase):
    def test_random_prefix_evolve(self):
        # 隨機前置原隨機遺失誤作指定
        r, a = acts("入場曲 隨機使1個自己的從者進化。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(a[0]["target"], "random_my_follower")
        r, a = acts("入場曲 隨機讓2個敵方從者超進化。")
        self.assertEqual(a[0]["action_type"], "super_evolve_follower")
        self.assertEqual(a[0]["target"], "random_opp_follower")
        self.assertEqual(a[0]["target_count"], 2)
        r, a = acts("入場曲 隨機使1個其他自己的從者進化。")
        self.assertEqual(a[0]["target"], "random_my_follower")
        self.assertTrue(a[0].get("filter_other"))

    def test_opp_other_and_designate_variants(self):
        r, a = acts("入場曲 使1個敵方的其他從者進化。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(a[0]["target"], "chosen_opp_follower")
        self.assertTrue(a[0].get("filter_other"))
        for t, tgt in (("入場曲 指定1個敵方從者，將其進化。",
                        "chosen_opp_follower"),
                       ("入場曲 選擇1個敵方從者使其進化。",
                        "chosen_opp_follower"),
                       ("入場曲 指定1個自己的從者，將其超進化。",
                        "chosen_my_follower")):
            r, a = acts(t)
            self.assertFalse(r["needs_llm"], t)
            self.assertEqual(a[0]["target"], tgt, t)
        r, a = acts("入場曲 指定2個自己的從者，將其進化。")
        self.assertEqual(a[0]["target_count"], 2)

    def test_filter_all_evolve(self):
        # 費用/身材過濾全體原整段無解析
        r, a = acts("入場曲 使自己的費用3以下的從者全體進化。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(a[0]["target"], "all_my_followers")
        self.assertEqual(a[0].get("filter_cost_max"), 3)
        r, a = acts("入場曲 使費用3以下的敵方從者全體超進化。")
        self.assertEqual(a[0]["target"], "all_opp_followers")
        self.assertEqual(a[0].get("filter_cost_max"), 3)
        r, a = acts("入場曲 使自己的攻擊力3以下的從者全體進化。")
        self.assertEqual(a[0].get("filter_atk_max"), 3)
        # 無陣營全體過濾單複/陣營不明，維持 needs_llm 不臆測
        r, a = acts("入場曲 使費用3以下的從者全體進化。")
        self.assertTrue(r["needs_llm"])

    def test_evolve_then_buff_same_target(self):
        # 體力+N 原靜默遺失；+N/+N 原 buff 在進化前且無同目標
        r, a = acts("入場曲 使1個自己的從者進化並使其體力+2。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual([x["action_type"] for x in a],
                         ["evolve_follower", "buff_ally"])
        self.assertEqual((a[1]["value"], a[1]["secondary_value"]), (0, 2))
        self.assertTrue(a[1].get("same_target_as_previous"))
        r, a = acts("入場曲 使1個自己的從者進化並給予其+2/+2。")
        self.assertEqual([x["action_type"] for x in a],
                         ["evolve_follower", "buff_ally"])
        self.assertTrue(a[1].get("same_target_as_previous"))
        r, a = acts("入場曲 使1個敵方從者進化並使其攻擊力-2。")
        self.assertEqual(a[1]["target"], "chosen_opp_follower")
        self.assertTrue(a[1].get("same_target_as_previous"))

    def test_sim_evolve_buff_same_follower(self):
        env = SVHeadlessEnv([], [], seed=29)
        env.hp = [20, 20]
        small = Follower({"name": "s", "type": "follower", "cost": 2,
                          "atk": 1, "hp": 1, "keywords": []})
        big = Follower({"name": "b", "type": "follower", "cost": 5,
                        "atk": 5, "hp": 5, "keywords": []})
        env.boards = [[small, big], []]
        env.hands, env.decks = [[], []], [[], []]
        card = {"name": "x", "type": "spell", "cost": 1,
                "effects_v2": C(
                    "入場曲 使1個自己的從者進化並使其體力+2。")}
        self.assertFalse(card["effects_v2"]["needs_llm"])
        env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        evolved = [f for f in (small, big) if f.evolved]
        self.assertEqual(len(evolved), 1)
        # 進化+2/+2 再體力+2：同一隻 max_hp 共 +4，另一隻不變
        self.assertEqual(evolved[0].max_hp,
                         (1 if evolved[0] is small else 5) + 4)
        other = big if evolved[0] is small else small
        self.assertEqual(other.max_hp, 5 if other is big else 1)


if __name__ == "__main__":
    unittest.main()
