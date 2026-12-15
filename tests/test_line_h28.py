# -*- coding: utf-8 -*-
"""線H28：進化五輪（指定變體/過濾進化/給予其/回復其/手牌空格觸發）。"""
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


class TestH28(unittest.TestCase):
    def test_chosen_word_order_variants(self):
        for t in ("入場曲 使自己的從者1個進化。",
                  "入場曲 讓1個自己的從者進化。",
                  "入場曲 讓自己的從者全體進化。"):
            r, a = acts(t)
            self.assertFalse(r["needs_llm"], t)
            self.assertEqual(a[0]["action_type"], "evolve_follower", t)
        for t in ("入場曲 使1個其他的自己的從者進化。",
                  "入場曲 使1個自己的其他從者進化。",
                  "入場曲 使其他1個自己的從者進化。"):
            r, a = acts(t)
            self.assertFalse(r["needs_llm"], t)
            self.assertTrue(a[0].get("filter_other"), t)
            self.assertEqual(a[0]["target"], "chosen_my_follower", t)

    def test_filter_evolve(self):
        r, a = acts("入場曲 使1個自己的精靈從者進化。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(a[0].get("filter_class_id"), 1)
        r, a = acts("入場曲 使自己的精靈從者全體進化。")
        self.assertEqual(a[0]["target"], "all_my_followers")
        self.assertEqual(a[0].get("filter_class_id"), 1)
        r, a = acts("入場曲 使1個具有「機械」特徵的自己的從者進化。")
        self.assertEqual(a[0].get("filter_trait"), "機械")
        r, a = acts("入場曲 使1個攻擊力2以下的自己的從者進化。")
        self.assertEqual(a[0].get("filter_atk_max"), 2)
        r, a = acts("入場曲 使1個體力3以下的敵方從者超進化。")
        self.assertEqual(a[0]["action_type"], "super_evolve_follower")
        self.assertEqual(a[0].get("filter_hp_max"), 3)
        self.assertEqual(a[0]["target"], "chosen_opp_follower")

    def test_evolve_then_grant_and_heal_same_target(self):
        r, a = acts("入場曲 使1個自己的從者進化並給予其【疾馳】。")
        self.assertFalse(r["needs_llm"])
        gain = [x for x in a if x["action_type"] == "gain_keyword"][0]
        self.assertEqual(gain["target"], "chosen_my_follower")
        self.assertTrue(gain.get("same_target_as_previous"))
        r, a = acts("入場曲 使1個自己的從者進化並回復其體力2點。")
        heal = [x for x in a if x["action_type"] == "heal"][0]
        self.assertEqual((heal["target"], heal["value"]),
                         ("chosen_my_follower", 2))
        self.assertTrue(heal.get("same_target_as_previous"))
        r, a = acts("入場曲 使1個自己的從者進化2次，抽1張牌。")
        self.assertTrue(r["needs_llm"])

    def test_hand_evolve_trigger_space_and_opp(self):
        r = C("手牌中 自己的從者進化時，抽1張牌。")
        self.assertEqual(r["branches"][0]["trigger"], "hand_ally_evolved")
        self.assertFalse(r["needs_llm"])
        r = C("手牌中 自己的從者超進化時，抽1張牌。")
        self.assertEqual(r["branches"][0]["trigger"],
                         "hand_ally_super_evolved")
        r = C("手牌中 敵方從者進化時，抽1張牌。")
        self.assertEqual(r["branches"][0]["trigger"], "unsupported")
        self.assertTrue(r["needs_llm"])
        r = C("自己的從者進化時，抽1張牌。")
        self.assertEqual(r["branches"][0]["trigger"], "ally_evolved")

    def test_sim_evolve_grant_same_and_class_filter(self):
        env = SVHeadlessEnv([], [], seed=28)
        env.hp = [20, 20]
        elf = Follower({"name": "e", "type": "follower", "cost": 2,
                        "atk": 1, "hp": 2, "class_id": 1, "keywords": []})
        big = Follower({"name": "b", "type": "follower", "cost": 5,
                        "atk": 5, "hp": 5, "class_id": 2, "keywords": []})
        env.boards = [[elf, big], []]
        env.hands, env.decks = [[], []], [[], []]
        card = {"name": "x", "type": "spell", "cost": 1,
                "effects_v2": C(
                    "入場曲 使1個自己的精靈從者進化並給予其【疾馳】。")}
        self.assertFalse(card["effects_v2"]["needs_llm"])
        env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertTrue(elf.evolved)
        self.assertFalse(big.evolved)
        self.assertTrue(elf.can_face)  # 疾馳授予同一目標
        self.assertFalse(big.can_face)


if __name__ == "__main__":
    unittest.main()
