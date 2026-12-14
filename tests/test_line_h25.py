# -*- coding: utf-8 -*-
"""線H25：進化三輪（EP/SEP 陣營與條件、全體語序、超進化快照）。"""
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


class TestH25(unittest.TestCase):
    def test_gain_ep_side_and_variants(self):
        # 原敵方回復進化點誤給自己（side 遺失、needs_llm=False）
        r, a = acts("入場曲 使敵方回復1點進化點，抽1張牌。")
        self.assertFalse(r["needs_llm"])
        ep = [x for x in a if x["action_type"] == "gain_ep"]
        self.assertEqual(len(ep), 1)
        self.assertEqual(ep[0].get("side"), "opp")
        # 雙方拆兩筆
        _, a = acts("入場曲 雙方回復1點超進化點。")
        sep = [x for x in a if x["action_type"] == "gain_sep"]
        self.assertEqual(len(sep), 2)
        self.assertEqual(sep[1].get("side"), "opp")
        # 變體原未解析；超進化點不雙計 gain_ep
        for t, ty in (("入場曲 進化點+1。", "gain_ep"),
                      ("入場曲 超進化點增加1。", "gain_sep"),
                      ("入場曲 使自己的進化點回復1點。", "gain_ep")):
            r, a = acts(t)
            self.assertFalse(r["needs_llm"], t)
            self.assertEqual([x["action_type"] for x in a], [ty], t)

    def test_ep_condition(self):
        # 原條件遺失無條件抽牌
        r = C("入場曲 自己的進化點為0時，抽1張牌。")
        b = r["branches"][0]
        self.assertEqual((b["condition_type"], b["condition_metric"],
                          b["condition_op"], b["condition_threshold"]),
                         ("threshold", "my_ep", "==", 0))
        r = C("入場曲 敵方超進化點剩餘1點以上時，抽1張牌。")
        b = r["branches"][0]
        self.assertEqual((b["condition_metric"], b["condition_op"]),
                         ("opp_sep", ">="))
        # 雙條件仍抑制不靜默丟第二條件
        r = C("入場曲 若進化點剩餘1點以上且手牌3張以上，抽1張牌。")
        self.assertTrue(r["needs_llm"])
        self.assertEqual(r["branches"][0]["condition_type"],
                         "unsupported")

    def test_evolve_all_word_orders(self):
        for t, ty, tgt in (
                ("入場曲 使敵方從者全體超進化。",
                 "super_evolve_follower", "all_opp_followers"),
                ("入場曲 使雙方從者全體進化。",
                 "evolve_follower", "all_followers"),
                ("入場曲 使未進化的自己的從者全體進化。",
                 "evolve_follower", "all_my_followers"),
                ("入場曲 使1個自己的未進化從者進化。",
                 "evolve_follower", "chosen_my_follower"),
                ("入場曲 使1個敵方未進化從者進化。",
                 "evolve_follower", "chosen_opp_follower")):
            r, a = acts(t)
            self.assertFalse(r["needs_llm"], t)
            self.assertTrue(any(x["action_type"] == ty
                                and x.get("target") == tgt for x in a), t)

    def test_sim_gain_ep_opp_and_metric(self):
        env = SVHeadlessEnv([], [], seed=25)
        env.ep, env.sep = [1, 0], [2, 1]
        card = {"name": "x", "type": "spell", "cost": 1,
                "effects_v2": {"branches": [{
                    "trigger": "fanfare", "actions": [
                        {"action_type": "gain_ep", "value": 1,
                         "side": "opp"},
                        {"action_type": "gain_sep", "value": 1,
                         "side": "opp"}]}]}}
        env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(env.ep, [1, 1])   # 原誤給自己 [2,0]
        self.assertEqual(env.sep, [2, 2])
        self.assertEqual(env._metric("opp_ep", 0), 1)
        self.assertEqual(env._metric("my_sep", 0), 2)

    def test_sim_super_evolve_hand_snapshot(self):
        # 超進化分支抽到的牌不應誤收 hand_ally_evolved
        env = SVHeadlessEnv([], [], seed=25)
        env.turn, env.active = 7, 0
        env.ep, env.sep = [2, 2], [2, 2]
        env.hp = [20, 20]
        hand_card = {"name": "h", "type": "spell", "cost": 3,
                     "effects_v2": {"branches": [{
                         "trigger": "hand_ally_evolved",
                         "actions": [{"action_type": "cost_reduce_self",
                                      "value": 1}]}]}}
        drawn = dict(hand_card, name="drawn")
        env.hands = [[hand_card], []]
        env.decks = [[drawn], []]
        f = Follower({"name": "f", "type": "follower", "cost": 2,
                      "atk": 2, "hp": 2, "keywords": [],
                      "effects_v2": {"branches": [{
                          "trigger": "super_evolve",
                          "actions": [{"action_type": "draw",
                                       "value": 1}]}]}})
        env.boards = [[f], []]
        self.assertTrue(env.step(122, skip_validation=True))
        self.assertEqual(len(env.hands[0]), 2)
        # 事件時在手者減費、剛抽到者不減（原兩者皆減）
        self.assertEqual(env._effective_cost(hand_card), 2)
        self.assertEqual(env._effective_cost(drawn), 3)


if __name__ == "__main__":
    unittest.main()
