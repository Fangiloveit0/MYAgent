# -*- coding: utf-8 -*-
"""線H25：進化四輪（不能進化自體判定、EP失去、已進化條件、關鍵字過濾進化）。"""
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

class TestH27(unittest.TestCase):
    def test_cannot_evolve_self_only(self):
        # 原子字串判定：授予他人不能進化誤標自身旗標
        for t in ("入場曲 使敵方從者全體不能進化。",
                  "入場曲 使1個敵方從者不能進化。",
                  "敵方從者不能進化。", "自己的從者全體不能進化。"):
            r = C(t)
            self.assertFalse(r["cannot_evolve"], t)
            self.assertTrue(r["needs_llm"], t)  # 無授予承載
        # 自體形（含無法進化變體原未解析）承載旗標
        for t in ("不能進化。", "無法進化。", "此從者不能進化。",
                  "此從者無法進化。", "自身無法進化。",
                  "【守護】不能進化。"):
            r = C(t)
            self.assertTrue(r["cannot_evolve"], t)
            self.assertFalse(r["needs_llm"], t)
        # 不能/無法超進化無旗標承載，維持 needs_llm 不誤擋普通進化
        for t in ("不能超進化。", "無法超進化。", "此從者無法超進化。"):
            r = C(t)
            self.assertFalse(r["cannot_evolve"], t)
            self.assertTrue(r["needs_llm"], t)
        # 同段其他動作：自體形不誤標 partial，授予/超進化形
        # 原靜默遺失（needs_llm=False）改明示
        r, a = acts("入場曲 抽1張牌，不能進化。")
        self.assertFalse(r["needs_llm"])
        self.assertTrue(r["cannot_evolve"])
        self.assertEqual([x["action_type"] for x in a], ["draw"])
        for t in ("入場曲 抽1張牌，使敵方從者全體無法進化。",
                  "入場曲 抽1張牌，使敵方從者全體不能超進化。",
                  "入場曲 抽1張牌，不能超進化。"):
            r, a = acts(t)
            self.assertTrue(r["needs_llm"], t)
            self.assertFalse(r["cannot_evolve"], t)

    def test_ep_lose_and_full(self):
        # 原失去進化點無解析，同段抽牌時靜默遺失
        cases = (("入場曲 使敵方失去1點進化點。", [("gain_ep", -1, "opp")]),
                 ("入場曲 失去1點進化點。", [("gain_ep", -1, None)]),
                 ("入場曲 使敵方失去1點超進化點。",
                  [("gain_sep", -1, "opp")]),
                 ("入場曲 敵方進化點-1。", [("gain_ep", -1, "opp")]),
                 ("入場曲 進化點減少1點。", [("gain_ep", -1, None)]),
                 ("入場曲 雙方失去1點進化點。",
                  [("gain_ep", -1, None), ("gain_ep", -1, "opp")]),
                 ("入場曲 進化點回復至上限。", [("gain_ep", 99, None)]),
                 ("入場曲 使敵方進化點回復至上限。",
                  [("gain_ep", 99, "opp")]),
                 ("入場曲 雙方進化點回復至上限。",
                  [("gain_ep", 99, None), ("gain_ep", 99, "opp")]),
                 ("入場曲 回復進化點至上限。", [("gain_ep", 99, None)]))
        for t, want in cases:
            r, a = acts(t)
            self.assertFalse(r["needs_llm"], t)
            self.assertEqual(
                [(x["action_type"], x["value"], x.get("side"))
                 for x in a], want, t)
        # 回復至1點無 set-to 承載，明示 needs_llm 不灌滿
        r, a = acts("入場曲 抽1張牌，進化點回復至1點。")
        self.assertTrue(r["needs_llm"])
        self.assertEqual([x["action_type"] for x in a], ["draw"])

    def test_evolved_board_condition_variants(self):
        # 原「已進化的從者」名詞變體 unsupported
        cases = (("入場曲 若自己的戰場上有已進化的從者，抽1張牌。",
                  "my_evolved_board_count", ">=", 1),
                 ("入場曲 若敵方戰場上有進化後的從者，抽1張牌。",
                  "opp_evolved_board_count", ">=", 1),
                 ("入場曲 若自己戰場上沒有已進化的從者，抽1張牌。",
                  "my_evolved_board_count", "==", 0),
                 ("入場曲 若自己的已進化從者有2個以上，抽1張牌。",
                  "my_evolved_board_count", ">=", 2),
                 ("入場曲 若自己的戰場上有2個以上的已進化從者，抽1張牌。",
                  "my_evolved_board_count", ">=", 2))
        for t, metric, op, thr in cases:
            r = C(t)
            self.assertFalse(r["needs_llm"], t)
            b = r["branches"][0]
            self.assertEqual((b["condition_metric"], b["condition_op"],
                              b["condition_threshold"]),
                             (metric, op, thr), t)

    def test_keyword_filter_evolve(self):
        # 原關鍵字過濾指定進化整段無解析
        r, a = acts("入場曲 使1個具有【守護】的自己的從者進化。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual((a[0]["action_type"], a[0]["target"],
                          a[0].get("filter_keyword")),
                         ("evolve_follower", "chosen_my_follower", "ward"))
        r, a = acts("入場曲 使1個具有【必殺】的敵方從者超進化。")
        self.assertEqual((a[0]["action_type"], a[0]["target"],
                          a[0].get("filter_keyword")),
                         ("super_evolve_follower",
                          "chosen_opp_follower", "bane"))
        r, a = acts("入場曲 使隨機1個具有【守護】的自己的從者進化。")
        self.assertEqual((a[0]["target"], a[0].get("filter_keyword")),
                         ("random_my_follower", "ward"))

    def test_sim_ep_lose_and_keyword_evolve(self):
        env = SVHeadlessEnv([], [], seed=27)
        env.ep, env.sep = [2, 1], [0, 2]
        env.hp = [20, 20]
        ward = Follower({"name": "w", "type": "follower", "cost": 2,
                         "atk": 1, "hp": 3, "keywords": ["ward"]})
        big = Follower({"name": "b", "type": "follower", "cost": 5,
                        "atk": 5, "hp": 5, "keywords": []})
        env.boards = [[ward, big], []]
        env.hands, env.decks = [[], []], [[], []]
        card = {"name": "x", "type": "spell", "cost": 1,
                "effects_v2": C(
                    "入場曲 使敵方失去1點進化點，"
                    "使1個具有【守護】的自己的從者進化。")}
        self.assertFalse(card["effects_v2"]["needs_llm"])
        env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(env.ep, [2, 0])      # 敵方扣至下限0
        self.assertTrue(ward.evolved)         # 只進化守護者
        self.assertFalse(big.evolved)
        self.assertEqual((ward.atk, ward.hp), (3, 5))


if __name__ == "__main__":
    unittest.main()
