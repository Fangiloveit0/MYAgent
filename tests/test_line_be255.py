# -*- coding: utf-8 -*-
"""線BE255：clone/encode 熱點低風險優化等價守衛。

優化三處：_cc memo id() 共用、keywords/tribes list() 淺複製、
_cost_int exact int 快路徑（及移除兩處結果丟棄的純呼叫）。
本檔鎖定語意不變：clone 獨立性/memo 身分/branches 共享/
dict 子類別遞迴、_cost_int 全型別等價、_effective_cost 與
encode 費用通道不變、encode 形狀契約 32/(9,24)/(5,24)。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import SVHeadlessEnv, _cost_int  # noqa: E402
from bench import synthetic_db, synthetic_env  # noqa: E402


def _card(**kw):
    c = {"id": "x1", "name": "測試卡", "class_id": 1, "cost": 3,
         "atk": 2, "hp": 2, "type": "follower", "target": "none",
         "keywords": ["rush"], "tribes": [1, 2], "effects": {},
         "effects_v2": {"target_mode": "none",
                        "keywords": ["ward"],
                        "is_earth_sigil": False,
                        "branches": [{"trigger": "fanfare",
                                      "actions": []}]}}
    c.update(kw)
    return c


class TestCloneEquivalence(unittest.TestCase):
    def _env(self):
        shared = _card()
        env = SVHeadlessEnv([shared, _card(id="x2")],
                            [_card(id="x3")], seed=7)
        env.hands = [[shared], []]
        env.decks = [[shared, _card(id="x2")], [_card(id="x3")]]
        env.boards = [[], []]
        return env, shared

    def test_clone_independence_and_memo_identity(self):
        env, shared = self._env()
        cl = env.clone()
        # BV255 copy-on-draw：牌堆卡共享、手牌複本獨立
        self.assertIsNot(cl.decks[0][0], cl.hands[0][0])
        self.assertIs(cl.decks[0][0], shared)
        self.assertIsNot(cl.hands[0][0], shared)
        # branches 唯讀共享
        self.assertIs(cl.hands[0][0]["effects_v2"]["branches"],
                      shared["effects_v2"]["branches"])
        # keywords/tribes/effects_v2 獨立複本
        cl.hands[0][0]["keywords"].append("storm")
        cl.hands[0][0]["tribes"].append(9)
        cl.hands[0][0]["effects_v2"]["keywords"].append("bane")
        cl.hands[0][0]["cost"] = 99
        self.assertEqual(shared["keywords"], ["rush"])
        self.assertEqual(shared["tribes"], [1, 2])
        self.assertEqual(shared["effects_v2"]["keywords"], ["ward"])
        self.assertEqual(shared["cost"], 3)
        self.assertEqual(cl.hands[0][0], {**shared, "cost": 99,
                                          "keywords": ["rush", "storm"],
                                          "tribes": [1, 2, 9],
                                          "effects_v2": {
                                              **shared["effects_v2"],
                                              "keywords": ["ward",
                                                           "bane"]}})

    def test_clone_dict_subclass_and_nested_list_dict(self):
        class SubDict(dict):
            pass
        inner = SubDict({"a": 1})
        card = _card(extra=inner, pool=[{"b": 2}, "s", 3])
        env = SVHeadlessEnv([card], [], seed=7)
        env.hands = [[card], []]; env.decks = [[card], []]
        env.boards = [[], []]
        cl = env.clone()
        got = cl.hands[0][0]
        self.assertIsNot(got["extra"], inner)
        self.assertEqual(got["extra"], {"a": 1})
        self.assertIsNot(got["pool"][0], card["pool"][0])
        got["pool"][0]["b"] = 99
        self.assertEqual(card["pool"][0]["b"], 2)
        self.assertEqual(got["pool"][1:], ["s", 3])


class TestCostIntEquivalence(unittest.TestCase):
    def test_all_types_match_reference(self):
        def ref(v):
            try:
                return int(v or 0)
            except (TypeError, ValueError):
                return 0
        for v in (0, 1, 10, -3, True, False, None, "3", "0", "x",
                  3.7, -1.2, 0.0, [], [1], {}, object()):
            self.assertEqual(_cost_int(v), ref(v), repr(v))

    def test_effective_cost_unchanged(self):
        env = SVHeadlessEnv([], [], seed=7)
        cases = [
            (_card(cost=3), 3),
            (_card(cost=3, cost_reduction=1), 2),
            (_card(cost=3, cost_reduction=5), 0),
            (_card(cost=3, cost_reduction_temp=1,
                   cost_reduction_opp_temp=1), 1),
            (_card(cost=3, _set_cost=1, cost_reduction=1), 0),
            (_card(cost=3, spellboost_count=9), 3),
            (_card(cost=None), 0),
            (_card(cost="4"), 4),
        ]
        for card, want in cases:
            self.assertEqual(env._effective_cost(card), want, card)


class TestEncodeEquivalence(unittest.TestCase):
    def test_shapes_and_cost_channel(self):
        db = synthetic_db()
        env = synthetic_env(db)
        env._ensure_state()
        g, hand, my_b, opp_b, _ids = env.encode_structured_state(db)
        self.assertEqual(g.shape, (32,))
        self.assertEqual(hand.shape, (9, 24))
        self.assertEqual(my_b.shape, (5, 24))
        self.assertEqual(opp_b.shape, (5, 24))
        for i, c in enumerate(env.hands[env.active][:9]):
            self.assertAlmostEqual(
                float(hand[i, 0]),
                env._effective_cost(c) / 10.0, places=6)
        # 重複 encode 逐位相同（快取路徑穩定）
        g2, hand2, my2, opp2, _ids = env.encode_structured_state(db)
        for a, b in ((g, g2), (hand, hand2), (my_b, my2),
                     (opp_b, opp2)):
            self.assertTrue((a == b).all())


if __name__ == "__main__":
    unittest.main()
