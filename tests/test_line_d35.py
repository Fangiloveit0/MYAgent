# -*- coding: utf-8 -*-
"""線D35：env clone 熱路徑優化，語意與原版逐字相同。

_cc 改 type-identity 快判 + memo.get + map；getattr 預設改共享
不可變常數；Follower.clone try 分支直接存取（缺欄位 fallback
預設不變）。本測試鎖定：巢狀隔離、branches 共享、身分 memo、
dict/list 子類別遞迴、tuple/set 共享、手刻 env/Follower 缺欄位
預設、共享預設不被 clone 改寫污染。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa


class _DictSub(dict):
    pass


class _ListSub(list):
    pass


def _card():
    return {"name": "x", "type": "follower", "cost": 2, "atk": 2, "hp": 2,
            "keywords": ["ward"],
            "effects": {"fanfare": "draw"},
            "effects_v2": {"keywords": ["ward"], "evo_keywords": [],
                           "branches": [{"trigger": "fanfare"}]},
            "_buff_base": {"atk": 2, "hp": 2, "keywords": ["ward"],
                           "v2_keywords": ["ward"]},
            "custom": {"nested": [1, {"deep": 1}]},
            "sub_dict": _DictSub(a={"b": 1}),
            "sub_list": _ListSub([{"c": 1}]),
            "plain_list_dicts": [{"d": 1}, "s"],
            "tup": ({"e": 1},), "st": {1, 2},
            "f": 1.5, "b": True, "n": None}


class TestD35Clone(unittest.TestCase):
    def test_nested_isolation_and_sharing(self):
        env = SVHeadlessEnv([], [], seed=9)
        card = _card()
        env.hands = [[card], []]
        env.decks = [[card], []]
        c = env.clone()
        # 線BV255 copy-on-draw：牌堆卡與本體共享、手牌複本
        # 與牌堆卡不再同一物件（離堆時才複製，見 bv255）
        self.assertIs(c.decks[0][0], card)
        self.assertIsNot(c.hands[0][0], c.decks[0][0])
        self.assertIsNot(c.hands[0][0], card)
        cc = c.hands[0][0]
        # branches 唯讀共享（原語意）
        self.assertIs(cc["effects_v2"]["branches"],
                      card["effects_v2"]["branches"])
        # tuple/set 共享（原語意：僅 dict/list 遞迴）
        self.assertIs(cc["tup"], card["tup"])
        self.assertIs(cc["st"], card["st"])
        # 其餘巢狀隔離（含子類別與自訂鍵）
        cc["keywords"].append("storm")
        cc["effects"]["fanfare"] = "x"
        cc["effects_v2"]["keywords"].append("storm")
        cc["_buff_base"]["keywords"].append("storm")
        cc["custom"]["nested"][1]["deep"] = 99
        cc["sub_dict"]["a"]["b"] = 99
        cc["sub_list"][0]["c"] = 99
        cc["plain_list_dicts"][0]["d"] = 99
        self.assertEqual(card["keywords"], ["ward"])
        self.assertEqual(card["effects"]["fanfare"], "draw")
        self.assertEqual(card["effects_v2"]["keywords"], ["ward"])
        self.assertEqual(card["_buff_base"]["keywords"], ["ward"])
        self.assertEqual(card["custom"]["nested"][1]["deep"], 1)
        self.assertEqual(card["sub_dict"]["a"]["b"], 1)
        self.assertEqual(card["sub_list"][0]["c"], 1)
        self.assertEqual(card["plain_list_dicts"][0]["d"], 1)
        self.assertEqual(cc["f"], 1.5)
        self.assertIs(cc["b"], True)
        self.assertIsNone(cc["n"])

    def test_empty_dict_card_memo(self):
        env = SVHeadlessEnv([], [], seed=9)
        empty = {}
        env.hands = [[empty], []]
        env.decks = [[empty], []]
        c = env.clone()
        # 線BV255 copy-on-draw：同上，牌堆共享、手牌複製
        self.assertIs(c.decks[0][0], empty)
        self.assertIsNot(c.hands[0][0], c.decks[0][0])
        self.assertIsNot(c.hands[0][0], empty)

    def test_handcrafted_env_defaults_not_polluted(self):
        # bench 式手刻 env：缺 Step22/23 欄位，clone 用預設；
        # 共享預設常數不得被 clone 改寫污染下一次 clone。
        env = SVHeadlessEnv.__new__(SVHeadlessEnv)
        env.turn, env.active = 6, 0
        env.hp = [16, 14]
        env.max_pp, env.cur_pp = [6, 6], [6, 0]
        env.ep, env.sep = [2, 2], [2, 2]
        env.extra_pp_used = [False, False]
        env.combo_count = [0, 0]
        env.earth_sigils = [0, 0]
        env.graveyard = [5, 7]
        env.has_super_evolved = [False, False]
        env.hands = [[], []]
        env.decks = [[], []]
        env.boards = [[], []]
        env.done, env.winner = False, -1
        c1 = env.clone()
        c1.pending_act[0].append({"name": "x"})
        c1.graveyard_cards[0].append({"name": "y"})
        c1.entered_name_counts[0]["a"] = 1
        c1.mulligan_detail[0]["a"] = 1
        c1.used_costs[0].add(3)
        c1.once_per_turn_used.add("k")
        c1._seq_state["k"] = 1
        c1.evidence_count[0] = 9
        c1.emblems[0].append({"name": "e"})
        c2 = env.clone()
        self.assertEqual(c2.pending_act, [[], []])
        self.assertEqual(c2.graveyard_cards, [[], []])
        self.assertEqual(c2.entered_name_counts, [{}, {}])
        self.assertEqual(c2.mulligan_detail, [{}, {}])
        self.assertEqual(c2.used_costs, [set(), set()])
        self.assertEqual(c2.once_per_turn_used, set())
        self.assertEqual(c2._seq_state, {})
        self.assertEqual(c2.evidence_count, [0, 0])
        self.assertEqual(c2.emblems, [[], []])
        self.assertEqual(c2.max_hp_leader, [20, 20])

    def test_handcrafted_follower_fallback(self):
        f = Follower.__new__(Follower)
        f.card_id, f.name = "1", "x"
        f.atk, f.hp, f.max_hp = 2, 2, 2
        f.can_attack, f.can_face = True, False
        f.ward, f.bane, f.drain = True, False, False
        f.immune_turn, f.sevo_face = False, 0
        f.card_data = {"cost": 2, "keywords": ["ward"],
                       "effects_v2": {"keywords": ["ward"]}}
        f.super_evolved = True
        f.silenced = False
        c = f.clone()
        # 缺 super_traits_active：fallback 預設 super_evolved 且未沉默
        self.assertTrue(c.super_traits_active)
        self.assertEqual(c.lost_keywords, [])
        self.assertEqual(c.temp_keywords_next_end, [])
        self.assertFalse(c.evo_attack_this_turn)
        self.assertFalse(c.acted_this_turn)
        self.assertEqual(c.granted_branches, [])
        self.assertEqual(c.attack_count, 1)
        c.card_data["keywords"].append("storm")
        c.card_data["effects_v2"]["keywords"].append("storm")
        self.assertEqual(f.card_data["keywords"], ["ward"])
        self.assertEqual(f.card_data["effects_v2"]["keywords"], ["ward"])

    def test_clone_mask_and_rng(self):
        deck = [_card() for _ in range(40)]
        env = SVHeadlessEnv(list(deck), list(deck), seed=3)
        c = env.clone()
        self.assertEqual(list(env.get_legal_mask()),
                         list(c.get_legal_mask()))
        self.assertEqual([env.rng.randrange(100) for _ in range(3)],
                         [c.rng.randrange(100) for _ in range(3)])


if __name__ == "__main__":
    unittest.main()
