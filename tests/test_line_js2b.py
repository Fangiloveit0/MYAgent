# -*- coding: utf-8 -*-
"""線JS2b：10005 前半稽核 11 張修復（官方 cht 原文 2026-12-15 實抓）。"""
import json, os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
from compile_effects_llm import (  # noqa
    compile_with_local_heuristic as C, validate_override_effects)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa

TEXTS = {
10502110: "【進化時】指定3張自己手牌中的卡片。將其捨棄。將自己手牌中由左數來的3張卡片各複製1張並以非公開形式增加到自己的手牌中。",
10502120: "【進化時】如果自己手牌中按「原始消費由大至小的前3張卡片之合計」大於敵方手牌中按「原始消費由大至小的前3張卡片之合計」，則會破壞敵方戰場上全部的從者卡。",
10503310: "由自己的牌堆中抽取2張卡片。隨機破壞1張敵方戰場上攻擊力最高的從者卡。\n【爆能強化_10】給予敵方戰場上全部的從者卡與敵方的主戰者4點傷害。",
10504110: "【入場曲】捨棄自己全部的手牌。指定1個【模式】並發動該能力。\n（1）由自己的牌堆中抽取8張卡片。\n（2）由自己的牌堆中抽取2張卡片。使其消費-8。",
10512110: "【入場曲】【連擊_5】召喚1張『新銳搭檔』到自己的戰場上。使其與這張卡片進化。",
10521310: "指定1張自己手牌中的法術卡。將其捨棄。發動2次「隨機給予1張敵方戰場上的從者卡3點傷害」。",
10531120: "【入場曲】隨機給予3張敵方戰場上的從者卡3點傷害。使自己手牌中全部的卡片發動3次魔力增幅。",
10531310: "指定1張自己手牌中的卡片。將其捨棄。由自己的牌堆中抽取2張卡片。",
10532120: "【魔力增幅時】使這張卡片的消費-1。\n【入場曲】由自己的牌堆中抽取1張卡片。\n【謝幕曲】使自己手牌中全部的卡片發動1次魔力增幅。",
10532310: "【土之秘術_2】由下列能力中隨機發動2個能力。\n（1）召喚1張『泥塵巨像』到自己的戰場上。\n（2）回復自己的主戰者2點生命值。\n（3）使自己戰場上的土之印+3。",
}
OV = {i: e for e in json.load(open(os.path.join(
    ROOT, "sv_ai_v2", "effect_overrides.json"), encoding="utf-8")
)["overrides"] for i in e.get("card_ids", [])}


def env(seed=2):
    e = SVHeadlessEnv([], [], seed=seed)
    e.hands = [[], []]; e.boards = [[], []]; e.decks = [[], []]
    e.active = 0; e.turn = 7; e.cur_pp = [10, 10]; e.max_pp = [10, 10]
    e.hp = [20, 20]
    return e


def card(cid, cost=3, atk=2, hp=2, typ="follower"):
    return {"name": f"c{cid}", "type": typ, "cost": cost,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": C(TEXTS[cid])}


def hand_card(name, cost, typ="follower"):
    return {"name": name, "type": typ, "cost": cost,
            "atk": 1, "hp": 1, "keywords": []}


def fol(name="靶", atk=2, hp=10):
    return Follower({"name": name, "type": "follower", "cost": 3,
                     "atk": atk, "hp": hp, "keywords": [],
                     "effects_v2": {"branches": [], "keywords": []}},
                    summon_sick=False)


class TestJs2b(unittest.TestCase):
    def test_compile_all_needs_false(self):
        for cid, txt in TEXTS.items():
            r = C(txt)
            self.assertFalse(r["needs_llm"],
                             (cid, r["unparsed_segments"]))

    def test_10502110_discard_then_copy_leftmost(self):
        e = env()
        e.hands[0] = [hand_card(n, c) for n, c in
                      zip("abcdef", (1, 2, 3, 9, 9, 9))]
        e.execute_compiled_branches(card(10502110, cost=5),
                                    trigger="evolve", owner=0)
        self.assertEqual([c["name"] for c in e.hands[0]],
                         list("abcabc"))

    def test_10502120_top3_original_cost_compare(self):
        e = env()
        mine = [hand_card(n, c) for n, c in
                zip("abcd", (10, 9, 1, 1))]
        mine[0]["cost_reduction"] = 9  # 原始消費仍計10
        e.hands[0] = mine
        e.hands[1] = [hand_card(n, c) for n, c in
                      zip("wxyz", (10, 5, 5, 1))]  # 前3=20平手
        e.boards[1] = [fol()]
        e.execute_compiled_branches(card(10502120, cost=4),
                                    trigger="evolve", owner=0)
        self.assertEqual(len(e.boards[1]), 1)
        e.hands[1] = [hand_card(n, c) for n, c in
                      zip("wxy", (5, 5, 4))]  # 前3=14<20
        e.execute_compiled_branches(card(10502120, cost=4),
                                    trigger="evolve", owner=0)
        self.assertEqual(e.boards[1], [])

    def test_10503310_enhance_extra_base_kept(self):
        e = env(); e.cur_pp = [0, 10]
        e.decks[0] = [hand_card("d1", 1), hand_card("d2", 1)]
        e.boards[1] = [fol("小", atk=1), fol("大1", atk=5),
                       fol("大2", atk=5)]
        e.execute_compiled_branches(
            card(10503310, cost=5, typ="spell"),
            trigger="fanfare", owner=0)
        self.assertEqual(len(e.hands[0]), 2)
        self.assertEqual(sorted(f.atk for f in e.boards[1]), [1, 5])
        self.assertEqual(e.hp[1], 20)
        e = env(); e.cur_pp = [5, 10]
        e.decks[0] = [hand_card("d1", 1), hand_card("d2", 1)]
        e.boards[1] = [fol("小", atk=1), fol("大", atk=5)]
        e.execute_compiled_branches(
            card(10503310, cost=5, typ="spell"),
            trigger="fanfare", owner=0)
        self.assertEqual(len(e.hands[0]), 2)
        self.assertEqual([f.hp for f in e.boards[1]], [6])
        self.assertEqual(e.hp[1], 16)

    def test_10504110_discard_all_and_mode2_cost(self):
        e = env()
        e.hands[0] = [hand_card("舊1", 1), hand_card("舊2", 2)]
        e.decks[0] = [hand_card(f"d{i}", 9) for i in range(10)]
        e.execute_compiled_branches(
            card(10504110, cost=8, atk=8, hp=8),
            trigger="fanfare", owner=0)
        self.assertTrue(all(c["name"].startswith("d")
                            for c in e.hands[0]))
        mode2 = [b for b in C(TEXTS[10504110])["branches"]
                 if b.get("choose_group")
                 and any(a["action_type"] == "cost_reduce_hand"
                         for a in b["actions"])][0]
        e = env()
        e.decks[0] = [hand_card("d1", 9), hand_card("d2", 8)]
        c = {"name": "八界花", "type": "follower", "cost": 8,
             "effects_v2": {"branches": [{**mode2, "choose_group": 0}],
                            "keywords": []}}
        e.execute_compiled_branches(c, trigger="fanfare", owner=0)
        self.assertEqual([e._effective_cost(x) for x in e.hands[0]],
                         [0, 1])  # 牌堆尾抽取序

    def test_10512110_combo_both_evolve(self):
        e = env(); e.combo_count[0] = 5
        me = fol("新銳搭檔", atk=2, hp=2); e.boards[0] = [me]
        e.execute_compiled_branches(card(10512110, cost=2),
                                    trigger="fanfare", owner=0,
                                    self_follower=me)
        self.assertEqual(len(e.boards[0]), 2)
        self.assertTrue(all(f.evolved for f in e.boards[0]))
        self.assertEqual((me.atk, me.hp), (4, 4))

    def test_10521310_random_3dmg_twice(self):
        e = env()
        e.hands[0] = [hand_card("法術", 1, typ="spell")]
        tgt = fol(); e.boards[1] = [tgt]
        e.execute_compiled_branches(
            card(10521310, cost=2, typ="spell"),
            trigger="fanfare", owner=0)
        self.assertEqual(e.hands[0], [])
        self.assertEqual(tgt.hp, 4)

    def test_10531120_random_3_distinct(self):
        validate_override_effects(OV[10531120]["effects"])
        e = env(); e.boards[1] = [fol(f"敵{i}") for i in range(4)]
        c = {"name": "流動的操符師", "type": "follower", "cost": 6,
             "effects_v2": OV[10531120]["effects"]}
        e.execute_compiled_branches(c, trigger="fanfare", owner=0)
        self.assertEqual(sorted(f.hp for f in e.boards[1]),
                         [7, 7, 7, 10])

    def test_10531310_discard_before_draw(self):
        e = env()
        e.hands[0] = [hand_card("x", 1)]
        e.decks[0] = [hand_card("y", 1), hand_card("big", 9)]
        e.execute_compiled_branches(
            card(10531310, cost=2, typ="spell"),
            trigger="fanfare", owner=0)
        self.assertEqual(sorted(c["name"] for c in e.hands[0]),
                         ["big", "y"])

    def test_10532120_hand_spellboost_cost_reduce(self):
        validate_override_effects(OV[10532120]["effects"])
        e = env()
        c = {"name": "雅韻的俳句詩人", "type": "follower", "cost": 6,
             "atk": 2, "hp": 1, "keywords": [],
             "effects_v2": OV[10532120]["effects"]}
        e.hands[0] = [c]
        booster = {"name": "增幅", "type": "spell", "cost": 1,
                   "effects_v2": {"branches": [{
                       "trigger": "fanfare", "condition_type": "none",
                       "actions": [{"action_type": "spellboost_hand",
                                    "value": 1}]}], "keywords": []}}
        e.execute_compiled_branches(booster, trigger="fanfare",
                                    owner=0)
        self.assertEqual(e._effective_cost(e.hands[0][0]), 5)

    def test_10532310_earth_rite_random_2_of_3(self):
        for seed in range(8):
            e = env(seed=seed); e.hp = [10, 20]
            e.earth_sigils[0] = 2
            e.execute_compiled_branches(
                card(10532310, cost=1, typ="spell"),
                trigger="fanfare", owner=0)
            effects = sum((bool(e.boards[0]), e.hp[0] == 12,
                           e.earth_sigils[0] == 3))
            self.assertEqual(effects, 2, seed)
            self.assertIn(e.earth_sigils[0], (0, 3))
        e = env(); e.hp = [10, 20]; e.earth_sigils[0] = 1
        e.execute_compiled_branches(
            card(10532310, cost=1, typ="spell"),
            trigger="fanfare", owner=0)
        self.assertEqual((e.boards[0], e.hp[0], e.earth_sigils[0]),
                         ([], 10, 1))

    def test_10541110_super_evolve_total_2(self):
        validate_override_effects(OV[10541110]["effects"])
        e = env(); e.boards[1] = [fol(f"敵{i}") for i in range(3)]
        c = {"name": "湧水的汲取者", "type": "follower", "cost": 2,
             "effects_v2": OV[10541110]["effects"]}
        e.execute_compiled_branches(c, trigger="evolve", owner=0)
        e.execute_compiled_branches(c, trigger="super_evolve",
                                    owner=0)
        self.assertEqual(sorted(f.hp for f in e.boards[1]),
                         [5, 5, 10])


if __name__ == "__main__":
    unittest.main()
