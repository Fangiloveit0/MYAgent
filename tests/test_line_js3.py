# -*- coding: utf-8 -*-
"""線JS3：10005 後半稽核修復（官方日文原文 2026-12-15 實抓
+ cht 語意稽核；cht 卡名未實抓，override 以 card_id 為準）。

10554110 隨機破壞6 target_count；10561310 隨機洗回1+抽3；
10563210 策動隨機洗回2+抽2+自毀；10572310 捨1+已破壞同名
2種入手；10571110 爆能疾馳給兩人偶、人偶敵回合結束自毀；
10573310 變身任意卡含護符；10564120 紋章白狐/獵鷹真身材、
shuffle random_choice 真隨機；10562110 同名複本保留身分；
10571120 tutor counts_as_draw；10541310 抽從者 X、無抽到 0。
低疑似「有效費用計數」未查證：last_drawn_cost 維持印刷費用。
"""
import json, os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
from module_2_simulator import Follower, SVHeadlessEnv  # noqa
from compile_effects_llm import (  # noqa
    compile_with_local_heuristic as C, validate_override_effects)

IDS = [10554110, 10561310, 10563210, 10572310, 10571110,
       10573310, 10564120, 10562110, 10571120, 10541310]
OV = {i: e for e in json.load(open(os.path.join(
    ROOT, "sv_ai_v2", "effect_overrides.json"),
    encoding="utf-8"))["overrides"]
    for i in e.get("card_ids", [])}


def _env(seed=255):
    e = SVHeadlessEnv([], [], seed=seed)
    e.hands = [[], []]; e.boards = [[], []]; e.decks = [[], []]
    e.active = 0; e.turn = 7; e.cur_pp = [10, 10]
    e.max_pp = [10, 10]; e.hp = [20, 20]
    return e


def _card(cid, cost=5, atk=3, hp=3, typ="follower", **kw):
    c = {"name": OV[cid]["names"][0], "type": typ, "cost": cost,
         "atk": atk, "hp": hp, "tribes": kw.pop("tribes", []),
         "effects_v2": OV[cid]["effects"]}
    c.update(kw)
    return c


def _fol(name, atk=2, hp=2, cost=2, **kw):
    return Follower({"name": name, "type": "follower",
                     "cost": cost, "atk": atk, "hp": hp,
                     "tribes": kw.pop("tribes", []),
                     "effects_v2": {"branches": [],
                                    "keywords": []}}, **kw)


def _hand(name, cost, typ="spell"):
    return {"name": name, "type": typ, "cost": cost,
            "atk": 1, "hp": 1, "tribes": [],
            "effects_v2": {"branches": [], "keywords": []}}


class TestJS3(unittest.TestCase):
    def test_overrides_present_valid(self):
        for cid in IDS:
            self.assertIn(cid, OV)
            validate_override_effects(OV[cid]["effects"])

    def test_10554110_evolve_destroy_six_others(self):
        e = _env()
        me = _fol("本體", 3, 3, cost=7)
        e.boards[0] = [me] + [_fol(f"a{i}") for i in range(3)]
        e.boards[1] = [_fol(f"b{i}") for i in range(4)]
        e.execute_compiled_branches(
            _card(10554110, cost=7), trigger="evolve", owner=0,
            self_follower=me)
        total = len(e.boards[0]) + len(e.boards[1])
        self.assertEqual(total, 2)
        self.assertIn(me, e.boards[0])

    def test_10561310_shuffle_one_draw_three(self):
        e = _env()
        e.hands[0] = [_hand("h1", 1), _hand("h2", 9)]
        e.decks[0] = [_hand(f"d{i}", 2) for i in range(5)]
        e.execute_compiled_branches(
            _card(10561310, cost=3, typ="spell"),
            trigger="fanfare", owner=0)
        self.assertEqual(len(e.hands[0]), 4)
        self.assertEqual(len(e.decks[0]), 3)

    def test_shuffle_random_choice_not_always_highest(self):
        shuffled = set()
        for seed in range(40):
            e = _env(seed=seed)
            e.hands[0] = [_hand("低", 1), _hand("高", 9)]
            e.decks[0] = [_hand(f"d{i}", 2) for i in range(10)]
            e.execute_compiled_branches(
                _card(10561310, cost=3, typ="spell"),
                trigger="fanfare", owner=0)
            # 原手牌剩餘者即未被洗回者；洗回者為另一張
            remain = [c["name"] for c in e.hands[0]
                      if c["name"] in ("低", "高")]
            shuffled.add(tuple(
                n for n in ("低", "高") if n not in remain))
        self.assertIn(("低",), shuffled)
        self.assertIn(("高",), shuffled)

    def test_10563210_fanfare_and_act(self):
        e = _env()
        tgt = _fol("敵", 5, 5)
        e.boards[1] = [tgt]
        amu = _card(10563210, cost=3, atk=0, hp=0, typ="amulet")
        e._enter_amulet_entity(0, amu)
        e.execute_compiled_branches(amu, trigger="fanfare",
                                    owner=0)
        self.assertNotIn(tgt, e.boards[1])
        e.hands[0] = [_hand("h1", 1), _hand("h2", 2),
                      _hand("h3", 3)]
        e.decks[0] = [_hand(f"d{i}", 2) for i in range(4)]
        e.execute_compiled_branches(amu, trigger="act", owner=0)
        self.assertEqual(e.amulet_entities[0], [])
        self.assertEqual(len(e.hands[0]), 3)
        self.assertEqual(len(e.decks[0]), 4)

    def test_10572310_discard_copy_two_kinds(self):
        e = _env()
        for nm in ("甲", "甲", "乙", "丙"):
            c = _hand(nm, 3, typ="follower")
            c["_entered_field"] = True
            e.destroyed_cards[0].append(c)
        e.hands[0] = [_hand("丁", 2, typ="follower")]
        e.execute_compiled_branches(
            _card(10572310, cost=1, typ="spell"),
            trigger="fanfare", owner=0)
        names = sorted(c["name"] for c in e.hands[0])
        self.assertEqual(len(names), 2)
        self.assertEqual(len(set(names)), 2)
        self.assertNotIn("丁", names)
        self.assertTrue(set(names) <= {"甲", "乙", "丙"})

    def test_10571110_puppets_enhance_storm_self_destroy(self):
        e = _env(); e.cur_pp = [3, 10]
        e.execute_compiled_branches(
            _card(10571110, cost=4), trigger="fanfare", owner=0)
        self.assertEqual(len(e.boards[0]), 2)
        by = {f.name: f for f in e.boards[0]}
        adv = by["改良型‧懸絲人偶"]; pup = by["懸絲人偶"]
        self.assertEqual((adv.atk, adv.hp), (3, 3))
        self.assertEqual((pup.atk, pup.hp), (1, 1))
        self.assertEqual(adv.card_data["cost"], 1)
        self.assertEqual(pup.card_data["cost"], 0)
        self.assertEqual(pup.card_data["class_id"], 7)
        self.assertTrue(adv.can_face and pup.can_face)
        for f in list(e.boards[0]):
            e.execute_compiled_branches(
                f.card_data, trigger="opp_end_of_turn",
                owner=0, self_follower=f)
        e._cleanup_dead_followers(0)
        self.assertEqual(e.boards[0], [])

    def test_10571110_no_enhance_no_storm(self):
        e = _env(); e.cur_pp = [0, 10]
        e.execute_compiled_branches(
            _card(10571110, cost=4), trigger="fanfare", owner=0)
        self.assertEqual(len(e.boards[0]), 2)
        for f in e.boards[0]:
            self.assertFalse(f.can_face)
            self.assertTrue(f.can_attack)

    def test_10573310_transform_amulet(self):
        e = _env()
        amu = _hand("敵護符", 2, typ="amulet")
        e._enter_amulet_entity(1, amu)
        e.execute_compiled_branches(
            _card(10573310, cost=1, typ="spell"),
            trigger="fanfare", owner=0)
        self.assertEqual(e.amulet_entities[1], [])
        self.assertEqual(len(e.boards[1]), 1)
        nf = e.boards[1][0]
        self.assertEqual((nf.name, nf.atk, nf.hp),
                         ("伊萬里的小鬼", 3, 3))
        self.assertTrue(nf.can_attack)

    def test_10564120_emblem_token_true_stats(self):
        seen = {}
        for seed in range(60):
            e = _env(seed=seed)
            e.hands[0] = [_hand("h1", 7), _hand("h2", 8)]
            e.decks[0] = [_hand(f"d{i}", 7) for i in range(5)]
            e.execute_compiled_branches(
                _card(10564120, cost=7, atk=5, hp=5),
                trigger="fanfare", owner=0)
            self.assertEqual(len(e.emblems[0]), 1)
            e.decks[0] = [_hand("odd", 3)]
            e._draw_cards(0, 1)
            self.assertEqual(len(e.boards[0]), 1)
            f = e.boards[0][0]
            seen[f.name] = (f.atk, f.hp, f.card_data["cost"],
                            f.ward, f.can_face)
            if len(seen) == 2:
                break
        self.assertEqual(seen["純淨白狐"], (1, 3, 2, True, False))
        self.assertEqual(seen["神聖獵鷹"], (2, 2, 3, False, True))

    def test_10562110_copies_keep_identity(self):
        e = _env()
        src = _card(10562110, cost=8, atk=4, hp=4, class_id=6)
        src["card_id"] = 10562110
        e.execute_compiled_branches(src, trigger="fanfare",
                                    owner=0)
        self.assertEqual(len(e.boards[0]), 3)
        for f in e.boards[0]:
            self.assertEqual((f.atk, f.hp), (4, 4))
            self.assertTrue(f.ward)
            self.assertEqual(f.card_data["cost"], 8)
            self.assertEqual(f.card_data["class_id"], 6)
            self.assertEqual(f.card_data["card_id"], 10562110)
            branches = f.card_data["effects_v2"]["branches"]
            self.assertTrue(any(
                b["trigger"] == "fanfare" for b in branches))

    def test_10571120_tutor_counts_as_draw(self):
        e = _env()
        e.decks[0] = [_hand("法術甲", 2),
                      _hand("從者", 2, "follower")]
        e.emblems[0] = [{"name": "監視", "effects_v2": {
            "branches": [{"trigger": "card_drawn",
                          "condition_type": "none",
                          "actions": [{"action_type": "draw",
                                       "value": 1}]}],
            "keywords": []}}]
        e.execute_compiled_branches(
            _card(10571120, cost=5), trigger="fanfare", owner=0)
        names = [c["name"] for c in e.hands[0]]
        self.assertIn("法術甲", names)
        self.assertEqual(len(names), 2)
        self.assertGreaterEqual(e.drawn_this_turn[0], 1)

    def test_10541310_x_cost_and_no_draw_zero(self):
        e = _env()
        tgt = _fol("敵", 2, 10); e.boards[1] = [tgt]
        e.decks[0] = [_hand("大怪", 6, "follower")]
        e.execute_compiled_branches(
            _card(10541310, cost=3, typ="spell"),
            trigger="fanfare", owner=0)
        self.assertEqual(tgt.hp, 4)
        e.decks[0] = [_hand("法術", 9)]
        e.execute_compiled_branches(
            _card(10541310, cost=3, typ="spell"),
            trigger="fanfare", owner=0)
        self.assertEqual(tgt.hp, 4)

    def test_compile_sentences(self):
        r = C("使自己手牌中隨機1張卡片返回牌堆。"
              "由自己的牌堆中抽取3張卡片。")
        acts = [a for b in r["branches"] for a in b["actions"]]
        sh = [a for a in acts
              if a["action_type"] == "shuffle_hand_to_deck"]
        self.assertEqual(len(sh), 1)
        self.assertTrue(sh[0].get("random_choice"))
        self.assertEqual([a["action_type"] for a in acts],
                         ["shuffle_hand_to_deck", "draw"])
        self.assertFalse(r["needs_llm"], r["unparsed_segments"])

        r = C("【策動】將這張卡片破壞。使自己手牌中隨機2張"
              "卡片返回牌堆。由自己的牌堆中抽取2張卡片。")
        acts = [a for b in r["branches"] for a in b["actions"]]
        kinds = [a["action_type"] for a in acts]
        self.assertIn("destroy_amulet", kinds)
        self.assertIn("shuffle_hand_to_deck", kinds)
        self.assertFalse(r["needs_llm"], r["unparsed_segments"])

        r = C("指定1張自己的手牌。將其捨棄。隨機將2種與本次"
              "對戰中自己已被破壞的從者卡同名的卡片各1張以"
              "非公開形式增加到自己的手牌中。")
        acts = [a for b in r["branches"] for a in b["actions"]]
        cp = [a for a in acts
              if a["action_type"] == "copy_from_destroyed"]
        self.assertEqual(len(cp), 1)
        self.assertEqual(cp[0]["value"], 2)
        self.assertTrue(cp[0].get("distinct_name"))
        self.assertFalse(r["needs_llm"], r["unparsed_segments"])

        r = C("【進化時】隨機破壞戰場上其他6張從者卡。")
        acts = [a for b in r["branches"] for a in b["actions"]]
        de = [a for a in acts
              if a["action_type"] == "destroy_follower"]
        self.assertEqual(len(de), 1)
        self.assertEqual(de[0].get("target_count"), 6)
        self.assertEqual(de[0].get("target"),
                         "random_other_any_follower")

        r = C("指定1張戰場上的卡片。使其變身為『伊萬里的小鬼』。")
        acts = [a for b in r["branches"] for a in b["actions"]]
        tr = [a for a in acts
              if a["action_type"] == "transform_follower"]
        self.assertEqual(len(tr), 1)
        self.assertEqual(tr[0].get("target"), "chosen_any_card")
        self.assertFalse(r["needs_llm"], r["unparsed_segments"])


if __name__ == "__main__":
    unittest.main()
