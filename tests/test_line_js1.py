# -*- coding: utf-8 -*-
"""線JS1：基本卡稽核修復（12張，官方cht原文為準）。

10001210策動移除守護、10002210策動突進給指定我從者、
10021310洗回手牌+tutor filter、10022120超進化抽全部同名+
疾馳給入手複本、10032110去多守護/summon寫正/buff巨像同目標、
10032310土秘不吞基礎全體2傷、10072120 summon寫正/複本守護、
10022210 buff entered_follower、10052120吸血給just_summoned
怨靈、10052310順序destroy→draw、10042110/10062110進化抑制
改self_super_evolved per-follower。
python tests/test_line_js1.py
"""
import copy, os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from compile_effects_llm import compile_card_rule_based  # noqa: E402
from effect_overrides import (  # noqa: E402
    apply_override, find_override, load_overrides)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402

# 官方 cht 原文（CardList API Lang:cht，2026-12-15）
CARDS = [
 (10001210, "偵探的放大鏡", "amulet", 2, 0, 0,
  "【策動】破壞這張卡片。指定1張敵方戰場上的從者卡。使其失去【守護】。"),
 (10002210, "冒險者公會", "amulet", 3, 0, 0,
  "【入場曲】由自己的牌堆中抽取1張從者卡。\n"
  "【策動】破壞這張卡片。指定1張自己戰場上的從者卡。使其獲得【突進】。"),
 (10021310, "女僕的準則", "spell", 2, 0, 0,
  "指定1張自己手牌中的卡片。使其返回牌堆中。"
  "由自己的牌堆中抽取2張皇家護衛‧從者卡。"),
 (10022120, "魔煌詭智者‧拉斯提", "follower", 3, 3, 3,
  "【超進化時】由自己的牌堆中抽取全部的『魔煌詭智者‧拉斯提』。"
  "使其獲得【疾馳】。"),
 (10022210, "傳家皇冠", "countdown_amulet", 4, 0, 0,
  "【倒數_4】\n當自己的從者卡進入戰場時，使其+1/+1。"),
 (10032110, "雙貌魔女‧蕾米拉米", "follower", 4, 4, 4,
  "【入場曲】【土之秘術_1】召喚1張『守護者巨像』到自己的戰場上。\n"
  "【超進化時】指定1張自己戰場上的巨像‧從者卡。使其進化。使其+3/+3。"),
 (10032310, "爆裂魔法", "spell", 4, 0, 0,
  "給予戰場上全部的從者卡2點傷害。【土之秘術_1】由自己的牌堆中抽取1張卡片。"),
 (10042110, "猛擊的龍族勇士", "follower", 4, 4, 5,
  "【進化時】指定1張敵方戰場上的從者卡。給予其4點傷害。\n"
  "【超進化時】由原本的指定1張轉變為全部。"),
 (10052120, "多情的死靈法師", "follower", 4, 5, 4,
  "【進化時】召喚2張『怨靈』到自己的戰場上。\n"
  "【超進化時】使其獲得【吸血】。"),
 (10052310, "捕食靈魂", "spell", 2, 0, 0,
  "指定1張自己戰場上的從者卡。將其破壞。由自己的牌堆中抽取2張卡片。"),
 (10062110, "鐵拳神父", "follower", 4, 5, 4,
  "【進化時】指定1張敵方戰場上生命值為3以下的從者卡。使其消失。\n"
  "【超進化時】由原本的指定1張轉變為全部。"),
 (10072120, "魔鋼騎兵", "follower", 5, 4, 4,
  "【守護】\n【進化時】召喚1張『魔鋼騎兵』到自己的戰場上。\n"
  "【超進化時】由原本的1張轉變為2張。"),
]
BY_ID = {c[0]: c for c in CARDS}
ENTRIES = load_overrides()


def compiled(cid):
    _, name, typ, cost, atk, hp, skill = BY_ID[cid]
    card = {"card_id": cid, "name": name, "type": typ,
            "cost": cost, "atk": atk, "hp": hp,
            "skill_text": skill, "evo_skill_text": skill}
    comp = compile_card_rule_based(card)
    ov = find_override(card, ENTRIES)
    assert ov is not None, cid
    return apply_override(comp, ov)


def make_card(cid):
    _, name, typ, cost, atk, hp, skill = BY_ID[cid]
    comp = compiled(cid)
    return {"card_id": cid, "name": name, "type": typ,
            "cost": cost, "atk": atk, "hp": hp,
            "skill_text": skill,
            "keywords": list(comp.get("keywords") or []),
            "effects_v2": copy.deepcopy(comp)}


def env():
    e = SVHeadlessEnv([], [], seed=11)
    e.hands = [[], []]; e.decks = [[], []]
    e.boards = [[], []]; e.amulet_entities = [[], []]
    e.active = 0; e.turn = 8
    e.cur_pp = [10, 10]; e.max_pp = [10, 10]
    e.ep = [2, 2]; e.sep = [2, 2]; e.hp = [20, 20]
    return e


def follower(name, atk=2, hp=2, kw=(), **kw2):
    card = {"name": name, "type": "follower",
            "cost": kw2.pop("cost", 2), "atk": atk, "hp": hp,
            "keywords": list(kw),
            "effects_v2": {"branches": [],
                           "keywords": list(kw),
                           "target_mode": "none"}}
    card.update(kw2)
    return Follower(card, summon_sick=False)


def plain_card(name, typ="follower", cost=2, atk=2, hp=2,
               class_id=0):
    return {"name": name, "type": typ, "cost": cost,
            "atk": atk, "hp": hp, "class_id": class_id,
            "keywords": [],
            "effects_v2": {"branches": [], "keywords": [],
                           "target_mode": "none"}}


class TestEncoding(unittest.TestCase):
    def test_all_override_needs_false(self):
        for cid in BY_ID:
            self.assertFalse(compiled(cid).get("needs_llm"), cid)

    def test_key_encodings(self):
        def acts(cid):
            return [a for b in compiled(cid)["branches"]
                    for a in b["actions"]]
        self.assertIn(("remove_keyword", "ward",
                       "chosen_opp_follower"),
                      [(a["action_type"], a.get("keyword"),
                        a.get("target")) for a in acts(10001210)])
        self.assertIn(("gain_keyword", "rush",
                       "chosen_my_follower"),
                      [(a["action_type"], a.get("keyword"),
                        a.get("target")) for a in acts(10002210)])
        a213 = acts(10021310)
        self.assertEqual([a["action_type"] for a in a213],
                         ["shuffle_hand_to_deck", "tutor"])
        self.assertNotIn("filter_trait", a213[1])
        self.assertEqual(a213[1]["filter_class_id"], 2)
        a221 = acts(10022120)
        self.assertEqual(a221[0]["filter_name"],
                         "魔煌詭智者‧拉斯提")
        self.assertGreaterEqual(a221[0]["value"], 3)
        self.assertEqual((a221[1]["action_type"],
                          a221[1]["target"]),
                         ("gain_keyword_hand", "just_added_hand"))
        c321 = compiled(10032110)
        self.assertEqual(c321["keywords"], [])
        s321 = acts(10032110)[0]
        self.assertEqual((s321["value"], s321["hp_value"],
                          s321["secondary_value"],
                          s321["keyword"]), (3, 3, 1, "ward"))
        b321 = acts(10032110)[2]
        self.assertEqual(b321["filter_trait"], "巨像")
        self.assertTrue(b321["same_target_as_previous"])
        br323 = compiled(10032310)["branches"]
        self.assertEqual([b["condition_type"] for b in br323],
                         ["none", "earth_rite"])
        self.assertEqual(br323[0]["actions"][0]["target"],
                         "all_followers")
        for a in acts(10072120):
            self.assertEqual((a["value"], a["hp_value"],
                              a["secondary_value"],
                              a["keyword"]), (4, 4, 1, "ward"))
        self.assertEqual(acts(10022210)[0]["target"],
                         "entered_follower")
        self.assertEqual(compiled(10022210)["countdown"], 4)
        self.assertEqual(acts(10052120)[1]["target"],
                         "just_summoned")
        self.assertEqual([a["action_type"]
                          for a in acts(10052310)],
                         ["destroy_follower", "draw"])
        for cid in (10042110, 10062110):
            br = compiled(cid)["branches"][0]
            self.assertEqual(br["condition_metric"],
                             "self_super_evolved")
            self.assertEqual((br["condition_op"],
                              br["condition_threshold"]),
                             ("<", 1))


class TestActAmulets(unittest.TestCase):
    def test_01210_act_removes_ward_and_self_destroys(self):
        e = env()
        card = make_card(10001210)
        e.amulet_entities[0] = [{"card": card,
                                 "countdown": None}]
        e.amulet_count = [1, 0]
        wall = follower("守護牆", 3, 6, kw=["ward"])
        e.boards[1] = [wall]
        e.execute_compiled_branches(card, trigger="act", owner=0)
        self.assertFalse(wall.ward)
        self.assertEqual(e.amulet_entities[0], [])

    def test_02210_fanfare_tutor_and_act_rush_to_follower(self):
        e = env()
        card = make_card(10002210)
        e.decks[0] = [plain_card("法術", "spell"),
                      plain_card("從者甲")]
        e.execute_compiled_branches(
            card, trigger="fanfare", owner=0)
        self.assertEqual([c["name"] for c in e.hands[0]],
                         ["從者甲"])
        e.amulet_entities[0] = [{"card": card,
                                 "countdown": None}]
        e.amulet_count = [1, 0]
        mine = follower("我從者", 2, 2)
        mine.can_attack = False
        e.boards[0] = [mine]
        e.execute_compiled_branches(card, trigger="act", owner=0)
        self.assertTrue(mine._storm_rush_state()[1])
        self.assertEqual(e.amulet_entities[0], [])


class TestSpells(unittest.TestCase):
    def test_21310_shuffle_then_tutor_two_royal(self):
        e = env()
        e.hands[0] = [plain_card("卡手牌", "spell", cost=9)]
        e.decks[0] = [plain_card("皇家甲", class_id=2),
                      plain_card("精靈乙", class_id=1),
                      plain_card("皇家丙", class_id=2),
                      plain_card("中立法術", "spell")]
        e.execute_compiled_branches(
            make_card(10021310), trigger="fanfare", owner=0)
        self.assertEqual(sorted(c["name"] for c in e.hands[0]),
                         ["皇家丙", "皇家甲"])
        self.assertIn("卡手牌",
                      [c["name"] for c in e.decks[0]])

    def test_32310_base_aoe_without_sigil(self):
        e = env()
        mine = follower("我方", 2, 5)
        opp = follower("敵方", 2, 5)
        e.boards = [[mine], [opp]]
        e.earth_sigils = [0, 0]
        e.execute_compiled_branches(
            make_card(10032310), trigger="fanfare", owner=0)
        self.assertEqual((mine.hp, opp.hp), (3, 3))
        self.assertEqual(e.hands[0], [])

    def test_32310_earth_rite_draws_after_aoe(self):
        e = env()
        opp = follower("敵方", 2, 5)
        e.boards[1] = [opp]
        e.earth_sigils = [1, 0]
        e.decks[0] = [plain_card("抽到的牌", "spell")]
        e.execute_compiled_branches(
            make_card(10032310), trigger="fanfare", owner=0)
        self.assertEqual(opp.hp, 3)
        self.assertEqual([c["name"] for c in e.hands[0]],
                         ["抽到的牌"])
        self.assertEqual(e.earth_sigils[0], 0)

    def test_52310_destroy_chosen_then_draw_two(self):
        e = env()
        victim = follower("祭品", 2, 2)
        keep = follower("保留", 3, 3)
        e.boards[0] = [victim, keep]
        e.decks[0] = [plain_card("牌一", "spell"),
                      plain_card("牌二", "spell")]
        e.execute_compiled_branches(
            make_card(10052310), trigger="fanfare", owner=0,
            chosen_my=0)
        self.assertEqual(e.boards[0], [keep])
        self.assertEqual(len(e.hands[0]), 2)


class TestEnteredBuff(unittest.TestCase):
    def test_22210_buffs_entered_not_strongest(self):
        e = env()
        crown = make_card(10022210)
        e.amulet_entities[0] = [{"card": crown, "countdown": 4}]
        big = follower("大怪", 9, 9)
        small = follower("小怪", 1, 1)
        e.boards[0] = [big, small]
        e._record_follower_entered(0, small)
        self.assertEqual((small.atk, small.hp), (2, 2))
        self.assertEqual((big.atk, big.hp), (9, 9))


class TestEvolveSuper(unittest.TestCase):
    def _place(self, e, cid):
        f = Follower(make_card(cid), summon_sick=False)
        e.boards[0] = [f]
        return f

    def test_22120_super_draws_all_copies_with_storm(self):
        e = env()
        f = self._place(e, 10022120)
        e.decks[0] = [make_card(10022120), make_card(10022120),
                      plain_card("其他牌", "spell")]
        self.assertTrue(e.step(122))
        self.assertEqual(len(e.hands[0]), 2)
        for c in e.hands[0]:
            self.assertEqual(c["name"], "魔煌詭智者‧拉斯提")
            self.assertIn("storm", c.get("keywords") or [])
        self.assertEqual([c["name"] for c in e.decks[0]],
                         ["其他牌"])
        self.assertFalse(f._storm_rush_state()[0])

    def test_32110_fanfare_earth_rite_summons_one_golem(self):
        e = env()
        e.earth_sigils = [1, 0]
        e.execute_compiled_branches(
            make_card(10032110), trigger="fanfare", owner=0)
        self.assertEqual(len(e.boards[0]), 1)
        g = e.boards[0][0]
        self.assertEqual((g.name, g.atk, g.hp, g.ward),
                         ("守護者巨像", 3, 3, True))

    def test_32110_super_evolves_and_buffs_same_golem(self):
        e = env()
        witch = self._place(e, 10032110)
        golem = follower("守護者巨像", 3, 3, kw=["ward"],
                         cost=3, tribes=[12])
        big = follower("無特徵大怪", 9, 9)
        e.boards[0] = [witch, golem, big]
        self.assertTrue(e.step(122))
        self.assertTrue(golem.evolved)
        self.assertEqual((golem.atk, golem.hp), (8, 8))
        self.assertEqual((big.atk, big.hp), (9, 9))
        self.assertFalse(witch.ward)

    def test_42110_normal_evolve_after_other_super(self):
        e = env()
        self._place(e, 10042110)
        a = follower("敵甲", 2, 5)
        b = follower("敵乙", 2, 5)
        e.boards[1] = [a, b]
        e.has_super_evolved = [True, False]
        self.assertTrue(e.step(117))
        self.assertEqual(sorted([a.hp, b.hp]), [1, 5])

    def test_42110_super_all_four_not_eight(self):
        e = env()
        self._place(e, 10042110)
        a = follower("敵甲", 2, 9)
        b = follower("敵乙", 2, 9)
        e.boards[1] = [a, b]
        self.assertTrue(e.step(122))
        self.assertEqual((a.hp, b.hp), (5, 5))

    def test_62110_normal_evolve_after_other_super(self):
        e = env()
        self._place(e, 10062110)
        a = follower("敵甲", 4, 3)
        b = follower("敵乙", 1, 2)
        c = follower("敵丙", 1, 5)
        e.boards[1] = [a, b, c]
        e.has_super_evolved = [True, False]
        self.assertTrue(e.step(117))
        self.assertEqual(len(e.boards[1]), 2)
        self.assertIn(c, e.boards[1])

    def test_62110_super_banishes_all_hp_le3(self):
        e = env()
        self._place(e, 10062110)
        a = follower("敵甲", 4, 3)
        b = follower("敵乙", 1, 2)
        c = follower("敵丙", 1, 5)
        e.boards[1] = [a, b, c]
        self.assertTrue(e.step(122))
        self.assertEqual(e.boards[1], [c])

    def test_52120_super_ghosts_gain_drain_not_self(self):
        e = env()
        f = self._place(e, 10052120)
        self.assertTrue(e.step(122))
        ghosts = [x for x in e.boards[0] if x.name == "怨靈"]
        self.assertEqual(len(ghosts), 2)
        for g in ghosts:
            self.assertEqual((g.atk, g.hp), (1, 1))
            self.assertTrue(g.drain)
            self.assertTrue(g._storm_rush_state()[0])
        self.assertFalse(f.drain)

    def test_52120_normal_evolve_ghosts_no_drain(self):
        e = env()
        self._place(e, 10052120)
        self.assertTrue(e.step(117))
        ghosts = [x for x in e.boards[0] if x.name == "怨靈"]
        self.assertEqual(len(ghosts), 2)
        self.assertTrue(all(not g.drain for g in ghosts))

    def test_72120_evolve_summons_one_ward_copy(self):
        e = env()
        self._place(e, 10072120)
        self.assertTrue(e.step(117))
        copies = [x for x in e.boards[0]
                  if x.name == "魔鋼騎兵"]
        self.assertEqual(len(copies), 2)
        copy_f = [x for x in copies if not x.evolved][0]
        self.assertEqual((copy_f.atk, copy_f.hp, copy_f.ward),
                         (4, 4, True))

    def test_72120_super_summons_two_ward_copies(self):
        e = env()
        self._place(e, 10072120)
        self.assertTrue(e.step(122))
        copies = [x for x in e.boards[0]
                  if x.name == "魔鋼騎兵"]
        self.assertEqual(len(copies), 3)
        fresh = [x for x in copies if not x.evolved]
        self.assertEqual(len(fresh), 2)
        for x in fresh:
            self.assertEqual((x.atk, x.hp, x.ward),
                             (4, 4, True))


if __name__ == "__main__":
    unittest.main(verbosity=2)
