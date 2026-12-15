# -*- coding: utf-8 -*-
"""線JT255：10006 稽核修復（官方 CardList API cht 原文）。

1. 基礎段併入爆能/死靈術分支（換行/無冒號切段）；
   模式+爆能轉全部（基礎 enhance_below 選1、爆能全選）。
2. 懶散的女僕洗回+tutor 特徵、侵蝕日常具名破壞、
   平庸的製圖召喚後增益、拙劣的人偶複本進化。
3. override：古老天晶 storm、崇奉的怯懦者 self_entered、
   汙濁的聖水 act 不可重複、指定捨棄/渴命 [近似] 明標。
4. token_stats 補表（天晶的魔手 tribes、商隊猛瑪象、
   歷險魔法書、熟成的海魚、古老天刀‧沃拉萊、
   崇拜的聖騎士、愚劣的兵器複本 effects）。
未修（機制/契約缺口）：信仰開局實體、結晶/激奏替代
出牌形態、渴命的破壞者開放無目標（mask 無 optional
target 欄位）。
"""
import copy, json, os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from compile_effects_llm import compile_with_local_heuristic  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from token_stats import lookup_token  # noqa: E402

TEXTS = {
    10621310: ("授予天劍", 5, "spell",
               "召喚3張『勇烈的士兵』到自己的戰場上。\n"
               "【爆能強化_7】使其+2/+2。"),
    10623110: ("苛烈的參謀", 4, "follower",
               "【入場曲】指定1張敵方戰場上的從者卡。將其破壞。\n"
               "【爆能強化_6】回復自己的PP 3點。"
               "增加1張『勇烈的士兵』到自己的手牌中。"),
    10651310: ("授予天眼", 3, "spell",
               "由自己的牌堆中抽取2張卡片。"
               "【死靈術_4】回復自己的主戰者2點生命值。"),
    10623310: ("淒烈的天劍", 1, "spell",
               "指定1個【模式】並發動該能力。\n"
               "（1）由自己的牌堆中抽取1張卡片。\n"
               "（2）隨機給予1張敵方戰場上的從者卡3點傷害。\n"
               "【爆能強化_3】由原本的指定1個轉變為全部。"),
    10633310: ("魔戀的天晶", 4, "spell",
               "指定1個【模式】並發動該能力。\n"
               "（1）召喚1張『天晶的魔手』到自己的戰場上。"
               "使其+1/+0並獲得【疾馳】。\n"
               "（2）召喚2張『天晶的魔手』到自己的戰場上。"
               "使其+1/+0。\n"
               "【爆能強化_6】由原本的指定1個轉變為全部。"),
    10621120: ("懶散的女僕", 4, "follower",
               "【入場曲】指定1張自己手牌中的卡片。使其返回牌堆中。"
               "由自己的牌堆中抽取2張皇家護衛‧從者卡。"),
    10632310: ("侵蝕日常", 1, "spell",
               "指定1張自己戰場上的『天晶的魔手』。將其破壞。"
               "由自己的牌堆中抽取2張卡片。"),
    10672310: ("平庸的製圖", 6, "spell",
               "召喚1張『愚劣的兵器』與1張『粗劣的玩具』與"
               "1張『拙劣的人偶』到自己的戰場上。使其+0/+1。"),
    10672110: ("拙劣的人偶", 5, "follower",
               "【入場曲】召喚1張『拙劣的人偶』到自己的戰場上。"
               "使其與這張卡片進化。"),
}


def _compiled(cid):
    name, cost, ctype, text = TEXTS[cid]
    out = compile_with_local_heuristic(text, card_name=name)
    return {"name": name, "type": ctype, "cost": cost,
            "atk": 2 if ctype == "follower" else 0,
            "hp": 1 if ctype == "follower" else 0,
            "keywords": [], "effects_v2": out}, out


def _env(pp=0):
    env = SVHeadlessEnv([], [], seed=255)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]
    env.active = 0; env.turn = 8
    env.cur_pp = [pp, 7]; env.max_pp = [10, 7]
    env.hp = [20, 20]
    return env


def _follower(name, atk=2, hp=2, cost=2, **kw):
    card = {"name": name, "type": "follower", "cost": cost,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"branches": [], "keywords": [],
                           "target_mode": "none"}}
    card.update(kw)
    return Follower(card, summon_sick=False)


def _deck_card(name, cost=2, class_id=2):
    return {"name": name, "type": "follower", "cost": cost,
            "atk": 2, "hp": 2, "keywords": [],
            "class_id": class_id, "raw_class": class_id,
            "effects_v2": {"branches": [], "keywords": [],
                           "target_mode": "none"}}


def _override(cid):
    path = os.path.join(ROOT, "sv_ai_v2", "effect_overrides.json")
    entries = json.load(open(path, encoding="utf-8"))["overrides"]
    hit = [e for e in entries if cid in e.get("card_ids", [])]
    assert len(hit) == 1, cid
    return hit[0]


class TestBaseNotMergedIntoCondition(unittest.TestCase):
    def test_compile_branches(self):
        _, out = _compiled(10621310)
        self.assertEqual(
            [(b["condition_type"], b["condition_threshold"])
             for b in out["branches"]],
            [("none", 0), ("enhance", 7)])
        self.assertEqual(out["branches"][0]["actions"][0]
                         ["secondary_value"], 3)
        buff = out["branches"][1]["actions"][0]
        self.assertEqual((buff["target"], buff["value"],
                          buff["secondary_value"]),
                         ("just_summoned", 2, 2))
        _, out = _compiled(10623110)
        self.assertEqual(
            [(b["condition_type"], b["condition_threshold"])
             for b in out["branches"]],
            [("none", 0), ("enhance", 6)])
        self.assertEqual(out["target_mode"], "opp_follower")
        self.assertEqual(
            [a["action_type"] for a in out["branches"][1]["actions"]],
            ["restore_pp", "add_to_hand"])
        _, out = _compiled(10651310)
        self.assertEqual(
            [(b["condition_type"], b["condition_threshold"])
             for b in out["branches"]],
            [("none", 0), ("necromancy", 4)])

    def test_grant_sword_unenhanced_and_enhanced(self):
        card, _ = _compiled(10621310)
        env = _env(pp=0)
        env.execute_compiled_branches(card, "fanfare", owner=0)
        self.assertEqual([(f.atk, f.hp) for f in env.boards[0]],
                         [(2, 2)] * 3)
        card, _ = _compiled(10621310)
        env = _env(pp=2)
        env.execute_compiled_branches(card, "fanfare", owner=0)
        self.assertEqual([(f.atk, f.hp) for f in env.boards[0]],
                         [(4, 4)] * 3)
        self.assertEqual(env.cur_pp[0], 0)

    def test_staff_officer_base_destroy_always(self):
        for pp, enhanced in ((0, False), (2, True)):
            card, _ = _compiled(10623110)
            env = _env(pp=pp)
            env.boards[1] = [_follower("敵從者")]
            env.execute_compiled_branches(
                card, "fanfare", owner=0, chosen_opp=0)
            self.assertEqual(env.boards[1], [])
            if enhanced:
                self.assertEqual(env.cur_pp[0], 3)
                self.assertEqual([c["name"] for c in env.hands[0]],
                                 ["勇烈的士兵"])
            else:
                self.assertEqual(env.hands[0], [])

    def test_grant_eye_draw_always_heal_necromancy_only(self):
        for grave, hp in ((0, 18), (4, 20)):
            card, _ = _compiled(10651310)
            env = _env()
            env.hp[0] = 18
            env.graveyard[0] = grave
            env.decks[0] = [_deck_card("牌A"), _deck_card("牌B")]
            env.execute_compiled_branches(card, "fanfare", owner=0)
            self.assertEqual(len(env.hands[0]), 2)
            self.assertEqual(env.hp[0], hp)
            self.assertEqual(env.graveyard[0], 0)


class TestModeEnhanceAll(unittest.TestCase):
    def test_compile_groups(self):
        for cid, tier in ((10623310, 3), (10633310, 6)):
            _, out = _compiled(cid)
            self.assertFalse(out["needs_llm"], out)
            base = [b for b in out["branches"]
                    if b["condition_type"] == "enhance_below"]
            enh = [b for b in out["branches"]
                   if b["condition_type"] == "enhance"]
            self.assertEqual(len(base), 2)
            self.assertEqual(len(enh), 2)
            self.assertTrue(all(
                b["condition_threshold"] == tier
                and b["choose_pick"] == 1 for b in base))
            self.assertTrue(all(
                b["condition_threshold"] == tier
                and b["choose_pick"] == 2 for b in enh))
            self.assertNotEqual(base[0]["choose_group"],
                                enh[0]["choose_group"])

    def test_fierce_sword_one_or_all(self):
        card, _ = _compiled(10623310)
        env = _env(pp=0)
        env.boards[1] = [_follower("敵從者", hp=5)]
        env.decks[0] = [_deck_card("牌A")]
        env.execute_compiled_branches(card, "fanfare", owner=0)
        self.assertEqual(
            (len(env.hands[0]) == 1) + (env.boards[1][0].hp == 2), 1)
        card, _ = _compiled(10623310)
        env = _env(pp=2)
        env.boards[1] = [_follower("敵從者", hp=5)]
        env.decks[0] = [_deck_card("牌A")]
        env.execute_compiled_branches(card, "fanfare", owner=0)
        self.assertEqual(len(env.hands[0]), 1)
        self.assertEqual(env.boards[1][0].hp, 2)

    def test_demon_crystal_modes_and_storm(self):
        _, out = _compiled(10633310)
        mode1 = out["branches"][0]["actions"]
        self.assertEqual([a["action_type"] for a in mode1],
                         ["summon_follower", "buff_ally",
                          "gain_keyword"])
        self.assertEqual(mode1[1]["target"], "just_summoned")
        self.assertEqual((mode1[2]["keyword"], mode1[2]["target"]),
                         ("storm", "just_summoned"))
        mode2 = out["branches"][1]["actions"]
        self.assertEqual(mode2[0]["secondary_value"], 2)
        self.assertEqual(mode2[1]["target"], "just_summoned")
        card, _ = _compiled(10633310)
        env = _env(pp=2)
        env.execute_compiled_branches(card, "fanfare", owner=0)
        self.assertEqual([f.atk for f in env.boards[0]], [2, 2, 2])
        self.assertTrue(env.boards[0][0].can_face)
        self.assertFalse(env.boards[0][1].can_face)
        self.assertTrue(env.boards[0][1].can_attack)


class TestMaidErosionSketchPuppet(unittest.TestCase):
    def test_lazy_maid_shuffle_and_tutor(self):
        _, out = _compiled(10621120)
        acts = out["branches"][0]["actions"]
        self.assertEqual([a["action_type"] for a in acts],
                         ["shuffle_hand_to_deck", "tutor"])
        self.assertEqual(acts[0]["value"], 1)
        self.assertNotIn("filter_trait", acts[1])
        self.assertEqual(acts[1]["filter_class_id"], 2)
        self.assertEqual(acts[1]["filter_type"], "follower")
        card, _ = _compiled(10621120)
        env = _env()
        env.hands[0] = [_deck_card("高費卡", cost=9),
                        _deck_card("低費卡", cost=1)]
        env.decks[0] = [_deck_card("皇家A"), _deck_card("皇家B"),
                        _deck_card("巫師卡", class_id=3)]
        env.execute_compiled_branches(card, "fanfare", owner=0)
        self.assertIn("高費卡", [c["name"] for c in env.decks[0]])
        self.assertEqual(sorted(c["name"] for c in env.hands[0]),
                         ["低費卡", "皇家A", "皇家B"])

    def test_erosion_destroy_named_then_draw(self):
        _, out = _compiled(10632310)
        self.assertEqual(out["target_mode"], "my_follower")
        acts = out["branches"][0]["actions"]
        self.assertEqual([a["action_type"] for a in acts],
                         ["destroy_follower", "draw"])
        self.assertEqual(acts[0]["target"], "chosen_my_follower")
        self.assertEqual(acts[0]["filter_name"], "天晶的魔手")
        card, _ = _compiled(10632310)
        env = _env()
        env.boards[0] = [_follower("天晶的魔手", atk=1, hp=1),
                         _follower("其他從者")]
        env.decks[0] = [_deck_card("牌A"), _deck_card("牌B")]
        env.execute_compiled_branches(
            card, "fanfare", owner=0, chosen_my=0)
        self.assertEqual([f.name for f in env.boards[0]],
                         ["其他從者"])
        self.assertEqual(len(env.hands[0]), 2)

    def test_sketch_buffs_all_summoned(self):
        _, out = _compiled(10672310)
        acts = out["branches"][0]["actions"]
        self.assertEqual(acts[-1]["action_type"], "buff_ally")
        self.assertEqual((acts[-1]["value"],
                          acts[-1]["secondary_value"]), (0, 1))
        self.assertEqual(acts[-1]["target"], "just_summoned_all")
        card, _ = _compiled(10672310)
        env = _env()
        env.execute_compiled_branches(card, "fanfare", owner=0)
        self.assertEqual([(f.name, f.atk, f.hp)
                          for f in env.boards[0]],
                         [("愚劣的兵器", 3, 5),
                          ("粗劣的玩具", 1, 4),
                          ("拙劣的人偶", 2, 2)])

    def test_puppet_copy_also_evolves(self):
        _, out = _compiled(10672110)
        acts = out["branches"][0]["actions"]
        self.assertEqual(
            [(a["action_type"], a.get("target")) for a in acts],
            [("summon_follower", None),
             ("evolve_follower", "just_summoned"),
             ("evolve_follower", "self")])
        card, _ = _compiled(10672110)
        env = _env()
        me = _follower("拙劣的人偶", atk=2, hp=1, cost=5)
        env.boards[0] = [me]
        env.execute_compiled_branches(
            card, "fanfare", owner=0, self_follower=me)
        self.assertEqual(len(env.boards[0]), 2)
        self.assertTrue(all(f.evolved for f in env.boards[0]))
        self.assertEqual([(f.atk, f.hp) for f in env.boards[0]],
                         [(4, 3), (4, 3)])


class TestOverrides(unittest.TestCase):
    def test_ancient_crystal_storm(self):
        entry = _override(10634120)
        gain = [a for b in entry["effects"]["branches"]
                for a in b["actions"]
                if a["action_type"] == "gain_keyword"]
        self.assertEqual([(a["keyword"], a["target"]) for a in gain],
                         [("storm", "just_summoned")])
        card = {"name": "古老天晶‧卡邇基登斯拉", "type": "follower",
                "cost": 10, "atk": 5, "hp": 5, "keywords": [],
                "effects_v2": copy.deepcopy(entry["effects"])}
        env = _env()
        env.execute_compiled_branches(card, "fanfare", owner=0)
        self.assertEqual(len(env.boards[0]), 2)
        self.assertTrue(all(f.can_face for f in env.boards[0]))

    def test_coward_self_entered(self):
        entry = _override(10661110)
        self.assertEqual(
            [b["trigger"] for b in entry["effects"]["branches"]],
            ["self_entered"])
        card = {"name": "崇奉的怯懦者", "type": "follower",
                "cost": 5, "atk": 4, "hp": 5,
                "keywords": ["bane", "ward"],
                "effects_v2": copy.deepcopy(entry["effects"])}
        env = _env(); env.hp[0] = 18
        env.execute_compiled_branches(card, "fanfare", owner=0)
        self.assertEqual(env.hp[0], 18)
        env.execute_compiled_branches(card, "self_entered", owner=0)
        self.assertEqual(env.hp[0], 20)

    def test_tainted_water_act_not_repeatable(self):
        entry = _override(10661210)
        act = [b for b in entry["effects"]["branches"]
               if b["trigger"] == "act"]
        self.assertEqual(len(act), 1)
        self.assertEqual(act[0]["act_cost"], 1)
        self.assertFalse(act[0]["act_repeatable"])

    def test_discard_and_thirst_notes_marked_approx(self):
        for cid in (10642110, 10642310, 10643110):  # JW255 渴命已解除近似
            notes = _override(cid)["reading_notes"]
            self.assertIn("[近似]", notes, cid)
            self.assertIn("指定", notes, cid)
        self.assertNotIn("隨機捨棄",
                         _override(10642110)["reading_notes"])
        self.assertIn("optional_target",
                      _override(10653110)["reading_notes"])


class TestTokenStats(unittest.TestCase):
    def test_lookup_values(self):
        devil = lookup_token("天晶的魔手")
        self.assertEqual(devil["tribes"], [19])
        mammoth = lookup_token("商隊猛瑪象")
        self.assertEqual((mammoth["cost"], mammoth["atk"],
                          mammoth["hp"]), (7, 10, 10))
        book = lookup_token("歷險魔法書")
        self.assertEqual((book["cost"], book["atk"], book["hp"],
                          book["keywords"]), (3, 3, 3, ["rush"]))
        self.assertEqual(
            book["effects_v2"]["branches"][0]["actions"][0]
            ["action_type"], "spellboost_hand")
        fish = lookup_token("熟成的海魚")
        self.assertEqual((fish["cost"], fish["atk"], fish["hp"]),
                         (2, 2, 2))
        heal = fish["effects_v2"]["branches"][0]
        self.assertEqual(heal["trigger"], "last_words")
        self.assertEqual(heal["actions"][0]["value"], 1)
        blade = lookup_token("古老天刀‧沃拉萊")
        self.assertEqual((blade["cost"], blade["atk"], blade["hp"],
                          blade["keywords"], blade["tribes"]),
                         (2, 0, 2, ["bane"], [19]))
        self.assertEqual(
            [b["trigger"] for b in blade["effects_v2"]["branches"]],
            ["discarded", "evolve", "super_evolve"])
        paladin = lookup_token("崇拜的聖騎士")
        self.assertEqual((paladin["cost"], paladin["atk"],
                          paladin["hp"]), (6, 2, 4))
        self.assertEqual(paladin["keywords"],
                         ["bane", "light_rune"])
        self.assertEqual(
            paladin["effects_v2"]["branches"][0]["trigger"],
            "evolve")
        weapon = lookup_token("愚劣的兵器")
        self.assertEqual((weapon["cost"], weapon["keywords"]),
                         (8, []))
        self.assertEqual(
            [b["trigger"] for b in weapon["effects_v2"]["branches"]],
            ["end_of_turn", "evolve"])

    def test_summoned_copies_carry_effects(self):
        for name, cost in (("歷險魔法書", 3), ("熟成的海魚", 2),
                           ("崇拜的聖騎士", 6), ("愚劣的兵器", 8),
                           ("商隊猛瑪象", 7)):
            card = {"name": "召喚測試", "type": "spell", "cost": 0,
                    "atk": 0, "hp": 0, "keywords": [],
                    "effects_v2": {
                        "target_mode": "none", "keywords": [],
                        "branches": [{
                            "trigger": "fanfare",
                            "condition_type": "none",
                            "actions": [{
                                "action_type": "summon_follower",
                                "token_name": name,
                                "secondary_value": 1,
                                "value": 0, "side": "my"}]}]}}
            env = _env()
            env.execute_compiled_branches(card, "fanfare", owner=0)
            self.assertEqual(len(env.boards[0]), 1, name)
            tpl = env.boards[0][0].card_data
            self.assertEqual(tpl.get("cost"), cost, name)
            if name != "商隊猛瑪象":
                self.assertTrue(
                    tpl["effects_v2"]["branches"], name)

    def test_fish_last_words_and_weapon_end_of_turn(self):
        fish = lookup_token("熟成的海魚")
        card = {"name": "熟成的海魚", "type": "follower", "cost": 2,
                "atk": 2, "hp": 2, "keywords": [],
                "effects_v2": copy.deepcopy(fish["effects_v2"])}
        env = _env(); env.hp[0] = 19
        env.execute_compiled_branches(card, "last_words", owner=0)
        self.assertEqual(env.hp[0], 20)
        weapon = lookup_token("愚劣的兵器")
        card = {"name": "愚劣的兵器", "type": "follower", "cost": 8,
                "atk": 3, "hp": 4, "keywords": [],
                "effects_v2": copy.deepcopy(weapon["effects_v2"])}
        env = _env()
        env.boards[1] = [_follower("敵A", hp=5),
                         _follower("敵B", hp=5)]
        env.execute_compiled_branches(card, "end_of_turn", owner=0)
        self.assertEqual(
            sum(5 - f.hp for f in env.boards[1]), 3)


if __name__ == "__main__":
    unittest.main()
