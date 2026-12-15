# -*- coding: utf-8 -*-
"""線JU255B：卡包10009阿茲弗特‧破咒再臨76張主動稽核修復。

官方 CardList API cht（Lang: cht）逐張 vs compile+override：
無覆寫9張中7張 compile 語意錯誤（漏段/目標/爆能整段誤編/
期限遺失）補覆寫；深根刺客必殺對象、希硯減費期限、夷蘇
紋章名、鹿鷹獸/聖炎猛虎/神祕的創造物/人偶生成身分修正；
sim 新增 exclude_chosen（隨機未指定者）與 add_to_deck
source=destroyed_highest_cost（洗回最高費已破壞同名卡）。
"""
import copy
import json
import os
import sys
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _entries():
    path = os.path.join(ROOT, "sv_ai_v2", "effect_overrides.json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)["overrides"]


def _card_from_override(name, cost=0, atk=0, hp=0, ctype="follower"):
    hit = [e for e in _entries() if name in e["names"]]
    assert len(hit) == 1, name
    return {"name": name, "type": ctype, "cost": cost,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": copy.deepcopy(hit[0]["effects"])}, hit[0]


def _env(pp=0):
    env = SVHeadlessEnv([], [], seed=255)
    env.hands = [[], []]
    env.boards = [[], []]
    env.decks = [[], []]
    env.active = 0
    env.turn = 8
    env.cur_pp = [pp, 7]
    env.max_pp = [10, 7]
    env.hp = [20, 20]
    return env


def _has_kw(f, kw):
    kws = list(f.card_data.get("keywords") or []) + list(
        (f.card_data.get("effects_v2") or {}).get("keywords") or [])
    for _lst in ("perm_keywords", "temp_keywords",
                 "temp_keywords_opp_end", "temp_keywords_next_end"):
        kws += list(getattr(f, _lst, []) or [])
    return kw in kws or bool(getattr(f, kw, False))


def _follower(name, atk=2, hp=2, cost=1):
    return Follower(
        {"name": name, "type": "follower", "cost": cost,
         "atk": atk, "hp": hp, "keywords": [],
         "effects_v2": {"branches": [], "keywords": [],
                        "target_mode": "none"}},
        summon_sick=False)


class TestPrisonWarden(unittest.TestCase):
    """10901110 邃古的獄卒：指定6傷+隨機未指定2傷。"""

    def test_chosen_dies_random_hits_other(self):
        env = _env()
        a = _follower("A", hp=6)
        b = _follower("B", hp=5)
        c = _follower("C", hp=5)
        env.boards[1] = [a, b, c]
        card, _ = _card_from_override("邃古的獄卒", cost=6, atk=6, hp=6)
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0, chosen_opp=0)
        self.assertNotIn(a, env.boards[1])
        # 隨機2傷落在 B/C 其一，總血量少2（索引位移不誤排 B）
        self.assertEqual(b.hp + c.hp, 8)

    def test_chosen_survives_random_excludes_chosen(self):
        env = _env()
        a = _follower("A", hp=10)
        b = _follower("B", hp=5)
        env.boards[1] = [a, b]
        card, _ = _card_from_override("邃古的獄卒", cost=6, atk=6, hp=6)
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0, chosen_opp=0)
        self.assertEqual(a.hp, 4)  # 只吃指定6傷
        self.assertEqual(b.hp, 3)  # 未指定者吃隨機2傷


class TestReincarnation(unittest.TestCase):
    """10901310 輪迴轉衝：洗回最高費已破壞同名卡+抽1。"""

    def _dead(self, name, cost):
        return {"name": name, "type": "follower", "cost": cost,
                "atk": 3, "hp": 3, "keywords": [],
                "_entered_field": True,
                "effects_v2": {"branches": [], "keywords": [],
                               "target_mode": "none"}}

    def test_shuffle_highest_cost_then_draw(self):
        env = _env()
        env.destroyed_cards[0] = [self._dead("低費者", 2),
                                  self._dead("高費者", 7),
                                  self._dead("中費者", 5)]
        env.decks[0] = [{"name": "牌庫卡", "type": "follower",
                         "cost": 1, "atk": 1, "hp": 1,
                         "keywords": [], "effects_v2": {
                             "branches": [], "keywords": [],
                             "target_mode": "none"}}]
        card, _ = _card_from_override("輪迴轉衝", cost=2, ctype="spell")
        env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        names = [c["name"] for c in env.decks[0]] + \
            [c["name"] for c in env.hands[0]]
        self.assertIn("高費者", names)
        self.assertNotIn("低費者", names)
        self.assertEqual(len(env.hands[0]), 1)  # 抽1
        # 已破壞池真卡不移除
        self.assertEqual(len(env.destroyed_cards[0]), 3)

    def test_no_destroyed_only_draw(self):
        env = _env()
        env.decks[0] = [self._dead("牌庫卡", 1)]
        card, _ = _card_from_override("輪迴轉衝", cost=2, ctype="spell")
        env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(len(env.hands[0]), 1)
        self.assertEqual(env.decks[0], [])


class TestBladeAngel(unittest.TestCase):
    """10902110 劍刃天使：指定其他2張+3/+3。"""

    def test_buffs_two_others_not_self(self):
        env = _env()
        me = _follower("劍刃天使", atk=6, hp=6, cost=7)
        a, b, c = (_follower("A"), _follower("B"), _follower("C"))
        env.boards[0] = [me, a, b, c]
        card, _ = _card_from_override("劍刃天使", cost=7, atk=6, hp=6)
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0, self_follower=me)
        self.assertEqual((me.atk, me.hp), (6, 6))
        buffed = [f for f in (a, b, c) if f.atk == 5 and f.hp == 5]
        self.assertEqual(len(buffed), 2)


class TestPhalanx(unittest.TestCase):
    """10921310 堅槍方陣：1張守護／爆能6改5張守護。"""

    def test_base_one_knight_ward(self):
        env = _env(pp=0)
        card, _ = _card_from_override("堅槍方陣", cost=2, ctype="spell")
        env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(len(env.boards[0]), 1)
        self.assertTrue(env.boards[0][0].ward)

    def test_enhance_five_knights_ward(self):
        env = _env(pp=4)  # 基礎2已付，總付6
        card, _ = _card_from_override("堅槍方陣", cost=2, ctype="spell")
        env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(len(env.boards[0]), 5)
        self.assertTrue(all(f.ward for f in env.boards[0]))
        self.assertEqual(env.cur_pp[0], 0)


class TestCommander(unittest.TestCase):
    """10922120 猛戾指揮官：召2騎士／爆能7騎士+本體+3/+0突進。"""

    def test_base_two_knights_plain(self):
        env = _env(pp=0)
        me = _follower("猛戾指揮官", atk=4, hp=4, cost=5)
        env.boards[0] = [me]
        card, _ = _card_from_override("猛戾指揮官", cost=5, atk=4, hp=4)
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0, self_follower=me)
        self.assertEqual(len(env.boards[0]), 3)
        self.assertEqual((me.atk, me.hp), (4, 4))
        knights = env.boards[0][1:]
        self.assertTrue(all(f.atk == 2 and not _has_kw(f, "rush")
                            for f in knights))

    def test_enhance_buffs_knights_and_self(self):
        env = _env(pp=2)  # 基礎5已付，總付7
        me = _follower("猛戾指揮官", atk=4, hp=4, cost=5)
        env.boards[0] = [me]
        card, _ = _card_from_override("猛戾指揮官", cost=5, atk=4, hp=4)
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0, self_follower=me)
        knights = env.boards[0][1:]
        self.assertEqual(len(knights), 2)
        self.assertTrue(all(f.atk == 5 and f.hp == 2 and _has_kw(f, "rush")
                            for f in knights))
        self.assertEqual(me.atk, 7)
        self.assertTrue(_has_kw(me, "rush"))


class TestDragonButlerAndSpy(unittest.TestCase):
    def test_butler_evolve_buffs_other(self):
        env = _env()
        me = _follower("龍人執事", atk=6, hp=9, cost=8)
        a = _follower("A")
        env.boards[0] = [me, a]
        env.hp[0] = 10
        card, _ = _card_from_override("龍人執事", cost=8, atk=6, hp=9)
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0, self_follower=me)
        self.assertEqual(env.hp[0], 13)
        self.assertEqual(env.cur_pp[0], 3)
        env.execute_compiled_branches(
            card, trigger="evolve", owner=0, self_follower=me)
        self.assertEqual((a.atk, a.hp), (5, 5))
        self.assertEqual((me.atk, me.hp), (6, 9))

    def test_spy_ambush_until_opp_turn_end(self):
        _, entry = _card_from_override("紀律間諜", cost=3, atk=1, hp=4)
        act = entry["effects"]["branches"][0]["actions"][0]
        self.assertEqual(act["keyword"], "ambush")
        self.assertEqual(act["duration"], "until_opp_end_of_turn")
        env = _env()
        me = _follower("紀律間諜", atk=1, hp=4, cost=3)
        env.boards[0] = [me]
        card, _ = _card_from_override("紀律間諜", cost=3, atk=1, hp=4)
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0, self_follower=me)
        self.assertTrue(me.ambush)


class TestDeepRootAssassin(unittest.TestCase):
    """10912110 深根刺客：連擊3必殺給妖精，非本體。"""

    def _run(self, combo):
        env = _env()
        env.combo_count = [combo, 0]
        me = _follower("深根刺客", atk=2, hp=2, cost=2)
        env.boards[0] = [me]
        card, _ = _card_from_override("深根刺客", cost=2, atk=2, hp=2)
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0, self_follower=me)
        return env, me

    def test_no_combo_fairy_rush_only(self):
        env, me = self._run(1)
        self.assertEqual(len(env.hands[0]), 1)
        fairy = env.hands[0][0]
        self.assertEqual(fairy["name"], "妖精")
        self.assertIn("rush", fairy["keywords"])
        self.assertNotIn("bane", fairy["keywords"])
        self.assertFalse(me.bane)

    def test_combo_fairy_gains_bane(self):
        env, me = self._run(3)
        self.assertEqual(len(env.hands[0]), 1)
        fairy = env.hands[0][0]
        self.assertIn("bane", fairy["keywords"])
        self.assertIn("rush", fairy["keywords"])
        self.assertFalse(me.bane)


class TestGeneratedIdentity(unittest.TestCase):
    def test_hien_cost_reduce_temp_only(self):
        env = _env()
        card, _ = _card_from_override("香風的轉變‧希硯", cost=9,
                                      atk=4, hp=4)
        env.hands[0] = [card]
        env.execute_compiled_branches(
            card, trigger="hand_card_played", owner=0)
        self.assertEqual(card.get("cost_reduction_temp"), 1)
        self.assertNotIn("cost_reduction", card)

    def test_buck_summoned_copies_rush(self):
        env = _env()
        me = _follower("鹿鷹獸", atk=3, hp=4, cost=6)
        env.boards[0] = [me]
        card, _ = _card_from_override("鹿鷹獸", cost=6, atk=3, hp=4)
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0, self_follower=me)
        self.assertEqual(len(env.boards[0]), 3)
        self.assertTrue(all(_has_kw(f, "rush") for f in env.boards[0][1:]))
        # 召喚體帶印刷費用6與入場曲（回手重打用，召喚不觸發）
        for f in env.boards[0][1:]:
            self.assertEqual(f.card_data.get("cost"), 6)

    def test_hien_summoned_copy_keeps_last_words(self):
        env = _env()
        card, _ = _card_from_override("香風的轉變‧希硯", cost=9,
                                      atk=4, hp=4)
        env.execute_compiled_branches(
            card, trigger="last_words", owner=0)
        self.assertEqual(len(env.boards[0]), 1)
        copy_f = env.boards[0][0]
        self.assertEqual(copy_f.card_data.get("cost"), 9)
        triggers = [b.get("trigger") for b in
                    copy_f.card_data["effects_v2"]["branches"]]
        self.assertIn("last_words", triggers)
        self.assertIn("hand_card_played", triggers)

    def test_tiger_rush_and_artifact_ward_trait(self):
        env = _env()
        card, _ = _card_from_override("咆哮的聖堂", cost=2,
                                      ctype="amulet")
        env.execute_compiled_branches(
            card, trigger="last_words", owner=0)
        tiger = env.boards[0][0]
        self.assertEqual(tiger.name, "聖炎猛虎")
        self.assertTrue(_has_kw(tiger, "rush"))

        env2 = _env()
        card2, entry2 = _card_from_override("次元的選定", cost=6,
                                            ctype="spell")
        # 直接執行模式(2)分支
        card2["effects_v2"]["branches"] = [
            entry2["effects"]["branches"][1]]
        card2["effects_v2"]["branches"][0] = dict(
            card2["effects_v2"]["branches"][0], choose_group=0)
        env2.execute_compiled_branches(
            card2, trigger="fanfare", owner=0)
        self.assertEqual(len(env2.boards[0]), 2)
        for f in env2.boards[0]:
            self.assertTrue(f.ward)
            self.assertIn(14, f.card_data.get("tribes") or [])

    def test_puppets_trait_and_face_damage(self):
        env = _env()
        me = _follower("飛刀細線手", atk=4, hp=4, cost=6)
        # 進場觸發分支須在場上實體的 card_data 上
        card, _ = _card_from_override("飛刀細線手", cost=6, atk=4, hp=4)
        me.card_data = card
        env.boards[0] = [me]
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0, self_follower=me)
        puppets = env.boards[0][1:]
        self.assertEqual(len(puppets), 2)
        for f in puppets:
            self.assertIn(15, f.card_data.get("tribes") or [])
            branches = (f.card_data.get("effects_v2") or {}).get(
                "branches") or []
            self.assertTrue(any(
                b.get("trigger") == "opp_end_of_turn"
                for b in branches), f.name)
        # 兩張人偶進場各打臉1
        self.assertEqual(env.hp[1], 18)

    def test_emblem_name_prefix(self):
        _, entry = _card_from_override("夷蘇丹忒VS茉爾契坎妲",
                                       cost=7, atk=3, hp=3)
        act = entry["effects"]["branches"][1]["actions"][0]
        self.assertEqual(act["token_name"],
                         "紋章：夷蘇丹忒VS茉爾契坎妲")


class TestCoverage10009(unittest.TestCase):
    def test_new_entries_validate_and_coverage(self):
        from compile_effects_llm import validate_override_effects
        ids = set()
        for e in _entries():
            validate_override_effects(e["effects"],
                                      label=str(e.get("names")))
            ids.update(e.get("card_ids") or [])
        # 10009 共76張：74張有覆寫，僅大猩猩之友/岩穴之龍
        # compile 已正確（威懾／覺醒進化+潛行）
        self.assertNotIn(10911120, ids)
        self.assertNotIn(10941120, ids)
        for cid in (10901110, 10901310, 10902110, 10921310,
                    10922120, 10942120, 10962110):
            self.assertIn(cid, ids)


if __name__ == "__main__":
    unittest.main()
