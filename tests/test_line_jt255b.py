# -*- coding: utf-8 -*-
"""線JT255B：10007稽核修復（官方CardList API cht 2026-12-15原文）。

1 compile通用：10701110 tutor無filter_trait='‧'留class0；
10711310 shuffle2在draw2前；10743110模式外destroy
highest_atk_opp_follower；10751310 buff target_count2在draw前。
2 override：10763110障壁無條件拆分支；10724110自身進化監視
ally_evolved+event_self（sim支援）；10741310手牌+牌堆同名全
變身焦龍的午睡新action+identity 3費法術。
3 token身分批次與同名複本完整effects/cost/class/tribes/關鍵字。
python tests/test_line_jt255b.py
"""
import os
import sys
import types
import unittest

for _name in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
              "pytesseract", "keyboard", "win32gui", "win32ui",
              "win32con"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))

from compile_effects_llm import compile_card_rule_based  # noqa: E402
from effect_overrides import (  # noqa: E402
    apply_override, find_override, load_overrides)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from token_stats import TOKEN_STAT_MAP  # noqa: E402

CARDS = {
    10701110: ("純真的孩子",
               "【進化時】由自己的牌堆中抽取1張中立‧卡片。"),
    10711310: ("人格切換",
               "指定2張自己手牌中的卡片。使其返回牌堆中。"
               "由自己的牌堆中抽取2張卡片。"),
    10743110: ("龍人引導者",
               "【入場曲】指定1個【模式】並發動該能力。"
               "隨機破壞1張敵方戰場上攻擊力最高的從者卡。\n"
               "（1）使這張卡片進化。\n（2）使這張卡片獲得【潛行】。"),
    10751310: ("靈魂調音",
               "指定2張自己戰場上的從者卡。使其+0/+1。"
               "由自己的牌堆中抽取1張卡片。"),
}


def _env():
    env = SVHeadlessEnv([], [], seed=255)
    env.hands = [[], []]
    env.decks = [[], []]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [5, 5]
    env.cur_pp = [5, 5]
    return env


def _card(name="卡", cost=2, atk=2, hp=2, ctype="follower",
          branches=None, kw=None):
    return {"id": name, "name": name, "type": ctype, "cost": cost,
            "atk": atk, "hp": hp, "keywords": kw or [],
            "target": "none",
            "effects_v2": {"target_mode": "none",
                           "keywords": kw or [],
                           "branches": branches or []}}


class CompileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compiled = {}
        for cid, (name, skill) in CARDS.items():
            cls.compiled[cid] = compile_card_rule_based(
                {"card_id": cid, "name": name, "skill_text": skill,
                 "evo_skill_text": skill})

    def acts(self, cid):
        return [a for b in self.compiled[cid]["branches"]
                for a in b.get("actions", [])]

    def test_needs_false(self):
        for cid, comp in self.compiled.items():
            self.assertFalse(comp["needs_llm"], cid)

    def test_tutor_neutral_no_dot_trait(self):
        tutor = [a for a in self.acts(10701110)
                 if a["action_type"] == "tutor"]
        self.assertEqual(len(tutor), 1)
        self.assertEqual(tutor[0].get("filter_class_id"), 0)
        self.assertNotIn("filter_trait", tutor[0])

    def test_shuffle_before_draw(self):
        acts = self.compiled[10711310]["branches"][0]["actions"]
        self.assertEqual([a["action_type"] for a in acts],
                         ["shuffle_hand_to_deck", "draw"])
        self.assertEqual([a["value"] for a in acts], [2, 2])

    def test_destroy_highest_outside_modes(self):
        branches = self.compiled[10743110]["branches"]
        plain = [b for b in branches if not b.get("choose_group")]
        modes = [b for b in branches if b.get("choose_group")]
        self.assertEqual(len(plain), 1)
        self.assertEqual(len(modes), 2)
        act = plain[0]["actions"][0]
        self.assertEqual(act["action_type"], "destroy_follower")
        self.assertEqual(act["target"], "highest_atk_opp_follower")
        self.assertEqual(act.get("target_count") or 1, 1)

    def test_buff_two_before_draw(self):
        acts = self.compiled[10751310]["branches"][0]["actions"]
        self.assertEqual([a["action_type"] for a in acts],
                         ["buff_ally", "draw"])
        self.assertEqual(acts[0]["target"], "chosen_my_follower")
        self.assertEqual(acts[0].get("target_count"), 2)
        self.assertEqual((acts[0]["value"],
                          acts[0]["secondary_value"]), (0, 1))


class OverrideSimTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries = load_overrides()

    def fx(self, cid, name):
        ov = find_override({"card_id": cid, "name": name},
                           self.entries)
        self.assertIsNotNone(ov, cid)
        return ov, apply_override({}, ov)

    def test_guard_barrier_unconditional(self):
        _ov, fx = self.fx(10763110, "審理的護衛")
        fan = [b for b in fx["branches"]
               if b["trigger"] == "fanfare"]
        evo = [b for b in fan if b["condition_type"] == "threshold"]
        barrier = [b for b in fan
                   if b["condition_type"] == "none"]
        self.assertEqual([a["action_type"] for a in evo[0]["actions"]],
                         ["evolve_follower"])
        self.assertEqual(evo[0]["condition_metric"],
                         "my_amulet_count")
        self.assertEqual(barrier[0]["actions"][0]["keyword"],
                         "barrier")
        env = _env()
        card = _card("審理的護衛", 6, 4, 6, kw=["ward"])
        card["effects_v2"] = fx
        fol = Follower(card)
        env.boards[0] = [fol]
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0, self_follower=fol)
        self.assertFalse(fol.evolved)
        self.assertTrue(fol.barrier)

    def test_giru_self_evolve_only(self):
        _ov, fx = self.fx(10724110, "統音的弒滅者‧吉露塔利亞")
        watch = [b for b in fx["branches"]
                 if b["trigger"] == "ally_evolved"]
        self.assertEqual(len(watch), 1)
        self.assertTrue(watch[0].get("event_self"))
        env = _env()
        card = _card("統音的弒滅者‧吉露塔利亞", 4, 4, 4)
        card["effects_v2"] = fx
        giru = Follower(card)
        other = Follower(_card("其他"))
        env.boards[0] = [giru, other]
        env._fire_evolved_watchers(0, other)
        self.assertEqual(len(env.boards[0]), 2)
        env._fire_evolved_watchers(0, giru)
        knights = [f for f in env.boards[0]
                   if f.name == "鐵甲騎士"]
        self.assertEqual(len(knights), 2)
        self.assertTrue(all(
            f.card_data.get("class_id") == 2 for f in knights))

    def test_transform_same_name_hand_deck(self):
        _ov, fx = self.fx(10741310, "厭倦的睥睨")
        self.assertEqual(
            [a["action_type"] for a in fx["branches"][0]["actions"]],
            ["ramp", "transform_same_name_hand_deck"])
        env = _env()
        src = _card("厭倦的睥睨", 4, 0, 0, "spell")
        src["effects_v2"] = fx
        env.hands[0] = [src,
                        _card("厭倦的睥睨", 4, 0, 0, "spell"),
                        _card("別的")]
        env.decks[0] = [_card("厭倦的睥睨", 4, 0, 0, "spell"),
                        _card("厭倦的睥睨", 4, 0, 0, "spell")]
        env.hands[1] = [_card("厭倦的睥睨", 4, 0, 0, "spell")]
        env.execute_compiled_branches(src, trigger="fanfare",
                                      owner=0)
        self.assertEqual(env.max_pp[0], 6)
        self.assertEqual(env.hands[0][0]["name"], "厭倦的睥睨")
        for zone in (env.hands[0][1:], env.decks[0]):
            for c in zone:
                if c["name"] == "別的":
                    continue
                self.assertEqual(c["name"], "焦龍的午睡")
                self.assertEqual(
                    (c["type"], c["cost"], c["class_id"],
                     c["tribes"]), ("spell", 3, 4, [20]))
        self.assertEqual(env.hands[1][0]["name"], "厭倦的睥睨")
        nap = env.decks[0][0]
        self.assertEqual(
            [b["condition_type"]
             for b in nap["effects_v2"]["branches"]],
            ["none", "overflow"])


class TokenIdentityTest(unittest.TestCase):
    def test_token_class_tribes(self):
        expect = {
            "騎士": (2, [2], 0), "鐵甲騎士": (2, [2], 1),
            "妖精": (1, [5], 1), "巨翼飛龍": (4, [], 5),
            "蝙蝠": (5, [], 1), "骷髏士兵": (5, [6], 0),
            "怨靈": (5, [6], 1), "腐臭的殭屍": (5, [6], 3),
            "神祕的創造物": (7, [14], 3),
        }
        for name, (cls, tribes, cost) in expect.items():
            hit = TOKEN_STAT_MAP[name]
            self.assertEqual(
                (hit.get("class_id"), hit.get("tribes"),
                 hit.get("cost")), (cls, tribes, cost), name)
        self.assertEqual(TOKEN_STAT_MAP["神祕的創造物"]["keywords"],
                         ["ward"])
        self.assertEqual(
            (TOKEN_STAT_MAP["神祕的創造物"]["atk"],
             TOKEN_STAT_MAP["神祕的創造物"]["hp"]), (4, 5))

    def test_generated_identity(self):
        env = _env()
        expect = {
            "森林的奧祕": ("spell", 0, 1, []),
            "月影指環": ("amulet", 8, 6, [20]),
            "縮小憂慮": ("spell", 1, 1, [20]),
            "擴大惡意": ("spell", 1, 1, [20]),
            "焦龍的午睡": ("spell", 3, 4, [20]),
        }
        for name, (typ, cost, cls, tribes) in expect.items():
            gen = env._generated_card({"token_name": name})
            self.assertEqual(
                (gen["type"], gen["cost"], gen.get("class_id"),
                 gen.get("tribes")), (typ, cost, cls, tribes), name)
            self.assertTrue(gen["effects_v2"]["branches"], name)

    def test_same_name_copies_complete(self):
        expect = {
            "神事記者": (3, 3, 2, 0, [], []),
            "特別註記目標‧赫萊哈妮": (6, 1, 4, 0, [], []),
            "萬食的弒滅者‧菈菈安瑟姆":
                (6, 4, 4, 3, [20], ["light_rune"]),
            "傳播的龍人": (2, 2, 1, 4, [], ["rush"]),
            "營利的支援者": (4, 3, 2, 6, [], ["rush"]),
            "酷炫舞者": (7, 5, 4, 7, [], ["rush"]),
            "巨化熊": (8, 6, 6, 1, [], ["rush", "ward"]),
            "魅力飛怪": (3, 4, 2, 3, [], ["rush"]),
            "迷人的傑作": (8, 4, 8, 3, [], ["ward"]),
        }
        env = _env()
        for name, (cost, atk, hp, cls, tribes, kw) in \
                expect.items():
            hit = TOKEN_STAT_MAP[name]
            self.assertEqual(
                (hit["cost"], hit["atk"], hit["hp"],
                 hit.get("class_id"), hit.get("tribes"),
                 hit["keywords"]),
                (cost, atk, hp, cls, tribes, kw), name)
            self.assertTrue(
                hit["effects_v2"]["branches"], name)
            gen = env._generated_card({"token_name": name})
            self.assertEqual(
                (gen["type"], gen["cost"], gen["atk"], gen["hp"],
                 gen.get("class_id"), gen.get("tribes")),
                ("follower", cost, atk, hp, cls, tribes), name)
            self.assertTrue(gen["effects_v2"]["branches"], name)

    def test_copy_key_effects(self):
        def triggers(name):
            return [b["trigger"] for b in
                    TOKEN_STAT_MAP[name]["effects_v2"]["branches"]]
        self.assertIn("last_words", triggers("神事記者"))
        self.assertIn("super_evolve", triggers("神事記者"))
        self.assertIn("strike",
                      triggers("特別註記目標‧赫萊哈妮"))
        self.assertIn("evolve",
                      triggers("萬食的弒滅者‧菈菈安瑟姆"))
        lw = [b for b in TOKEN_STAT_MAP["營利的支援者"]
              ["effects_v2"]["branches"]
              if b["trigger"] == "last_words"]
        self.assertEqual(lw[0]["actions"][0]["action_type"], "draw")
        fan = [b for b in TOKEN_STAT_MAP["迷人的傑作"]
               ["effects_v2"]["branches"]
               if b["trigger"] == "fanfare"]
        self.assertEqual(fan[0]["actions"][0]["action_type"],
                         "dmg_all_opp")
        self.assertEqual(fan[0]["actions"][0]["value"], 6)
        self.assertEqual(fan[0]["actions"][0]["target"],
                         "all_opp_followers")


if __name__ == "__main__":
    unittest.main(verbosity=2)
