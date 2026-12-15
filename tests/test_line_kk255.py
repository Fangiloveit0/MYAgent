# -*- coding: utf-8 -*-
"""線KK255：結晶護符謝幕曲洩漏進本體，月兔妖無限重生。

Nai 2026-12-15 回放 84-87 步：奇蹟的月兔妖 2/1 連續攻擊
鐵甲騎士 3/5 守護四次，騎士血 5→3→1→死亡，每步連攜+1
墓地+1，月兔妖始終存活。

卡文查證：奇蹟的月兔妖 10962120，3費 2/1，疾馳＋結晶1
（倒數3、謝幕曲召喚月兔妖、策動1倒數-1），無多次攻擊/
攻擊免傷（GameWith JP shadowverse-wb/573818、Game8
shadowverse-beyond/699451）。

根因三層：
1. compile：結晶標頭段被 pending_cond 抑制，但倒數段把
   pending 消耗掉，後續謝幕曲召喚自己段變無條件編入本體。
2. sim summon_follower 同名複製（線JS3）：結晶護符謝幕曲
   召喚本體時來源 effects_v2 已換替代分支，整份複製使
   本體繼承護符謝幕曲，死亡再召喚自己（疾馳可再攻）。
3. sim _generated_card 同名複製同型風險。
修：compile 替代標頭後整段尾巴強制 unsupported；sim 兩處
alt_form 來源不複製替代 effects，改以覆寫本體為準。
"""
import copy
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
from compile_effects_llm import compile_with_local_heuristic as C  # noqa: E402
from module_2_simulator import ALT_FORMS, Follower, SVHeadlessEnv  # noqa: E402

RABBIT_TEXT = ("【疾馳】\n結晶 1\n【倒數_3】\n"
               "【謝幕曲】召喚1張「奇蹟的月兔妖」到自己的戰場上。\n"
               "---\n【策動】消費1點PP使這張卡片的倒數回合數-1。")


def _env():
    env = SVHeadlessEnv([], [], seed=255)
    env.hands = [[], []]
    env.decks = [[], []]
    env.boards = [[], []]
    env.active = 0
    env.turn = 9
    env.cur_pp = [9, 9]
    env.max_pp = [9, 9]
    env.hp = [19, 8]
    return env


def _crystallized_rabbit():
    """結晶形態打出後的護符 dict（比照 step() 替代形態換裝）。"""
    _cost, _kind, _cd, _br = ALT_FORMS[10962120]
    return {"card_id": 10962120, "name": "奇蹟的月兔妖",
            "type": "amulet", "cost": _cost, "original_cost": 3,
            "atk": 0, "hp": 0, "countdown": _cd,
            "alt_form": _kind, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "countdown": _cd,
                           "branches": copy.deepcopy(_br)}}


class TestCompileAltTail(unittest.TestCase):
    def test_crystallize_tail_not_compiled_into_body(self):
        r = C(RABBIT_TEXT, "奇蹟的月兔妖", "follower")
        self.assertIn("storm", r["keywords"])
        for b in r["branches"]:
            self.assertEqual(b["condition_type"], "unsupported", b)

    def test_accelerate_tail_suppressed_body_kept(self):
        r = C("【入場曲】抽1張卡片。\n激奏 1\n"
              "對1個敵方從者造成2點傷害。", "測試", "follower")
        got = [(b["trigger"], b["condition_type"])
               for b in r["branches"]]
        self.assertEqual(got, [("fanfare", "none"),
                               ("fanfare", "unsupported")])

    def test_body_last_words_before_crystallize_kept(self):
        # 淵底上校型：本體合法謝幕曲在結晶標頭前，不得誤刪；
        # 結晶尾段謝幕曲召喚自己須抑制。
        r = C("【謝幕曲】破壞1個敵方從者。\n結晶 2\n【倒數_4】\n"
              "【謝幕曲】召喚1張「淵底上校」到自己的戰場上。",
              "淵底上校", "follower")
        got = [(b["trigger"], b["condition_type"],
                [a["action_type"] for a in b["actions"]])
               for b in r["branches"]]
        self.assertEqual(got[0], ("last_words", "none",
                                  ["destroy_opp_follower"]))
        self.assertEqual(got[1][1], "unsupported")


class TestCrystallizeSummonBody(unittest.TestCase):
    def test_summoned_rabbit_has_no_amulet_last_words(self):
        env = _env()
        env.execute_compiled_branches(
            _crystallized_rabbit(), trigger="last_words", owner=0)
        self.assertEqual(len(env.boards[0]), 1)
        rabbit = env.boards[0][0]
        self.assertEqual((rabbit.atk, rabbit.hp), (2, 1))
        self.assertIn("storm",
                      rabbit.card_data.get("keywords") or [])
        self.assertEqual(rabbit.card_data.get("cost"), 3)
        self.assertEqual(rabbit.card_data.get("type"), "follower")
        branches = (rabbit.card_data.get("effects_v2") or {}
                    ).get("branches") or []
        self.assertEqual(branches, [])

    def test_rabbit_attacks_knight_dies_once_no_respawn(self):
        # 重現 Nai 回放：月兔妖 2/1 攻鐵甲騎士 3/5 守護，
        # 應只死一次、騎士剩 3 血，不得重生連攻。
        env = _env()
        env.execute_compiled_branches(
            _crystallized_rabbit(), trigger="last_words", owner=0)
        knight = Follower(
            {"name": "鐵甲騎士", "type": "follower", "cost": 3,
             "atk": 3, "hp": 5, "keywords": ["ward"]},
            summon_sick=False)
        env.boards[1] = [knight]
        grave0 = env.graveyard[0]
        rally0 = env.rally_count[0]
        self.assertEqual(env.get_legal_mask()[128], 1.0)
        env.step(128)  # 攻擊者0 → 敵從者0
        self.assertEqual(env.boards[0], [])
        self.assertEqual(knight.hp, 3)
        self.assertEqual(env.graveyard[0], grave0 + 1)
        self.assertEqual(env.rally_count[0], rally0)


if __name__ == "__main__":
    unittest.main()
