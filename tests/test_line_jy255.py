# -*- coding: utf-8 -*-
"""線JY255：結晶/激奏不可自選守衛。

查證（2026-12-15）：
- 官方 Apocalypse Pact 卡包頁
  https://shadowverse-wb.com/en/cards/pack/apocalypse-pact/
  "If you're short on play points, a follower with these
  abilities can be played at a lower cost as a spell or an
  amulet instead."（PP 不足時才以替代形態打出）
- Glossary https://shadowverse.fandom.com/wiki/Glossary
  Accelerate/Crystallize 皆 "If you don't have enough play
  points to play a card, it can be played as a spell/amulet
  instead"。
即 PP 足夠打出本體時不可自選替代形態，現行 _alt_form
（PP < 本體總付預覽才回替代形態）正確，本測試鎖定之。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import ALT_FORMS, SVHeadlessEnv  # noqa: E402


def _card(cid, cost):
    return {"card_id": cid, "name": f"alt{cid}", "type": "follower",
            "cost": cost, "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"branches": [], "keywords": [],
                           "target_mode": "none"}}


def _env(pp):
    env = SVHeadlessEnv([], [], seed=255)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]; env.active = 0; env.turn = 8
    env.cur_pp = [pp, 7]; env.max_pp = [10, 7]
    env.hp = [20, 20]
    return env


class TestAltFormNotChoosable(unittest.TestCase):
    def test_all_alt_forms_none_when_pp_enough_for_body(self):
        # 指定內 10 張替代形態，PP 恰足本體費用即不可自選
        self.assertEqual(len(ALT_FORMS), 10)
        for cid, spec in ALT_FORMS.items():
            body_cost = spec[0] + 3
            env = _env(pp=body_cost)
            card = _card(cid, body_cost)
            self.assertIsNone(env._alt_form(card, 0), cid)
            env = _env(pp=body_cost + 2)
            self.assertIsNone(env._alt_form(card, 0), cid)

    def test_alt_form_only_when_pp_short(self):
        for cid, spec in ALT_FORMS.items():
            body_cost = spec[0] + 3
            env = _env(pp=body_cost - 1)
            self.assertIsNotNone(
                env._alt_form(_card(cid, body_cost), 0), cid)
            env = _env(pp=spec[0] - 1)
            self.assertIsNone(
                env._alt_form(_card(cid, body_cost), 0), cid)

    def test_crystallize_plays_body_and_pays_body_cost(self):
        env = _env(pp=4)
        env.hands[0] = [_card(10662110, 4)]  # 崇敬的塗抹者 結晶1
        self.assertTrue(env.step(0))
        self.assertEqual(env.cur_pp[0], 0)  # 付本體4，非結晶1
        self.assertEqual(len(env.boards[0]), 1)
        self.assertEqual(len(env.amulet_entities[0]), 0)

    def test_accelerate_plays_body_no_alt_effect(self):
        env = _env(pp=8)
        env.hands[0] = [_card(10844120, 8)]  # 璐米歐兒＆雅爾貞特 激奏3 ramp
        before = env.max_pp[0]
        self.assertTrue(env.step(0))
        self.assertEqual(env.cur_pp[0], 0)  # 付本體8，非激奏3
        self.assertEqual(env.max_pp[0], before)  # 無 ramp
        self.assertEqual(len(env.boards[0]), 1)


if __name__ == "__main__":
    unittest.main()
