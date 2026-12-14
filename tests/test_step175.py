# -*- coding: utf-8 -*-
"""Step175：亡者召還資格——招出者須入過場（Nai 指正）。

亡者召還（reanimate）與已破壞池複製/召喚
（copy_from_destroyed/summon_from_destroyed）只參照
「入過場後被破壞」者：入池時標記 _entered_field，讀取
端把關。僅爆牌（燒牌/捨棄/融合素材）、放逐、回手者
不具資格；葬送為召喚到戰場後破壞，屬入過場。
"""
import os
import sys
import types
import unittest

for _name in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
              "pytesseract", "keyboard", "win32gui", "win32ui",
              "win32con"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
_pydantic = types.ModuleType("pydantic")
_pydantic.BaseModel = object
_pydantic.Field = lambda *args, **kwargs: None
sys.modules.setdefault("pydantic", _pydantic)
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _act(action_type, value=0, secondary=0, **extra):
    act = {"action_type": action_type, "value": value,
           "secondary_value": secondary, "keyword": "",
           "target": ""}
    act.update(extra)
    return act


def _branch(trigger, actions, **extra):
    br = {"trigger": trigger, "condition_type": "none",
          "condition_threshold": 0, "actions": actions}
    br.update(extra)
    return br


def _card(name="卡", cost=2, atk=2, hp=2, ctype="follower",
          branches=None, **extra):
    card = {"id": name, "name": name, "type": ctype, "cost": cost,
            "atk": atk, "hp": hp, "keywords": [],
            "target": "none",
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "is_earth_sigil": False,
                           "branches": branches or []}}
    card.update(extra)
    return card


def _env():
    env = SVHeadlessEnv([], [], seed=175)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}", cost=1) for i in range(20)],
                 [_card(f"敵牌庫{i}", cost=1) for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


def _reanimate(env, n=4):
    card = _card("亡召法術", ctype="spell", branches=[
        _branch("fanfare", [_act("reanimate", n, 1)])])
    env.execute_compiled_branches(card, trigger="fanfare", owner=0)
    return [f.name for f in env.boards[0]]


class TestReanimateEnteredField(unittest.TestCase):
    def test_burned_card_not_eligible(self):
        # 爆牌：進燒牌區（Step196），不具資格。
        env = _env()
        env.hands[0] = [_card(f"手{i}", cost=1) for i in range(9)]
        env.decks[0].append(_card("燒掉的二費"))
        env._draw_cards(0, 1)
        self.assertEqual(env.graveyard[0], 0)
        self.assertEqual(env.destroyed_followers[0], [])
        self.assertEqual(
            [c["name"] for c in env.burned_cards[0]],
            ["燒掉的二費"])
        self.assertEqual(_reanimate(env), [])

    def test_discarded_and_fused_not_eligible(self):
        env = _env()
        env.hands[0] = [_card("被捨棄者")]
        env._discard_card_at(0, 0)
        self.assertEqual(_reanimate(env), [])
        env = _env()
        fuse_card = _card("融合本體", cost=3, branches=[
            _branch("fanfare", [_act("fuse", 1)])])
        env.hands[0] = [fuse_card, _card("融合素材")]
        env.execute_compiled_branches(
            fuse_card, trigger="fanfare", owner=0)
        self.assertEqual(env.destroyed_followers[0], [])
        self.assertEqual(_reanimate(env), [])

    def test_banished_and_bounced_not_eligible(self):
        # 入過場但未被破壞（放逐/回手）同樣不具資格。
        for atype in ("banish_follower", "bounce_follower"):
            env = _env()
            env.boards[0] = [Follower(_card("離場者"),
                                      summon_sick=False)]
            spell = _card("離場法術", ctype="spell", branches=[
                _branch("fanfare", [_act(
                    atype, target="chosen_opp_follower")])])
            env.execute_compiled_branches(
                spell, trigger="fanfare", owner=1)
            self.assertEqual(env.destroyed_followers[0], [])
            self.assertEqual(_reanimate(env), [])

    def test_destroyed_on_field_eligible_and_tagged(self):
        env = _env()
        env.boards[0] = [Follower(_card("戰死者", hp=1),
                                  summon_sick=False)]
        env.boards[0][0].hp = 0
        env._cleanup_dead_followers(0)
        self.assertTrue(
            env.destroyed_followers[0][0]["_entered_field"])
        self.assertTrue(
            env.destroyed_cards[0][0]["_entered_field"])
        self.assertEqual(_reanimate(env), ["戰死者"])
        # 招出複本不帶標記（重新進場，之後被破壞再標記）。
        self.assertNotIn("_entered_field",
                         env.boards[0][0].card_data)

    def test_untagged_pool_entry_not_eligible(self):
        # 讀取端把關：池中混入無入場標記者（僅爆牌/狀態
        # 匯入的墓地身分）不被拉出，即使費用層最高。
        env = _env()
        env.destroyed_followers[0] = [
            _card("未入場四費", cost=4, atk=4, hp=4),
            _card("入場二費", cost=2, _entered_field=True)]
        self.assertEqual(_reanimate(env, 4), ["入場二費"])
        env = _env()
        env.destroyed_followers[0] = [_card("未入場者")]
        self.assertEqual(_reanimate(env), [])

    def test_burial_counts_as_entered(self):
        # 葬送＝召喚到戰場後破壞，入過場，具資格；
        # 同名進場歷史亦登記。
        env = _env()
        spell = _card("葬送亡招", ctype="spell", branches=[
            _branch("fanfare", [_act("reanimate", 3, 1)],
                    condition_type="burial_rite",
                    condition_threshold=1)])
        env.hands[0] = [spell, _card("葬送素材", cost=3,
                                     atk=3, hp=3)]
        env.step(0)
        self.assertEqual([f.name for f in env.boards[0]],
                         ["葬送素材"])
        self.assertTrue(
            env.destroyed_followers[0][0]["_entered_field"])
        # 葬送進場 1 + 亡者召還招出進場 1。
        self.assertEqual(
            env.entered_name_counts[0]["葬送素材"], 2)

    def test_copy_from_destroyed_requires_entered(self):
        env = _env()
        env.destroyed_cards[0] = [_card("未入場者")]
        card = _card("複製卡", ctype="spell", branches=[
            _branch("fanfare", [_act(
                "copy_from_destroyed", 1,
                filter_type="follower")])])
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0)
        self.assertEqual(env.hands[0], [])
        env.destroyed_cards[0] = [
            _card("戰死者", _entered_field=True)]
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0)
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["戰死者"])
        self.assertNotIn("_entered_field", env.hands[0][0])


if __name__ == "__main__":
    unittest.main()
