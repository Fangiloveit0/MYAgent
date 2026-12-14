# -*- coding: utf-8 -*-
"""Step74C：Gemini 審查模擬器修正（護符佔格/partial 抑制/奧義進手）。"""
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


def _act(action_type, value=0, **extra):
    act = {"action_type": action_type, "value": value,
           "secondary_value": 0, "keyword": "", "target": ""}
    act.update(extra)
    return act


def _branch(trigger, actions, **extra):
    br = {"trigger": trigger, "condition_type": "none",
          "condition_threshold": 0, "actions": actions}
    br.update(extra)
    return br


def _card(name="卡", cost=1, atk=2, hp=2, ctype="follower",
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
    env = SVHeadlessEnv([], [], seed=74)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}") for i in range(10)],
                 [_card(f"敵牌庫{i}") for i in range(10)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


class TestAmuletSlot(unittest.TestCase):
    def test_amulet_occupies_board_slot(self):
        env = _env()
        env.boards[0] = [Follower(_card(f"怪{i}")) for i in range(4)]
        amulet = _card("倒數符", ctype="amulet", atk=0, hp=0)
        env.hands[0] = [amulet]
        self.assertTrue(env.step(0))
        self.assertEqual(len(env.amulet_entities[0]), 1)
        # 4 從者 + 1 護符 = 滿場：從者不可再打出
        env.hands[0] = [_card("新怪")]
        mask = env.get_legal_mask()
        self.assertEqual(mask[0], 0.0)

    def test_summon_blocked_by_amulet_slot(self):
        env = _env()
        env.boards[0] = [Follower(_card(f"怪{i}")) for i in range(4)]
        env.amulet_entities[0] = [{"card": _card("符", ctype="amulet"),
                                   "countdown": None}]
        env.amulet_count[0] = 1
        card = _card("召喚者", branches=[_branch(
            "fanfare", [_act("summon_follower", 2, secondary_value=2)])])
        env.hands[0] = [card]
        mask = env.get_legal_mask()
        self.assertEqual(mask[0], 0.0)  # 滿場連本體都不可打


class TestPartialSuppression(unittest.TestCase):
    def test_partial_cost_branch_suppressed(self):
        env = _env()
        env.hands[0] = [_card("手牌A"), _card("手牌B")]
        card = _card("代價卡", branches=[_branch(
            "fanfare", [_act("discard_hand", 2)], partial=True)])
        env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(len(env.hands[0]), 2)

    def test_partial_pure_gain_still_executes(self):
        env = _env()
        card = _card("收益卡", branches=[_branch(
            "fanfare", [_act("draw", 1)], partial=True)])
        env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(len(env.hands[0]), 1)

    def test_partial_choose_group_suppressed(self):
        env = _env()
        card = _card("選擇卡", branches=[
            _branch("fanfare", [_act("draw", 2)],
                    choose_group=1, partial=True),
            _branch("fanfare", [_act("heal", 3)],
                    choose_group=1, partial=True)])
        env.hp[0] = 10
        env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(len(env.hands[0]), 0)
        self.assertEqual(env.hp[0], 10)


class TestSkyboundHandEntry(unittest.TestCase):
    def test_late_draw_not_instantly_charged(self):
        env = _env()
        env.turn = 9
        env.evolve_count = [3, 0]
        env._draw_cards(0, 1)
        drawn = env.hands[0][0]
        # 官方：計數=目前回合數+在手期間進化次數。
        # 第9回合神抽、進手前已進化3次不計，計數=9。
        self.assertEqual(
            env._metric("skybound_count", 0, drawn), 9)
        env.turn = 12
        self.assertEqual(
            env._metric("skybound_count", 0, drawn), 12)
        env.evolve_count = [5, 0]
        self.assertEqual(
            env._metric("skybound_count", 0, drawn), 14)

    def test_unstamped_card_falls_back_global(self):
        env = _env()
        env.turn = 9
        env.evolve_count = [3, 0]
        self.assertEqual(
            env._metric("skybound_count", 0, _card("舊卡")), 12)

    def test_opening_hand_stamped(self):
        deck = [_card(f"卡{i}", cost=2) for i in range(40)]
        env = SVHeadlessEnv(list(deck), list(deck), seed=1)
        for side in (0, 1):
            for c in env.hands[side]:
                self.assertIn("_skybound_base", c)


class TestAuditFixes(unittest.TestCase):
    def test_summon_from_deck_raw_class_filter(self):
        env = _env()
        target = _card("皇家怪", cost=2)
        target["raw_class"] = 2
        for k in ("class_id", "clan", "class"):
            target.pop(k, None)
        env.decks[0] = [target]
        card = _card("拉怪", branches=[_branch(
            "fanfare", [_act("summon_from_deck", 1,
                             filter_class_id=2)])])
        env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual([f.name for f in env.boards[0]], ["皇家怪"])

    def test_enhance_diff_paid_once(self):
        env = _env()
        env.cur_pp[0] = 10
        card = _card("爆能", cost=3, branches=[
            _branch("fanfare", [_act("draw", 1)],
                    condition_type="enhance", condition_threshold=6),
            _branch("fanfare", [_act("heal", 1)],
                    condition_type="enhance", condition_threshold=6)])
        env.hp[0] = 10
        env.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(env.cur_pp[0], 7)  # 差額 3 只扣一次

    def test_static_cost_ignores_last_words(self):
        env = _env()
        card = _card("亡語減費", cost=5, branches=[_branch(
            "last_words", [_act("cost_reduce_self", 3)])])
        self.assertEqual(env._effective_cost(card), 5)


class TestCombatAudit(unittest.TestCase):
    def test_ghost_combat_aborted(self):
        env = _env()
        attacker = Follower(_card("攻擊者", atk=3, hp=5, branches=[
            _branch("strike", [_act(
                "bounce_follower", target="chosen_opp_follower")])]),
            summon_sick=False)
        defender = Follower(_card("守方", atk=4, hp=5),
                            summon_sick=False)
        env.boards = [[attacker], [defender]]
        env.step(127 + 1)  # 攻擊守方
        self.assertEqual(attacker.hp, 5)  # 無幽靈反擊
        self.assertEqual(defender.hp, 5)
        self.assertEqual(env.hands[1][0]["name"], "守方")

    def test_evolve_does_not_refresh_attack(self):
        env = _env()
        f = Follower(_card("打臉者", atk=2, hp=2), summon_sick=False)
        env.boards[0] = [f]
        env.ep[0] = 2
        env.step(127)  # 打臉
        env.step(117)  # 進化
        self.assertFalse(f.can_attack)

    def test_seed_deterministic_opening(self):
        deck = [_card(f"卡{i}", cost=i % 5) for i in range(40)]
        a = SVHeadlessEnv(list(deck), list(deck), seed=123)
        b = SVHeadlessEnv(list(deck), list(deck), seed=123)
        self.assertEqual([c["name"] for c in a.hands[0]],
                         [c["name"] for c in b.hands[0]])


if __name__ == "__main__":
    unittest.main()
