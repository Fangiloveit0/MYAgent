# -*- coding: utf-8 -*-
"""Step111 C 組：進化／超進化稽核新增測試（未跑，待協調員整合後執行）。

官方規則依據：
- 官網 https://shadowverse-wb.com/en/system/cardbattle/battle/
  「when enemy followers are destroyed by a super-evolved follower,
  the enemy leader also takes 1 damage」
- shadowverse.gg https://shadowverse.gg/keywords/
  「Whenever this follower attacks and destroys an enemy follower
  (either with the attack itself or an ability), deal 1 damage」
- 10654110 官方卡片原文「1 回合中可進行 3 次攻擊」（Step 101 已核對）

對應修復：PATCH_C.md C-1（追擊 1 傷漏發）、C-2（先攻後超進化拿不到剩餘次數）。
執行：python3 tests/test_step111_c.py（在 step111/ 目錄下）。
本檔沿用 test_step75.py / test_step103_a1.py 的 helper 寫法。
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


def _card(name="卡", atk=2, hp=2, branches=None, **extra):
    card = {"id": name, "name": name, "type": "follower", "cost": 1,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}
    card.update(extra)
    return card


def _br(trigger, atype, value, **extra):
    br = {"trigger": trigger, "condition_type": "none",
          "condition_threshold": 0,
          "actions": [{"action_type": atype, "value": value,
                       "secondary_value": 0, "keyword": "",
                       "target": extra.pop("target", "")}]}
    br.update(extra)
    return br


def _env(turn=7):
    env = SVHeadlessEnv([], [], seed=111)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}") for i in range(10)],
                 [_card(f"敵牌庫{i}") for i in range(10)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = turn
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


# 10654110 枯渴的神魔‧阿爾梅斯（同 test_step103_a1.py DRAFT）
DRAFT_ALMES_EFFECTS = {
    "branches": [
        {"actions": [{"action_type": "destroy_follower",
                      "target": "entered_follower"}],
         "condition_type": "none", "trigger": "clash"},
        {"actions": [{"action_type": "gain_keyword",
                      "duration": "until_end_of_turn",
                      "keyword": "triple_attack", "target": "self"}],
         "condition_type": "none", "trigger": "super_evolve"}],
    "cannot_be_destroyed_by_effects": True,
    "evo_keywords": [],
    "keywords": ["light_rune"],
    "light_rune": True,
    "target_mode": "none"}


def _almes(atk=5, hp=5):
    card = _card("枯渴的神魔‧阿爾梅斯", atk=atk, hp=hp, cost=7,
                 keywords=["light_rune"])
    card["effects_v2"] = dict(DRAFT_ALMES_EFFECTS)
    card["effects_v2"]["keywords"] = ["light_rune"]
    return card


def _super_evolved_follower(card):
    """以旗標直接設為超進化狀態（隔離超進化動作本身，只測攻擊結算）。"""
    f = Follower(card, summon_sick=False)
    f.evolved = True
    f.super_evolved = True
    return f


class TestSevoFollowThroughOnAbilityKill(unittest.TestCase):
    """C-1：攻擊中以能力破壞防禦者，追擊 1 傷仍應發。"""

    def test_sevo_clash_kill_deals_one_to_leader(self):
        env = _env()
        atk = _super_evolved_follower(_almes())
        env.boards[0] = [atk]
        env.boards[1] = [Follower(_card("敵從者", atk=1, hp=1),
                                  summon_sick=False)]
        # 128 = 第 1 張從者攻擊第 1 張敵方從者；交戰破壞防禦者
        self.assertTrue(env.step(128))
        self.assertEqual(env.boards[1], [])
        self.assertEqual(env.hp[1], 19)  # 追擊 1 傷

    def test_sevo_strike_kill_deals_one_to_leader(self):
        env = _env()
        card = _card("突襲破壞者", atk=5, hp=5, branches=[
            _br("strike", "destroy_follower", 0,
                target="chosen_opp_follower")])
        atk = _super_evolved_follower(card)
        env.boards[0] = [atk]
        env.boards[1] = [Follower(_card("敵從者", atk=1, hp=1),
                                  summon_sick=False)]
        self.assertTrue(env.step(128))
        self.assertEqual(env.boards[1], [])
        self.assertEqual(env.hp[1], 19)  # 突襲破壞亦計追擊

    def test_sevo_strike_dmg_kill_deals_one_to_leader(self):
        env = _env()
        card = _card("突襲打傷者", atk=5, hp=5, branches=[
            _br("strike", "dmg_follower", 5,
                target="chosen_opp_follower")])
        atk = _super_evolved_follower(card)
        env.boards[0] = [atk]
        env.boards[1] = [Follower(_card("敵從者", atk=1, hp=1),
                                  summon_sick=False)]
        self.assertTrue(env.step(128))
        self.assertEqual(env.boards[1], [])
        self.assertEqual(env.hp[1], 19)  # 突襲傷害擊殺亦計追擊

    def test_sevo_clash_kill_no_damage_when_not_super_evolved(self):
        env = _env()
        atk = Follower(_almes(), summon_sick=False)
        atk.evolved = True  # 僅進化，未超進化
        env.boards[0] = [atk]
        env.boards[1] = [Follower(_card("敵從者", atk=1, hp=1),
                                  summon_sick=False)]
        self.assertTrue(env.step(128))
        self.assertEqual(env.boards[1], [])
        self.assertEqual(env.hp[1], 20)  # 非超進化者無追擊

    def test_sevo_combat_kill_no_damage_when_silenced(self):
        env = _env()
        atk = _super_evolved_follower(_card("沉默超進化者", atk=5, hp=5))
        atk.silenced = True
        env.boards[0] = [atk]
        env.boards[1] = [Follower(_card("敵從者", atk=1, hp=1),
                                  summon_sick=False)]
        self.assertTrue(env.step(128))
        self.assertEqual(env.boards[1], [])
        self.assertEqual(env.hp[1], 20)  # 沉默者失去追擊

    def test_sevo_clash_banish_no_damage(self):
        env = _env()
        card = _card("交戰放逐者", atk=5, hp=5, branches=[
            _br("clash", "banish_follower", 0,
                target="entered_follower")])
        atk = _super_evolved_follower(card)
        env.boards[0] = [atk]
        env.boards[1] = [Follower(_card("敵從者", atk=1, hp=1),
                                  summon_sick=False)]
        self.assertTrue(env.step(128))
        self.assertEqual(env.boards[1], [])
        self.assertEqual(env.hp[1], 20)  # 放逐非破壞，不計追擊


class TestMultiAttackGrantAfterAttacking(unittest.TestCase):
    """C-2：先攻擊後獲得多次攻擊，剩餘次數須可使用。"""

    def test_attack_then_superevolve_triple_attack_can_attack_twice_more(
            self):
        env = _env()
        env.hp[1] = 30  # 避免斬殺使 step(158) 被擋（同 test_step103_a1）
        f = Follower(_almes(), summon_sick=False)
        env.boards[0] = [f]
        # 先打臉 1 次（未進化 5 傷）
        self.assertTrue(env.step(127))
        self.assertEqual(f.attacks_used, 1)
        self.assertEqual(env.hp[1], 25)
        # 再超進化（+3/+3 → 8 攻，授予 triple_attack）
        self.assertEqual(env.get_legal_mask()[122], 1.0)
        env.step(122)
        self.assertTrue(f.super_evolved)
        self.assertTrue(f.triple_attack)
        self.assertEqual(f.attack_count, 3)
        # 剩餘 2 次攻擊須可用
        self.assertTrue(f.can_attack)
        self.assertEqual(env.get_legal_mask()[127], 1.0)
        env.step(127)
        env.step(127)
        self.assertEqual(f.attacks_used, 3)
        self.assertFalse(f.can_attack)
        self.assertEqual(env.hp[1], 30 - 5 - 8 * 2)

    def test_grant_double_attack_after_attack_refreshes(self):
        f = Follower(_card("測試從者", atk=2, hp=2), summon_sick=False)
        f.can_attack = False
        f.attacked_this_turn = True
        f.attacks_used = 1
        f.attack_count = 1
        f.apply_keyword("double_attack", "until_end_of_turn")
        self.assertEqual(f.attack_count, 2)
        self.assertTrue(f.can_attack)
        self.assertFalse(f.attacked_this_turn)

    def test_grant_double_attack_summon_sick_no_rush(self):
        # 召喚失調者獲 double_attack 不得誤授突進
        f = Follower(_card("測試從者", atk=2, hp=2))  # summon_sick=True
        self.assertFalse(f.can_attack)
        f.apply_keyword("double_attack", "until_end_of_turn")
        self.assertEqual(f.attack_count, 2)
        self.assertFalse(f.can_attack)

    def test_evolve_after_attack_no_refresh(self):
        # 既有正確行為：無多次攻擊授予時，進化不刷新已用攻擊
        env = _env()
        f = Follower(_card("測試從者", atk=2, hp=2), summon_sick=False)
        env.boards[0] = [f]
        self.assertTrue(env.step(127))  # 打臉 1 次
        self.assertTrue(env.step(117))  # 進化
        self.assertEqual((f.atk, f.hp), (4, 4))
        self.assertFalse(f.can_attack)


if __name__ == "__main__":
    unittest.main()
