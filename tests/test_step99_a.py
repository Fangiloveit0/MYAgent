# -*- coding: utf-8 -*-
"""Step99A：已破壞池機制（copy_from_destroyed /
summon_from_destroyed）、目標類型條件（target_is_my_amulet）、
本回合被破壞式神合計 metric（90034120）。測試在本環境不執行，
留待本機驗證。"""
import os
import sys
import types
import typing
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

from compile_effects_llm import (  # noqa: E402
    ActionType, ConditionType, ValueSource, validate_override_effects)
from manual_authoring import describe_effects, _CONDITION_ZH  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


# --- Step 100 待寫入 effect_overrides.json 的 6 張草稿（本檔同步驗證） ---
# 10803110 遺忘的純潔‧雅卡（official_cht）：入場曲隨機將 1 張與
# 本次對戰中自己已被破壞的從者卡同名的卡片以非公開形式增加到自己
# 的手牌中；進化時發動與入場曲相同的能力。
DRAFT_YAKA = {
    "target_mode": "none", "keywords": [],
    "branches": [
        {"trigger": "fanfare", "actions": [
            {"action_type": "copy_from_destroyed", "value": 1,
             "filter_type": "follower"}]},
        {"trigger": "evolve", "actions": [
            {"action_type": "copy_from_destroyed", "value": 1,
             "filter_type": "follower"}]}]}
# 10871130 器械操縱者‧吉爾克（official_cht）：入場曲隨機將 1 張與
# 本次對戰中自己已被破壞的創造物‧從者卡同名的卡片以非公開形式
# 增加到自己的手牌中。
DRAFT_GILK = {
    "target_mode": "none", "keywords": [],
    "branches": [
        {"trigger": "fanfare", "actions": [
            {"action_type": "copy_from_destroyed", "value": 1,
             "filter_type": "follower",
             "filter_trait": "創造物"}]}]}
# 10663210 崇高的天書（official_cht）：入場曲指定 1 張戰場上的其他
# 卡片。將其破壞。如果指定的是自己的護符卡，則會回復自己的 PP 2
# 點。倒數 2。謝幕曲隨機召喚 1 張與本次對戰中自己已被破壞且原始
# 消費為 2 以下，擁有謝幕曲的護符卡同名的卡片到自己的戰場上。
# [近似] 破壞分支用 destroy_follower + chosen_any_follower（動作
# 編碼只能指定從者，護符目標無法指定；獎勵分支因此在從者被破壞時
# 不發動，保守低估）。
DRAFT_TOME = {
    "target_mode": "none", "keywords": [], "countdown": 2,
    "branches": [
        {"trigger": "fanfare", "actions": [
            {"action_type": "destroy_follower",
             "target": "chosen_any_follower"}]},
        {"trigger": "fanfare", "condition_type": "target_is_my_amulet",
         "condition_threshold": 1, "actions": [
            {"action_type": "restore_pp", "value": 2}]},
        {"trigger": "last_words", "actions": [
            {"action_type": "summon_from_destroyed", "value": 1,
             "filter_type": "amulet", "filter_cost_max": 2,
             "filter_last_words": True}]}]}
# 10664110 崇高的憎惡‧坎蒂瑪（official_cht）：入場曲隨機召喚 2 種
# 與本次對戰中自己已被破壞且原始消費為 2 以下，擁有謝幕曲的護符
# 卡同名的卡片各 1 張到自己的戰場上。超進化時指定 1 張戰場上的
# 其他卡片。將其破壞。如果指定的是自己的護符卡，則會給予敵方戰場
# 上全部的從者卡 3 點傷害。[近似] 破壞分支同 10663210。
DRAFT_KANTIMA = {
    "target_mode": "none", "keywords": [],
    "branches": [
        {"trigger": "fanfare", "actions": [
            {"action_type": "summon_from_destroyed", "value": 2,
             "distinct_name": True, "filter_type": "amulet",
             "filter_cost_max": 2, "filter_last_words": True}]},
        {"trigger": "super_evolve", "actions": [
            {"action_type": "destroy_follower",
             "target": "chosen_any_follower"}]},
        {"trigger": "super_evolve",
         "condition_type": "target_is_my_amulet",
         "condition_threshold": 1, "actions": [
            {"action_type": "dmg_all_opp", "value": 3,
             "target": "all_opp_followers"}]}]}
# 10903210 崩亂的監獄‧阿茲弗特（official_cht）：謝幕曲隨機召喚 4 種
# 與本次對戰中自己已被破壞的從者卡同名的卡片各 1 張到自己的戰場
# 上。使自己戰場上全部的從者卡 +3/+3。
# [未寫] 回合結束自毀條件（本次對戰中自己已使用的卡片原始消費
# 包含 1～8 全部數值）是 E 組的 used-cost-coverage 條件，不在本組
# 草稿內；Step 100 寫入時須與 E 組合併。
DRAFT_PRISON = {
    "target_mode": "none", "keywords": [],
    "branches": [
        {"trigger": "last_words", "actions": [
            {"action_type": "summon_from_destroyed", "value": 4,
             "distinct_name": True, "filter_type": "follower"},
            {"action_type": "buff_all_ally", "value": 3,
             "secondary_value": 3,
             "target": "all_my_followers"}]}]}
# 90034120 式神‧貴人（official_cht）：當這張卡片進入戰場時，使這
# 張卡片 +X/+Y。X/Y 為本回合中自己已被破壞的式神‧從者卡的原始
# 攻擊力/生命值之合計。守護、光紋。
DRAFT_NOBLEMAN = {
    "target_mode": "none", "keywords": ["ward", "light_rune"],
    "light_rune": True,
    "branches": [
        {"trigger": "self_entered", "actions": [
            {"action_type": "buff_self", "target": "self", "value": 1,
             "value_source": "destroyed_shikigami_atk_sum_turn",
             "secondary_value": 1,
             "secondary_source":
                 "destroyed_shikigami_hp_sum_turn"}]}]}

_DRAFTS = (
    ("10803110", DRAFT_YAKA),
    ("10871130", DRAFT_GILK),
    ("10663210", DRAFT_TOME),
    ("10664110", DRAFT_KANTIMA),
    ("10903210", DRAFT_PRISON),
    ("90034120", DRAFT_NOBLEMAN),
)


def _card(name="卡", atk=2, hp=2, branches=None, **extra):
    card = {"id": name, "name": name, "type": "follower", "cost": 1,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}
    card.update(extra)
    return card


def _amulet(name, cost, last_words=False):
    branches = [{"trigger": "last_words", "actions": [
        {"action_type": "draw", "value": 1}]}] if last_words else []
    return _card(name, atk=0, hp=0, cost=cost, type="amulet",
                 branches=branches)


def _env():
    env = SVHeadlessEnv([], [], seed=99)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}") for i in range(20)],
                 [_card(f"敵牌庫{i}") for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


def _destroy_board_follower(env, side, follower):
    """以傷害破壞場上從者（走 _cleanup_dead_followers 漏斗）。"""
    env._damage_follower(side, follower, 99)
    env._cleanup_dead_followers(side)


class TestStep99AValidator(unittest.TestCase):
    def test_new_enum_members_exist(self):
        self.assertIn("copy_from_destroyed",
                      typing.get_args(ActionType))
        self.assertIn("summon_from_destroyed",
                      typing.get_args(ActionType))
        self.assertIn("target_is_my_amulet",
                      typing.get_args(ConditionType))
        self.assertIn("destroyed_shikigami_atk_sum_turn",
                      typing.get_args(ValueSource))
        self.assertIn("destroyed_shikigami_hp_sum_turn",
                      typing.get_args(ValueSource))

    def test_six_step100_drafts_validate(self):
        for label, draft in _DRAFTS:
            self.assertTrue(validate_override_effects(draft, label),
                            label)

    def test_unknown_action_still_rejected(self):
        bad = {"target_mode": "none", "keywords": [],
               "branches": [{"trigger": "fanfare", "actions": [
                   {"action_type": "copy_from_nowhere", "value": 1}]}]}
        with self.assertRaises(ValueError):
            validate_override_effects(bad, "bad-action")

    def test_unknown_condition_still_rejected(self):
        bad = {"target_mode": "none", "keywords": [],
               "branches": [{"trigger": "fanfare",
                             "condition_type": "target_is_opp_amulet",
                             "actions": [
                                 {"action_type": "draw", "value": 1}]}]}
        with self.assertRaises(ValueError):
            validate_override_effects(bad, "bad-condition")

    def test_manual_authoring_readback(self):
        lines = describe_effects(DRAFT_TOME)
        self.assertTrue(any("filter_last_words=true" in line
                            for line in lines))
        self.assertEqual(
            _CONDITION_ZH["target_is_my_amulet"],
            "指定目標為自己的護符卡")


class TestStep99ACopyFromDestroyed(unittest.TestCase):
    def _copy_card(self, **act_extra):
        act = {"action_type": "copy_from_destroyed", "value": 1,
               "filter_type": "follower"}
        act.update(act_extra)
        return _card("複製卡", branches=[
            {"trigger": "fanfare", "actions": [act]}])

    def test_copy_follower_keeps_graveyard(self):
        env = _env()
        a = _card("從者甲", atk=2, hp=2, cost=2)
        b = _card("從者乙", atk=3, hp=3, cost=3)
        s = _card("法術丙", cost=1, type="spell")
        env.graveyard_cards[0] = [a, b, s]
        env.destroyed_cards[0] = [dict(c, _entered_field=True) for c in env.graveyard_cards[0]]  # Step175 入過場已破壞池
        env.graveyard[0] = 3
        env.execute_compiled_branches(
            self._copy_card(), "fanfare", owner=0)
        self.assertEqual(len(env.hands[0]), 1)
        self.assertIn(env.hands[0][0]["name"], ("從者甲", "從者乙"))
        # 墓地真卡未移除、計數不變
        self.assertEqual(len(env.graveyard_cards[0]), 3)
        self.assertEqual(env.graveyard[0], 3)
        self.assertEqual(len(env._last_added_hand), 1)

    def test_empty_graveyard_noop(self):
        env = _env()
        env.graveyard_cards[0] = []
        env.destroyed_cards[0] = [dict(c, _entered_field=True) for c in env.graveyard_cards[0]]  # Step175 入過場已破壞池
        env.graveyard[0] = 0
        env.execute_compiled_branches(
            self._copy_card(), "fanfare", owner=0)
        self.assertEqual(env.hands[0], [])
        self.assertEqual(env.graveyard[0], 0)

    def test_no_matching_filter_noop(self):
        env = _env()
        env.graveyard_cards[0] = [
            _card("法術丙", cost=1, type="spell")]
        env.destroyed_cards[0] = [dict(c, _entered_field=True) for c in env.graveyard_cards[0]]  # Step175 入過場已破壞池
        env.graveyard[0] = 1
        env.execute_compiled_branches(
            self._copy_card(), "fanfare", owner=0)
        self.assertEqual(env.hands[0], [])
        self.assertEqual(len(env.graveyard_cards[0]), 1)

    def test_trait_filter_artifact_only(self):
        env = _env()
        art = _card("古老的創造物", atk=3, hp=1, cost=1,
                    tribes=[14])
        plain = _card("普通從者", atk=2, hp=2, cost=2, tribes=[0])
        env.graveyard_cards[0] = [plain, art]
        env.destroyed_cards[0] = [dict(c, _entered_field=True) for c in env.graveyard_cards[0]]  # Step175 入過場已破壞池
        env.graveyard[0] = 2
        env.execute_compiled_branches(
            self._copy_card(filter_trait="創造物"),
            "fanfare", owner=0)
        self.assertEqual(len(env.hands[0]), 1)
        self.assertEqual(env.hands[0][0]["name"], "古老的創造物")
        self.assertEqual(len(env.graveyard_cards[0]), 2)

    def test_hand_full_no_copy(self):
        env = _env()
        env.hands[0] = [_card(f"手牌{i}") for i in range(9)]
        env.graveyard_cards[0] = [_card("從者甲", cost=2)]
        env.destroyed_cards[0] = [dict(c, _entered_field=True) for c in env.graveyard_cards[0]]  # Step175 入過場已破壞池
        env.graveyard[0] = 1
        env.execute_compiled_branches(
            self._copy_card(), "fanfare", owner=0)
        self.assertEqual(len(env.hands[0]), 9)
        self.assertEqual(len(env.graveyard_cards[0]), 1)

    def test_distinct_two_names(self):
        env = _env()
        env.graveyard_cards[0] = [
            _card("從者甲", cost=2), _card("從者甲", cost=2),
            _card("從者乙", cost=3)]
        env.destroyed_cards[0] = [dict(c, _entered_field=True) for c in env.graveyard_cards[0]]  # Step175 入過場已破壞池
        env.graveyard[0] = 3
        env.execute_compiled_branches(
            self._copy_card(value=2, distinct_name=True),
            "fanfare", owner=0)
        self.assertEqual(
            {c["name"] for c in env.hands[0]}, {"從者甲", "從者乙"})
        self.assertEqual(len(env.hands[0]), 2)
        self.assertEqual(len(env.graveyard_cards[0]), 3)


class TestStep99ASummonFromDestroyed(unittest.TestCase):
    def _summon_card(self, **act_extra):
        act = {"action_type": "summon_from_destroyed", "value": 1}
        act.update(act_extra)
        return _card("召喚卡", branches=[
            {"trigger": "fanfare", "actions": [act]}])

    def test_summon_last_words_amulet_cost_max_2(self):
        env = _env()
        env.graveyard_cards[0] = [
            _amulet("天書的深淵", cost=1, last_words=True),
            _amulet("救贖的聖典", cost=2, last_words=True),
            _amulet("高費護符", cost=5, last_words=True),
            _amulet("無謝幕曲護符", cost=2, last_words=False)]
        env.destroyed_cards[0] = [dict(c, _entered_field=True) for c in env.graveyard_cards[0]]  # Step175 入過場已破壞池
        env.graveyard[0] = 4
        env.execute_compiled_branches(
            self._summon_card(filter_type="amulet",
                              filter_cost_max=2,
                              filter_last_words=True),
            "fanfare", owner=0)
        self.assertEqual(len(env.amulet_entities[0]), 1)
        self.assertIn(env.amulet_entities[0][0]["card"]["name"],
                      ("天書的深淵", "救贖的聖典"))
        self.assertEqual(env.amulet_count[0], 1)
        # 墓地真卡未移除、計數不變
        self.assertEqual(len(env.graveyard_cards[0]), 4)
        self.assertEqual(env.graveyard[0], 4)

    def test_empty_graveyard_noop(self):
        env = _env()
        env.graveyard_cards[0] = []
        env.destroyed_cards[0] = [dict(c, _entered_field=True) for c in env.graveyard_cards[0]]  # Step175 入過場已破壞池
        env.graveyard[0] = 0
        env.execute_compiled_branches(
            self._summon_card(filter_type="follower"),
            "fanfare", owner=0)
        self.assertEqual(env.boards[0], [])
        self.assertEqual(env.amulet_entities[0], [])

    def test_no_matching_last_words_noop(self):
        env = _env()
        env.graveyard_cards[0] = [
            _amulet("無謝幕曲護符", cost=2, last_words=False)]
        env.destroyed_cards[0] = [dict(c, _entered_field=True) for c in env.graveyard_cards[0]]  # Step175 入過場已破壞池
        env.graveyard[0] = 1
        env.execute_compiled_branches(
            self._summon_card(filter_type="amulet",
                              filter_cost_max=2,
                              filter_last_words=True),
            "fanfare", owner=0)
        self.assertEqual(env.amulet_entities[0], [])
        self.assertEqual(len(env.graveyard_cards[0]), 1)

    def test_summon_two_distinct_amulets(self):
        env = _env()
        env.graveyard_cards[0] = [
            _amulet("天書的深淵", cost=1, last_words=True),
            _amulet("救贖的聖典", cost=2, last_words=True),
            _amulet("新約‧白之章", cost=1, last_words=True)]
        env.destroyed_cards[0] = [dict(c, _entered_field=True) for c in env.graveyard_cards[0]]  # Step175 入過場已破壞池
        env.graveyard[0] = 3
        env.execute_compiled_branches(
            self._summon_card(value=2, distinct_name=True,
                              filter_type="amulet",
                              filter_cost_max=2,
                              filter_last_words=True),
            "fanfare", owner=0)
        names = sorted(e["card"]["name"]
                       for e in env.amulet_entities[0])
        self.assertEqual(len(names), 2)
        self.assertEqual(len(set(names)), 2)
        self.assertEqual(env.amulet_count[0], 2)
        self.assertEqual(len(env.graveyard_cards[0]), 3)

    def test_summoned_amulet_last_words_fires_on_destroy(self):
        env = _env()
        env.graveyard_cards[0] = [
            _amulet("天書的深淵", cost=1, last_words=True)]
        env.destroyed_cards[0] = [dict(c, _entered_field=True) for c in env.graveyard_cards[0]]  # Step175 入過場已破壞池
        env.graveyard[0] = 1
        env.execute_compiled_branches(
            self._summon_card(filter_type="amulet",
                              filter_cost_max=2,
                              filter_last_words=True),
            "fanfare", owner=0)
        self.assertEqual(len(env.amulet_entities[0]), 1)
        destroyer = _card("破壞卡", branches=[
            {"trigger": "fanfare", "actions": [
                {"action_type": "destroy_amulet",
                 "target": "chosen_my_follower"}]}])
        env.execute_compiled_branches(
            destroyer, "fanfare", owner=0)
        self.assertEqual(env.amulet_entities[0], [])
        # 謝幕曲抽 1 張；Step194/195 護符破壞進已被破壞區，
        # 墓地身分只留原真卡，已被破壞區有原卡與複本
        self.assertEqual(len(env.hands[0]), 1)
        self.assertEqual(
            [c["name"] for c in env.graveyard_cards[0]],
            ["天書的深淵"])
        self.assertEqual(
            [c["name"] for c in env.destroyed_cards[0]],
            ["天書的深淵", "天書的深淵"])

    def test_prison_four_distinct_followers_then_buff(self):
        env = _env()
        env.graveyard_cards[0] = [
            _card("從者甲", atk=2, hp=2, cost=2),
            _card("從者乙", atk=2, hp=2, cost=3),
            _card("從者丙", atk=2, hp=2, cost=4),
            _card("從者丁", atk=2, hp=2, cost=5),
            _card("從者甲", atk=2, hp=2, cost=2)]
        env.destroyed_cards[0] = [dict(c, _entered_field=True) for c in env.graveyard_cards[0]]  # Step175 入過場已破壞池
        env.graveyard[0] = 5
        prison = _card("崩亂的監獄‧阿茲弗特", cost=8,
                       type="amulet",
                       branches=DRAFT_PRISON["branches"])
        env.execute_compiled_branches(
            prison, "last_words", owner=0)
        self.assertEqual(len(env.boards[0]), 4)
        self.assertEqual(
            {f.name for f in env.boards[0]},
            {"從者甲", "從者乙", "從者丙", "從者丁"})
        # 同分支後續 buff_all_ally 含新召喚者：2/2 → 5/5
        for f in env.boards[0]:
            self.assertEqual((f.atk, f.hp), (5, 5))
        self.assertEqual(len(env.graveyard_cards[0]), 5)
        self.assertEqual(env.graveyard[0], 5)

    def test_board_full_no_summon(self):
        env = _env()
        env.boards[0] = [Follower(_card(f"場上{i}"),
                                  summon_sick=False)
                         for i in range(5)]
        env.graveyard_cards[0] = [_card("從者甲", cost=2)]
        env.destroyed_cards[0] = [dict(c, _entered_field=True) for c in env.graveyard_cards[0]]  # Step175 入過場已破壞池
        env.graveyard[0] = 1
        env.execute_compiled_branches(
            self._summon_card(filter_type="follower"),
            "fanfare", owner=0)
        self.assertEqual(len(env.boards[0]), 5)
        self.assertEqual(len(env.graveyard_cards[0]), 1)


class TestStep99ATargetIsMyAmulet(unittest.TestCase):
    def _two_branch_card(self, destroy_act):
        return _card("指定破壞卡", branches=[
            {"trigger": "fanfare", "actions": [destroy_act]},
            {"trigger": "fanfare",
             "condition_type": "target_is_my_amulet",
             "condition_threshold": 1, "actions": [
                {"action_type": "restore_pp", "value": 2}]}])

    def test_destroy_own_amulet_fires_bonus(self):
        env = _env()
        env.amulet_entities[0] = [{
            "card": _amulet("我的護符", cost=2), "countdown": None}]
        env.amulet_count[0] = 1
        env.cur_pp[0] = 3
        env.execute_compiled_branches(
            self._two_branch_card(
                {"action_type": "destroy_amulet",
                 "target": "chosen_my_follower"}),
            "fanfare", owner=0)
        self.assertEqual(env.amulet_entities[0], [])
        self.assertEqual(env.amulet_count[0], 0)
        self.assertEqual(env.cur_pp[0], 5)

    def test_destroy_follower_no_bonus(self):
        env = _env()
        env.boards[1] = [Follower(_card("敵從者", atk=2, hp=2),
                                  summon_sick=False)]
        env.cur_pp[0] = 3
        env.execute_compiled_branches(
            self._two_branch_card(
                {"action_type": "destroy_follower",
                 "target": "chosen_any_follower"}),
            "fanfare", owner=0)
        self.assertEqual(env.boards[1], [])
        self.assertEqual(env.cur_pp[0], 3)

    def test_no_destroy_branch_no_bonus(self):
        env = _env()
        env.cur_pp[0] = 3
        only_bonus = _card("只有獎勵卡", branches=[
            {"trigger": "fanfare",
             "condition_type": "target_is_my_amulet",
             "condition_threshold": 1, "actions": [
                {"action_type": "restore_pp", "value": 2}]}])
        env.execute_compiled_branches(
            only_bonus, "fanfare", owner=0)
        self.assertEqual(env.cur_pp[0], 3)

    def test_nested_last_words_does_not_clobber_flag(self):
        env = _env()
        env.amulet_entities[0] = [{
            "card": _amulet("我的護符", cost=2, last_words=True),
            "countdown": None}]
        env.amulet_count[0] = 1
        env.cur_pp[0] = 3
        env.execute_compiled_branches(
            self._two_branch_card(
                {"action_type": "destroy_amulet",
                 "target": "chosen_my_follower"}),
            "fanfare", owner=0)
        self.assertEqual(env.amulet_entities[0], [])
        # 被破壞護符的謝幕曲（抽 1）與獎勵分支（PP+2）皆發動
        self.assertEqual(len(env.hands[0]), 1)
        self.assertEqual(env.cur_pp[0], 5)

    def test_destroy_opp_amulet_no_bonus(self):
        env = _env()
        env.amulet_entities[1] = [{
            "card": _amulet("敵方護符", cost=2), "countdown": None}]
        env.amulet_count[1] = 1
        env.cur_pp[0] = 3
        env.execute_compiled_branches(
            self._two_branch_card(
                {"action_type": "destroy_amulet",
                 "target": "chosen_opp_follower"}),
            "fanfare", owner=0)
        self.assertEqual(env.amulet_entities[1], [])
        self.assertEqual(env.cur_pp[0], 3)


class TestStep99AShikigamiSums(unittest.TestCase):
    def test_destroyed_shikigami_uses_original_stats(self):
        env = _env()
        shiki_a = Follower(
            _card("式神‧小紙人", atk=2, hp=1, cost=2, tribes=[13]),
            summon_sick=False)
        shiki_a.atk, shiki_a.hp, shiki_a.max_hp = 5, 5, 5
        shiki_b = Follower(
            _card("式神‧暴鬼", atk=3, hp=3, cost=3, tribes=[0]),
            summon_sick=False)
        shiki_c = Follower(
            _card("測試從者", atk=4, hp=4, cost=4, tribes=[13]),
            summon_sick=False)
        plain = Follower(
            _card("普通從者", atk=9, hp=9, cost=5, tribes=[0]),
            summon_sick=False)
        env.boards[0] = [shiki_a, shiki_b, shiki_c, plain]
        for f in list(env.boards[0]):
            _destroy_board_follower(env, 0, f)
        # (a) 印刷 2/1（非 buff 後 5/5）+(b) 3/3（名稱判定）
        # +(c) 4/4（tribe 13 判定）；普通從者不計
        self.assertEqual(
            env._metric("destroyed_shikigami_atk_sum_turn", 0), 9)
        self.assertEqual(
            env._metric("destroyed_shikigami_hp_sum_turn", 0), 8)
        self.assertEqual(env.graveyard[0], 4)

    def test_nobleman_buff_from_sums(self):
        env = _env()
        env.destroyed_shikigami_atk_sum_turn[0] = 3
        env.destroyed_shikigami_hp_sum_turn[0] = 4
        noble = Follower(
            _card("式神‧貴人", atk=1, hp=1, cost=10, tribes=[13],
                  branches=DRAFT_NOBLEMAN["branches"]),
            summon_sick=False)
        env.boards[0] = [noble]
        env._record_follower_entered(0, noble)
        self.assertEqual((noble.atk, noble.hp), (4, 5))

    def test_nobleman_zero_sums_stays_1_1(self):
        env = _env()
        noble = Follower(
            _card("式神‧貴人", atk=1, hp=1, cost=10, tribes=[13],
                  branches=DRAFT_NOBLEMAN["branches"]),
            summon_sick=False)
        env.boards[0] = [noble]
        env._record_follower_entered(0, noble)
        self.assertEqual((noble.atk, noble.hp), (1, 1))

    def test_sums_reset_on_turn_start(self):
        env = _env()
        env.destroyed_shikigami_atk_sum_turn = [7, 5]
        env.destroyed_shikigami_hp_sum_turn = [8, 6]
        self.assertTrue(env.step(158))  # 0 方回合結束，輪到 1 方
        self.assertEqual(env.active, 1)
        # 新回合方（1 方）歸零；0 方留待自己下回合開始才歸零
        self.assertEqual(env.destroyed_shikigami_atk_sum_turn[1], 0)
        self.assertEqual(env.destroyed_shikigami_hp_sum_turn[1], 0)
        self.assertEqual(env.destroyed_shikigami_atk_sum_turn[0], 7)
        self.assertEqual(env.destroyed_shikigami_hp_sum_turn[0], 8)

    def test_discard_and_fuse_do_not_count(self):
        env = _env()
        shiki = _card("式神‧小紙人", atk=2, hp=1, cost=2,
                      tribes=[13])
        env.hands[0] = [shiki, _card("其他卡", cost=1)]
        env._discard_card_at(0, 0)
        self.assertEqual(
            env._metric("destroyed_shikigami_atk_sum_turn", 0), 0)
        self.assertEqual(
            env._metric("destroyed_shikigami_hp_sum_turn", 0), 0)
        self.assertEqual(len(env.graveyard_cards[0]), 1)
        env.hands[0] = [_card("式神‧暴鬼", atk=3, hp=3, cost=3,
                              tribes=[13])]
        fuse_card = _card("融合卡", branches=[
            {"trigger": "fanfare", "actions": [
                {"action_type": "fuse", "value": 1}]}])
        env.execute_compiled_branches(fuse_card, "fanfare", owner=0)
        self.assertEqual(env.fusion_count[0], 1)
        self.assertEqual(
            env._metric("destroyed_shikigami_atk_sum_turn", 0), 0)
        self.assertEqual(
            env._metric("destroyed_shikigami_hp_sum_turn", 0), 0)


if __name__ == "__main__":
    unittest.main()
