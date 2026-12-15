# -*- coding: utf-8 -*-
"""Step103 D組 tests:紋章完成度稽核(27 筆 gain_emblem 逐筆核對後之補寫/修正).

寫好不跑(本環境不執行 repo 程式碼,見任務說明)。
覆蓋:
- validator:event_filter_type 新欄位、8 筆修改後 entries、10714120 連擊條件修正
- sim:進場觸發擴充(_fire_entered_triggers 含護符/紋章)、倒數謝幕曲、
  回合結束觸發(10744120/10964110)、11004110 出牌授予、10714120 連擊門檻
"""
import json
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
    ActionType, ConditionType, ValueSource, validate_override_effects,
    _OVERRIDE_BRANCH_FIELDS)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name="card", atk=2, hp=2, branches=None, **extra):
    card = {"id": name, "name": name, "type": "follower", "cost": 1,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}
    card.update(extra)
    return card


def _emblem(token_name, countdown, branches):
    """仿 gain_emblem 產出的紋章 dict(見 module_2 gain_emblem)。"""
    emblem = {"id": "emblem", "name": "紋章：" + token_name,
              "type": "amulet", "cost": 0, "atk": 0, "hp": 0,
              "keywords": [],
              "effects_v2": {"target_mode": "none", "keywords": [],
                             "is_emblem": True,
                             "branches": branches}}
    if countdown >= 0:
        emblem["countdown"] = countdown
    return emblem


def _env():
    env = SVHeadlessEnv([], [], seed=99)
    env.hands = [[], []]
    env.decks = [[_card("deck%d" % i) for i in range(20)],
                 [_card("oppdeck%d" % i) for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


def _destroy_board_follower(env, side, follower):
    env._damage_follower(side, follower, 99)
    env._cleanup_dead_followers(side)


def _effects_with_gain_emblem(token_name, countdown, emblem_branches):
    return {"target_mode": "none", "keywords": [], "branches": [
        {"trigger": "fanfare", "actions": [
            {"action_type": "gain_emblem", "token_name": token_name,
             "emblem_countdown": countdown,
             "emblem_branches": emblem_branches}]}]}


# --- Step103D 手寫草稿(與副本 effect_overrides.json 內新寫內容同型) ---
DRAFT_10712310 = _effects_with_gain_emblem(
    "紋章：縮小憂慮", 1, [{
        "actions": [{"action_type": "add_to_hand", "source": "generated",
                     "token_name": "擴大惡意", "value": 1,
                     "filter_type": "spell"}],
        "condition_type": "none", "trigger": "last_words"}])
DRAFT_10713310 = _effects_with_gain_emblem(
    "紋章：擴大惡意", 1, [{
        "actions": [{"action_type": "add_to_hand", "source": "generated",
                     "token_name": "縮小憂慮", "value": 1,
                     "filter_type": "spell"}],
        "condition_type": "none", "trigger": "last_words"}])
DRAFT_10744120 = _effects_with_gain_emblem(
    "紋章：龍谷的古龍", 2, [{
        "actions": [{"action_type": "summon_follower",
                     "token_name": "巨翼飛龍", "value": 5, "hp_value": 5,
                     "secondary_value": 1, "side": "my"}],
        "condition_type": "none", "trigger": "end_of_turn"}])
DRAFT_10964110 = _effects_with_gain_emblem(
    "紋章：神紋的罪人‧艾路拉戴", -1, [{
        "trigger": "end_of_turn", "condition_type": "threshold",
        "condition_metric": "my_board_original_cost_ge6_count",
        "condition_op": ">=", "condition_threshold": 1,
        "actions": [
            {"action_type": "dmg_face", "target": "opp_leader",
             "value": 1},
            {"action_type": "heal", "target": "my_leader", "value": 1},
        ]}])
DRAFT_11004110 = _effects_with_gain_emblem(
    "理想鄉之神‧勒澤爾", -1, [{
        "actions": [
            {"action_type": "grant_last_words",
             "target": "entered_follower", "value": 1},
            {"action_type": "gain_keyword", "keyword": "cannot_attack",
             "target": "entered_follower",
             "duration": "until_end_of_turn"},
        ],
        "condition_type": "none", "trigger": "card_played",
        "event_filter_type": "follower"}])
DRAFT_10714120_FIXED = _effects_with_gain_emblem(
    "紋章：冰界鹿王", 3, [{
        "actions": [{"action_type": "add_to_hand", "source": "generated",
                     "token_name": "森林的奧祕", "value": 1}],
        "condition_threshold": 3, "condition_type": "combo",
        "trigger": "end_of_turn"}])
DRAFT_10704110 = {"target_mode": "none", "keywords": [], "branches": [
    {"trigger": "last_words", "actions": [{
        "action_type": "gain_emblem",
        "token_name": "紋章：特別註記目標‧赫萊哈妮",
        "emblem_countdown": 2,
        "emblem_branches": [{
            "actions": [
                {"action_type": "summon_follower", "hp_value": 4,
                 "secondary_value": 1, "side": "my",
                 "token_name": "特別註記目標‧赫萊哈妮", "value": 1},
                {"action_type": "evolve_follower",
                 "target": "just_summoned", "value": 0},
            ],
            "condition_type": "none", "trigger": "last_words"}]}],
     "condition_type": "none"}]}
DRAFT_10844110 = {"target_mode": "none", "keywords": [], "branches": [
    {"trigger": "last_words", "actions": [{
        "action_type": "gain_emblem",
        "token_name": "紋章：返照的赤紅‧德萊克＆亞瑞札特",
        "emblem_countdown": 2,
        "emblem_branches": [{
            "actions": [{"action_type": "add_to_hand",
                         "generated_cost": 2, "source": "generated",
                         "token_name": "返照的赤紅‧德萊克＆亞瑞札特",
                         "value": 1, "filter_type": "follower"}],
            "condition_type": "none", "trigger": "last_words"}]}],
     "condition_type": "none"}]}

_DRAFTS = (
    ("10712310", DRAFT_10712310),
    ("10713310", DRAFT_10713310),
    ("10744120", DRAFT_10744120),
    ("10964110", DRAFT_10964110),
    ("11004110", DRAFT_11004110),
    ("10714120-fixed", DRAFT_10714120_FIXED),
    ("10704110", DRAFT_10704110),
    ("10844110", DRAFT_10844110),
)
_MODIFIED_IDS = (10712310, 10713310, 10744120, 10964110, 11004110,
                 10714120, 10704110, 10844110)


class TestStep103DValidator(unittest.TestCase):
    def test_event_filter_type_in_branch_fields(self):
        self.assertIn("event_filter_type", _OVERRIDE_BRANCH_FIELDS)

    def test_eight_drafts_validate(self):
        for label, draft in _DRAFTS:
            self.assertTrue(validate_override_effects(draft, label),
                            label)

    def test_eight_modified_file_entries_validate(self):
        path = os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2",
                            "effect_overrides.json")
        data = json.load(open(path, encoding="utf-8"))
        by_id = {tuple(e["card_ids"]): e for e in data["overrides"]}
        # Step 103 補 10622310 威武行軍後由 394 筆增為 395 筆。
        self.assertEqual(len(data["overrides"]), 474)  # Step124 +3，線A254 +6，線JO/JP/JQ255 指定修復、線JS1 基本卡稽核 +8、線JS3 +5
        for cid in _MODIFIED_IDS:
            entry = by_id[(cid,)]
            self.assertTrue(
                validate_override_effects(entry["effects"], str(cid)),
                cid)
            self.assertIn("Step103", entry["source"], cid)

    def test_cannot_attack_keyword_now_grantable(self):
        # Step103D:_KEYWORDS 納入 cannot_attack(11004110 紋章授予;
        # sim 早已支援,舊版只差 validator 擋下,與 Step91
        # double_attack 同例)。
        draft = {"target_mode": "none", "keywords": [], "branches": [
            {"trigger": "fanfare", "actions": [
                {"action_type": "gain_keyword",
                 "keyword": "cannot_attack", "target": "self",
                 "duration": "until_end_of_turn"}]}]}
        self.assertTrue(validate_override_effects(draft, "cannot_attack"))

    def test_unknown_trigger_still_rejected(self):
        bad = {"target_mode": "none", "keywords": [], "branches": [
            {"trigger": "follower_played_typo", "actions": [
                {"action_type": "draw", "value": 1}]}]}
        with self.assertRaises(ValueError):
            validate_override_effects(bad, "bad-trigger")


class TestStep103DEnteredTriggers(unittest.TestCase):
    def _rinkuru_emblem(self):
        return _emblem("紋章：步履《愚者》‧琳庫露", -1, [{
            "actions": [{"action_type": "set_leader_max_hp",
                         "side": "opp", "value": -2}],
            "condition_type": "none",
            "event_filter_name": "琳庫露",
            "trigger": "ally_follower_entered"}])

    def test_emblem_ally_follower_entered_fires(self):
        env = _env()
        env.emblems[0] = [self._rinkuru_emblem()]
        entered = Follower(_card("步履《愚者》‧琳庫露", atk=1, hp=1,
                                 cost=1), summon_sick=True)
        env.boards[0] = [entered]
        env._record_follower_entered(0, entered)
        self.assertEqual(env.max_hp_leader[1], 18)
        self.assertEqual(env.hp[1], 18)

    def test_emblem_ally_follower_entered_name_filter(self):
        env = _env()
        env.emblems[0] = [self._rinkuru_emblem()]
        entered = Follower(_card("其他從者", atk=2, hp=2, cost=2),
                           summon_sick=True)
        env.boards[0] = [entered]
        env._record_follower_entered(0, entered)
        self.assertEqual(env.max_hp_leader[1], 20)
        self.assertEqual(env.hp[1], 20)

    def test_emblem_ally_follower_entered_own_turn_only(self):
        # 10724110 型:ally_follower_entered + event_own_turn
        env = _env()
        emblem = _emblem("紋章：統音的弒滅者‧吉露塔利亞", 1, [{
            "actions": [{"action_type": "dmg_face",
                         "target": "opp_leader", "value": 1}],
            "condition_type": "none", "event_own_turn": True,
            "trigger": "ally_follower_entered"}])
        env.emblems[0] = [emblem]
        env.active = 1  # 非持有者回合
        entered = Follower(_card("鐵甲騎士", atk=2, hp=2, cost=2),
                           summon_sick=True)
        env.boards[0] = [entered]
        env._record_follower_entered(0, entered)
        self.assertEqual(env.hp[1], 20)
        env.active = 0
        env.boards[0] = [entered]
        env._record_follower_entered(0, entered)
        self.assertEqual(env.hp[1], 19)

    def test_amulet_opp_follower_entered_fires(self):
        # 10911210 森林陷阱:敵從者進場時破壞該從者,並破壞自身護符
        env = _env()
        trap = _card("森林陷阱", atk=0, hp=0, cost=2, type="amulet",
                     branches=[{
                         "trigger": "opp_follower_entered",
                         "condition_type": "none",
                         "actions": [
                             {"action_type": "destroy_follower",
                              "target": "entered_follower"},
                             {"action_type": "destroy_amulet",
                              "target": "self"}]}])
        env.amulet_entities[0] = [{"card": trap, "countdown": None}]
        env.amulet_count[0] = 1
        entered = Follower(_card("敵從者", atk=3, hp=3, cost=3),
                           summon_sick=True)
        env.boards[1] = [entered]
        env._record_follower_entered(1, entered)
        self.assertEqual(env.boards[1], [])
        self.assertEqual(env.amulet_entities[0], [])
        self.assertEqual(env.amulet_count[0], 0)


class TestStep103DCountdownLastWords(unittest.TestCase):
    def test_10712310_expiry_adds_opposite_spell(self):
        env = _env()
        emblem = _emblem(
            "紋章：縮小憂慮", 1,
            DRAFT_10712310["branches"][0]["actions"][0][
                "emblem_branches"])
        env.emblems[0] = [emblem]
        env._expire_emblem(0, emblem)
        self.assertEqual(env.emblems[0], [])
        self.assertEqual(len(env.hands[0]), 1)
        self.assertEqual(env.hands[0][0]["name"], "擴大惡意")
        self.assertEqual(env.hands[0][0]["type"], "spell")
        self.assertEqual(env.hands[0][0]["cost"], 1)

    def test_10713310_expiry_adds_opposite_spell(self):
        env = _env()
        emblem = _emblem(
            "紋章：擴大惡意", 1,
            DRAFT_10713310["branches"][0]["actions"][0][
                "emblem_branches"])
        env.emblems[0] = [emblem]
        env._expire_emblem(0, emblem)
        self.assertEqual(len(env.hands[0]), 1)
        self.assertEqual(env.hands[0][0]["name"], "縮小憂慮")
        self.assertEqual(env.hands[0][0]["type"], "spell")
        self.assertEqual(env.hands[0][0]["cost"], 1)

    def test_10744120_end_of_turn_summons_dragon(self):
        env = _env()
        emblem = _emblem(
            "紋章：龍谷的古龍", 2,
            DRAFT_10744120["branches"][0]["actions"][0][
                "emblem_branches"])
        env.emblems[0] = [emblem]
        env.execute_compiled_branches(emblem, "end_of_turn", owner=0)
        self.assertEqual(len(env.boards[0]), 1)
        self.assertEqual(env.boards[0][0].name, "巨翼飛龍")
        self.assertEqual((env.boards[0][0].atk, env.boards[0][0].hp),
                         (5, 5))

    def test_10704110_last_words_summons_and_evolves_self(self):
        env = _env()
        gain = DRAFT_10704110["branches"][0]["actions"][0]
        emblem = _emblem("紋章：特別註記目標‧赫萊哈妮", 2,
                         gain["emblem_branches"])
        env.emblems[0] = [emblem]
        env.execute_compiled_branches(emblem, "last_words", owner=0)
        self.assertEqual(len(env.boards[0]), 1)
        summoned = env.boards[0][0]
        self.assertEqual(summoned.name, "特別註記目標‧赫萊哈妮")
        # 召喚 1/4 + 進化 +2/+2 = 3/6
        self.assertEqual((summoned.atk, summoned.hp), (3, 6))
        self.assertTrue(summoned.evolved)

    def test_10844110_last_words_adds_self_cost2(self):
        env = _env()
        gain = DRAFT_10844110["branches"][0]["actions"][0]
        emblem = _emblem("紋章：返照的赤紅‧德萊克＆亞瑞札特", 2,
                         gain["emblem_branches"])
        env.emblems[0] = [emblem]
        env.execute_compiled_branches(emblem, "last_words", owner=0)
        self.assertEqual(len(env.hands[0]), 1)
        added = env.hands[0][0]
        self.assertEqual(added["name"], "返照的赤紅‧德萊克＆亞瑞札特")
        self.assertEqual(added["cost"], 2)


class TestStep103D10964110(unittest.TestCase):
    def _emblem(self):
        return _emblem(
            "紋章：神紋的罪人‧艾路拉戴", -1,
            DRAFT_10964110["branches"][0]["actions"][0][
                "emblem_branches"])

    def test_fires_with_cost6_on_board(self):
        env = _env()
        env.hp = [19, 20]
        big = Follower(_card("六費從者", atk=6, hp=6, cost=6),
                       summon_sick=False)
        env.boards[0] = [big]
        env.execute_compiled_branches(self._emblem(), "end_of_turn",
                                      owner=0)
        self.assertEqual(env.hp, [20, 19])

    def test_no_fire_without_cost6(self):
        env = _env()
        env.hp = [19, 20]
        small = Follower(_card("五費從者", atk=5, hp=5, cost=5),
                         summon_sick=False)
        env.boards[0] = [small]
        env.execute_compiled_branches(self._emblem(), "end_of_turn",
                                      owner=0)
        self.assertEqual(env.hp, [19, 20])


class TestStep103D11004110(unittest.TestCase):
    def _emblem(self):
        return _emblem(
            "理想鄉之神‧勒澤爾", -1,
            DRAFT_11004110["branches"][0]["actions"][0][
                "emblem_branches"])

    def _played(self, env):
        follower = Follower(
            _card("test-follower", atk=2, hp=2, cost=2),
            summon_sick=True)
        env.boards[0] = [follower]
        return follower

    def test_follower_play_grants_last_words_and_cannot_attack(self):
        env = _env()
        follower = self._played(env)
        played = _card("test-follower", atk=2, hp=2, cost=2)
        env.execute_compiled_branches(
            self._emblem(), "card_played", owner=0,
            context_card=played, context_follower=follower)
        self.assertEqual(len(follower.granted_branches), 1)
        self.assertEqual(follower.granted_branches[0]["trigger"],
                         "last_words")
        self.assertTrue(follower.cannot_attack)

    def test_spell_play_does_not_grant(self):
        env = _env()
        follower = self._played(env)
        spell = _card("test-spell", cost=1, type="spell")
        env.execute_compiled_branches(
            self._emblem(), "card_played", owner=0,
            context_card=spell, context_follower=None)
        self.assertEqual(follower.granted_branches, [])
        self.assertFalse(follower.cannot_attack)

    def test_amulet_play_does_not_grant(self):
        env = _env()
        follower = self._played(env)
        amulet = _card("test-amulet", cost=2, type="amulet")
        env.execute_compiled_branches(
            self._emblem(), "card_played", owner=0,
            context_card=amulet, context_follower=None)
        self.assertEqual(follower.granted_branches, [])
        self.assertFalse(follower.cannot_attack)

    def test_granted_last_words_summons_same_name_on_death(self):
        env = _env()
        follower = self._played(env)
        played = _card("test-follower", atk=2, hp=2, cost=2)
        env.execute_compiled_branches(
            self._emblem(), "card_played", owner=0,
            context_card=played, context_follower=follower)
        _destroy_board_follower(env, 0, follower)
        self.assertEqual(len(env.boards[0]), 1)
        self.assertEqual(env.boards[0][0].name, "test-follower")
        self.assertEqual((env.boards[0][0].atk, env.boards[0][0].hp),
                         (2, 2))

    def test_cannot_attack_expires_at_end_of_turn(self):
        env = _env()
        follower = self._played(env)
        played = _card("test-follower", atk=2, hp=2, cost=2)
        env.execute_compiled_branches(
            self._emblem(), "card_played", owner=0,
            context_card=played, context_follower=follower)
        self.assertTrue(follower.cannot_attack)
        follower.remove_temp_effects()
        self.assertFalse(follower.cannot_attack)


class TestStep103D10714120(unittest.TestCase):
    def _emblem(self):
        return _emblem(
            "紋章：冰界鹿王", 3,
            DRAFT_10714120_FIXED["branches"][0]["actions"][0][
                "emblem_branches"])

    def test_combo3_adds_secret(self):
        env = _env()
        env.combo_count[0] = 3
        env.execute_compiled_branches(self._emblem(), "end_of_turn",
                                      owner=0)
        self.assertEqual(len(env.hands[0]), 1)
        self.assertEqual(env.hands[0][0]["name"], "森林的奧祕")

    def test_combo_below_3_adds_nothing(self):
        env = _env()
        env.combo_count[0] = 2
        env.execute_compiled_branches(self._emblem(), "end_of_turn",
                                      owner=0)
        self.assertEqual(env.hands[0], [])


if __name__ == "__main__":
    unittest.main()
