# -*- coding: utf-8 -*-
"""Step99E test file (part 1): validator + Step 100 drafts."""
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


# --- Step 100 drafts ---
# 10602210 (official_cht): act: transform_hand_card value 1.
DRAFT_WORLD = {
    "target_mode": "none", "keywords": [],
    "branches": [
        {"trigger": "act", "actions": [
            {"action_type": "transform_hand_card", "value": 1}]}]}
# 10912120 (official_cht): fanfare + evolve: copy_opp_hand_to_hand.
DRAFT_MONKEY = {
    "target_mode": "none", "keywords": [],
    "branches": [
        {"trigger": "fanfare", "actions": [
            {"action_type": "copy_opp_hand_to_hand", "value": 1}]},
        {"trigger": "evolve", "actions": [
            {"action_type": "copy_opp_hand_to_hand", "value": 1}]}]}
# 11014120 (official_cht): fanfare: draw_then_summon_drawn x2;
# super_evolve: same x2.
_DRAFT_ALIEN_ACTS = [
    {"action_type": "draw_then_summon_drawn", "value": 1,
     "filter_class_id": 1},
    {"action_type": "draw_then_summon_drawn", "value": 1,
     "filter_class_id": 1}]
DRAFT_ALIEN = {
    "target_mode": "none", "keywords": [],
    "branches": [
        {"trigger": "fanfare", "actions": list(_DRAFT_ALIEN_ACTS)},
        {"trigger": "super_evolve", "actions": list(_DRAFT_ALIEN_ACTS)}]}
# 10953310 (official_cht): fanfare: grant_last_words.
DRAFT_REAPER = {
    "target_mode": "my_follower", "keywords": [],
    "branches": [
        {"trigger": "fanfare", "actions": [
            {"action_type": "grant_last_words", "value": 1,
             "target": "chosen_my_follower"}]}]}
# 10903210 (official_cht): end_of_turn used_costs_cover_1_to_8
# -> destroy_amulet self; last_words: summon_from_destroyed x4
# distinct + buff_all_ally +3/+3 (last_words from Step99A).
DRAFT_PRISON_FULL = {
    "target_mode": "none", "keywords": [],
    "branches": [
        {"trigger": "end_of_turn",
         "condition_type": "used_costs_cover_1_to_8",
         "condition_threshold": 1, "actions": [
            {"action_type": "destroy_amulet", "target": "self"}]},
        {"trigger": "last_words", "actions": [
            {"action_type": "summon_from_destroyed", "value": 4,
             "distinct_name": True, "filter_type": "follower"},
            {"action_type": "buff_all_ally", "value": 3,
             "secondary_value": 3,
             "target": "all_my_followers"}]}]}

_DRAFTS = (
    ("10602210", DRAFT_WORLD),
    ("10912120", DRAFT_MONKEY),
    ("11014120", DRAFT_ALIEN),
    ("10953310", DRAFT_REAPER),
    ("10903210", DRAFT_PRISON_FULL),
)


def _card(name="card", atk=2, hp=2, branches=None, **extra):
    card = {"id": name, "name": name, "type": "follower", "cost": 1,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}
    card.update(extra)
    return card


def _amulet(name, cost, branches=None):
    return _card(name, atk=0, hp=0, cost=cost, type="amulet",
                 branches=branches)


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


class TestStep99EValidator(unittest.TestCase):
    def test_new_enum_members_exist(self):
        actions = typing.get_args(ActionType)
        for name in ("transform_hand_card", "copy_opp_hand_to_hand",
                     "draw_then_summon_drawn", "grant_last_words",
                     "summon_same_name"):
            self.assertIn(name, actions)
        self.assertIn("used_costs_cover_1_to_8",
                      typing.get_args(ConditionType))
        self.assertIn("used_costs_covered_count",
                      typing.get_args(ValueSource))

    def test_five_step100_drafts_validate(self):
        for label, draft in _DRAFTS:
            self.assertTrue(validate_override_effects(draft, label),
                            label)

    def test_unknown_action_still_rejected(self):
        bad = {"target_mode": "none", "keywords": [],
               "branches": [{"trigger": "fanfare", "actions": [
                   {"action_type": "transform_hand_to_nowhere",
                    "value": 1}]}]}
        with self.assertRaises(ValueError):
            validate_override_effects(bad, "bad-action")

    def test_unknown_condition_still_rejected(self):
        bad = {"target_mode": "none", "keywords": [],
               "branches": [{"trigger": "end_of_turn",
                             "condition_type": "used_costs_cover_1_to_9",
                             "actions": [
                                 {"action_type": "draw", "value": 1}]}]}
        with self.assertRaises(ValueError):
            validate_override_effects(bad, "bad-condition")

    def test_manual_authoring_readback(self):
        self.assertEqual(
            _CONDITION_ZH["used_costs_cover_1_to_8"],
            "本局已使用卡片原始消費含 1～8 全部")
        lines = describe_effects(DRAFT_ALIEN)
        self.assertTrue(any("draw_then_summon_drawn" in line
                            and "filter_class_id=1" in line
                            for line in lines))
        lines = describe_effects(DRAFT_PRISON_FULL)
        # Step106C：describe_effects 的條件一律以 _CONDITION_ZH
        # 中文呈現（非原始 enum 名；同 test_step81／test_step99_a／
        # test_step99_c 的既有慣例），故驗中文敘述而非 raw 名稱。
        self.assertTrue(any("本局已使用卡片原始消費含 1～8 全部" in line
                            for line in lines))


class TestStep99ETransformHandCard(unittest.TestCase):
    def _world_card(self, **act_extra):
        act = {"action_type": "transform_hand_card", "value": 1}
        act.update(act_extra)
        return _amulet("world", cost=3, branches=[
            {"trigger": "act", "actions": [act]}])

    def test_transforms_cheapest_hand_card_from_opp_deck(self):
        env = _env()
        cheap = _card("cheap-spell", cost=1, type="spell")
        mid = _card("mid-follower", atk=3, hp=3, cost=3)
        pricey = _card("pricey-follower", atk=5, hp=5, cost=5)
        env.hands[0] = [mid, pricey, cheap]
        opp_a = _card("opp-a", atk=2, hp=2, cost=2)
        opp_b = _card("opp-b", atk=4, hp=4, cost=4)
        env.decks[1] = [opp_a, opp_b]
        env.execute_compiled_branches(
            self._world_card(), "act", owner=0)
        self.assertEqual(len(env.hands[0]), 3)
        self.assertNotIn("cheap-spell",
                         [c["name"] for c in env.hands[0]])
        self.assertIn(env._last_added_hand[0]["name"],
                      ("opp-a", "opp-b"))
        self.assertIn(env.hands[0][2]["name"], ("opp-a", "opp-b"))
        self.assertEqual(len(env.decks[1]), 2)
        self.assertEqual([c["name"] for c in env.decks[1]],
                         ["opp-a", "opp-b"])
        self.assertIn(env.hands[0][2]["cost"], (2, 4))

    def test_empty_opp_deck_noop(self):
        env = _env()
        env.hands[0] = [_card("hand-card", cost=2)]
        env.decks[1] = []
        env.execute_compiled_branches(
            self._world_card(), "act", owner=0)
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["hand-card"])
        self.assertEqual(env._last_added_hand, [])

    def test_empty_hand_noop(self):
        env = _env()
        env.hands[0] = []
        env.decks[1] = [_card("opp-a", cost=2)]
        env.execute_compiled_branches(
            self._world_card(), "act", owner=0)
        self.assertEqual(env.hands[0], [])

    def test_filter_type_limits_pool(self):
        env = _env()
        cheap_spell = _card("cheap-spell", cost=1, type="spell")
        follower = _card("target-follower", atk=3, hp=3, cost=3)
        env.hands[0] = [cheap_spell, follower]
        env.decks[1] = [_card("opp-a", atk=2, hp=2, cost=2)]
        env.execute_compiled_branches(
            self._world_card(filter_type="follower"), "act", owner=0)
        self.assertEqual(env.hands[0][0]["name"], "cheap-spell")
        self.assertEqual(env.hands[0][1]["name"], "opp-a")


class TestStep99ECopyOppHand(unittest.TestCase):
    def _monkey_card(self, value=1):
        return _card("monkey", atk=3, hp=3, cost=3,
                     branches=[
                         {"trigger": "fanfare", "actions": [
                             {"action_type": "copy_opp_hand_to_hand",
                              "value": value}]}])

    def test_copies_one_opp_hand_card(self):
        env = _env()
        env.hands[1] = [_card("opp-hand-a", atk=2, hp=2, cost=2),
                        _card("opp-hand-b", atk=3, hp=3, cost=3)]
        env.execute_compiled_branches(
            self._monkey_card(), "fanfare", owner=0)
        self.assertEqual(len(env.hands[0]), 1)
        self.assertIn(env.hands[0][0]["name"],
                      ("opp-hand-a", "opp-hand-b"))
        self.assertEqual(len(env.hands[1]), 2)
        self.assertEqual(len(env._last_added_hand), 1)
        self.assertIs(env.hands[0][0], env._last_added_hand[0])

    def test_empty_opp_hand_noop(self):
        env = _env()
        env.hands[1] = []
        env.execute_compiled_branches(
            self._monkey_card(), "fanfare", owner=0)
        self.assertEqual(env.hands[0], [])
        self.assertEqual(env._last_added_hand, [])

    def test_hand_full_noop(self):
        env = _env()
        env.hands[0] = [_card("hand%d" % i, cost=1)
                        for i in range(9)]
        env.hands[1] = [_card("opp-hand-a", cost=2)]
        env.execute_compiled_branches(
            self._monkey_card(), "fanfare", owner=0)
        self.assertEqual(len(env.hands[0]), 9)
        self.assertEqual(len(env.hands[1]), 1)
        self.assertEqual(env._last_added_hand, [])

    def test_distinct_names_for_value_two(self):
        env = _env()
        env.hands[1] = [_card("same-name", atk=2, hp=2, cost=2),
                        _card("same-name", atk=2, hp=2, cost=2),
                        _card("other-card", atk=1, hp=1, cost=1)]
        env.execute_compiled_branches(
            self._monkey_card(value=2), "fanfare", owner=0)
        self.assertEqual(len(env.hands[0]), 2)
        self.assertEqual({c["name"] for c in env.hands[0]},
                         {"same-name", "other-card"})


class TestStep99EDrawThenSummon(unittest.TestCase):
    def _alien_card(self):
        return _card("alien", atk=6, hp=6, cost=8,
                     branches=[
                         {"trigger": "fanfare",
                          "actions": list(_DRAFT_ALIEN_ACTS)}])

    def _elf(self, name, atk=2, hp=2, cost=2):
        return _card(name, atk=atk, hp=hp, cost=cost, class_id=1)

    def test_elf_drawn_is_summoned(self):
        env = _env()
        env.decks[0] = [_card("filler", cost=1),
                        self._elf("elf-a")]
        env.execute_compiled_branches(
            self._alien_card(), "fanfare", owner=0)
        self.assertEqual(len(env.boards[0]), 1)
        self.assertEqual(env.boards[0][0].name, "elf-a")
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["filler"])
        self.assertEqual(env._last_summoned[0].name, "elf-a")

    def test_non_elf_follower_stays_in_hand(self):
        env = _env()
        royal = _card("royal-follower", atk=3, hp=3, cost=3,
                      class_id=2)
        env.decks[0] = [self._elf("elf-a"), royal]
        env.execute_compiled_branches(
            self._alien_card(), "fanfare", owner=0)
        self.assertEqual(len(env.boards[0]), 1)
        self.assertEqual(env.boards[0][0].name, "elf-a")
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["royal-follower"])

    def test_spell_drawn_stays_in_hand(self):
        env = _env()
        spell = _card("elf-spell", cost=1, type="spell", class_id=1)
        env.decks[0] = [self._elf("elf-a"), spell]
        env.execute_compiled_branches(
            self._alien_card(), "fanfare", owner=0)
        self.assertEqual(len(env.boards[0]), 1)
        self.assertEqual(env.boards[0][0].name, "elf-a")
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["elf-spell"])

    def test_board_full_elf_stays_in_hand(self):
        env = _env()
        env.boards[0] = [Follower(_card("board%d" % i, atk=1, hp=1),
                                  summon_sick=False)
                         for i in range(5)]
        env.decks[0] = [self._elf("elf-a"), self._elf("elf-b")]
        env.execute_compiled_branches(
            self._alien_card(), "fanfare", owner=0)
        self.assertEqual(len(env.boards[0]), 5)
        self.assertEqual({c["name"] for c in env.hands[0]},
                         {"elf-a", "elf-b"})

    def test_hand_full_draw_burns_no_summon(self):
        # Step111A/E：手牌滿時抽出的牌棄置於墓場（燒牌，官方規則），
        # 不進手牌、不觸發 card_drawn、不召喚；牌庫仍消耗。
        # 本例牌庫僅 1 張：第一次抽牌燒掉 elf-a，第二次抽牌時
        # 牌庫已空 → 依官方規則該玩家敗北（hp=0）。
        env = _env()
        env.hands[0] = [_card("hand%d" % i, cost=1)
                        for i in range(9)]
        env.decks[0] = [self._elf("elf-a")]
        env.execute_compiled_branches(
            self._alien_card(), "fanfare", owner=0)
        self.assertEqual(len(env.hands[0]), 9)
        self.assertEqual(len(env.boards[0]), 0)
        self.assertEqual(len(env.decks[0]), 0)
        self.assertEqual(env.graveyard[0], 1)
        self.assertEqual([c["name"] for c in env.graveyard_cards[0]],
                         ["elf-a"])
        self.assertEqual(env.hp[0], 0)

    def test_empty_deck_draw_loses(self):
        # Step111A/E：必須抽牌而牌庫為空時該玩家敗北（官方規則）。
        # 舊名 test_empty_deck_noop 釘住錯誤行為，已更正。
        env = _env()
        env.decks[0] = []
        env.execute_compiled_branches(
            self._alien_card(), "fanfare", owner=0)
        self.assertEqual(env.boards[0], [])
        self.assertEqual(env.hands[0], [])
        self.assertEqual(env.hp[0], 0)
        self.assertEqual(env._first_lethal, 0)

    def test_last_drawn_records_plain_draw(self):
        env = _env()
        env.decks[0] = [_card("filler", cost=1),
                        _card("target-card", cost=2)]
        draw_card = _card("draw-card", branches=[
            {"trigger": "fanfare", "actions": [
                {"action_type": "draw", "value": 1}]}])
        env.execute_compiled_branches(draw_card, "fanfare", owner=0)
        self.assertEqual([c["name"] for c in env._last_drawn],
                         ["target-card"])
        self.assertEqual(len(env.decks[0]), 1)


class TestStep99EGrantLastWords(unittest.TestCase):
    def _grant(self, env, target_idx=0):
        grant_card = _card("reaper", cost=2, type="spell", branches=[
            {"trigger": "fanfare", "actions": [
                {"action_type": "grant_last_words", "value": 1,
                 "target": "chosen_my_follower"}]}])
        env.execute_compiled_branches(
            grant_card, "fanfare", owner=0, chosen_my=target_idx)

    def _target(self, env):
        follower = Follower(
            _card("test-follower", atk=2, hp=2, cost=2),
            summon_sick=False)
        env.boards[0] = [follower]
        return follower

    def test_granted_last_words_summons_same_name(self):
        env = _env()
        follower = self._target(env)
        self._grant(env)
        self.assertEqual(len(follower.granted_branches), 1)
        self.assertEqual(
            follower.granted_branches[0]["trigger"], "last_words")
        _destroy_board_follower(env, 0, follower)
        self.assertEqual(len(env.boards[0]), 1)
        self.assertEqual(env.boards[0][0].name, "test-follower")
        self.assertEqual((env.boards[0][0].atk, env.boards[0][0].hp),
                         (2, 2))
        self.assertEqual(env.boards[0][0].granted_branches, [])
        self.assertEqual(len(env.graveyard_cards[0]), 1)

    def test_summon_uses_printed_stats_not_buffed(self):
        env = _env()
        follower = self._target(env)
        follower.atk, follower.hp, follower.max_hp = 5, 5, 5
        self._grant(env)
        _destroy_board_follower(env, 0, follower)
        self.assertEqual((env.boards[0][0].atk, env.boards[0][0].hp),
                         (2, 2))

    def test_silenced_before_death_no_summon(self):
        env = _env()
        follower = self._target(env)
        self._grant(env)
        follower.silence()
        self.assertEqual(follower.granted_branches, [])
        _destroy_board_follower(env, 0, follower)
        self.assertEqual(env.boards[0], [])

    def test_temp_silence_restores_grant(self):
        env = _env()
        follower = self._target(env)
        self._grant(env)
        follower.silence("until_end_of_turn")
        self.assertEqual(follower.granted_branches, [])
        follower.remove_temp_effects()
        self.assertEqual(len(follower.granted_branches), 1)
        _destroy_board_follower(env, 0, follower)
        self.assertEqual(len(env.boards[0]), 1)
        self.assertEqual(env.boards[0][0].name, "test-follower")

    def test_double_grant_summons_twice(self):
        env = _env()
        follower = self._target(env)
        self._grant(env)
        self._grant(env)
        self.assertEqual(len(follower.granted_branches), 2)
        _destroy_board_follower(env, 0, follower)
        self.assertEqual(len(env.boards[0]), 2)
        self.assertTrue(all(f.name == "test-follower"
                            for f in env.boards[0]))

    def test_banish_does_not_fire_granted_last_words(self):
        env = _env()
        follower = self._target(env)
        self._grant(env)
        banish_card = _card("banish-card", branches=[
            {"trigger": "fanfare", "actions": [
                {"action_type": "banish_follower",
                 "target": "chosen_my_follower"}]}])
        env.execute_compiled_branches(
            banish_card, "fanfare", owner=0, chosen_my=0)
        self.assertEqual(env.boards[0], [])
        self.assertEqual(len(env.graveyard_cards[0]), 0)

    def test_grant_survives_clone(self):
        env = _env()
        follower = self._target(env)
        self._grant(env)
        clone = env.clone()
        self.assertEqual(
            len(clone.boards[0][0].granted_branches), 1)
        _destroy_board_follower(clone, 0, clone.boards[0][0])
        self.assertEqual(len(clone.boards[0]), 1)
        self.assertEqual(clone.boards[0][0].name, "test-follower")
        self.assertEqual(len(env.boards[0]), 1)
        self.assertEqual(env.boards[0][0].name, "test-follower")


class TestStep99EUsedCosts(unittest.TestCase):
    def _prison(self):
        return _amulet("prison", cost=8,
                       branches=DRAFT_PRISON_FULL["branches"])

    def _place_prison(self, env):
        prison = self._prison()
        env.amulet_entities[0] = [{"card": prison, "countdown": None}]
        env.amulet_count[0] = 1
        return prison

    def test_playing_cards_records_original_costs(self):
        env = _env()
        env.hands[0] = [_card("cost3-follower", atk=1, hp=1, cost=3),
                        _card("cost2-spell", cost=2, type="spell")]
        self.assertTrue(env.step(0))
        self.assertTrue(env.step(0))
        self.assertEqual(env.used_costs[0], {3, 2})
        self.assertEqual(env.used_costs[1], set())
        self.assertEqual(
            env._metric("used_costs_covered_count", 0), 2)

    def test_full_coverage_self_destructs_and_last_words_fire(self):
        env = _env()
        env.used_costs[0] = {1, 2, 3, 4, 5, 6, 7, 8}
        self.assertEqual(
            env._metric("used_costs_covered_count", 0), 8)
        dead = _card("destroyed-follower", atk=2, hp=2, cost=2)
        env.graveyard_cards[0] = [dead]
        env.destroyed_cards[0] = [dict(c, _entered_field=True) for c in env.graveyard_cards[0]]  # Step175 入過場已破壞池
        env.graveyard[0] = 1
        prison = self._place_prison(env)
        env.execute_compiled_branches(
            prison, "end_of_turn", owner=0)
        self.assertEqual(env.amulet_entities[0], [])
        self.assertEqual(env.amulet_count[0], 0)
        self.assertEqual(len(env.boards[0]), 1)
        self.assertEqual(env.boards[0][0].name, "destroyed-follower")
        self.assertEqual((env.boards[0][0].atk, env.boards[0][0].hp),
                         (5, 5))

    def test_incomplete_coverage_no_self_destruct(self):
        env = _env()
        env.used_costs[0] = {1, 2, 3, 4, 5, 6, 7}
        self.assertEqual(
            env._metric("used_costs_covered_count", 0), 7)
        prison = self._place_prison(env)
        env.execute_compiled_branches(
            prison, "end_of_turn", owner=0)
        self.assertEqual(len(env.amulet_entities[0]), 1)
        self.assertEqual(env.amulet_count[0], 1)
        self.assertEqual(env.boards[0], [])

    def test_costs_outside_1_to_8_do_not_count(self):
        env = _env()
        env.used_costs[0] = {0, 1, 2, 3, 4, 5, 6, 7, 9, 10}
        self.assertEqual(
            env._metric("used_costs_covered_count", 0), 7)
        prison = self._place_prison(env)
        env.execute_compiled_branches(
            prison, "end_of_turn", owner=0)
        self.assertEqual(len(env.amulet_entities[0]), 1)

    def test_used_costs_survive_clone_independently(self):
        env = _env()
        env.used_costs[0] = {1, 2, 3}
        clone = env.clone()
        self.assertEqual(clone.used_costs[0], {1, 2, 3})
        clone.used_costs[0].add(4)
        self.assertEqual(env.used_costs[0], {1, 2, 3})
        self.assertEqual(clone.used_costs[0], {1, 2, 3, 4})

    def test_threshold_metric_form_is_equivalent(self):
        env = _env()
        env.used_costs[0] = {1, 2, 3, 4, 5, 6, 7, 8}
        branch = {"trigger": "end_of_turn",
                  "condition_type": "threshold",
                  "condition_metric": "used_costs_covered_count",
                  "condition_op": "==",
                  "condition_threshold": 8}
        self.assertTrue(env._condition_met(branch, 0, {}))
        env.used_costs[0] = {1, 2, 3}
        self.assertFalse(env._condition_met(branch, 0, {}))


if __name__ == "__main__":
    unittest.main()
