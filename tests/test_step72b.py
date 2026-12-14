# -*- coding: utf-8 -*-
"""Step72B：牌效模擬器全面盤點（沉默/交換手牌/紋章/倒數等）。"""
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


def _card(name="卡", cost=1, atk=2, hp=2, ctype="follower",
          keywords=None, branches=None, **extra):
    card = {"id": name, "name": name, "type": ctype, "cost": cost,
            "atk": atk, "hp": hp, "keywords": keywords or [],
            "target": extra.pop("target", "none"),
            "effects_v2": {"target_mode": "none",
                           "keywords": list(keywords or []),
                           "is_earth_sigil": False,
                           "branches": branches or []}}
    card.update(extra)
    return card


def _env():
    env = SVHeadlessEnv([], [], seed=72)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}") for i in range(10)],
                 [_card(f"敵牌庫{i}") for i in range(10)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


def _play(env, card, t_idx=0, side=0):
    env.active = side
    env.hands[side] = [card]
    env.cur_pp[side] = 10
    assert env.step(t_idx)
    return env


class TestSilence(unittest.TestCase):
    def test_silence_clears_keywords_flags_and_last_words(self):
        env = _env()
        foe = Follower(_card(
            "守護謝幕", atk=3, hp=3,
            keywords=["ward", "bane", "drain", "barrier"],
            branches=[_branch("last_words", [_act("draw", 1)])]),
            summon_sick=False)
        foe.untargetable = True
        foe.cannot_be_destroyed_by_effects = True
        env.boards[1] = [foe]
        spell = _card("全體沉默", ctype="spell", branches=[
            _branch("fanfare", [_act(
                "silence", target="all_opp_followers")])])
        _play(env, spell)
        self.assertTrue(foe.silenced)
        self.assertFalse(foe.ward or foe.bane or foe.drain
                         or foe.barrier or foe.untargetable
                         or foe.cannot_be_destroyed_by_effects)
        self.assertEqual((foe.atk, foe.hp), (3, 3))
        before = len(env.hands[1])
        kill = _card("破壞", ctype="spell", target="opp_follower",
                     branches=[_branch("fanfare", [_act(
                         "destroy_follower",
                         target="chosen_opp_follower")])])
        _play(env, kill, t_idx=2)
        self.assertEqual(env.boards[1], [])
        self.assertEqual(len(env.hands[1]), before)
        self.assertEqual(env.graveyard[1], 1)

    def test_silence_storm_entered_this_turn_cannot_attack(self):
        env = _env()
        storm = Follower(_card("疾馳", keywords=["storm"]))
        self.assertTrue(storm.can_attack and storm.can_face)
        env.boards[1] = [storm]
        spell = _card("沉默", ctype="spell", target="opp_follower",
                      branches=[_branch("fanfare", [_act(
                          "silence",
                          target="chosen_opp_follower")])])
        _play(env, spell, t_idx=2)
        self.assertFalse(storm.can_attack)
        self.assertFalse(storm.can_face)

    def test_silence_old_follower_can_still_attack_face(self):
        old = Follower(_card("疾馳", keywords=["storm"]),
                       summon_sick=False)
        old.silence()
        self.assertTrue(old.can_attack and old.can_face)

    def test_silence_removes_cannot_attack_and_clone_keeps(self):
        env = _env()
        f = Follower(_card("不能攻擊"), summon_sick=False)
        f.cannot_attack = True
        f.silence()
        self.assertFalse(f.cannot_attack)
        env.boards[0] = [f]
        clone = env.clone()
        self.assertTrue(clone.boards[0][0].silenced)
        self.assertFalse(clone.boards[0][0].cannot_attack)

    def test_silenced_strike_trigger_does_not_fire(self):
        env = _env()
        f = Follower(_card("觸發", atk=2, hp=5, branches=[
            _branch("strike", [_act("dmg_face", 3)])]),
            summon_sick=False)
        f.silence()
        env.boards[0] = [f]
        env.step(127)
        self.assertEqual(env.hp[1], 18)


class TestSwapHands(unittest.TestCase):
    def test_swap_hands_exchanges_entire_hands(self):
        env = _env()
        env.hands[1] = [_card("敵甲"), _card("敵乙")]
        spell = _card("交換", ctype="spell", branches=[
            _branch("fanfare", [_act("swap_hands")])])
        env.hands[0] = [spell, _card("我甲")]
        env.step(0)
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["敵甲", "敵乙"])
        self.assertEqual([c["name"] for c in env.hands[1]],
                         ["我甲"])


class TestAmuletEmblemCountdown(unittest.TestCase):
    def test_countdown_amulet_expires_with_last_words(self):
        env = _env()
        amulet = _card("倒數符", ctype="amulet", atk=0, hp=0,
                       branches=[_branch(
                           "last_words", [_act("draw", 1)])],
                       skill_text="【倒數_1】【謝幕曲】抽1張牌。")
        _play(env, amulet)
        self.assertEqual(env.amulet_count[0], 1)
        self.assertEqual(env.amulet_entities[0][0]["countdown"], 1)
        env.step(158)
        self.assertEqual(env.amulet_count[0], 1)
        env.step(158)
        self.assertEqual(env.amulet_count[0], 0)
        self.assertEqual(env.amulet_entities[0], [])
        self.assertEqual(env.graveyard[0], 0)  # Step194 護符不計墓地
        self.assertEqual(len(env.hands[0]), 2)

    def test_destroy_amulet_fires_last_words(self):
        env = _env()
        amulet = _card("謝幕符", ctype="amulet", atk=0, hp=0,
                       branches=[_branch(
                           "last_words", [_act("dmg_face", 2)])])
        _play(env, amulet)
        spell = _card("拆符", ctype="spell", branches=[
            _branch("fanfare", [_act(
                "destroy_amulet",
                target="chosen_opp_follower")])])
        _play(env, spell, side=1)
        self.assertEqual(env.amulet_count[0], 0)
        self.assertEqual(env.hp[1], 18)

    def test_emblem_not_amulet_and_start_trigger_fires(self):
        env = _env()
        env.boards[0] = [Follower(_card(f"滿{i}")) for i in range(5)]
        emblem = _card("紋章", ctype="amulet", atk=0, hp=0,
                       branches=[_branch(
                           "start_of_turn", [_act("heal", 1)])])
        emblem["effects_v2"]["is_emblem"] = True
        env.hp[0] = 10
        _play(env, emblem)
        self.assertEqual(env.amulet_count[0], 0)
        self.assertEqual(len(env.emblems[0]), 1)
        env.step(158)
        env.step(158)
        self.assertEqual(env.hp[0], 11)

    def test_earth_sigil_not_double_counted_as_amulet(self):
        env = _env()
        sigil = _card("土之印", ctype="amulet", atk=0, hp=0)
        sigil["effects_v2"]["is_earth_sigil"] = True
        _play(env, sigil)
        self.assertEqual(env.earth_sigils[0], 1)
        self.assertEqual(env.amulet_count[0], 0)
        self.assertEqual(env._metric("my_amulet_count", 0), 1)

    def test_unsupported_accelerate_branch_suppressed(self):
        env = _env()
        card = _card("激奏卡", branches=[
            _branch("fanfare", [_act("draw", 2)],
                    condition_type="unsupported",
                    condition_threshold=2),
            _branch("unsupported", [_act("draw", 2)]),
            _branch("fanfare", [_act("heal", 1)])])
        env.hp[0] = 10
        _play(env, card)
        self.assertEqual(len(env.hands[0]), 0)
        self.assertEqual(env.hp[0], 11)


class TestKeywordAndCombatFixes(unittest.TestCase):
    def test_v2_only_keywords_apply(self):
        card = _card("v2守護", keywords=[])
        card["effects_v2"]["keywords"] = ["ward", "storm"]
        f = Follower(card)
        self.assertTrue(f.ward)
        self.assertTrue(f.can_attack and f.can_face)

    def test_ambush_lost_after_attacking(self):
        env = _env()
        f = Follower(_card("潛伏", keywords=["ambush"]),
                     summon_sick=False)
        env.boards[0] = [f]
        env.step(127)
        self.assertFalse(f.ambush)

    def test_destroy_bypasses_super_evolve_immune(self):
        env = _env()
        foe = Follower(_card("超進化", hp=5), summon_sick=False)
        foe.immune_turn = True
        foe.super_evolved = True
        env.boards[1] = [foe]
        spell = _card("破壞", ctype="spell", target="opp_follower",
                      branches=[_branch("fanfare", [_act(
                          "destroy_follower",
                          target="chosen_opp_follower")])])
        _play(env, spell, t_idx=2)
        self.assertEqual(env.boards[1], [])

    def test_banish_no_last_words_no_graveyard(self):
        env = _env()
        foe = Follower(_card("謝幕", branches=[
            _branch("last_words", [_act("draw", 1)])]))
        env.boards[1] = [foe]
        spell = _card("放逐", ctype="spell", target="opp_follower",
                      branches=[_branch("fanfare", [_act(
                          "banish_follower",
                          target="chosen_opp_follower")])])
        _play(env, spell, t_idx=2)
        self.assertEqual(env.boards[1], [])
        self.assertEqual(env.graveyard[1], 0)
        self.assertEqual(len(env.hands[1]), 0)

    def test_leader_damaged_fires_on_combat_face(self):
        env = _env()
        watcher = Follower(_card("守望", branches=[
            _branch("leader_damaged", [_act("draw", 1)])]),
            summon_sick=False)
        env.boards[1] = [watcher]
        env.boards[0] = [Follower(_card("打手", atk=2),
                                  summon_sick=False)]
        env.step(127)
        self.assertEqual(env.hp[1], 18)
        self.assertEqual(len(env.hands[1]), 1)

    def test_evolve_mask_blocks_repeat_evolution(self):
        env = _env()
        f = Follower(_card("已進化"), summon_sick=False)
        f.evolved = True
        env.boards[0] = [f]
        mask = env.get_legal_mask()
        self.assertEqual(mask[117], 0)
        # Step75：已進化者不可再超進化（原斷言1為bug）
        self.assertEqual(mask[122], 0)
        f.super_evolved = True
        self.assertEqual(env.get_legal_mask()[122], 0)

    def test_remove_storm_entered_this_turn(self):
        f = Follower(_card("疾馳", keywords=["storm"]))
        f.remove_keyword("storm")
        self.assertFalse(f.can_attack or f.can_face)


class TestTargetsAndCounters(unittest.TestCase):
    def test_chosen_my_multi_target(self):
        env = _env()
        env.boards[0] = [Follower(_card(f"友{i}", atk=i, hp=5),
                                  summon_sick=False)
                         for i in range(3)]
        spell = _card("群增", ctype="spell", target="my_follower",
                      branches=[_branch("fanfare", [_act(
                          "buff_follower", 1, 1,
                          target="chosen_my_follower",
                          target_count=2)])])
        _play(env, spell, t_idx=8)
        buffed = [f for f in env.boards[0] if f.hp == 6]
        self.assertEqual(len(buffed), 2)

    def test_necromancy_consumes_graveyard_identity(self):
        env = _env()
        env.graveyard[0] = 2
        env.graveyard_cards[0] = [_card("亡甲", cost=3),
                                  _card("亡乙", cost=3)]
        spell = _card("死靈", ctype="spell", branches=[
            _branch("fanfare", [_act("draw", 1)],
                    condition_type="necromancy",
                    condition_threshold=2)])
        _play(env, spell)
        # 死靈術消耗 2，法術本身進墓地 +1
        self.assertEqual(env.graveyard[0], 1)
        self.assertEqual([c["name"] for c in
                          env.graveyard_cards[0]], ["死靈"])

    def test_add_to_hand_recovers_real_graveyard_card(self):
        env = _env()
        env.graveyard[0] = 1
        env.graveyard_cards[0] = [_card("回收目標", cost=4, atk=4,
                                        hp=4)]
        spell = _card("回收", ctype="spell", branches=[
            _branch("fanfare", [_act(
                "add_to_hand", 1, source="graveyard",
                filter_type="follower")])])
        _play(env, spell)
        self.assertEqual(env.hands[0][0]["name"], "回收目標")
        self.assertEqual(env.graveyard[0], 0)  # Step194 法術不計墓地，回收扣1

    def test_burial_feeds_reanimate_pool(self):
        env = _env()
        spell = _card("葬送", ctype="spell", branches=[
            _branch("fanfare", [_act("reanimate", 3, 1)],
                    condition_type="burial_rite",
                    condition_threshold=1)])
        env.hands[0] = [spell, _card("素材", cost=3, atk=3, hp=3)]
        env.step(0)
        self.assertEqual(len(env.boards[0]), 1)
        self.assertEqual(env.boards[0][0].name, "素材")

    def test_transform_to_storm_can_face(self):
        env = _env()
        env.boards[0] = [Follower(_card("原形", atk=1, hp=1))]
        spell = _card("變身", ctype="spell", target="my_follower",
                      branches=[_branch("fanfare", [_act(
                          "transform_follower", 3, hp_value=3,
                          keyword="storm",
                          target="chosen_my_follower")])])
        _play(env, spell, t_idx=8)
        new = env.boards[0][0]
        self.assertTrue(new.can_attack and new.can_face)

    def test_choose_branch_context_not_mutating_original(self):
        env = _env()
        attacker = Follower(_card("攻擊者", atk=2, hp=5),
                            summon_sick=False)
        defender = Follower(_card("防禦者", atk=1, hp=5, branches=[
            _branch("attacked", [_act(
                "buff_follower", 5, 0, target="attacker")],
                choose_group=1),
            _branch("attacked", [_act("draw", 1)],
                    choose_group=1)]), summon_sick=False)
        env.boards[0] = [attacker]
        env.boards[1] = [defender]
        env.step(128)
        self.assertIn(attacker.atk, (2, 7))


class TestCompilerConventions72(unittest.TestCase):
    def test_gain_rally_and_cost_increase_hand(self):
        env = _env()
        env.hands[1] = [_card("敵牌", cost=2)]
        spell = _card("干擾", ctype="spell", branches=[
            _branch("fanfare", [
                _act("gain_rally", 2),
                _act("cost_increase_hand", 1, target="opp_leader")])])
        _play(env, spell)
        self.assertEqual(env.rally_count[0], 2)
        self.assertEqual(env._effective_cost(env.hands[1][0]), 3)

    def test_discard_both_players_with_filter(self):
        env = _env()
        env.hands[1] = [_card("敵法", ctype="spell"),
                        _card("敵從")]
        spell = _card("雙方棄", ctype="spell", branches=[
            _branch("fanfare", [_act(
                "discard_hand", 1, target="both_players",
                filter_type="spell")])])
        env.hands[0] = [spell, _card("我法", ctype="spell"),
                        _card("我從")]
        env.step(0)
        self.assertEqual([c["name"] for c in env.hands[0]], ["我從"])
        self.assertEqual([c["name"] for c in env.hands[1]], ["敵從"])
        self.assertEqual(env.graveyard, [0, 0])  # Step194 捨棄不計墓地

    def test_gain_pseudo_keyword_temp_expiry(self):
        env = _env()
        foe = Follower(_card("敵"), summon_sick=False)
        env.boards[1] = [foe]
        spell = _card("封鎖", ctype="spell", target="opp_follower",
                      branches=[_branch("fanfare", [_act(
                          "gain_keyword", keyword="cannot_attack",
                          target="chosen_opp_follower",
                          duration="until_end_of_turn")])])
        _play(env, spell, t_idx=2)
        self.assertTrue(foe.cannot_attack)
        foe.remove_temp_effects()
        self.assertFalse(foe.cannot_attack)

    def test_temp_silence_expires(self):
        f = Follower(_card("守護", keywords=["ward"]),
                     summon_sick=False)
        f.silence("until_end_of_turn")
        self.assertTrue(f.silenced and not f.ward)
        f.remove_temp_effects()
        self.assertFalse(f.silenced)
        self.assertTrue(f.ward)

    def test_destroy_amulet_self_only_own(self):
        env = _env()
        env.amulet_count = [1, 1]
        spell = _card("自毀", ctype="spell", branches=[
            _branch("fanfare", [_act("destroy_amulet",
                                     target="self")])])
        _play(env, spell)
        self.assertEqual(env.amulet_count, [0, 1])


if __name__ == "__main__":
    unittest.main()
