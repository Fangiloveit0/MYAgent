# -*- coding: utf-8 -*-
"""Step99 D2 test file (part 1)."""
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

from compile_effects_llm import (  # noqa: E402
    _split_segments, validate_override_effects)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from token_stats import lookup_token  # noqa: E402


# --- Step 100 drafts (validated here, written to overrides in Step 100) ---
# 10964120: amulet destroyed -> sequential (1) dmg 3 to 2 random opp
# followers, (2) heal 2, (3) summon Holy Falcon; evolve destroys all
# own amulets.
DRAFT_ORUMELIO = {
    "target_mode": "none", "keywords": [],
    "branches": [
        {"trigger": "ally_amulet_destroyed", "sequence_index": 1,
         "actions": [{"action_type": "dmg_follower", "value": 3,
                      "target": "random_opp_follower",
                      "target_count": 2}]},
        {"trigger": "ally_amulet_destroyed", "sequence_index": 2,
         "actions": [{"action_type": "heal", "value": 2,
                      "target": "my_leader"}]},
        {"trigger": "ally_amulet_destroyed", "sequence_index": 3,
         "actions": [{"action_type": "summon_follower", "value": 2,
                      "hp_value": 2, "secondary_value": 1,
                      "token_name": "神聖獵鷹"}]},
        {"trigger": "evolve",
         "actions": [{"action_type": "destroy_amulet",
                      "target": "all_my_followers"}]}]}
# 11064120: opp follower vanishes on own turn -> copy-summon it;
# cannot attack; evolve banishes a chosen opp follower.
DRAFT_IDOL = {
    "target_mode": "none", "keywords": ["intimidate"],
    "light_rune": True, "cannot_attack": True,
    "branches": [
        {"trigger": "opp_card_vanished", "event_own_turn": True,
         "actions": [{"action_type": "summon_last_vanished"}]},
        {"trigger": "evolve",
         "actions": [{"action_type": "banish_follower",
                      "target": "chosen_opp_follower"}]}]}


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
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "is_earth_sigil": False,
                           "branches": branches or []}}
    card.update(extra)
    return card


def _orumelio_card():
    card = _card("翼天的轉變‧奧魯梅利歐", cost=6, atk=3, hp=5)
    card["effects_v2"] = DRAFT_ORUMELIO
    return card


def _idol_card():
    card = _card("亞教的偶像", cost=6, atk=0, hp=4)
    card["effects_v2"] = DRAFT_IDOL
    return card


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


def _add_amulet(env, side, countdown=None):
    env.amulet_entities[side].append(
        {"card": _card("護符", ctype="amulet", atk=0, hp=0),
         "countdown": countdown})
    env.amulet_count[side] += 1


def _destroy_own_amulets(env, owner=0):
    helper = _card("拆符者", branches=[
        _branch("fanfare", [_act("destroy_amulet",
                                 target="all_my_followers")])])
    env.execute_compiled_branches(helper, trigger="fanfare", owner=owner)


def _banish_opp_follower(env, owner=0):
    helper = _card("放逐者", branches=[
        _branch("fanfare", [_act("banish_follower",
                                 target="chosen_opp_follower")])])
    env.execute_compiled_branches(helper, trigger="fanfare", owner=owner)


class TestStep99D2Validator(unittest.TestCase):
    def test_drafts_validate(self):
        for label, draft in (("10964120", DRAFT_ORUMELIO),
                             ("11064120", DRAFT_IDOL)):
            self.assertTrue(validate_override_effects(draft, label))

    def test_new_enum_members(self):
        import typing
        from compile_effects_llm import ActionType, TriggerType
        triggers = set(typing.get_args(TriggerType))
        actions = set(typing.get_args(ActionType))
        self.assertIn("ally_amulet_destroyed", triggers)
        self.assertIn("opp_card_vanished", triggers)
        self.assertIn("summon_last_vanished", actions)

    def test_trigger_phrase_markers(self):
        segs = _split_segments("當自己的護符卡被破壞時，發動能力。")
        self.assertEqual(segs[0][0], "ally_amulet_destroyed")
        segs = _split_segments(
            "當敵方的從者卡在戰場上消失時，如果是自己的回合，"
            "則會將其複製1張並召喚到自己的戰場上。")
        self.assertEqual(segs[0][0], "opp_card_vanished")

    def test_holy_falcon_token_stats(self):
        hit = lookup_token("神聖獵鷹")
        self.assertIsNotNone(hit)
        self.assertEqual((hit["atk"], hit["hp"], hit["cost"]), (2, 2, 3))
        # Step106C：官方 90061110 skill_text【疾馳】，本庫約定
        # 疾馳→"storm"（突進→"rush"）；Step102 已更正 token_stats
        # 為 ["storm"]，原 "rush" 預期過期。
        self.assertIn("storm", hit["keywords"])


class TestStep99D2Sequential(unittest.TestCase):
    def _setup(self):
        env = _env()
        card = _orumelio_card()
        env.boards[0] = [Follower(card)]
        env.boards[1] = [Follower(_card("敵怪A", atk=3, hp=5)),
                         Follower(_card("敵怪B", atk=3, hp=5))]
        env.hp = [18, 20]
        return env, card

    def test_first_trigger_damages_two_random_opp(self):
        env, _ = self._setup()
        _add_amulet(env, 0)
        _destroy_own_amulets(env)
        self.assertEqual(len(env.amulet_entities[0]), 0)
        self.assertEqual([f.hp for f in env.boards[1]], [2, 2])
        self.assertEqual(env.hp[0], 18)  # 未觸發(2)回復
        self.assertEqual(len(env.boards[0]), 1)  # 未觸發(3)召喚

    def test_sequence_cycles_back_to_first_after_third(self):
        env, _ = self._setup()
        # 第 1 次：(1) 敵方兩怪 5 -> 2
        _add_amulet(env, 0)
        _destroy_own_amulets(env)
        self.assertEqual([f.hp for f in env.boards[1]], [2, 2])
        # 第 2 次：(2) 主戰者 18 -> 20
        _add_amulet(env, 0)
        _destroy_own_amulets(env)
        self.assertEqual(env.hp[0], 20)
        self.assertEqual([f.hp for f in env.boards[1]], [2, 2])
        # 第 3 次：(3) 召喚神聖獵鷹 2/2 疾馳
        _add_amulet(env, 0)
        _destroy_own_amulets(env)
        self.assertEqual(len(env.boards[0]), 2)
        falcon = env.boards[0][1]
        self.assertEqual(falcon.name, "神聖獵鷹")
        self.assertEqual((falcon.atk, falcon.hp), (2, 2))
        self.assertTrue(falcon.can_attack)  # 疾馳
        # Step106C：官方 90061110【疾馳】；本庫約定疾馳→"storm"
        # （module_1_database.py:19-20、compile_effects_llm
        # _KEYWORD_ZH），Step102 已把 token_stats 更正為 storm，
        # 故召喚體可打臉；原 assertFalse 是 rush 時代的過期預期。
        self.assertTrue(falcon.can_face)
        # 第 4 次：循環回 (1)——官網 Q&A：(3)發動後下次仍發動(1)；
        # 兩怪 2 血吃 3 傷死亡清場，且不重複召喚獵鷹
        _add_amulet(env, 0)
        _destroy_own_amulets(env)
        self.assertEqual(len(env.boards[1]), 0)
        self.assertEqual(len(env.boards[0]), 2)

    def test_opp_amulet_and_banish_do_not_trigger(self):
        env, _ = self._setup()
        # 破壞敵方護符：不觸發（觸發對象限「自己的護符卡」）
        _add_amulet(env, 1)
        helper = _card("拆敵符者", branches=[
            _branch("fanfare", [_act("destroy_amulet",
                                     target="all_opp_followers")])])
        env.execute_compiled_branches(helper, trigger="fanfare", owner=0)
        self.assertEqual(len(env.amulet_entities[1]), 0)
        self.assertEqual([f.hp for f in env.boards[1]], [5, 5])
        self.assertEqual(env.hp[0], 18)
        # 自己護符消失（banish_amulet）：不觸發（消失≠破壞）
        _add_amulet(env, 0)
        banisher = _card("消符者", branches=[
            _branch("fanfare", [_act("banish_amulet", side="my")])])
        env.execute_compiled_branches(banisher, trigger="fanfare", owner=0)
        self.assertEqual(len(env.amulet_entities[0]), 0)
        self.assertEqual([f.hp for f in env.boards[1]], [5, 5])
        self.assertEqual(len(env.boards[0]), 1)

    def test_countdown_expiry_dispatches(self):
        # 倒數歸零破壞（回合開始）亦分派 ally_amulet_destroyed
        env, _ = self._setup()
        env.active = 1  # 敵方回合結束 -> 回到自己回合開始，倒數-1
        _add_amulet(env, 0, countdown=1)
        self.assertTrue(env.step(158))  # 結束回合
        self.assertEqual(env.active, 0)
        self.assertEqual(len(env.amulet_entities[0]), 0)
        self.assertEqual([f.hp for f in env.boards[1]], [2, 2])

    def test_evolve_destroys_all_amulets_and_chains_sequence(self):
        # 進化時破壞全部自己護符：每張護符各觸發一次依序能力
        # （2 張護符 -> (1)傷害 + (2)回復），連鎖確實發生
        env, card = self._setup()
        _add_amulet(env, 0)
        _add_amulet(env, 0)
        env.execute_compiled_branches(
            card, trigger="evolve", owner=0,
            self_follower=env.boards[0][0])
        self.assertEqual(len(env.amulet_entities[0]), 0)
        self.assertEqual(env.amulet_count[0], 0)
        self.assertEqual([f.hp for f in env.boards[1]], [2, 2])
        self.assertEqual(env.hp[0], 20)


class TestStep99D2OppVanished(unittest.TestCase):
    def _setup(self, active=0):
        env = _env()
        env.active = active
        card = _idol_card()
        env.boards[0] = [Follower(card)]
        env.boards[1] = [Follower(_card("敵怪", atk=4, hp=5))]
        return env, card

    def test_copy_vanished_on_own_turn(self):
        env, _ = self._setup(active=0)
        _banish_opp_follower(env)
        self.assertEqual(len(env.boards[1]), 0)
        self.assertEqual(len(env.boards[0]), 2)
        copy = env.boards[0][1]
        self.assertEqual(copy.name, "敵怪")
        self.assertEqual((copy.atk, copy.hp), (4, 5))

    def test_no_copy_off_own_turn(self):
        env, _ = self._setup(active=1)  # 敵方回合消失：不觸發
        _banish_opp_follower(env)
        self.assertEqual(len(env.boards[1]), 0)
        self.assertEqual(len(env.boards[0]), 1)  # 只有偶像本體

    def test_vanished_token_copied(self):
        env = _env()
        env.active = 0
        env.boards[0] = [Follower(_idol_card())]
        token = _card("神聖獵鷹", cost=3, atk=2, hp=2)
        token["keywords"] = ["rush"]
        env.boards[1] = [Follower(token)]
        _banish_opp_follower(env)
        self.assertEqual(len(env.boards[0]), 2)
        copy = env.boards[0][1]
        self.assertEqual(copy.name, "神聖獵鷹")
        self.assertEqual((copy.atk, copy.hp), (2, 2))
        self.assertTrue(copy.can_attack)  # 疾馳複製體可攻擊從者

    def test_buffed_vanished_copy_keeps_current_stats(self):
        env = _env()
        env.active = 0
        env.boards[0] = [Follower(_idol_card())]
        buffed = Follower(_card("敵怪", atk=4, hp=5))
        buffed.atk = 6
        buffed.hp = 7
        buffed.max_hp = 7
        env.boards[1] = [buffed]
        _banish_opp_follower(env)
        copy = env.boards[0][1]
        self.assertEqual((copy.atk, copy.hp), (6, 7))

    def test_evolve_banish_triggers_copy(self):
        # 進化時使其消失：自己回合，消失後觸發複製（連鎖確實發生）
        env, card = self._setup(active=0)
        env.execute_compiled_branches(
            card, trigger="evolve", owner=0,
            self_follower=env.boards[0][0])
        self.assertEqual(len(env.boards[1]), 0)
        self.assertEqual(len(env.boards[0]), 2)
        self.assertEqual(env.boards[0][1].name, "敵怪")

    def test_cannot_attack(self):
        env, _ = self._setup(active=0)
        idol = env.boards[0][0]
        self.assertTrue(idol.cannot_attack)
        idol.atk = 3  # 排除 0 攻本身不可攻擊的干擾
        idol.can_attack = True
        idol.can_face = True
        mask = env.get_legal_mask()
        # 攻擊動作：127 + 0*6 + (0 打臉 / 1..5 指定敵怪)
        for slot in range(6):
            self.assertEqual(mask[127 + slot], 0.0)


if __name__ == "__main__":
    unittest.main()
