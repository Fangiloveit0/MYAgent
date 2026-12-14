# -*- coding: utf-8 -*-
"""Step102A：護符指定（合併實體索引）——出牌指定槽位沿用既有
每方 5 格（敵方 t=2..6、我方 t=8..12），對應戰場實體（從者＋護符）
0..4，不動 ACTION_SIZE=160 / GLOBAL_DIM=18。破壞/放逐動作依目標
實體類型分派；超進化等無目標槽位的觸發以啟發式決定目標。
測試在本環境不執行，留待本機驗證。"""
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
    CardCompiledSchema, TargetType, validate_override_effects)
from config import ACTION_SIZE, GLOBAL_DIM  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


# --- Step102A 更新後的 4 筆覆寫 effects（與 effect_overrides.json 同步） ---
# 10663210 崇高的天書（official_cht）：入場曲指定 1 張戰場上的其他
# 卡片。將其破壞。如果指定的是自己的護符卡，則會回復自己的 PP 2 點。
# 倒數 2。謝幕曲隨機召喚 1 張與本次對戰中自己已被破壞且原始消費為 2
# 以下，擁有謝幕曲的護符卡同名的卡片到自己的戰場上。
EFFECTS_TOME = {
    "target_mode": "any_card", "keywords": [], "countdown": 2,
    "branches": [
        {"trigger": "fanfare", "actions": [
            {"action_type": "destroy_follower",
             "target": "chosen_any_card", "filter_other": True}]},
        {"trigger": "fanfare", "condition_type": "target_is_my_amulet",
         "condition_threshold": 1, "actions": [
            {"action_type": "restore_pp", "value": 2}]},
        {"trigger": "last_words", "actions": [
            {"action_type": "summon_from_destroyed", "value": 1,
             "filter_type": "amulet", "filter_cost_max": 2,
             "filter_last_words": True}]}]}
# 10664110 崇高的憎惡‧坎蒂瑪（official_cht）：入場曲隨機召喚 2 種與
# 本次對戰中自己已被破壞且原始消費為 2 以下，擁有謝幕曲的護符卡同名
# 的卡片各 1 張到自己的戰場上。超進化時指定 1 張戰場上的其他卡片。
# 將其破壞。如果指定的是自己的護符卡，則會給予敵方戰場上全部的從者
# 卡 3 點傷害。target_mode 維持 none：出牌時入場曲不需指定；超進化
# 動作無目標槽位，目標由 sim 啟發式決定。
EFFECTS_KANTIMA = {
    "target_mode": "none", "keywords": [],
    "branches": [
        {"trigger": "fanfare", "actions": [
            {"action_type": "summon_from_destroyed", "value": 2,
             "distinct_name": True, "filter_type": "amulet",
             "filter_cost_max": 2, "filter_last_words": True}]},
        {"trigger": "super_evolve", "actions": [
            {"action_type": "destroy_follower",
             "target": "chosen_any_card", "filter_other": True}]},
        {"trigger": "super_evolve",
         "condition_type": "target_is_my_amulet",
         "condition_threshold": 1, "actions": [
            {"action_type": "dmg_all_opp", "value": 3,
             "target": "all_opp_followers"}]}]}
# 90064320 天書的深淵（official_cht）：指定 1 張戰場上的卡片。將其破壞。
# 如果指定的是自己的護符卡，則會給予敵方的主戰者 2 點傷害。增加 1 張
# 『天書的深淵』到自己的手牌中。
EFFECTS_ABYSS = {
    "target_mode": "any_card", "keywords": [],
    "branches": [
        {"trigger": "fanfare", "condition_type": "none", "actions": [
            {"action_type": "destroy_follower",
             "target": "chosen_any_card"},
            {"action_type": "add_to_hand", "filter_type": "spell",
             "generated_cost": 1, "source": "generated",
             "token_name": "天書的深淵", "value": 1}]},
        {"trigger": "fanfare", "condition_type": "target_is_my_amulet",
         "condition_threshold": 1, "actions": [
            {"action_type": "dmg_face", "target": "opp_leader",
             "value": 2}]}]}
# 10701310 衰廢之淚（official_cht）：指定 1 張敵方戰場上的卡片。使其消失。
EFFECTS_TEAR = {
    "target_mode": "opp_card", "keywords": [],
    "branches": [
        {"trigger": "fanfare", "condition_type": "none", "actions": [
            {"action_type": "banish_follower",
             "target": "chosen_opp_card"}]}]}

_UPDATED = (
    ("10663210", EFFECTS_TOME),
    ("10664110", EFFECTS_KANTIMA),
    ("90064320", EFFECTS_ABYSS),
    ("10701310", EFFECTS_TEAR),
)


def _card(name="卡", atk=2, hp=2, branches=None, **extra):
    card = {"id": name, "name": name, "type": "follower", "cost": 1,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}
    card.update(extra)
    return card


def _amulet_card(name, cost, last_words=False):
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
    env.amulet_entities = [[], []]
    env.amulet_count = [0, 0]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


def _put_amulet(env, side, card):
    env.amulet_entities[side].append({"card": card, "countdown": None})
    env.amulet_count[side] += 1


def _tome_card():
    return _card("崇高的天書", atk=0, hp=0, cost=4, type="amulet",
                 target="any_card",
                 effects_v2=EFFECTS_TOME)


def _abyss_card():
    return _card("天書的深淵", atk=0, hp=0, cost=1, type="spell",
                 target="any_card",
                 effects_v2=EFFECTS_ABYSS)


def _tear_card():
    return _card("衰廢之淚", atk=0, hp=0, cost=4, type="spell",
                 target="opp_card",
                 effects_v2=EFFECTS_TEAR)


def _kantima_card():
    return _card("崇高的憎惡‧坎蒂瑪", atk=3, hp=3, cost=4,
                 type="follower", target="none",
                 effects_v2=EFFECTS_KANTIMA)


class TestStep102AContractAndValidator(unittest.TestCase):
    def test_contract_unchanged(self):
        # 核心契約：ACTION_SIZE=160、GLOBAL_DIM=18 不動。
        self.assertEqual(ACTION_SIZE, 160)
        self.assertEqual(GLOBAL_DIM, 18)

    def test_new_target_types_exist(self):
        targets = typing.get_args(TargetType)
        for t in ("chosen_any_card", "chosen_opp_card",
                  "chosen_my_card"):
            self.assertIn(t, targets)
        modes = typing.get_args(
            CardCompiledSchema.__annotations__["target_mode"])
        for m in ("any_card", "opp_card", "my_card"):
            self.assertIn(m, modes)

    def test_four_updated_effects_validate(self):
        for label, effects in _UPDATED:
            self.assertTrue(validate_override_effects(effects, label),
                            label)

    def test_chosen_card_rejected_for_non_destroy_action(self):
        bad = {"target_mode": "any_card", "keywords": [],
               "branches": [{"trigger": "fanfare", "actions": [
                   {"action_type": "dmg_follower", "value": 3,
                    "target": "chosen_any_card"}]}]}
        with self.assertRaises(ValueError):
            validate_override_effects(bad, "bad-card-target")

    def test_unknown_target_mode_still_rejected(self):
        bad = {"target_mode": "any_follower", "keywords": [],
               "branches": []}
        with self.assertRaises(ValueError):
            validate_override_effects(bad, "bad-mode")

    def test_overrides_json_matches(self):
        path = os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2",
                            "effect_overrides.json")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        by_id = {}
        for e in data["overrides"]:
            for cid in e.get("card_ids", []):
                by_id[cid] = e
        for label, effects in _UPDATED:
            entry = by_id[int(label)]
            self.assertEqual(entry["effects"]["target_mode"],
                             effects["target_mode"], label)
            self.assertEqual(entry["source"], "Step102 官方原文", label)
            got_targets = [
                a.get("target")
                for b in entry["effects"]["branches"]
                for a in b.get("actions", [])
                if a.get("target", "").startswith("chosen_")]
            want_targets = [
                a.get("target")
                for b in effects["branches"]
                for a in b.get("actions", [])
                if a.get("target", "").startswith("chosen_")]
            self.assertEqual(got_targets, want_targets, label)
        # 10663210/10664110 的 [近似]（護符無法指定）已解除；
        # 90064320 僅剩生成卡複本的 [近似]。
        self.assertNotIn("護符本身無法被指定",
                         by_id[10663210]["reading_notes"])
        self.assertNotIn("護符本身無法被指定",
                         by_id[10664110]["reading_notes"])


class TestStep102ATome(unittest.TestCase):
    def _setup(self):
        env = _env()
        env.boards[0] = [Follower(_card("我方從者", atk=2, hp=2))]
        env.boards[1] = [Follower(_card("敵方從者", atk=2, hp=2))]
        _put_amulet(env, 0, _amulet_card("我方護符", cost=2))
        env.hands[0] = [_tome_card()]
        return env

    def test_mask_offers_combined_slots(self):
        env = self._setup()
        mask = env.get_legal_mask()
        # 合併實體索引：我方 [從者 0, 護符 1]、敵方 [從者 0]。
        self.assertEqual(mask[2], 1.0)   # 敵方從者
        self.assertEqual(mask[8], 1.0)   # 我方從者
        self.assertEqual(mask[9], 1.0)   # 我方護符
        self.assertEqual(mask[3], 0.0)   # 敵方無第 2 實體

    def test_mask_excludes_self(self):
        # 我方場上只有 1 從者：天書打出後自身占護符格，但 mask
        # 不得提供自身未來的槽位（合併索引 1）。
        env = _env()
        env.boards[0] = [Follower(_card("我方從者", atk=2, hp=2))]
        env.hands[0] = [_tome_card()]
        mask = env.get_legal_mask()
        self.assertEqual(mask[8], 1.0)
        self.assertEqual(mask[9], 0.0)

    def test_destroy_my_amulet_restores_pp(self):
        env = self._setup()
        self.assertTrue(env.step(9))  # 我方合併索引 1 = 我方護符
        self.assertEqual(len(env.amulet_entities[0]), 1)
        self.assertEqual(env.amulet_entities[0][0]["card"]["name"],
                         "崇高的天書")
        self.assertEqual(env.graveyard[0], 0)  # Step194 護符不計墓地
        self.assertEqual(env.cur_pp[0], 8)  # 10 - 4 費 + 2 回復
        self.assertEqual(len(env.boards[1]), 1)  # 敵方從者無恙

    def test_destroy_opp_follower_no_pp(self):
        env = self._setup()
        self.assertTrue(env.step(2))  # 敵方合併索引 0 = 敵方從者
        self.assertEqual(len(env.boards[1]), 0)
        self.assertEqual(len(env.amulet_entities[0]), 2)  # 護符+天書
        self.assertEqual(env.cur_pp[0], 6)  # 10 - 4 費，無回復

    def test_destroy_opp_amulet_no_pp(self):
        env = self._setup()
        _put_amulet(env, 1, _amulet_card("敵方護符", cost=3))
        self.assertTrue(env.step(3))  # 敵方合併索引 1 = 敵方護符
        self.assertEqual(len(env.amulet_entities[1]), 0)
        self.assertEqual(env.graveyard[1], 0)  # Step194 護符不計墓地
        self.assertEqual(env.cur_pp[0], 6)  # 指定敵方護符不發獎勵


class TestStep102AKantima(unittest.TestCase):
    def _setup(self, opp_followers):
        env = _env()
        env.boards[0] = [Follower(_kantima_card())]
        env.boards[1] = [Follower(c) for c in opp_followers]
        _put_amulet(env, 0, _amulet_card("我方護符", cost=2))
        env.sep = [2, 2]
        return env

    def test_sevo_reward_fires_when_two_kills(self):
        # 獎勵全敵 3 傷可擊破 2 名敵方從者：啟發式犧牲最便宜的
        # 自己護符，獎勵分支發動。
        env = self._setup([_card("敵甲", atk=2, hp=2),
                           _card("敵乙", atk=1, hp=3)])
        self.assertTrue(env.step(122))  # 超進化我方從者 0
        self.assertEqual(len(env.amulet_entities[0]), 0)
        self.assertEqual(len(env.boards[1]), 0)

    def test_sevo_no_reward_vs_single_big_follower(self):
        # 獎勵只能打 1 名 8/8 從者 3 傷：啟發式選最佳敵方從者，
        # 獎勵分支不發動，自己護符保留。
        env = self._setup([_card("敵大哥", atk=8, hp=8)])
        self.assertTrue(env.step(122))
        self.assertEqual(len(env.boards[1]), 0)
        self.assertEqual(len(env.amulet_entities[0]), 1)
        self.assertEqual(env.amulet_entities[0][0]["card"]["name"],
                         "我方護符")


class TestStep102AAbyssAndTear(unittest.TestCase):
    def test_abyss_my_amulet_face_damage(self):
        env = _env()
        env.boards[0] = [Follower(_card("我方從者", atk=2, hp=2))]
        env.boards[1] = [Follower(_card("敵方從者", atk=2, hp=2))]
        _put_amulet(env, 0, _amulet_card("我方護符", cost=2))
        env.hands[0] = [_abyss_card()]
        self.assertTrue(env.step(9))  # 我方合併索引 1 = 我方護符
        self.assertEqual(len(env.amulet_entities[0]), 0)
        self.assertEqual(env.hp[1], 18)  # 獎勵：敵方主戰者 2 傷
        self.assertEqual(env.cur_pp[0], 9)  # 10 - 1 費

    def test_abyss_opp_follower_no_face_damage(self):
        env = _env()
        env.boards[1] = [Follower(_card("敵方從者", atk=2, hp=2))]
        env.hands[0] = [_abyss_card()]
        self.assertTrue(env.step(2))  # 敵方合併索引 0 = 敵方從者
        self.assertEqual(len(env.boards[1]), 0)
        self.assertEqual(env.hp[1], 20)

    def test_tear_banish_opp_amulet_no_last_words(self):
        env = _env()
        _put_amulet(env, 1, _amulet_card("敵方護符", cost=3,
                                         last_words=True))
        env.hands[0] = [_tear_card()]
        hand_before = len(env.hands[0])
        self.assertTrue(env.step(2))  # 敵方合併索引 0 = 敵方護符
        self.assertEqual(len(env.amulet_entities[1]), 0)
        self.assertEqual(env.amulet_count[1], 0)
        self.assertEqual(env.graveyard[1], 0)  # 放逐不進墓地
        # 謝幕曲不觸發（抽 1 張未發生；手牌只剩打出的法術已離手，
        # 不計生成卡——本卡無 add_to_hand，故手牌應為空）。
        self.assertEqual(len(env.hands[0]), 0)
        self.assertEqual(hand_before, 1)

    def test_tear_banish_opp_follower(self):
        env = _env()
        env.boards[1] = [Follower(_card("敵方從者", atk=2, hp=2))]
        env.hands[0] = [_tear_card()]
        self.assertTrue(env.step(2))
        self.assertEqual(len(env.boards[1]), 0)
        self.assertEqual(env.graveyard[1], 0)  # 放逐不進墓地


if __name__ == "__main__":
    unittest.main()
