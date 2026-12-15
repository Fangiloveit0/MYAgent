# -*- coding: utf-8 -*-
"""Step87：schema/sim 擴充補完 101 種 partial + type 映射修正。"""
import json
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

from compile_effects_llm import validate_override_effects  # noqa: E402
from effect_overrides import load_overrides  # noqa: E402
from module_1_database import WB_TYPE_MAP  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name="卡", atk=2, hp=2, branches=None, **extra):
    card = {"id": name, "name": name, "type": "follower", "cost": 1,
            "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}
    card.update(extra)
    return card


def _env():
    env = SVHeadlessEnv([], [], seed=87)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}") for i in range(20)],
                 [_card(f"敵牌庫{i}") for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


class TestOverridesComplete(unittest.TestCase):
    def test_no_partial_unsupported_needs_llm(self):
        entries = load_overrides()
        # Step96：162 筆（Step87）+ 11 筆（Step90 衍生物）+ 4 筆（Step92，
        # 需 Step91 schema 擴充）+ 32 筆（Step93 剩餘衍生物）+ 37 筆
        # （Step94 卡包 10006 主卡）+ 38 筆（Step95 卡包 10008 主卡）
        # + 33 筆（Step96 卡包 10007 主卡）= 317 筆。
        # Step97：+ 29 筆（卡包 10009 主卡；34 張中 5 張未寫：
        # 10903210、10912120、10932120、10953310、10964120）= 346 筆。
        # Step98：+ 25 筆（卡包 10010 主卡；27 張中 2 張未寫：
        # 11014120、11064120）= 371 筆。
        # Step100：+ 23 筆（需 Step99 schema 擴充：衍生物 6 筆
        # + 卡包 10006 未寫 5 筆 + 10007 未寫 1 筆 + 10008 未寫 4 筆
        # + 10009 未寫 5 筆 + 10010 未寫 2 筆）= 394 筆。
        # Step101：重核修 166 筆，筆數維持 394 筆。
        # Step102：護符指定、多素材融合、token_stats 修復，筆數維持 394 筆。
        # Step103：+ 1 筆（10622310 威武行軍，紋章定義見 Game8 紋章一覽，
        # needs_llm 歸零）= 395 筆；另修 15 筆（A1 2 筆、A2 2 筆、B 2 筆、
        # D 8 筆）＋ 10911210 筆記更新。
        # Step 90 單獨合併時此處應為 173；Step90+91+92 合併時為 177；
        # Step90+91+92+93 合併時為 209；Step90+91+92+93+94 合併時為 246；
        # Step90+91+92+93+94+95 合併時為 284。
        self.assertEqual(len(entries), 474)  # Step124 +3，線A254 +6，線JO/JP/JQ255 指定修復、線JS1 基本卡稽核 +8、線JS3 +5
        for e in entries:
            validate_override_effects(e["effects"], str(e["names"]))
            self.assertFalse(e["effects"].get("needs_llm"), e["names"])
            for br in e["effects"].get("branches") or []:
                self.assertFalse(br.get("partial"), e["names"])
                self.assertNotEqual(br.get("trigger"), "unsupported",
                                    e["names"])
                self.assertNotEqual(br.get("condition_type"),
                                    "unsupported", e["names"])

    def test_wb_type_map_official(self):
        self.assertEqual(WB_TYPE_MAP, {1: "follower", 2: "amulet",
                                       3: "amulet", 4: "spell"})


class TestNewMechanics(unittest.TestCase):
    def test_gain_emblem_countdown_expire_last_words(self):
        env = _env()
        card = _card("法術", branches=[{
            "trigger": "fanfare", "actions": [{
                "action_type": "gain_emblem", "token_name": "測試",
                "emblem_countdown": 1,
                "emblem_branches": [{
                    "trigger": "last_words", "actions": [{
                        "action_type": "dmg_face", "value": 3,
                        "target": "opp_leader"}]}]}]}])
        env.execute_compiled_branches(card, "fanfare", owner=0)
        self.assertEqual(len(env.emblems[0]), 1)
        env.step(158)  # 結束回合 -> 對手回合
        env.step(158)  # 回到自己回合開始，倒數歸零
        self.assertEqual(len(env.emblems[0]), 0)
        self.assertEqual(env.hp[1], 17)

    def test_distribute_damage_kills_first(self):
        # Step179/180：分配傷害以自己視角由右到左
        # （最右＝最早進場的小 1/1 吃 1 死亡，大 5/5 吃 2）
        env = _env()
        env.boards[1] = [Follower(_card("小", 1, 1)),
                         Follower(_card("大", 5, 5))]
        card = _card("法術", branches=[{
            "trigger": "fanfare", "actions": [{
                "action_type": "distribute_damage", "value": 3,
                "target": "all_opp_followers"}]}])
        env.execute_compiled_branches(card, "fanfare", owner=0)
        names = [f.name for f in env.boards[1]]
        self.assertEqual(names, ["大"])
        self.assertEqual(env.boards[1][0].hp, 3)

    def test_hand_spellboost_cost_reduce_and_swap(self):
        env = _env()
        hand_card = _card("手牌", atk=1, hp=4, cost=5, branches=[
            {"trigger": "hand_spellboost", "actions": [{
                "action_type": "cost_reduce_self", "value": 1}]},
            {"trigger": "hand_evidence_act", "actions": [
                {"action_type": "swap_atk_hp", "target": "self"},
                {"action_type": "buff_self", "value": 1,
                 "secondary_value": 0, "target": "self"}]}])
        env.hands[0] = [hand_card]
        env._apply_spellboost_to_hand(0, 1)
        self.assertEqual(env._effective_cost(env.hands[0][0]), 4)
        env._fire_hand_triggers(0, "hand_evidence_act")
        c = env.hands[0][0]
        self.assertEqual((c["atk"], c["hp"]), (5, 1))

    def test_triple_attack_ignore_ward(self):
        env = _env()
        atk_card = _card("武皇", atk=2, hp=12)
        atk_card["effects_v2"].update(
            {"attack_count": 3, "ignore_ward": True,
             "light_rune": True, "keywords": ["storm"]})
        atk_card["keywords"] = ["storm"]
        attacker = Follower(atk_card)
        ward = Follower(_card("守護", 1, 9, keywords=["ward"]))
        ward.ward = True
        env.boards = [[attacker], [ward]]
        mask = env.get_legal_mask()
        self.assertEqual(mask[127], 1.0)  # 無視守護打臉
        for _ in range(3):
            self.assertTrue(env.step(127))
        self.assertEqual(env.hp[1], 14)
        self.assertFalse(attacker.can_attack)

    def test_entered_filter_trait_and_just_summoned(self):
        env = _env()
        watcher = _card("看守", branches=[{
            "trigger": "ally_follower_entered",
            "event_filter_trait": "創造物",
            "actions": [{"action_type": "gain_keyword",
                         "keyword": "rush",
                         "target": "entered_follower"}]}])
        env.boards[0] = [Follower(watcher)]
        art = _card("解析的創造物", atk=1, hp=1, tribes=[14])
        f = Follower(art)
        env.boards[0].append(f)
        env._record_follower_entered(0, f)
        self.assertTrue(f.can_attack)
        self.assertEqual(env._metric("artifact_kinds_entered", 0), 1)

    def test_discarded_trigger_and_countdown_adjust(self):
        env = _env()
        disc = _card("授予天刀", cost=4, branches=[{
            "trigger": "discarded",
            "condition_type": "threshold",
            "condition_metric": "self_cost",
            "condition_op": "==", "condition_threshold": 4,
            "actions": [{"action_type": "add_to_hand", "value": 1,
                         "token_name": "授予天刀",
                         "generated_cost": 2}]}])
        env.hands[0] = [disc]
        env._discard_card_at(0, 0)
        self.assertEqual(len(env.hands[0]), 1)
        # 線J254：印刷費用保留 4，消費變 2 走 cost_reduction
        self.assertEqual(env.hands[0][0]["cost"], 4)
        self.assertEqual(env._effective_cost(env.hands[0][0]), 2)

    def test_prev_turn_attacked_leader_metric(self):
        env = _env()
        attacker = Follower(_card("攻", 2, 2))
        attacker.can_attack = attacker.can_face = True
        env.boards[0] = [attacker]
        env.step(127)
        env.step(158)
        self.assertTrue(env.prev_attacked_leader[0])
        self.assertEqual(
            env._metric("prev_turn_attacked_leader", 0), 1)

    def test_sequential_and_once_per_turn(self):
        env = _env()
        card = _card("城", type="amulet", branches=[
            {"trigger": "end_of_turn", "sequence_index": 1,
             "actions": [{"action_type": "heal", "value": 2,
                          "target": "my_leader"}]},
            {"trigger": "end_of_turn", "sequence_index": 2,
             "actions": [{"action_type": "dmg_face", "value": 2,
                          "target": "opp_leader"}]}])
        env.hp[0] = 10
        env.execute_compiled_branches(card, "end_of_turn", owner=0)
        self.assertEqual((env.hp[0], env.hp[1]), (12, 20))
        env.execute_compiled_branches(card, "end_of_turn", owner=0)
        self.assertEqual((env.hp[0], env.hp[1]), (12, 18))


if __name__ == "__main__":
    unittest.main(verbosity=2)
