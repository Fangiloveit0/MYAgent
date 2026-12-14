# -*- coding: utf-8 -*-
"""Step139：證據相關 35 張逐卡稽核（Nai 追問是否全確認）。

範圍：effect_overrides 中含「證據」或「物證」的 110xxxxx 卡
共 35 張，逐卡以種子證據 3 執行其全部 trigger，驗證不變量：
每方證據護符實體 <=1、evidence_count 與實體攜帶數同步、
無實體時計數 0（無幽靈證據）。另驗召喚複本謝幕曲/進場
觸發與 1 費卡計數含護符。
"""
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
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))

from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _plain(name, cost=2):
    return {"id": name, "name": name, "type": "follower",
            "cost": cost, "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"branches": []}}


def _env():
    env = SVHeadlessEnv([], [], seed=139)
    env.hands = [[], []]
    env.boards = [[], []]
    env.decks = [[_plain(f"牌{i}") for i in range(30)],
                 [_plain(f"敵牌{i}") for i in range(30)]]
    env.active = 0
    env.cur_pp = [10, 10]
    env.max_pp = [10, 10]
    env.boards[1] = [Follower(_plain("敵從者", 3))]
    seed = {"id": "s", "name": "種子", "type": "spell",
            "cost": 1, "atk": 0, "hp": 0, "keywords": [],
            "effects_v2": {"branches": [{
                "trigger": "fanfare", "condition_type": "none",
                "actions": [{
                    "action_type": "summon_follower",
                    "filter_type": "amulet",
                    "token_name": "神域的物證",
                    "secondary_value": 1, "value": 0,
                    "side": "my"}]}]}}
    for _ in range(3):
        env.execute_compiled_branches(
            seed, trigger="fanfare", owner=0)
    return env


class EvidenceAuditTest(unittest.TestCase):
    def test_all_35_evidence_cards_invariant(self):
        with open(os.path.join(
                ROOT, "sv_ai_v2", "effect_overrides.json"),
                encoding="utf-8") as fh:
            overrides = json.load(fh)["overrides"]
        cards = [e for e in overrides
                 if ("證據" in json.dumps(e, ensure_ascii=False)
                     or "物證" in json.dumps(e, ensure_ascii=False))
                 and str(e["card_ids"][0]).startswith("110")]
        self.assertEqual(len(cards), 35)
        for entry in cards:
            with self.subTest(card=entry["names"][0]):
                env = _env()
                env.hands[0] = [
                    env._generated_card(
                        {"token_name": "神域的物證",
                         "filter_type": "amulet"}),
                    _plain("手牌從者")]
                card = {
                    "id": str(entry["card_ids"][0]),
                    "name": entry["names"][0],
                    "type": "follower", "cost": 3, "atk": 3,
                    "hp": 3, "keywords": [], "tribes": [],
                    "effects_v2": entry["effects"]}
                if entry["names"][0] == "理想鄉‧尼坎赫亞":
                    card["type"] = "amulet"
                    card["tribes"] = [21]
                for trigger in sorted({
                        b["trigger"] for b in
                        entry["effects"].get("branches", [])}):
                    env.execute_compiled_branches(
                        card, trigger=trigger, owner=0)
                for side in (0, 1):
                    entities = env._evidence_entities(side)
                    self.assertLessEqual(len(entities), 1)
                    if entities:
                        self.assertEqual(
                            env.evidence_count[side],
                            entities[0].get("evidence"))
                    else:
                        self.assertEqual(env.evidence_count[side], 0)

    def test_summoned_newsie_last_words_summons_evidence(self):
        env = _env()  # 證據 3
        card = {"id": "x", "name": "召喚者", "type": "spell",
                "cost": 1, "atk": 0, "hp": 0, "keywords": [],
                "effects_v2": {"branches": [{
                    "trigger": "fanfare",
                    "condition_type": "none",
                    "actions": [{
                        "action_type": "summon_follower",
                        "token_name": "純真的報童",
                        "secondary_value": 1, "value": 2,
                        "hp_value": 1, "side": "my"}]}]}}
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0)
        newsie = env.boards[0][-1]
        self.assertEqual(newsie.name, "純真的報童")
        newsie.hp = 0
        env._cleanup_dead_followers(0)
        self.assertEqual(env.evidence_count[0], 4)

    def test_cost1_count_includes_evidence_amulet(self):
        env = _env()  # 場上 1 張 1 費證據護符
        self.assertEqual(env._metric(
            "my_board_original_cost_1_count", 0), 1)


if __name__ == "__main__":
    unittest.main()
