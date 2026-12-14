# -*- coding: utf-8 -*-
"""Step152：手牌中「自己從者進場時」觸發 hand_ally_entered
（10634120 天晶的魔手進場永久-1、10673310 原始消費5以上
從者進場至回合結束-1），cost_reduce_self 支援 duration。"""
import json, os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
           "pytesseract", "keyboard", "win32gui", "win32ui",
           "win32con"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "sv_ai_v2"))
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _env():
    env = SVHeadlessEnv([], [], seed=152)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]; env.ep = [2, 2]; env.sep = [2, 2]
    env.turn = 8
    return env


def _hand_card(cid, name, cost, branch):
    return {"id": cid, "name": name, "type": "spell",
            "cost": cost, "atk": 0, "hp": 0, "keywords": [],
            "effects_v2": {"branches": [branch]}}


def _enter(env, name, cost, side=0):
    card = {"id": name, "name": name, "type": "follower",
            "cost": cost, "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"branches": []}}
    f = Follower(card)
    env.boards[side].append(f)
    env._record_follower_entered(side, f)
    return f


class Step152Test(unittest.TestCase):
    def test_named_entered_reduces_permanently(self):
        env = _env()
        hand = _hand_card("10634120", "古老天晶‧卡邇基登斯拉", 7, {
            "trigger": "hand_ally_entered",
            "condition_type": "none",
            "event_filter_name": "天晶的魔手",
            "actions": [{"action_type": "cost_reduce_self",
                         "value": 1}]})
        env.hands[0] = [hand]
        _enter(env, "其他從者", 1)          # 名稱不符不觸發
        self.assertEqual(env._effective_cost(hand), 7)
        _enter(env, "天晶的魔手", 1)
        self.assertEqual(env._effective_cost(hand), 6)
        _enter(env, "天晶的魔手", 1, side=1)  # 敵方進場不觸發
        self.assertEqual(env._effective_cost(hand), 6)
        _enter(env, "天晶的魔手", 1)          # 每張進場各-1
        self.assertEqual(env._effective_cost(hand), 5)
        self.assertNotIn("cost_reduction_temp", hand)

    def test_cost_min_entered_temp_reduction_expires(self):
        env = _env()
        hand = _hand_card("10673310", "惡劣的天斧", 4, {
            "trigger": "hand_ally_entered",
            "condition_type": "none",
            "event_filter_cost_min": 5,
            "actions": [{"action_type": "cost_reduce_self",
                         "duration": "until_end_of_turn",
                         "value": 1}]})
        env.hands[0] = [hand]
        _enter(env, "小從者", 4)              # 原始消費<5 不觸發
        self.assertEqual(env._effective_cost(hand), 4)
        _enter(env, "大從者", 5)
        self.assertEqual(env._effective_cost(hand), 3)
        self.assertEqual(hand.get("cost_reduction_temp"), 1)
        self.assertNotIn("cost_reduction", hand)
        env.step(158)                          # 結束回合到期
        # 到期以 dict 複製清 temp（不污染 clone），讀手牌現值
        self.assertEqual(env._effective_cost(env.hands[0][0]), 4)

    def test_summon_path_fires_hand_trigger(self):
        # 召喚路徑（summon_follower）同樣觸發手牌進場分支
        env = _env()
        hand = _hand_card("10634120", "古老天晶‧卡邇基登斯拉", 7, {
            "trigger": "hand_ally_entered",
            "condition_type": "none",
            "event_filter_name": "天晶的魔手",
            "actions": [{"action_type": "cost_reduce_self",
                         "value": 1}]})
        env.hands[0] = [hand]
        src = {"id": "src", "name": "源", "type": "spell",
               "cost": 2, "atk": 0, "hp": 0, "keywords": [],
               "effects_v2": {"branches": [{
                   "trigger": "fanfare", "condition_type": "none",
                   "actions": [{"action_type": "summon_follower",
                                "token_name": "天晶的魔手",
                                "secondary_value": 2, "value": 1,
                                "hp_value": 1}]}]}}
        env.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual(len(env.boards[0]), 2)
        self.assertEqual(env._effective_cost(hand), 5)  # 2張各-1

    def test_overrides_have_hand_branches(self):
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "effect_overrides.json")
        with open(path, encoding="utf-8") as fh:
            ovs = json.load(fh)["overrides"]
        by_id = {e["card_ids"][0]: e for e in ovs if e.get("card_ids")}
        for cid, key in ((10634120, "event_filter_name"),
                         (10673310, "event_filter_cost_min")):
            branches = by_id[cid]["effects"]["branches"]
            hit = [b for b in branches
                   if b.get("trigger") == "hand_ally_entered"]
            self.assertEqual(len(hit), 1, cid)
            self.assertIn(key, hit[0])
            self.assertNotIn("[近似]", by_id[cid]["reading_notes"])


if __name__ == "__main__":
    unittest.main()
