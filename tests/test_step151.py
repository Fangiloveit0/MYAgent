# -*- coding: utf-8 -*-
"""Step151：嫣花獻禮手牌進化減費補寫＋過時近似標記清除驗證
（召喚複本 token effects、ge6 metric 計護符、信仰分配已修）。"""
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
    env = SVHeadlessEnv([], [], seed=151)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [10, 20]; env.ep = [2, 2]; env.sep = [2, 2]
    env.turn = 8
    return env


def _summon(env, name):
    card = {"id": "src", "name": "源", "type": "follower",
            "cost": 2, "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"keywords": [], "branches": [{
                "trigger": "fanfare", "condition_type": "none",
                "actions": [{"action_type": "summon_follower",
                             "token_name": name,
                             "secondary_value": 1, "value": 0}]}]}}
    env.execute_compiled_branches(card, trigger="fanfare", owner=0)


class Step151Test(unittest.TestCase):
    def test_hand_ally_evolved_reduces_cost(self):
        # 嫣花獻禮 10612310：手牌中自己從者進化時消費-1
        env = _env()
        board = {"id": "b", "name": "場上", "type": "follower",
                 "cost": 3, "atk": 2, "hp": 2, "keywords": [],
                 "effects_v2": {"branches": []}}
        env.boards[0] = [Follower(board)]
        hand = {"id": "10612310", "name": "嫣花獻禮",
                "type": "spell", "cost": 5, "atk": 0, "hp": 0,
                "keywords": [],
                "effects_v2": {"branches": [{
                    "trigger": "hand_ally_evolved",
                    "condition_type": "none",
                    "actions": [{"action_type": "cost_reduce_self",
                                 "value": 1}]}]}}
        env.hands[0] = [hand]
        env.step(117)  # 進化第1格
        self.assertEqual(env._effective_cost(hand), 4)

    def test_override_has_hand_branch(self):
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "effect_overrides.json")
        with open(path, encoding="utf-8") as fh:
            ov = json.load(fh)["overrides"]
        hit = [e for e in ov if 10612310 in e.get("card_ids", [])]
        self.assertEqual(len(hit), 1)
        triggers = [b["trigger"]
                    for b in hit[0]["effects"]["branches"]]
        self.assertIn("hand_ally_evolved", triggers)
        self.assertNotIn("[近似]", hit[0]["reading_notes"])

    def test_summoned_token_effects_fire(self):
        # 純真的報童謝幕曲召喚神域的物證（證據1）
        env = _env(); _summon(env, "純真的報童")
        env.boards[0][0].hp = 0
        env._cleanup_dead_followers(0)
        self.assertEqual(env.evidence_count[0], 1)
        # 好奇的探鼠：其他1費卡2張時進場+2/+1
        env = _env()
        for i in range(2):
            f = Follower({"id": str(i), "name": "一費%d" % i,
                          "type": "follower", "cost": 1, "atk": 1,
                          "hp": 1, "keywords": [],
                          "effects_v2": {"branches": []}})
            env.boards[0].append(f)
            env._record_follower_entered(0, f)
        _summon(env, "好奇的探鼠")
        rat = env.boards[0][-1]
        self.assertEqual((rat.atk, rat.hp), (3, 2))
        # 擊針看守謝幕曲回復主戰者2
        env = _env(); _summon(env, "擊針看守")
        self.assertTrue(env.boards[0][0].ward)
        env.boards[0][0].hp = 0
        env._cleanup_dead_followers(0)
        self.assertEqual(env.hp[0], 12)

    def test_ge6_metric_counts_amulet(self):
        env = _env()
        env.amulet_entities[0] = [{
            "card": {"name": "大護符", "type": "amulet", "cost": 7},
            "countdown": None}]
        self.assertEqual(
            env._metric("my_board_original_cost_ge6_count", 0), 1)

    def test_approx_count_38(self):
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "effect_overrides.json")
        with open(path, encoding="utf-8") as fh:
            ov = json.load(fh)["overrides"]
        n = sum(1 for e in ov
                if "[近似]" in (e.get("reading_notes") or ""))
        self.assertEqual(n, 17)  # 線JT255 指定捨棄3筆+渴命可選指定1筆明標[近似] +4  # Step163 再清1筆；原 Step159 再清3筆；原 Step157 再清3筆；原 Step156 再清7筆；原 Step155 再清3筆；原 Step154 再清2筆


if __name__ == "__main__":
    unittest.main()
