# -*- coding: utf-8 -*-
"""Step150：buff_hand_follower 尊重 target_count（運載翼龍指定
手牌 1 張 +2/+2 不再全手牌增益）＋過時 [近似] 清除驗證
（腐臭的殭屍/菲亞召喚複本費用、my_amulet_count 實體張數）。"""
import json, os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
           "pytesseract", "keyboard", "win32gui", "win32ui",
           "win32con"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _env():
    env = SVHeadlessEnv([], [], seed=150)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]
    return env


def _run(env, action, trigger="evolve"):
    card = {"id": "src", "name": "源", "type": "follower",
            "cost": 2, "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"keywords": [], "branches": [{
                "trigger": trigger, "condition_type": "none",
                "actions": [action]}]}}
    env.execute_compiled_branches(card, trigger=trigger, owner=0)


class BuffHandTargetCountTest(unittest.TestCase):
    def _hand(self, env):
        env.hands[0] = [
            {"id": str(i), "name": "h%d" % i, "type": "follower",
             "cost": i, "atk": i, "hp": i} for i in (1, 3, 5)]

    def test_target_count_1_buffs_only_one(self):
        env = _env(); self._hand(env)
        _run(env, {"action_type": "buff_hand_follower", "value": 2,
                   "secondary_value": 2, "target_count": 1})
        got = [(c["atk"], c["hp"]) for c in env.hands[0]]
        self.assertEqual(got, [(1, 1), (3, 3), (7, 7)])

    def test_no_target_count_buffs_all(self):
        env = _env(); self._hand(env)
        _run(env, {"action_type": "buff_hand_follower", "value": 1,
                   "secondary_value": 1})
        got = [(c["atk"], c["hp"]) for c in env.hands[0]]
        self.assertEqual(got, [(2, 2), (4, 4), (6, 6)])

    def test_spells_in_hand_untouched(self):
        env = _env(); self._hand(env)
        env.hands[0].append({"id": "s", "name": "法術",
                             "type": "spell", "cost": 9,
                             "atk": 9, "hp": 9})
        _run(env, {"action_type": "buff_hand_follower", "value": 2,
                   "secondary_value": 2, "target_count": 1})
        self.assertEqual(env.hands[0][-1]["atk"], 9)


class StaleApproxClearedTest(unittest.TestCase):
    def _summon(self, name, value, hp_value, keyword=""):
        env = _env()
        _run(env, {"action_type": "summon_follower", "value": value,
                   "hp_value": hp_value, "secondary_value": 1,
                   "side": "my", "token_name": name,
                   "keyword": keyword}, trigger="fanfare")
        return env.boards[0][-1]

    def test_putrid_zombie_copy_cost(self):
        f = self._summon("腐臭的殭屍", 2, 2)
        self.assertEqual((f.atk, f.hp), (2, 2))
        self.assertEqual(f.card_data.get("cost"), 3)

    def test_fia_copy_cost_and_bane(self):
        f = self._summon("無心虐殺者‧菲亞", 1, 1, keyword="bane")
        self.assertEqual((f.atk, f.hp), (1, 1))
        self.assertEqual(f.card_data.get("cost"), 2)
        self.assertTrue(f.bane)

    def test_amulet_count_is_entity_count(self):
        env = _env()
        env.amulet_count = [2, 0]
        self.assertEqual(env._metric("my_amulet_count", 0), 2)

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
