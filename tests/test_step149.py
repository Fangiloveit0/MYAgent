# -*- coding: utf-8 -*-
"""Step149：進化/超進化解禁 metric（沖田總司）＋具名倒數護符
召喚鏈（海賊旗/黑白之章）實跑驗證，清除過時 [近似]。"""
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
    env = SVHeadlessEnv([], [], seed=149)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]
    return env


def _summon(env, token_name):
    card = {"id": "src", "name": "召喚源", "type": "follower",
            "cost": 2, "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"keywords": [], "branches": [{
                "trigger": "fanfare", "condition_type": "none",
                "actions": [{"action_type": "summon_follower",
                             "filter_type": "amulet", "value": 0,
                             "secondary_value": 1, "hp_value": 0,
                             "side": "my",
                             "token_name": token_name}]}]}}
    env.execute_compiled_branches(card, trigger="fanfare", owner=0)
    return env.amulet_entities[0][-1]


class UnlockMetricTest(unittest.TestCase):
    def test_super_evolve_unlocked_by_seat(self):
        env = _env()
        for turn, first, second in ((5, 0, 0), (6, 0, 1), (7, 1, 1)):
            env.turn = turn
            self.assertEqual(
                env._metric("super_evolve_unlocked", 0), first)
            self.assertEqual(
                env._metric("super_evolve_unlocked", 1), second)

    def test_evolve_unlocked_by_seat(self):
        env = _env()
        for turn, first, second in ((3, 0, 0), (4, 0, 1), (5, 1, 1)):
            env.turn = turn
            self.assertEqual(env._metric("evolve_unlocked", 0), first)
            self.assertEqual(env._metric("evolve_unlocked", 1), second)

    def test_okita_override_uses_unlock_metric(self):
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "effect_overrides.json")
        with open(path, encoding="utf-8") as fh:
            ov = json.load(fh)["overrides"]
        okita = next(v for v in ov if v["names"][0] == "沖田總司")
        br = okita["effects"]["branches"][0]
        self.assertEqual(br["condition_metric"],
                         "super_evolve_unlocked")
        self.assertEqual(br["condition_threshold"], 1)


class NamedAmuletSummonTest(unittest.TestCase):
    def test_pirate_flag_countdown_and_spell_tick(self):
        env = _env()
        ent = _summon(env, "戰慄的海賊旗")
        self.assertEqual(ent["countdown"], 7)
        env.execute_compiled_branches(
            ent["card"], trigger="spell_played", owner=0)
        self.assertEqual(ent["countdown"], 6)
        # 倒數歸零：破壞進已被破壞區、謝幕曲敵主戰者 2 傷
        ent["countdown"] = 1
        env.execute_compiled_branches(
            ent["card"], trigger="spell_played", owner=0)
        self.assertEqual(env.amulet_entities[0], [])
        self.assertEqual(env.hp[1], 18)
        self.assertEqual(env.graveyard[0], 0)  # Step194 護符不計墓地

    def test_pirate_flag_adjust_minus_five(self):
        # 逆行的罪人：召喚後同名倒數 -5（含剛召喚者）→ 2
        env = _env()
        ent = _summon(env, "戰慄的海賊旗")
        card = {"id": "adj", "name": "調整源", "type": "follower",
                "cost": 2, "atk": 2, "hp": 2, "keywords": [],
                "effects_v2": {"keywords": [], "branches": [{
                    "trigger": "fanfare", "condition_type": "none",
                    "actions": [{"action_type": "adjust_countdown",
                                 "value": -5,
                                 "filter_name": "戰慄的海賊旗"}]}]}}
        env.execute_compiled_branches(card, trigger="fanfare",
                                      owner=0)
        self.assertEqual(ent["countdown"], 2)

    def test_black_white_chapter_chain_and_cost(self):
        env = _env()
        env.hp = [19, 20]
        ent = _summon(env, "新約‧黑之章")
        self.assertEqual(ent["countdown"], 1)
        self.assertEqual(ent["card"]["cost"], 3)
        # 倒數歸零：敵主戰者 1 傷 + 召喚白之章（倒數1/3費）
        card = {"id": "adj", "name": "調整源", "type": "follower",
                "cost": 2, "atk": 2, "hp": 2, "keywords": [],
                "effects_v2": {"keywords": [], "branches": [{
                    "trigger": "fanfare", "condition_type": "none",
                    "actions": [{"action_type": "adjust_countdown",
                                 "value": -1, "target": "self"}]}]}}
        env.execute_compiled_branches(ent["card"],
                                      trigger="last_words", owner=0)
        self.assertEqual(env.hp[1], 19)
        white = env.amulet_entities[0][-1]
        self.assertEqual(white["card"]["name"], "新約‧白之章")
        self.assertEqual(white["countdown"], 1)
        self.assertEqual(white["card"]["cost"], 3)
        env.execute_compiled_branches(white["card"],
                                      trigger="last_words", owner=0)
        self.assertEqual(env.hp[0], 20)
        black = env.amulet_entities[0][-1]
        self.assertEqual(black["card"]["name"], "新約‧黑之章")


if __name__ == "__main__":
    unittest.main()
