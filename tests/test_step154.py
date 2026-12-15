# -*- coding: utf-8 -*-
"""Step154：傷害上限（巨化熊 4以上→3）＋ adjust_countdown
隨機單體（羅德歐進化隨機1張月影指環倒數+1）。
解除 2 筆 [近似]（33→31）。"""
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

_OV = None


def _effects(name):
    global _OV
    if _OV is None:
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "effect_overrides.json")
        with open(path, encoding="utf-8") as fh:
            _OV = json.load(fh)["overrides"]
    hit = [e for e in _OV if name in e["names"]]
    assert len(hit) == 1, name
    return hit[0]


def _env():
    env = SVHeadlessEnv([], [], seed=154)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]; env.ep = [2, 2]; env.sep = [2, 2]
    env.turn = 8
    return env


def _bear():
    return {"name": "巨化熊", "type": "follower", "cost": 6,
            "atk": 6, "hp": 6, "keywords": ["rush", "ward"],
            "effects_v2": _effects("巨化熊")["effects"]}


class Step154Test(unittest.TestCase):
    def test_damage_cap_threshold(self):
        env = _env(); f = Follower(_bear(), summon_sick=False)
        env.boards[0] = [f]
        self.assertEqual(env._damage_follower(0, f, 3), 3)
        self.assertEqual(f.hp, 3)
        f.hp = 6
        self.assertEqual(env._damage_follower(0, f, 4), 3)
        self.assertEqual(f.hp, 3)
        f.hp = 6  # 每次皆然，非每回合首次
        self.assertEqual(env._damage_follower(0, f, 9), 3)
        self.assertEqual(f.hp, 3)

    def test_barrier_first_and_silence_removes(self):
        env = _env(); f = Follower(_bear(), summon_sick=False)
        f.barrier = True
        self.assertEqual(env._damage_follower(0, f, 9), 0)
        self.assertEqual(f.hp, 6)
        f.silence()
        self.assertIsNone(f.damage_cap)
        self.assertEqual(env._damage_follower(0, f, 5), 5)
        self.assertEqual(f.hp, 1)

    def test_temp_silence_restores_and_clone(self):
        env = _env(); f = Follower(_bear(), summon_sick=False)
        self.assertEqual(f.clone().damage_cap, (4, 3))
        f.silence(duration="until_end_of_turn")
        self.assertIsNone(f.damage_cap)
        f.remove_temp_effects(own_turn_end=True)
        self.assertEqual(f.damage_cap, (4, 3))

    def test_summoned_copy_carries_cap_and_keywords(self):
        env = _env()
        env.execute_compiled_branches(
            _bear(), trigger="fanfare", owner=0)
        self.assertEqual(len(env.boards[0]), 1)
        copy_f = env.boards[0][0]
        self.assertEqual((copy_f.atk, copy_f.hp), (6, 6))
        self.assertTrue(copy_f.ward)
        self.assertTrue(copy_f.can_attack)  # 突進
        self.assertEqual(copy_f.damage_cap, (4, 3))
        self.assertEqual(env._damage_follower(0, copy_f, 6), 3)

    def test_rodeo_evolve_random_one_ring(self):
        env = _env()
        card = {"name": "裁神的弒滅者‧羅德歐", "type": "follower",
                "cost": 5, "atk": 4, "hp": 4, "keywords": [],
                "effects_v2": _effects(
                    "裁神的弒滅者‧羅德歐")["effects"]}
        env.execute_compiled_branches(card, trigger="fanfare",
                                      owner=0)
        env.execute_compiled_branches(card, trigger="fanfare",
                                      owner=0)
        env.execute_compiled_branches(card, trigger="fanfare",
                                      owner=0)
        cds = [e["countdown"] for e in env.amulet_entities[0]]
        self.assertEqual(cds, [1, 1, 1])
        env.execute_compiled_branches(card, trigger="evolve",
                                      owner=0)
        cds = sorted(e["countdown"]
                     for e in env.amulet_entities[0])
        self.assertEqual(cds, [1, 1, 2])  # 只隨機1張+1

    def test_adjust_without_target_count_all(self):
        # 無 target_count 維持全部（既有覆寫行為不變）
        env = _env()
        card = {"name": "合成", "type": "amulet", "cost": 1,
                "atk": 0, "hp": 0, "keywords": [],
                "effects_v2": {"branches": [{
                    "trigger": "fanfare",
                    "condition_type": "none",
                    "actions": [{
                        "action_type": "adjust_countdown",
                        "filter_name": "月影指環",
                        "value": 1}]}]}}
        rodeo = {"name": "裁神的弒滅者‧羅德歐",
                 "type": "follower", "cost": 5, "atk": 4,
                 "hp": 4, "keywords": [],
                 "effects_v2": _effects(
                     "裁神的弒滅者‧羅德歐")["effects"]}
        env.execute_compiled_branches(rodeo, trigger="fanfare",
                                      owner=0)
        env.execute_compiled_branches(rodeo, trigger="fanfare",
                                      owner=0)
        env.execute_compiled_branches(card, trigger="fanfare",
                                      owner=0)
        cds = [e["countdown"] for e in env.amulet_entities[0]]
        self.assertEqual(cds, [2, 2])

    def test_approx_count_31(self):
        _effects("巨化熊")
        n = sum(1 for e in _OV
                if "[近似]" in (e.get("reading_notes") or ""))
        self.assertEqual(n, 17)  # 線JT255 指定捨棄3筆+渴命可選指定1筆明標[近似] +4  # Step163 再清1筆；原 Step159 再清3筆；原 Step157 再清3筆；原 Step156 再清7筆；原 Step155 再清3筆；原 Step154 再清 2 筆


if __name__ == "__main__":
    unittest.main()
