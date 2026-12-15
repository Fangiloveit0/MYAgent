# -*- coding: utf-8 -*-
"""Step155：指定「卡片」（含護符）目標三筆＋無目標整套不發動。
- 渴命的破壞者 10653110：入場曲 condition my_other_board>=1，
  無其他己方從者時不進化、不召喚蝙蝠。
- 古老天書‧莉安托絲 10664120：消滅3張其他卡片改
  chosen_any_card，多指定跨雙方補足（含護符）。
- 奏絕的獨唱 90074310：指定自己戰場卡片改 chosen_my_card，
  明確索引可破壞自己護符，隨機4傷照常。
解除 3 筆 [近似]（31→28）。"""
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
    env = SVHeadlessEnv([], [], seed=155)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]; env.ep = [2, 2]; env.sep = [2, 2]
    env.turn = 8
    return env


def _f(name, atk, hp, cost=2):
    return Follower({"name": name, "type": "follower",
                     "cost": cost, "atk": atk, "hp": hp,
                     "keywords": []}, summon_sick=False)


def _amulet(name, cost=2):
    return {"card": {"name": name, "type": "amulet",
                     "cost": cost, "atk": 0, "hp": 0,
                     "keywords": []},
            "countdown": None}


class Step155Test(unittest.TestCase):
    def test_desperate_destroyer_no_target_no_effect(self):
        env = _env()
        card = {"name": "渴命的破壞者", "type": "follower",
                "cost": 3, "atk": 2, "hp": 2, "keywords": [],
                "effects_v2": _effects("渴命的破壞者")["effects"]}
        me = Follower(card, summon_sick=True)
        env.boards[0] = [me]
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0, self_follower=me)
        self.assertEqual(env.boards[0], [me])  # 無蝙蝠
        self.assertFalse(me.evolved)

    def test_desperate_destroyer_with_target(self):
        env = _env()
        card = {"name": "渴命的破壞者", "type": "follower",
                "cost": 3, "atk": 2, "hp": 2, "keywords": [],
                "effects_v2": _effects("渴命的破壞者")["effects"]}
        me = Follower(card, summon_sick=True)
        ally = _f("味方", 1, 1)
        env.boards[0] = [ally, me]
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0, self_follower=me,
            chosen_my=0)
        names = [f.name for f in env.boards[0]]
        self.assertNotIn("味方", names)
        self.assertIn("蝙蝠", names)
        self.assertTrue(me.evolved)
        bat = [f for f in env.boards[0] if f.name == "蝙蝠"][0]
        self.assertTrue(bat.evolved)

    def test_ancient_tome_destroys_three_any_cards(self):
        env = _env()
        card = {"name": "古老天書‧莉安托絲", "type": "follower",
                "cost": 7, "atk": 4, "hp": 4, "keywords": ["ward"],
                "effects_v2": _effects(
                    "古老天書‧莉安托絲")["effects"]}
        me = Follower(card, summon_sick=True)
        weak, strong = _f("弱", 1, 1), _f("強", 4, 4)
        env.boards[0] = [weak, strong, me]
        env.boards[1] = [_f("敵", 5, 5)]
        env.amulet_entities[1] = [_amulet("敵護符")]
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0, self_follower=me)
        self.assertEqual(env.boards[1], [])
        self.assertEqual(env.amulet_entities[1], [])
        # 第三張犧牲我方最弱者，自身與強者保留
        self.assertEqual([f.name for f in env.boards[0]],
                         ["強", "古老天書‧莉安托絲"])

    def test_solo_destroy_own_amulet_by_index(self):
        env = _env()
        card = {"name": "奏絕的獨唱", "type": "spell", "cost": 2,
                "atk": 0, "hp": 0, "keywords": [],
                "effects_v2": _effects("奏絕的獨唱")["effects"]}
        ally = _f("味方", 2, 2)
        env.boards[0] = [ally]
        env.amulet_entities[0] = [_amulet("己護符")]
        env.boards[1] = [_f("敵", 3, 3)]
        # 合併實體索引：從者在前(0)、護符在後(1)
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0, chosen_my=1)
        self.assertEqual(env.amulet_entities[0], [])
        self.assertEqual(env.boards[0], [ally])
        self.assertEqual(env.boards[1], [])  # 隨機4傷照常

    def test_approx_count_28(self):
        _effects("渴命的破壞者")
        n = sum(1 for e in _OV
                if "[近似]" in (e.get("reading_notes") or ""))
        self.assertEqual(n, 17)  # 線JT255 指定捨棄3筆+渴命可選指定1筆明標[近似] +4  # Step163 再清1筆；原 Step159 再清3筆；原 Step157 再清3筆；原 Step156 再清7筆；原 Step155 再清 3 筆


if __name__ == "__main__":
    unittest.main()
