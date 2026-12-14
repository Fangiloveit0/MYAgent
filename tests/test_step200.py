# -*- coding: utf-8 -*-
"""Step200：束刃/無果紋章（Nai 官方截圖）。"""
import json, os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402

OV = {e["names"][0]: e for e in json.load(open(
    os.path.join(ROOT, "sv_ai_v2", "effect_overrides.json"),
    encoding="utf-8"))["overrides"]}


def _card(name):
    e = OV[name]
    return {"name": name, "type": "follower", "cost": 1,
            "atk": 1, "hp": 1, "keywords": [],
            "effects_v2": e["effects"]}


def _env():
    env = SVHeadlessEnv([], [], seed=200)
    env.hands = [[], []]; env.decks = [[], []]
    env.boards = [[], []]; env.active = 0; env.turn = 5
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    return env


class TestCrests(unittest.TestCase):
    def test_cutthroat_crest_evolves_played(self):
        env = _env()
        env.decks[0] = [{"name": "必殺者", "type": "follower",
                         "cost": 2, "atk": 2, "hp": 2,
                         "class_id": 7, "keywords": ["bane"],
                         "effects_v2": {"branches": [],
                                        "keywords": ["bane"]}}]
        card = _card("束刃的罪人‧卡托司瑞德")
        env.execute_compiled_branches(
            card, trigger="evolve", owner=0)
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["必殺者"])
        self.assertEqual(len(env.emblems[0]), 1)
        # 使用從者卡 -> 紋章使其進化（每回合1次）
        env.hands[0] = [{"name": "小兵", "type": "follower",
                         "cost": 1, "atk": 1, "hp": 1,
                         "keywords": []}]
        env.step(0)
        self.assertTrue(env.boards[0][0].evolved)
        self.assertEqual((env.boards[0][0].atk,
                          env.boards[0][0].hp), (3, 3))

    def test_fruitless_crest_countdown(self):
        env = _env()
        env.hp[0] = 15
        env.boards[1] = [Follower(
            {"name": "敵", "type": "follower", "cost": 2,
             "atk": 2, "hp": 5, "keywords": []},
            summon_sick=False)]
        card = _card("無果的證詞")
        card["type"] = "spell"; card["cost"] = 3
        # 直接執行模式(1)分支（模式選擇為價值啟發式）
        card["effects_v2"] = {"branches": [
            card["effects_v2"]["branches"][0]],
            "keywords": [], "target_mode": "none"}
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0)
        self.assertEqual(env.boards[1][0].hp, 1)
        self.assertEqual(len(env.emblems[0]), 1)
        emb = env.emblems[0][0]
        env.execute_compiled_branches(
            emb, trigger="start_of_turn", owner=0)
        self.assertEqual(env.hp[0], 16)
        self.assertIn("神域的物證",
                      [c["name"] for c in env.hands[0]])


if __name__ == "__main__":
    unittest.main()
