# -*- coding: utf-8 -*-
"""線LB255 淵底上校回合結束消失判讀：合法，非 bug。

Nai 截圖 167-168 步：場上淵底上校 4/6 守護＋葛洛達特
8/8，結束回合後淵底消失、血 11->13、墓地 27->30。
官方（override 官網原文）：淵底上校 10952110 守護，
謝幕曲隨機破壞 1 敵從者、回復主戰者 2，無自毀/倒數。
夷蘇丹忒VS茉爾契坎妲超進化紋章：自己回合結束若場上有
謝幕曲卡，隨機破壞自己 1 張謝幕曲卡與隨機敵方 1 張。
葛洛達特無謝幕曲，淵底為唯一對象必被破壞；謝幕曲
回復 +2（11->13），敵場空隨機破壞落空；扭轉厄運紋章
回合結束墓地 +2 加淵底入墓 +1，合計 27->30。全對上。
"""
import json, os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa

_OV = {o["card_ids"][0]: o for o in json.load(open(os.path.join(
    os.path.dirname(__file__), "..", "sv_ai_v2",
    "effect_overrides.json")))["overrides"] if o.get("card_ids")}


def _emblem(cid):
    for b in _OV[cid]["effects"]["branches"]:
        for a in b.get("actions", []):
            if a.get("action_type") == "gain_emblem":
                return {"name": a["token_name"], "countdown": None,
                        "effects_v2": {"branches":
                                       a["emblem_branches"]}}
    raise AssertionError(cid)


def _env():
    e = SVHeadlessEnv([], [], seed=255)
    e.hands = [[], []]; e.active = 0; e.hp = [11, 16]
    e.graveyard = [27, 39]
    e.decks = [[{"name": "x", "type": "follower", "cost": 1,
                 "atk": 1, "hp": 1}] * 5 for _ in range(2)]
    colonel = Follower({"name": "淵底上校", "type": "follower",
                        "cost": 5, "atk": 4, "hp": 6,
                        "keywords": ["ward"],
                        "effects_v2": _OV[10952110]["effects"]})
    garodart = Follower({"name": "葛洛達特VS杰德",
                         "type": "follower", "cost": 8,
                         "atk": 8, "hp": 8, "keywords": ["ward"],
                         "effects_v2": {"branches": []}})
    e.boards = [[colonel, garodart], []]
    # 夷蘇丹 10954110 紋章＋扭轉厄運 11054120 紋章
    e.emblems = [[_emblem(10954110), _emblem(11054120)], []]
    return e, colonel, garodart


class TestLB255(unittest.TestCase):
    def test_screenshot_end_turn(self):
        e, colonel, garodart = _env()
        # 扭轉厄運紋章來源卡 id 以名稱反查，確保兩紋章齊
        self.assertEqual(len(e.emblems[0]), 2,
                         [x["name"] for x in e.emblems[0]])
        self.assertTrue(e.step(158))
        self.assertNotIn(colonel, e.boards[0])
        self.assertIn(garodart, e.boards[0])
        self.assertEqual(e.hp[0], 13)        # 謝幕曲回復 2
        self.assertEqual(e.graveyard[0], 30)  # 扭轉+2、淵底+1

    def test_no_last_words_no_destroy(self):
        e, colonel, garodart = _env()
        e.boards[0] = [garodart]
        self.assertTrue(e.step(158))
        self.assertIn(garodart, e.boards[0])
        self.assertEqual(e.hp[0], 11)
        self.assertEqual(e.graveyard[0], 29)  # 僅扭轉厄運 +2

    def test_emblem_also_destroys_enemy(self):
        e, colonel, garodart = _env()
        enemy = Follower({"name": "敵", "type": "follower",
                          "cost": 2, "atk": 2, "hp": 2,
                          "keywords": [],
                          "effects_v2": {"branches": []}})
        e.boards[1] = [enemy]
        self.assertTrue(e.step(158))
        self.assertNotIn(colonel, e.boards[0])
        self.assertEqual(e.boards[1], [])
        self.assertEqual(e.hp[0], 13)


if __name__ == "__main__":
    unittest.main()
