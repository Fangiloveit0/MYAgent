# -*- coding: utf-8 -*-
"""線LJ255 增幅巫逐張稽核守衛（官方 cht 原文對照）。

14 種牌表實跑結論全正確（見 STATUS Step294）；唯一真弱點：
手牌增幅編碼 sb/10 於 10 飽和，恩愛的大地 X>=10/20 兩門檻
模型分不出，改 sb/20（同維度、契約不變、舊 buffer 建議隔離）。
"""
import copy, json, os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_1_database import CardDatabase  # noqa
from module_2_simulator import Follower, SVHeadlessEnv  # noqa

# 官方身材 (cost, atk, hp, type) 2026-12-16 CardList cht 實抓
STATS = {
    10503210: ("大遊戲世界", 1, 0, 0, "amulet"),
    11003210: ("理想鄉‧尼坎赫亞", 1, 0, 0, "amulet"),
    10534110: ("步履《愚者》‧琳庫露", 1, 1, 1, "follower"),
    10031310: ("智慧耀光", 1, 0, 0, "spell"),
    10131320: ("暴風噴射", 1, 0, 0, "spell"),
    11032310: ("解謎旋律", 1, 0, 0, "spell"),
    10803310: ("相承的意志", 2, 0, 0, "spell"),
    10832310: ("和睦歡聚", 2, 0, 0, "spell"),
    11033310: ("奈茵赫倫的審問", 2, 0, 0, "spell"),
    10833110: ("馬納歷亞記錄者‧琪可", 3, 3, 2, "follower"),
    10833310: ("鋼鐵的小憩", 3, 0, 0, "spell"),
    10832110: ("歡悅之花‧薩米＆瑪莉", 5, 1, 2, "follower"),
    10834110: ("恩愛的大地‧坦忒菈＆拉緹卡", 6, 5, 5, "follower"),
    10534120: ("明越花‧鴉良", 10, 4, 4, "follower"),
}
with open(os.path.join(ROOT, "sv_ai_v2", "effect_overrides.json"),
          encoding="utf-8") as _f:
    _OV = json.load(_f)["overrides"]


def card(cid, sb=0):
    name, cost, atk, hp, ctype = STATS[cid]
    entry = [o for o in _OV if cid in o["card_ids"]][0]
    d = {"card_id": cid, "name": name, "type": ctype, "cost": cost,
         "atk": atk, "hp": hp, "keywords": [],
         "effects_v2": copy.deepcopy(entry["effects"])}
    if sb:
        d["spellboost_count"] = sb
    return d


def filler(i=0):
    return {"card_id": 20000000 + i, "name": "填充", "type": "follower",
            "cost": 1, "atk": 1, "hp": 1, "keywords": [],
            "effects_v2": {"branches": [], "keywords": [],
                           "target_mode": "none"}}


def env():
    e = SVHeadlessEnv([filler(i) for i in range(40)],
                      [filler(100 + i) for i in range(40)], seed=255)
    e.active = 0; e.turn = 10
    e.cur_pp = [10, 10]; e.max_pp = [10, 10]
    e.hands = [[], []]; e.boards = [[], []]
    e.decks = [[filler(i) for i in range(20)],
               [filler(100 + i) for i in range(20)]]
    e.hp = [15, 20]
    return e


def play_first(e):
    m = e.get_legal_mask()
    a = next(i for i in range(13) if m[i])
    return e.step(a)


class TestSpellboostAudit(unittest.TestCase):
    def test_all_14_playable(self):
        for cid in STATS:
            e = env()
            e.boards[1] = [Follower({**filler(999), "name": "敵",
                                     "atk": 3, "hp": 10})]
            e.hands[0] = [card(cid)]
            self.assertTrue(play_first(e), cid)

    def test_spellboost_count_and_cost(self):
        e = env()
        e.hands[0] = [card(10031310), card(10832110),
                      card(10534120), card(10131320)]
        self.assertTrue(e.step(0))  # 智慧耀光：法術增幅全手牌
        sb = {c["name"]: c.get("spellboost_count") for c in e.hands[0]}
        self.assertEqual(sb["歡悅之花‧薩米＆瑪莉"], 1)
        self.assertEqual(sb["暴風噴射"], 1)
        costs = {c["name"]: e._effective_cost(c) for c in e.hands[0]}
        self.assertEqual(costs["歡悅之花‧薩米＆瑪莉"], 4)
        self.assertEqual(costs["明越花‧鴉良"], 9)

    def test_thresholds(self):
        e = env()  # 暴風 X=2+3
        e.boards[1] = [Follower({**filler(999), "name": "敵",
                                 "atk": 3, "hp": 10})]
        e.hands[0] = [card(10131320, sb=3)]
        self.assertTrue(play_first(e))
        self.assertEqual(e.boards[1][0].hp, 5)
        e = env()  # 鋼鐵 X<5 不回血、不回PP（PP回復同在X>=5條件內，
        # GameWith增幅5次才淨1費；2026-12-16複稽核更正）
        e.hands[0] = [card(10833310)]
        self.assertTrue(e.step(0))
        self.assertEqual((e.hp[0], e.cur_pp[0], len(e.hands[0])),
                         (15, 7, 2))
        e = env()  # 鋼鐵 X>=5 回血2+回PP2（淨1費）
        e.hands[0] = [card(10833310, sb=5)]
        self.assertTrue(e.step(0))
        self.assertEqual((e.hp[0], e.cur_pp[0]), (17, 9))
        e = env()  # 恩愛 X20 雙生成
        e.hands[0] = [card(10834110, sb=20)]
        self.assertTrue(e.step(0))
        self.assertEqual([c["name"] for c in e.hands[0]],
                         ["蒼奏之四", "宏大的回歸"])

    def test_encoding_distinguishes_10_20(self):
        db = CardDatabase.__new__(CardDatabase)
        vals = []
        for sb in (10, 20):
            e = env()
            e.hands[0] = [card(10834110, sb=sb)]
            _g, hand, _mb, _ob, _ids = e.encode_structured_state(db)
            vals.append(float(hand[0][20]))
        self.assertAlmostEqual(vals[0], 0.5)
        self.assertAlmostEqual(vals[1], 1.0)


if __name__ == "__main__":
    unittest.main()
