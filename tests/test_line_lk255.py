# -*- coding: utf-8 -*-
"""線LK255 護符主教逐張稽核守衛（官方 CardList cht 2026-12-16 實抓）。

16 種實跑結論：牌效/倒數/策動/謝幕曲/結晶/信仰天書皆正確；
唯一真 bug：_evaluate_state 不計護符/紋章，白銀巴哈姆特模式
2/3 與模式1 同分恆取模式1（場上只有敵護符/紋章亦不清除），
已補護符（倒數越近越值）/紋章/信仰值計值。
未知（未改）：策動指定無目標時官方可否發動（海蝕三叉戟無敵
從者 sim 可策動自毀換信仰）；結晶形態 used_costs 記 2 非 5
（監獄原始消費）；監獄 Q&A 謝幕曲晚於瞬念召喚，sim 順序相反
（瞬念卡不在本牌表）。
"""
import copy, json, os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa

# 官方身材 (name, cost, atk, hp, type) CardList cht 實抓
STATS = {
    10761210: ("陽光耳飾", 1, 0, 0, "amulet"),
    10662210: ("救贖的聖典", 2, 0, 0, "amulet"),
    10762210: ("完美之錶", 2, 0, 0, "amulet"),
    10863210: ("同窗之友", 2, 0, 0, "amulet"),
    11063310: ("無果的證詞", 3, 0, 0, "spell"),
    10763210: ("海蝕三叉戟", 3, 0, 0, "amulet"),
    10663210: ("崇高的天書", 4, 0, 0, "amulet"),
    10661110: ("崇奉的怯懦者", 5, 4, 5, "follower"),
    10864120: ("希望的光彩‧莉迪耶爾", 5, 2, 4, "follower"),
    10964110: ("神紋的罪人‧艾路拉戴", 6, 6, 6, "follower"),
    10963210: ("神紋猶拉緹奧", 6, 0, 0, "amulet"),
    10764120: ("崇拜的經理人‧伊妮西雅", 7, 4, 7, "follower"),
    10963110: ("立誓幹部", 7, 6, 6, "follower"),
    10903210: ("崩亂的監獄‧阿茲弗特", 8, 0, 0, "amulet"),
    10804110: ("白銀巴哈姆特", 9, 13, 13, "follower"),
    10664120: ("古老天書‧莉安托絲", 9, 9, 9, "follower"),
}
with open(os.path.join(ROOT, "sv_ai_v2", "effect_overrides.json"),
          encoding="utf-8") as _f:
    _OV = json.load(_f)["overrides"]


def card(cid):
    name, cost, atk, hp, typ = STATS[cid]
    entry = [o for o in _OV if cid in o["card_ids"]][0]
    return {"card_id": cid, "name": name, "type": typ, "cost": cost,
            "atk": atk, "hp": hp,
            "keywords": copy.deepcopy(
                entry["effects"].get("keywords", [])),
            "effects_v2": copy.deepcopy(entry["effects"])}


def filler(i=0, cost=1, atk=1, hp=1, name=None):
    return {"card_id": 20000000 + i, "name": name or f"填充{i}",
            "type": "follower", "cost": cost, "atk": atk, "hp": hp,
            "keywords": [],
            "effects_v2": {"branches": [], "keywords": [],
                           "target_mode": "none"}}


def env():
    e = SVHeadlessEnv([filler(i) for i in range(40)],
                      [filler(100 + i) for i in range(40)], seed=255)
    e.active = 0; e.turn = 10
    e.cur_pp = [10, 10]; e.max_pp = [10, 10]
    e.hands = [[], []]; e.boards = [[], []]
    e.amulet_entities = [[], []]; e.emblems = [[], []]
    e.decks = [[filler(i) for i in range(20)],
               [filler(100 + i) for i in range(20)]]
    e.hp = [15, 20]; e.ep = [2, 2]; e.sep = [2, 2]
    e.faith_count = [0, 0]; e.used_costs = [set(), set()]
    e.destroyed_cards = [[], []]
    return e


def opp_f(e, hp=10, atk=3, name="敵"):
    f = Follower(filler(999, cost=3, atk=atk, hp=hp, name=name))
    e.boards[1].append(f); return f


def end2(e):  # 自己+敵方各結束一次，回到自己回合開始後
    e.step(158); e.step(158)


FAITH = {"name": "信仰：古老天書‧莉安托絲", "is_faith": True,
         "faith_source_id": 10664120, "countdown": None,
         "effects_v2": {"branches": [
             {"trigger": "ally_amulet_destroyed",
              "condition_type": "none",
              "actions": [{"action_type": "gain_faith",
                           "value": 1}]}]}}


class TestAmulets(unittest.TestCase):
    def test_earring_fanfare_and_engage(self):
        e = env()
        e.hands[0] = [card(10761210), filler(1, cost=9, name="高費"),
                      filler(2, name="低費")]
        self.assertTrue(e.step(0))
        self.assertEqual([c["name"] for c in e.hands[0]][0], "低費")
        self.assertTrue(e.get_legal_mask()[160])
        self.assertTrue(e.step(160))  # 策動自毀重發入場曲
        self.assertEqual(e.amulet_entities[0], [])
        self.assertEqual(len(e.hands[0]), 2)

    def test_scripture_countdown4_last_words(self):
        e = env(); opp_f(e, hp=5)
        e.hands[0] = [card(10662210)]; e.step(0)
        for _ in range(3):
            end2(e)
        self.assertEqual(e.amulet_entities[0][0]["countdown"], 1)
        hand = len(e.hands[0]); end2(e)
        self.assertEqual(e.amulet_entities[0], [])
        self.assertEqual(e.hp[0], 17)          # 回復2
        self.assertEqual(e.boards[1][0].hp, 3)  # 全敵2傷
        self.assertEqual(len(e.hands[0]), hand + 3)  # 回合抽+謝幕2

    def test_watch_enhance_and_engage(self):
        e = env(); opp_f(e, hp=5); e.cur_pp = [3, 10]
        e.hands[0] = [card(10762210)]; e.step(0)
        self.assertEqual(e.boards[1][0].hp, 5)  # 未爆能無傷
        e.step(160)
        self.assertEqual(e.boards[1][0].hp, 4)  # 策動1傷自毀
        e = env(); opp_f(e, hp=5)
        e.hands[0] = [card(10762210)]; e.step(0)
        self.assertEqual((e.boards[1][0].hp, e.cur_pp[0]), (4, 6))

    def test_classroom_draw_heal_tiers_countdown(self):
        for setup, heal in ((lambda e: None, 0),
                            (lambda e: setattr(
                                e.boards[0][0], "evolved", True), 1),
                            (lambda e: (setattr(
                                e.boards[0][0], "evolved", True),
                                setattr(e.boards[0][0],
                                        "super_evolved", True)), 2)):
            e = env()
            e.boards[0].append(Follower(filler(998, name="我")))
            setup(e)
            e.hands[0] = [card(10863210)]; e.step(0); e.step(158)
            self.assertEqual(e.hp[0], 15 + heal)
            self.assertEqual(len(e.hands[0]), 1)  # 回合結束抽1
            end2(e); e.step(158)  # 倒數2到期（自己回合開始）
            self.assertEqual(e.amulet_entities[0], [])

    def test_trident_fanfare_engage(self):
        e = env(); opp_f(e, hp=10)
        e.hands[0] = [card(10763210)]; e.step(2)
        self.assertEqual(e.boards[1][0].hp, 6)
        e.step(160)
        self.assertEqual(e.boards[1][0].hp, 4)
        self.assertEqual(e.amulet_entities[0], [])

    def test_sublime_tome_destroy_own_amulet_pp_and_revival(self):
        e = env(); opp_f(e, hp=5)
        e.hands[0] = [card(10662210)]; e.step(0)
        e.hands[0] = [card(10663210)]; e.cur_pp = [4, 10]
        e.step(8)  # 指定自己聖典：破壞+謝幕曲+回PP2
        self.assertEqual(e.cur_pp[0], 2)
        self.assertEqual((e.hp[0], e.boards[1][0].hp), (17, 3))
        end2(e); end2(e)  # 天書倒數2謝幕曲召回聖典（新倒數4）
        self.assertEqual(
            [(a["card"]["name"], a["countdown"])
             for a in e.amulet_entities[0]], [("救贖的聖典", 4)])

    def test_yulatio_wipe_and_engage_cost(self):
        e = env(); opp_f(e)
        e.boards[0].append(Follower(filler(998, name="我")))
        e.hands[0] = [card(10963210)]; e.step(0)
        self.assertEqual((e.boards[0], e.boards[1]), ([], []))
        e.cur_pp = [0, 10]
        self.assertFalse(e.get_legal_mask()[160])
        e.cur_pp = [1, 10]; e.step(160)
        self.assertEqual((e.hp[0], len(e.hands[0])), (16, 1))

    def test_prison_condition_and_last_words(self):
        e = env(); e.used_costs[0] = {1, 2, 3, 4, 5, 6}
        e.hands[0] = [card(10903210)]; e.step(0); e.step(158)
        self.assertEqual(len(e.amulet_entities[0]), 1)  # 缺7不自毀
        e = env(); e.used_costs[0] = {1, 2, 3, 4, 5, 6, 7}
        pool = [filler(i, cost=i + 1, atk=i + 1, hp=i + 1,
                       name=f"亡{chr(65 + i)}") for i in range(5)]
        pool.append(filler(9, cost=2, atk=2, hp=2, name="亡A"))
        for c in pool:
            c["_entered_field"] = True
        e.destroyed_cards[0] = pool
        e.boards[0].append(Follower(filler(998, name="既存")))
        e.hands[0] = [card(10903210)]; e.step(0); e.step(158)
        names = [f.name for f in e.boards[0]]
        self.assertEqual(len(names), 5)  # 既存+4種不同名
        self.assertEqual(len(set(names)), 5)
        self.assertTrue(all(f.atk >= 4 for f in e.boards[0]))


class TestFollowers(unittest.TestCase):
    def test_coward_and_crystallize(self):
        e = env(); e.hands[0] = [card(10661110)]; e.step(0)
        f = e.boards[0][0]
        self.assertEqual((e.hp[0], f.ward, f.bane), (17, True, True))
        e = env(); e.cur_pp = [2, 10]
        e.hands[0] = [card(10661110)]; e.step(0)  # 結晶2費倒數3
        self.assertEqual(e.amulet_entities[0][0]["countdown"], 3)
        for _ in range(3):
            end2(e)
        f = e.boards[0][0]  # 謝幕曲召喚4/5並觸發進場回2
        self.assertEqual((f.atk, f.hp, f.ward, f.bane, e.hp[0]),
                         (4, 5, True, True, 17))

    def test_testimony_emblem_and_rabbit(self):
        e = env(); opp_f(e, hp=10)
        e.hands[0] = [card(11063310), filler(1, name="低費")]
        e.step(0)
        self.assertEqual(e.boards[1][0].hp, 6)
        self.assertEqual(e.emblems[0][0]["countdown"], 2)
        end2(e)
        self.assertEqual(e.hp[0], 16)
        self.assertIn("神域的物證", [c["name"] for c in e.hands[0]])
        end2(e)  # 第二次觸發後倒數到期消失
        self.assertEqual((e.hp[0], e.emblems[0]), (17, []))
        e = env()
        e.hands[0] = [card(11063310), filler(1, name="低費"),
                      filler(2, cost=5, name="高費")]
        e.step(0)  # 無敵從者選兔：消失最低費手牌並進化
        self.assertEqual([c["name"] for c in e.hands[0]], ["高費"])
        self.assertEqual((e.boards[0][0].atk, e.boards[0][0].hp),
                         (3, 3))

    def test_hope_modes_evolve_emblem(self):
        e = env(); opp_f(e, hp=10)
        e.hands[0] = [card(10864120)]; e.step(0)
        self.assertEqual((e.boards[0][0].hp, e.boards[1][0].hp),
                         (1, 7))  # 自傷3+全敵3
        e.step(117)
        self.assertEqual(e.emblems[0][0]["countdown"], 1)
        end2(e)  # 紋章謝幕曲召喚同名並使其進化（不重獲紋章）
        self.assertEqual(
            [(f.atk, f.hp) for f in e.boards[0]],
            [(4, 3), (4, 6)])
        self.assertEqual(e.emblems[0], [])

    def test_sinner_emblem_end_of_turn(self):
        e = env(); opp_f(e)
        e.hands[0] = [card(10964110)]; e.step(2)
        self.assertEqual(e.boards[1], [])
        e.step(117); e.step(158)
        self.assertEqual(e.hp, [16, 19])  # 場上有6費卡（自身）

    def test_manager_banish_heal_light_rune_super(self):
        for namu, hp in ((2, 15), (3, 18)):
            e = env(); opp_f(e)
            for _ in range(namu):
                e.amulet_entities[0].append(
                    {"card": card(10761210), "countdown": None})
            e.amulet_count = [namu, 0]
            e.hands[0] = [card(10764120)]; e.step(2)
            self.assertEqual((e.boards[1], e.hp[0]), ([], hp))
            self.assertTrue(e.boards[0][0].light_rune)
        e = env(); opp_f(e); opp_f(e, name="敵2")
        e.hands[0] = [card(10764120)]; e.step(2); e.step(122)
        self.assertEqual(e.boards[1], [])  # 超進化重發入場曲

    def test_oath_heal_trigger(self):
        e = env(); opp_f(e)
        e.hands[0] = [card(10963110)]; e.step(0)
        self.assertEqual((e.hp[0], e.boards[1]), (17, []))
        e = env(); e.hp = [20, 20]; opp_f(e)  # 滿血無實際回復不觸發
        e.hands[0] = [card(10963110)]; e.step(0)
        self.assertEqual(len(e.boards[1]), 1)

    def test_bahamut_choose_modes(self):
        # 線LK255 修復：只有敵護符時選模式2（消失護符）
        e = env()
        e.amulet_entities[1].append(
            {"card": card(10662210), "countdown": 1})
        e.amulet_count = [0, 1]
        e.hands[0] = [card(10804110)]; e.step(0)
        self.assertEqual(e.amulet_entities[1], [])
        self.assertEqual(e.hp[0], 15)  # 消失不觸發謝幕曲
        # 只有敵紋章時選模式3；信仰不消失（官方Q&A）
        e = env()
        e.emblems[1] = [{"name": "紋章Y", "countdown": 3,
                         "effects_v2": {"branches": []}}]
        e.emblems[0] = [copy.deepcopy(FAITH)]
        e.hands[0] = [card(10804110)]; e.step(0)
        self.assertEqual(e.emblems[1], [])
        self.assertEqual(len(e.emblems[0]), 1)
        # 自己護符多於敵方時不選模式2自傷
        e = env()
        for _ in range(3):
            e.amulet_entities[0].append(
                {"card": card(10761210), "countdown": None})
        e.amulet_entities[1].append(
            {"card": card(10761210), "countdown": None})
        e.amulet_count = [3, 1]
        e.hands[0] = [card(10804110)]; e.step(0)
        self.assertEqual(len(e.amulet_entities[0]), 3)

    def test_liantos_faith_and_abyss(self):
        # 牌組含莉安托絲開局信仰實體
        e = SVHeadlessEnv([card(10664120)]
                          + [filler(i) for i in range(39)],
                          [filler(100 + i) for i in range(40)],
                          seed=1)
        self.assertTrue(e.emblems[0][0].get("is_faith"))
        e = env(); e.emblems[0] = [copy.deepcopy(FAITH)]
        opp_f(e); opp_f(e, name="敵2")
        e.amulet_entities[1].append(
            {"card": card(10761210), "countdown": None})
        e.amulet_count = [0, 1]
        e.hands[0] = [card(10664120)]; e.step(2)
        self.assertEqual((e.boards[1], e.amulet_entities[1]),
                         ([], []))  # 消滅3張其他卡片
        self.assertTrue(e.boards[0][0].ward)
        # 自己護符被破壞信仰+1；消失不加
        e.hands[0] = [card(10761210)]; e.cur_pp = [10, 10]
        e.step(0); e.step(161)  # 實體序：莉安托絲0、耳飾1
        self.assertEqual(e.faith_count[0], 1)
        # 回合結束信仰10消耗換天書的深淵；9不換
        e.faith_count = [9, 0]; e.step(158)
        self.assertNotIn("天書的深淵",
                         [c["name"] for c in e.hands[0]])
        e.faith_count = [25, 0]; end2(e)
        self.assertEqual(e.faith_count[0], 15)
        self.assertIn("天書的深淵", [c["name"] for c in e.hands[0]])


if __name__ == "__main__":
    unittest.main()
