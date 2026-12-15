# -*- coding: utf-8 -*-
"""線JP255：指定10005 needs前半22張（官方cht原文2026-12-15實抓）。
19張修復（compile通用句式+7 override），3張紋章待pending GE/ES/HP。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from effect_overrides import load_overrides, find_override  # noqa
from module_2_simulator import Follower, SVHeadlessEnv  # noqa

TEXTS = {
10561120: "【爆能強化_4】由自己的牌堆中抽取1張卡片。使這張卡片獲得【必殺】。\n當自己抽取卡片時，如果是自己的回合，則會使這張卡片獲得【突進】。",
10511110: "【潛行】\n<ev>【進化時】由自己的牌堆中抽取1張卡片。</ev>",
10542120: "【入場曲】增加1張『滄海虎鯨』到自己的手牌中。\n當自己的海洋‧從者卡進入戰場時，使這張卡片獲得【突進】與【必殺】。",
10552310: "給予生命值最低的全部主戰者3點傷害。",
10562210: "【策動】破壞這張卡片。由自己的牌堆中抽取X張卡片。X為「自己戰場上擁有【守護】的從者卡張數」。",
10572120: "【守護】\n當自己使用法術卡時，使這張卡片進化。",
10531110: "【入場曲】使自己戰場上的土之印+2。\n<sev>【超進化時】召喚2張『守護者巨像』到自己的戰場上。</sev>",
10541410: "由自己的牌堆中抽取1張從者卡。隨機給予1張敵方戰場上的從者卡X點傷害。X為「這張卡片所抽取之卡片的消費值」。",
10552110: "【入場曲】召喚1張『怨靈』與1張『骷髏士兵』到自己的戰場上。\n<ev>【進化時】召喚1張『腐臭的殭屍』到自己的戰場上。</ev>",
10561110: "【入場曲】指定1張敵方戰場上的從者卡。給予其2點傷害。\n【守護】\n<ev>【進化時】發動與【入場曲】相同的能力。</ev>",
10523110: "無法攻擊從者或主戰者。\n自己的回合結束時，召喚1張『鐵甲騎士』到自己的戰場上。\n<sev>【超進化時】使自己戰場上全部的其他從者卡+3/+3。</sev>",
10542310: "給予戰場上全部的從者卡X點傷害。X為「戰場上的從者卡張數」。",
10551120: "【入場曲】發動【亡者召還_2】。\n<ev>【進化時】發動與【入場曲】相同的能力。</ev>",
}
OVERRIDE_IDS = [10522310, 10541110, 10551310, 10512310, 10521120, 10564110]


def env():
    e = SVHeadlessEnv([], [], seed=255)
    e.hands = [[], []]; e.boards = [[], []]; e.decks = [[], []]
    e.active = 0; e.turn = 7; e.cur_pp = [10, 10]; e.max_pp = [10, 10]
    e.hp = [20, 20]
    return e


def fol(name="靶", atk=2, hp=5, **kw):
    f = Follower({"name": name, "type": "follower", "cost": 3,
                  "atk": atk, "hp": hp, "keywords": kw.pop("keywords", []),
                  "effects_v2": {"branches": [], "keywords": [],
                                 "target_mode": "none"}},
                 summon_sick=False)
    for k, v in kw.items():
        setattr(f, k, v)
    return f


class TestJp255(unittest.TestCase):
    def test_compile_fixed_needs_false(self):
        for cid, txt in TEXTS.items():
            r = C(txt)
            self.assertFalse(r["needs_llm"], (cid, r["unparsed_segments"]))

    def test_overrides_present(self):
        entries = load_overrides()
        self.assertEqual(len(entries), 453)
        for cid in OVERRIDE_IDS:
            self.assertIsNotNone(find_override(
                {"card_id": cid, "name": ""}, entries), cid)
        coin = [e for e in entries if "閃耀的金幣" in e["names"]]
        self.assertEqual(coin[0]["identity"], {"cost": 0, "type": "spell"})

    def test_pending_emblem_still_needs(self):
        for txt in ("使自己獲得『紋章：嚴酷的奧夜花』。",
                    "【入場曲】使自己獲得『紋章：難眠的魔女』。"):
            self.assertTrue(C(txt)["needs_llm"])

    def test_lowest_leaders(self):
        e = env(); e.hp = [10, 15]
        card = {"name": "殘虐的炸裂", "type": "spell", "cost": 2,
                "effects_v2": C(TEXTS[10552310])}
        e.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(e.hp, [7, 15])
        e.hp = [12, 12]
        e.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(e.hp, [9, 9])

    def test_wave_tutor_cost_damage(self):
        e = env()
        e.decks[0] = [{"name": "大怪", "type": "follower", "cost": 6,
                       "atk": 6, "hp": 6, "keywords": []}]
        tgt = fol(hp=10); e.boards[1] = [tgt]
        card = {"name": "波搖花的裁斷", "type": "spell", "cost": 3,
                "effects_v2": C(TEXTS[10541410])}
        e.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertEqual(tgt.hp, 4)
        self.assertEqual(len(e.hands[0]), 1)

    def test_evolve_bonus(self):
        e = env()
        ally = fol(atk=1, hp=1, ward=True); e.boards[0] = [ally, fol()]
        card = {"name": "索菲娜", "type": "follower", "cost": 4,
                "atk": 2, "hp": 2,
                "effects_v2": {"branches": [{
                    "trigger": "fanfare", "condition_type": "none",
                    "actions": [{"action_type": "evolve_follower",
                                 "value": 0, "bonus_atk": 1, "bonus_hp": 1,
                                 "filter_keyword": "ward",
                                 "filter_evolved": 0,
                                 "target": "random_other_my_follower"}]}],
                    "keywords": ["ward"], "target_mode": "none"}}
        e.execute_compiled_branches(card, trigger="fanfare", owner=0)
        self.assertTrue(ally.evolved)
        self.assertEqual((ally.atk, ally.hp), (4, 4))


if __name__ == "__main__":
    unittest.main()
