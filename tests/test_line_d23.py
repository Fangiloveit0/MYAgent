# -*- coding: utf-8 -*-
"""線D23：compile 抽牌句式二輪稽核。

官方主句式「抽取N張卡片」原同時產生 draw+tutor(counts_as_draw)
雙計（抽兩倍、還檢索洗牌）；敵方抽取的 tutor 甚至歸自己。
雙方/抽到N張與其他抽牌並列時原 elif 互斥漏抽；draw_until
敵方/雙方目標遺失且 sim 只抽自己；變量抽牌目標遺失；
「自己抽取卡片時」觸發誤 unsupported、「雙方抽牌時」誤歸自己。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import SVHeadlessEnv  # noqa


def _acts(text):
    r = C(text)
    return r, [a for b in r["branches"] for a in b["actions"]]


def _sig(text):
    _, a = _acts(text)
    return [(x["action_type"], x.get("value"), x.get("target"))
            for x in a]


class TestD23(unittest.TestCase):
    def test_bare_chouqu_not_double_counted(self):
        self.assertEqual(_sig("入場曲 抽取1張卡片。"),
                         [("draw", 1, None)])
        self.assertEqual(_sig("入場曲 抽取3張卡片，捨棄2張手牌。"),
                         [("draw", 3, None),
                          ("discard_hand", 2, None)])
        self.assertEqual(_sig("入場曲 從牌組中抽取1張卡片。"),
                         [("draw", 1, None)])
        # 敵方抽取：只有敵方抽，不再多一筆自己 tutor
        self.assertEqual(_sig("入場曲 使敵方抽取1張卡片。"),
                         [("draw", 1, "opp_leader")])
        # 有限定詞/類型仍是檢索形 counts_as_draw，不雙計
        r, a = _acts("入場曲 抽取1張法術卡。")
        self.assertEqual([(x["action_type"], x.get("filter_type"),
                           x.get("counts_as_draw")) for x in a],
                         [("tutor", "spell", True)])
        r, a = _acts("入場曲 抽1張從者卡。")
        self.assertEqual([(x["action_type"], x.get("filter_type"),
                           x.get("counts_as_draw")) for x in a],
                         [("tutor", "follower", True)])

    def test_both_players_variants_and_extra_draw(self):
        for text in ("入場曲 雙方抽2張卡片。",
                     "入場曲 雙方玩家抽2張卡片。",
                     "入場曲 每位玩家抽2張卡片。",
                     "入場曲 所有玩家各抽2張卡片。",
                     "入場曲 雙方各抽取2張卡片。"):
            self.assertEqual(_sig(text),
                             [("draw", 2, "both_players")], text)
        # 雙方抽與額外抽並列：兩筆都在（原 elif 只剩雙方）
        self.assertEqual(
            _sig("入場曲 抽1張卡片，雙方各抽1張卡片。"),
            [("draw", 1, None), ("draw", 1, "both_players")])
        self.assertEqual(
            _sig("入場曲 雙方各抽1張卡片，自己再抽1張卡片。"),
            [("draw", 1, "both_players"), ("draw", 1, None)])

    def test_draw_until_variants_target_and_extra(self):
        for text in ("入場曲 抽牌直到手牌變為5張。",
                     "入場曲 抽牌直到手牌達到5張。",
                     "入場曲 抽牌直到手牌為5張。"):
            self.assertEqual(_sig(text),
                             [("draw_until", 5, None)], text)
        self.assertEqual(
            _sig("入場曲 使敵方抽牌直到手牌有5張。"),
            [("draw_until", 5, "opp_leader")])
        self.assertEqual(
            _sig("入場曲 雙方抽牌直到手牌有5張。"),
            [("draw_until", 5, "both_players")])
        self.assertEqual(
            _sig("入場曲 抽1張卡片，抽牌直到手牌有5張。"),
            [("draw", 1, None), ("draw_until", 5, None)])
        self.assertEqual(
            _sig("入場曲 抽牌直到手牌有5張，敵方抽1張卡片。"),
            [("draw_until", 5, None),
             ("draw", 1, "opp_leader")])

    def test_draw_until_sim_targets(self):
        def run(target):
            e = SVHeadlessEnv([], [], seed=23)
            e.hands = [[{"name": "a"}], []]
            e.decks = [[{"name": f"m{i}", "type": "spell",
                         "cost": 1} for i in range(10)],
                       [{"name": f"o{i}", "type": "spell",
                         "cost": 1} for i in range(10)]]
            e.boards = [[], []]; e.active = 0
            e.execute_compiled_branches(
                {"name": "x", "effects_v2": {"branches": [
                    {"trigger": "fanfare", "actions": [
                        {"action_type": "draw_until", "value": 3,
                         "target": target}]}]}},
                trigger="fanfare", owner=0)
            return len(e.hands[0]), len(e.hands[1])
        self.assertEqual(run("opp_leader"), (1, 3))
        self.assertEqual(run("both_players"), (3, 3))
        self.assertEqual(run(""), (3, 0))

    def test_variable_draw_target(self):
        r, a = _acts("入場曲 敵方抽X張卡片。X為自己場上從者數量。")
        self.assertEqual([(x["action_type"], x.get("target"),
                           x.get("value_source")) for x in a],
                         [("draw", "opp_leader", "my_board_count")])
        r, a = _acts("入場曲 雙方各抽等同於自己場上從者數量的卡片。")
        self.assertEqual([(x["action_type"], x.get("target"),
                           x.get("value_source")) for x in a],
                         [("draw", "both_players", "my_board_count")])
        r, a = _acts("入場曲 使敵方抽等同於敵方場上從者數量的卡片。")
        self.assertEqual([(x["action_type"], x.get("target"),
                           x.get("value_source")) for x in a],
                         [("draw", "opp_leader", "opp_board_count")])

    def test_cost_extreme_tutor_single_needs_llm(self):
        # 費用最高/最低無 filter 欄位：單筆 tutor + needs_llm，
        # 不再 draw+tutor 雙計且不標記
        r, a = _acts("入場曲 抽1張費用最高的卡片。")
        self.assertEqual([x["action_type"] for x in a], ["tutor"])
        self.assertTrue(r["needs_llm"])

    def test_card_drawn_trigger_variants(self):
        for text in ("自己抽取卡片時，給予敵方主戰者1點傷害。",
                     "當自己抽取卡片時，給予敵方主戰者1點傷害。",
                     "每當自己抽牌時，給予敵方主戰者1點傷害。"):
            r = C(text)
            self.assertEqual(r["branches"][0]["trigger"],
                             "card_drawn", text)
            self.assertFalse(r["needs_llm"], text)
        # 雙方抽牌監視未建模：unsupported 安全抑制，不誤歸自己
        r = C("雙方抽牌時，給予敵方主戰者1點傷害。")
        self.assertEqual(r["branches"][0]["trigger"], "unsupported")


if __name__ == "__main__":
    unittest.main()
