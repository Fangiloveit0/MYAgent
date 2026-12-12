"""Step25B 測試：act_cost、cost_reduce duration、choose-one/tutor 改善。

執行：python3 tests/test_step25b.py（在 step25/ 目錄下）
"""
import os
import sys
import types
import unittest

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))
for _m in ("cv2", "httpx", "imagehash", "rapidocr_onnxruntime"):
    sys.modules.setdefault(_m, types.ModuleType(_m))
try:
    import pydantic  # noqa: F401
except ModuleNotFoundError:
    _stub = types.ModuleType("pydantic")

    class _BM:
        def __init__(self, **k):
            self.__dict__.update(k)

        def model_dump(self):
            return dict(self.__dict__)

    _stub.BaseModel = _BM
    _stub.Field = lambda default=None, default_factory=None, description="": \
        default_factory() if default_factory else default
    sys.modules["pydantic"] = _stub

from compile_effects_llm import compile_with_local_heuristic as C  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def card(name, cost=1, atk=2, hp=2, text="", ctype="follower", keywords=None):
    c = {"id": name, "name": name, "type": ctype, "cost": cost, "atk": atk,
         "hp": hp, "target": "none", "keywords": keywords or [],
         "effects": {}}
    if text:
        comp = C(text)
        c["effects_v2"] = comp
        c["target"] = comp["target_mode"]
        if keywords is None:
            c["keywords"] = comp["keywords"]
    return c


def make_env():
    e = SVHeadlessEnv.__new__(SVHeadlessEnv)
    e.turn, e.active = 3, 0
    e.hp, e.max_pp, e.cur_pp = [20, 20], [5, 5], [5, 0]
    e.ep, e.sep = [2, 2], [2, 2]
    e.extra_pp_used = [False, False]
    e.combo_count, e.earth_sigils = [0, 0], [0, 0]
    e.graveyard, e.has_super_evolved = [0, 0], [False, False]
    e.hands = [[], []]
    e.decks = [[card(f"d{i}") for i in range(15)],
               [card(f"e{i}") for i in range(15)]]
    e.boards = [[], []]
    e.done, e.winner = False, -1
    e.last_illegal_action, e.illegal_count = None, 0
    e._ensure_state()
    e.rng.seed(7)
    return e


def hand_card(e, name, side=0):
    return next(c for c in e.hands[side] if c["name"] == name)


class TestCompilerActCost(unittest.TestCase):
    def test_act_cost_variants(self):
        for text in ("策動_2：抽1張牌。", "策動（2費）：抽1張牌。",
                     "支付2點PP策動：抽1張牌。", "策動：支付2點PP，抽1張牌。"):
            br = C(text)["branches"][0]
            self.assertEqual(br["trigger"], "act", text)
            self.assertEqual(br["act_cost"], 2, text)
            self.assertFalse(C(text)["needs_llm"], text)

    def test_act_no_cost_old_shape_and_repeatable(self):
        br = C("策動：抽1張牌。")["branches"][0]
        self.assertNotIn("act_cost", br)  # 舊 cards.json 形狀不變
        self.assertNotIn("act_repeatable", br)
        br = C("策動_1：抽1張牌（可重複策動）。")["branches"][0]
        self.assertEqual((br["act_cost"], br["act_repeatable"]), (1, True))


class TestCompilerDurationAndTutorFilter(unittest.TestCase):
    def test_cost_duration_parse(self):
        cases = {
            "本回合中，自己的手牌中所有法術的費用-1。": "until_end_of_turn",
            "直到回合結束為止，手牌中所有卡片的費用-1。": "until_end_of_turn",
            "下個自己的回合中，手牌中所有卡片的費用-1。": "next_turn",
            "永久使手牌中所有卡片的費用-1。": "permanent",
        }
        for text, dur in cases.items():
            a = C(text)["branches"][0]["actions"][0]
            self.assertEqual(a["duration"], dur, text)
        # 無期間詞 = 永久（舊形狀不寫 duration）
        a = C("自己的手牌中所有法術的費用-1。")["branches"][0]["actions"][0]
        self.assertNotIn("duration", a)
        # 連擊條件的「本回合中」不得誤判為本回合限定減費
        a = C("若本回合中已使用的卡片為2張以上，"
              "自己的手牌中所有法術的費用-1。")["branches"][0]["actions"][0]
        self.assertNotIn("duration", a)

    def test_tutor_cost_range_filter(self):
        a = C("檢索1張費用為2以下的從者加入手牌。")["branches"][0]["actions"][0]
        self.assertEqual(a["filter_cost_max"], 2)
        self.assertNotIn("filter_cost", a)
        a = C("檢索1張費用為5以上的法術加入手牌。")["branches"][0]["actions"][0]
        self.assertEqual(a["filter_cost_min"], 5)
        a = C("檢索1張費用為2的從者加入手牌。")["branches"][0]["actions"][0]
        self.assertEqual(a["filter_cost"], 2)


class TestSimActCost(unittest.TestCase):
    def test_act_deducts_pp_and_insufficient_no_trigger(self):
        e = make_env()
        amu = card("amu", ctype="amulet", text="策動_2：抽1張牌。")
        self.assertEqual(
            e.execute_compiled_branches(amu, trigger="act", owner=0), 1)
        self.assertEqual((e.cur_pp[0], len(e.hands[0])), (3, 1))
        e.cur_pp[0] = 1
        self.assertEqual(
            e.execute_compiled_branches(amu, trigger="act", owner=0), 0)
        self.assertEqual((e.cur_pp[0], len(e.hands[0])), (1, 1))

    def test_act_pp_insufficient_does_not_consume_condition(self):
        e = make_env()
        e.earth_sigils[0] = 1
        e.cur_pp[0] = 2
        c = card("amu", ctype="amulet")
        c["effects_v2"] = {"branches": [{
            "trigger": "act", "condition_type": "earth_rite",
            "condition_threshold": 1, "choose_group": 0, "act_cost": 5,
            "actions": [{"action_type": "draw", "value": 1,
                         "secondary_value": 0, "keyword": ""}]}]}
        self.assertEqual(
            e.execute_compiled_branches(c, trigger="act", owner=0), 0)
        self.assertEqual(e.earth_sigils[0], 1)  # 土印未被白消耗

    def test_pending_act_pays_at_turn_start(self):
        e = make_env()
        e.hands[0] = [card("amu", ctype="amulet", text="策動_2：抽1張牌。")]
        self.assertTrue(e.step(0))
        self.assertTrue(e.step(158))
        self.assertTrue(e.step(158))  # 自己回合開始：PP6、抽牌+策動抽牌
        self.assertEqual((e.cur_pp[0], len(e.hands[0]),
                          len(e.pending_act[0])), (4, 2, 0))

    def test_pending_act_retained_when_pp_insufficient(self):
        e = make_env()
        e.hands[0] = [card("amu", ctype="amulet", text="策動_9：抽1張牌。")]
        self.assertTrue(e.step(0))
        self.assertTrue(e.step(158))
        self.assertTrue(e.step(158))
        # PP6 < 9 不觸發、不扣費，保留待下回合（手牌僅回合抽牌）
        self.assertEqual((e.cur_pp[0], len(e.hands[0]),
                          len(e.pending_act[0])), (6, 1, 1))

    def test_act_value_gate_skips_bad_trade(self):
        e = make_env()
        e.hands[0] = [card("amu", ctype="amulet",
                           text="策動_3：給予敵方主戰者2點傷害。")]
        self.assertTrue(e.step(0))
        self.assertTrue(e.step(158))
        self.assertTrue(e.step(158))
        # 3PP 打2臉不抵 PP 機會成本：不觸發、保留佇列
        self.assertEqual((e.hp[1], e.cur_pp[0], len(e.pending_act[0])),
                         (20, 6, 1))

    def test_repeatable_act_repeats_and_stays_queued(self):
        e = make_env()
        e.hands[0] = [card("amu", ctype="amulet",
                           text="策動_1：抽1張牌（可重複策動）。")]
        self.assertTrue(e.step(0))
        self.assertTrue(e.step(158))
        self.assertTrue(e.step(158))
        # 回合開始 PP6：價值為正重複抽牌 5 次；剩 1PP 時再抽會
        # 失去手牌可打出的節奏價值，閘門停手保留 PP，仍保留佇列
        self.assertEqual((e.cur_pp[0], len(e.hands[0]),
                          len(e.pending_act[0])), (1, 6, 1))

    def test_follower_act_pays_pp(self):
        e = make_env()
        e.boards[0] = [Follower(card("f", text="策動_2：抽1張牌。"))]
        self.assertTrue(e.step(158))
        self.assertTrue(e.step(158))
        self.assertEqual((e.cur_pp[0], len(e.hands[0])), (4, 2))


class TestSimCostDuration(unittest.TestCase):
    def _play_reducer(self, text):
        e = make_env()
        e.hands[0] = [card("sp", cost=3, ctype="spell"),
                      card("red", ctype="spell", text=text)]
        self.assertTrue(e.step(13))
        return e

    def test_until_end_of_turn_expires(self):
        e = self._play_reducer("本回合中，手牌中所有卡片的費用-1。")
        self.assertEqual(e._effective_cost(hand_card(e, "sp")), 2)
        clone = e.clone()
        self.assertTrue(e.step(158))  # 自己回合結束到期還原
        self.assertEqual(e._effective_cost(hand_card(e, "sp")), 3)
        # clone 共用 dict 不受到期修改污染
        self.assertEqual(clone._effective_cost(hand_card(clone, "sp")), 2)

    def test_next_turn_activates_then_expires(self):
        e = self._play_reducer("下個自己的回合中，手牌中所有卡片的費用-1。")
        self.assertEqual(e._effective_cost(hand_card(e, "sp")), 3)
        self.assertTrue(e.step(158))
        self.assertTrue(e.step(158))  # 下個自己回合開始生效
        self.assertEqual(e._effective_cost(hand_card(e, "sp")), 2)
        self.assertTrue(e.step(158))  # 該回合結束到期
        self.assertEqual(e._effective_cost(hand_card(e, "sp")), 3)

    def test_permanent_and_legacy_no_duration(self):
        for text in ("手牌中所有卡片的費用-1。",
                     "永久使手牌中所有卡片的費用-1。"):
            e = self._play_reducer(text)
            self.assertEqual(e._effective_cost(hand_card(e, "sp")), 2, text)
            self.assertTrue(e.step(158))
            self.assertTrue(e.step(158))
            self.assertEqual(e._effective_cost(hand_card(e, "sp")), 2, text)


class TestSimChooseOne(unittest.TestCase):
    def test_draw_vs_face_by_hp(self):
        text = "選擇1個模式：抽2張牌；或給予敵方主戰者3點傷害。"
        e = make_env()  # 滿血：卡差優先（同舊第一選項結果）
        e.hands[0] = [card("s", ctype="spell", text=text)]
        self.assertTrue(e.step(0))
        self.assertEqual((len(e.hands[0]), e.hp[1]), (2, 20))
        e = make_env()
        e.hp[1] = 3  # 可斬殺：改選打臉
        e.hands[0] = [card("s", ctype="spell", text=text)]
        self.assertTrue(e.step(0))
        self.assertEqual((len(e.hands[0]), e.hp[1]), (0, 0))

    def test_destroy_big_vs_draw_small(self):
        text = "選擇1個模式：抽1張牌；或破壞1個敵方從者。"
        e = make_env()
        e.boards[1] = [Follower(card("big", atk=5, hp=5))]
        e.hands[0] = [card("s", ctype="spell", text=text)]
        self.assertTrue(e.step(2))  # 指定敵方從者
        self.assertEqual((len(e.boards[1]), len(e.hands[0])), (0, 0))
        e = make_env()
        e.boards[1] = [Follower(card("small", atk=1, hp=1))]
        e.hands[0] = [card("s", ctype="spell", text=text)]
        self.assertTrue(e.step(2))
        self.assertEqual((len(e.boards[1]), len(e.hands[0])), (1, 1))

    def test_heal_when_low_hp_draw_when_full(self):
        text = "選擇1個模式：抽1張牌；或回復自己的主戰者5點生命。"
        e = make_env()
        e.hp[0] = 5
        e.hands[0] = [card("s", ctype="spell", text=text)]
        self.assertTrue(e.step(0))
        self.assertEqual((e.hp[0], len(e.hands[0])), (10, 0))
        e = make_env()
        e.hands[0] = [card("s", ctype="spell", text=text)]
        self.assertTrue(e.step(0))
        self.assertEqual((e.hp[0], len(e.hands[0])), (20, 1))

    def test_unmet_condition_option_skipped(self):
        e = make_env()
        c = card("s", ctype="spell")
        c["effects_v2"] = {"branches": [
            {"trigger": "fanfare", "condition_type": "combo",
             "condition_threshold": 5, "choose_group": 1,
             "actions": [{"action_type": "draw", "value": 2,
                          "secondary_value": 0, "keyword": ""}]},
            {"trigger": "fanfare", "condition_type": "none",
             "condition_threshold": 0, "choose_group": 1,
             "actions": [{"action_type": "dmg_face", "value": 3,
                          "secondary_value": 0, "keyword": "",
                          "target": "opp_leader"}]}]}
        e.hands[0] = [c]
        self.assertTrue(e.step(0))
        self.assertEqual((len(e.hands[0]), e.hp[1]), (0, 17))


class TestSimTutor(unittest.TestCase):
    def _tutor(self, e, text="檢索1張從者加入手牌。"):
        e.hands[0] = [c for c in e.hands[0]] + [
            card("tut", ctype="spell", text=text)]
        idx = len(e.hands[0]) - 1
        self.assertTrue(e.step(idx * 13))
        return [c["name"] for c in e.hands[0] if c["name"] != "tut"]

    def test_removal_need_vs_big_body(self):
        removal = card("rem", cost=2, ctype="spell",
                       text="破壞1個敵方從者。")
        big = card("big", cost=5, atk=5, hp=5)
        e = make_env()
        e.boards[1] = [Follower(card("foe", atk=6, hp=6),
                                 summon_sick=False)]
        e.boards[1][0].ward = True
        e.decks[0] = [big, removal]
        self.assertEqual(self._tutor(e, "檢索1張卡片加入手牌。"), ["rem"])
        e = make_env()  # 無解場需求：選大身材
        e.decks[0] = [dict(big), dict(removal)]
        self.assertEqual(self._tutor(e, "檢索1張卡片加入手牌。"), ["big"])

    def test_storm_lethal_preferred(self):
        e = make_env()
        e.hp[1] = 3
        e.decks[0] = [card("big", cost=5, atk=5, hp=5),
                      card("stormy", cost=3, atk=3, hp=1,
                           keywords=["storm"])]
        self.assertEqual(self._tutor(e), ["stormy"])

    def test_curve_gap_avoids_duplicate_cost(self):
        e = make_env()
        e.hands[0] = [card("have2", cost=2)]
        e.decks[0] = [card("c2", cost=2), card("c3", cost=3)]
        names = self._tutor(e)
        self.assertIn("c3", names)  # 手牌已有2費，補3費曲線
        e = make_env()  # 手牌空：同身材選便宜高效者
        e.decks[0] = [card("c2", cost=2), card("c3", cost=3)]
        self.assertEqual(self._tutor(e), ["c2"])

    def test_filter_cost_max_and_multi_rescore(self):
        e = make_env()
        e.decks[0] = [card("big", cost=5, atk=5, hp=5),
                      card("small", cost=2)]
        self.assertEqual(
            self._tutor(e, "檢索1張費用為2以下的從者加入手牌。"), ["small"])
        e = make_env()
        e.decks[0] = [card("a2", cost=2), card("b2", cost=2),
                      card("c3", cost=3)]
        names = self._tutor(e, "檢索2張從者加入手牌。")
        # 第一張取2費，第二張重評後補3費曲線而非第二張2費
        self.assertEqual(len(names), 2)
        self.assertIn("c3", names)


class TestOldFormatCompat(unittest.TestCase):
    def test_old_branch_without_new_fields(self):
        e = make_env()
        old = card("amu", ctype="amulet")
        old["effects_v2"] = {"target_mode": "none", "keywords": [],
                             "is_earth_sigil": False, "branches": [{
                                 "trigger": "act",
                                 "condition_type": "none",
                                 "condition_threshold": 0,
                                 "actions": [{"action_type": "draw",
                                              "value": 1,
                                              "secondary_value": 0,
                                              "keyword": ""}]}]}
        e.hands[0] = [old]
        self.assertTrue(e.step(0))
        self.assertTrue(e.step(158))
        self.assertTrue(e.step(158))
        # 舊策動免費觸發一次後消耗（Step22 行為）
        self.assertEqual((len(e.hands[0]), len(e.pending_act[0])), (2, 0))


if __name__ == "__main__":
    unittest.main()
