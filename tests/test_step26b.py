"""Step26B 測試：filter_cost mask/目標過濾、cost_reduce duration 完整化。

執行：python3 tests/test_step26b.py（在 step26/ 目錄下）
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


def card(name, cost=1, atk=2, hp=2, text="", ctype="follower",
         keywords=None):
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


def raw_card(name, actions, target="none", ctype="spell", cost=1,
             trigger="fanfare", **branch_kw):
    c = card(name, cost=cost, ctype=ctype)
    c["target"] = target
    br = {"trigger": trigger, "condition_type": "none",
          "condition_threshold": 0, "choose_group": 0,
          "actions": actions}
    br.update(branch_kw)
    c["effects_v2"] = {"target_mode": target, "keywords": [],
                       "is_earth_sigil": False, "branches": [br]}
    return c


def act(atype, value=0, **kw):
    d = {"action_type": atype, "value": value, "secondary_value": 0,
         "keyword": ""}
    d.update(kw)
    return d


def make_env():
    e = SVHeadlessEnv.__new__(SVHeadlessEnv)
    e.turn, e.active = 3, 0
    e.hp, e.max_pp, e.cur_pp = [20, 20], [5, 5], [5, 5]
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


def first_action(text):
    return C(text)["branches"][0]["actions"][0]


class TestCompilerFilter(unittest.TestCase):
    def test_chosen_target_filter_variants(self):
        cases = [
            ("破壞1個費用為2以下的敵方從者。", "opp_follower",
             {"filter_cost_max": 2}),
            ("破壞1個費用為5以上的敵方從者。", "opp_follower",
             {"filter_cost_min": 5}),
            ("破壞1個費用為2至4的自己的從者。", "my_follower",
             {"filter_cost_min": 2, "filter_cost_max": 4}),
            ("給予1個費用為3以上的敵方從者2點傷害。", "opp_follower",
             {"filter_cost_min": 3}),
            ("給予1個費用為2以下的自己的從者2點傷害。", "my_follower",
             {"filter_cost_max": 2}),
            ("將1個費用為2以下的敵方從者返回手牌。", "opp_follower",
             {"filter_cost_max": 2}),
            ("回復1個費用為3以上的自己的從者2點。", "my_follower",
             {"filter_cost_min": 3}),
            ("使1個費用為2以下的敵方從者變身為1/1的青蛙。", "opp_follower",
             {"filter_cost_max": 2}),
        ]
        for text, mode, want in cases:
            comp = C(text)
            self.assertEqual(comp["target_mode"], mode, text)
            a = comp["branches"][0]["actions"][0]
            for k, v in want.items():
                self.assertEqual(a.get(k), v, text)

    def test_random_all_filter_and_tutor_range(self):
        a = first_action("破壞所有費用為2以下的敵方從者。")
        self.assertEqual((a["target"], a["filter_cost_max"]),
                         ("all_opp_followers", 2))
        a = first_action("破壞隨機1個費用為2以下的敵方從者。")
        self.assertEqual((a["target"], a["filter_cost_max"]),
                         ("random_opp_follower", 2))
        a = first_action("檢索1張費用為2至4的從者加入手牌。")
        self.assertEqual((a["filter_cost_min"], a["filter_cost_max"]),
                         (2, 4))
        a = first_action("檢索1張費用2以下的從者加入手牌。")
        self.assertEqual(a["filter_cost_max"], 2)
        a = first_action("將1張費用為2以下的從者加入手牌。")
        self.assertEqual((a["action_type"], a["filter_cost_max"]),
                         ("add_to_hand", 2))

    def test_cost_reduce_filter_and_duration_variants(self):
        a = first_action("手牌中所有費用為2以下的法術的費用-1。")
        self.assertEqual((a["action_type"], a["filter_type"],
                          a["filter_cost_max"]),
                         ("cost_reduce_hand", "spell", 2))
        cases = {
            "直到下個自己的回合結束為止，手牌中所有卡片的費用-1。":
                "until_next_turn_end",
            "直到敵方回合結束為止，手牌中所有卡片的費用-1。":
                "until_end_of_turn",
            "下一個自己的回合中，手牌中所有卡片的費用-1。": "next_turn",
            "這個回合中，手牌中所有卡片的費用-1。": "until_end_of_turn",
        }
        for text, dur in cases.items():
            self.assertEqual(first_action(text)["duration"], dur, text)
        # 連擊條件仍不得誤判（Step25B 行為保持）
        a = first_action("若本回合中已使用的卡片為2張以上，"
                         "自己的手牌中所有法術的費用-1。")
        self.assertNotIn("duration", a)


class TestMaskFilter(unittest.TestCase):
    def _env_with_opp(self, costs, spell_text="破壞1個費用為2以下的敵方從者。"):
        e = make_env()
        e.hands[0] = [card("rem", ctype="spell", text=spell_text)]
        e.boards[1] = [Follower(card(f"foe{c}", cost=c)) for c in costs]
        return e

    def test_mask_filters_overcost_target(self):
        e = self._env_with_opp([5, 2])
        mask = e.get_legal_mask()
        self.assertEqual(mask[2], 0.0)   # 5費不可選
        self.assertEqual(mask[3], 1.0)   # 2費可選
        self.assertEqual(mask[0], 0.0)   # 法術須指定
        # 非法動作安全 no-op：手牌/PP/場面不變
        self.assertFalse(e.step(2))
        self.assertEqual((len(e.hands[0]), e.cur_pp[0],
                          len(e.boards[1])), (1, 5, 2))
        self.assertTrue(e.step(3))
        self.assertEqual([f.name for f in e.boards[1]], ["foe5"])

    def test_no_legal_target_spell_unplayable_follower_enters(self):
        e = self._env_with_opp([5])
        mask = e.get_legal_mask()
        self.assertEqual(mask[:13].sum(), 0.0)
        e = make_env()
        e.hands[0] = [card("body", text="入場曲 破壞1個費用為2以下的敵方從者。")]
        e.boards[1] = [Follower(card("foe5", cost=5))]
        mask = e.get_legal_mask()
        self.assertEqual((mask[0], mask[2]), (1.0, 0.0))
        self.assertTrue(e.step(0))  # 本體進場，效果安全跳過
        self.assertEqual((len(e.boards[0]), len(e.boards[1])), (1, 1))

    def test_mask_min_exact_range_and_my_side(self):
        e = self._env_with_opp([2, 5], "破壞1個費用為5以上的敵方從者。")
        mask = e.get_legal_mask()
        self.assertEqual((mask[2], mask[3]), (0.0, 1.0))
        e = make_env()
        e.hands[0] = [raw_card(
            "rem", [act("destroy_opp_follower",
                        target="chosen_opp_follower", filter_cost=3)],
            target="opp_follower")]
        e.boards[1] = [Follower(card(f"foe{c}", cost=c))
                       for c in (2, 3, 4)]
        mask = e.get_legal_mask()
        self.assertEqual([mask[2], mask[3], mask[4]], [0.0, 1.0, 0.0])
        e = make_env()
        e.hands[0] = [card("buff", ctype="spell",
                           text="1個費用為2以下的自己的從者獲得+2/+2。")]
        e.boards[0] = [Follower(card("big", cost=5)),
                       Follower(card("small", cost=2))]
        mask = e.get_legal_mask()
        self.assertEqual((mask[8], mask[9]), (0.0, 1.0))

    def test_mask_unmet_condition_and_choose_alternative(self):
        # 條件未滿足的過濾 branch 不產生約束（效果不會執行，
        # 不誤擋）；條件滿足時恢復過濾。
        e = make_env()
        e.hands[0] = [raw_card(
            "rem", [act("destroy_opp_follower",
                        target="chosen_opp_follower",
                        filter_cost_max=2)],
            target="opp_follower", condition_type="combo",
            condition_threshold=5)]
        e.boards[1] = [Follower(card("foe5", cost=5))]
        self.assertEqual(e.get_legal_mask()[2], 1.0)
        e.combo_count[0] = 5
        self.assertEqual(e.get_legal_mask()[2], 0.0)
        # choose-one 有無目標選項：無合法指定目標仍可無目標打出
        e = make_env()
        c = raw_card("choice", [act("draw", 1)], target="opp_follower")
        c["effects_v2"]["branches"] = [
            {"trigger": "fanfare", "condition_type": "none",
             "condition_threshold": 0, "choose_group": 1,
             "actions": [act("draw", 1)]},
            {"trigger": "fanfare", "condition_type": "none",
             "condition_threshold": 0, "choose_group": 1,
             "actions": [act("destroy_opp_follower",
                             target="chosen_opp_follower",
                             filter_cost_max=2)]}]
        e.hands[0] = [c]
        e.boards[1] = [Follower(card("foe5", cost=5))]
        mask = e.get_legal_mask()
        self.assertEqual((mask[0], mask[2]), (1.0, 0.0))


class TestResolveAndTutorFilter(unittest.TestCase):
    def test_resolve_my_all_random_any(self):
        e = make_env()
        e.boards[0] = [Follower(card("big", cost=5)),
                       Follower(card("small", cost=2))]
        buff = raw_card("buff", [act(
            "buff_ally", 2, secondary_value=2,
            target="chosen_my_follower", filter_cost_max=2)],
            target="my_follower")
        e.hands[0] = [buff]
        self.assertFalse(e.step(8))       # mask 擋超費我方目標
        self.assertTrue(e.step(9))
        self.assertEqual(e.boards[0][1].atk, 4)
        # 全體只作用符合費用者
        e = make_env()
        e.hands[0] = [card("wipe", ctype="spell",
                           text="破壞所有費用為2以下的敵方從者。")]
        e.boards[1] = [Follower(card("foe5", cost=5)),
                       Follower(card("foe2", cost=2))]
        self.assertTrue(e.step(0))
        self.assertEqual([f.name for f in e.boards[1]], ["foe5"])
        # 隨機池只含符合費用者（唯一合格者必中）
        e = make_env()
        e.hands[0] = [card("rnd", ctype="spell",
                           text="破壞隨機1個費用為2以下的敵方從者。")]
        e.boards[1] = [Follower(card("foe5", cost=5)),
                       Follower(card("foe2", cost=2))]
        self.assertTrue(e.step(0))
        self.assertEqual([f.name for f in e.boards[1]], ["foe5"])

    def test_tutor_range_and_no_legal_safe_skip(self):
        e = make_env()
        e.decks[0] = [card("c5", cost=5), card("c3", cost=3),
                      card("c1", cost=1)]
        e.hands[0] = [card("tut", ctype="spell",
                           text="檢索1張費用為2至4的從者加入手牌。")]
        self.assertTrue(e.step(0))
        self.assertEqual([c["name"] for c in e.hands[0]], ["c3"])
        e = make_env()
        e.decks[0] = [card("c5", cost=5)]
        e.hands[0] = [card("tut", ctype="spell",
                           text="檢索1張費用為2以下的從者加入手牌。")]
        self.assertTrue(e.step(0))  # 無合法目標安全跳過
        self.assertEqual((len(e.hands[0]), len(e.decks[0])), (1 - 1, 1))


class TestCostDuration(unittest.TestCase):
    def _play_reducer(self, text, extra_cost=3):
        e = make_env()
        e.hands[0] = [card("sp", cost=extra_cost, ctype="spell"),
                      card("red", ctype="spell", text=text)]
        self.assertTrue(e.step(13))
        return e

    def test_opponent_turn_expiry_and_next_turn_activation(self):
        # 對手回合中觸發 until_end_of_turn：對手回合結束到期，
        # 不保留到持有者下回合。
        e = make_env()
        e.active = 1
        e.hands[0] = [card("sp", cost=3, ctype="spell")]
        src = card("src", ctype="spell",
                   text="本回合中，手牌中所有卡片的費用-1。")
        e.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual(e._effective_cost(hand_card(e, "sp")), 2)
        self.assertTrue(e.step(158))  # 對手回合結束
        self.assertEqual(e._effective_cost(hand_card(e, "sp")), 3)
        # 對手回合中觸發 next_turn：持有者回合開始即生效
        e = make_env()
        e.active = 1
        e.hands[0] = [card("sp", cost=3, ctype="spell")]
        src = card("src", ctype="spell",
                   text="下個自己的回合中，手牌中所有卡片的費用-1。")
        e.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertTrue(e.step(158))
        self.assertEqual(e.active, 0)
        self.assertEqual(e._effective_cost(hand_card(e, "sp")), 2)
        self.assertTrue(e.step(158))
        self.assertEqual(e._effective_cost(hand_card(e, "sp")), 3)

    def test_until_next_turn_end_dual_track(self):
        e = self._play_reducer(
            "直到下個自己的回合結束為止，手牌中所有卡片的費用-1。")
        self.assertEqual(e._effective_cost(hand_card(e, "sp")), 2)
        self.assertTrue(e.step(158))  # 自己回合結束：temp 到期
        self.assertTrue(e.step(158))  # 對手結束→自己回合：pending 生效
        self.assertEqual(e._effective_cost(hand_card(e, "sp")), 2)
        self.assertTrue(e.step(158))  # 下個自己回合結束到期
        self.assertEqual(e._effective_cost(hand_card(e, "sp")), 3)

    def test_stacking_floor_and_unknown_duration(self):
        e = make_env()
        e.hands[0] = [card("sp", cost=5, ctype="spell")]
        for dur in ("permanent", "until_end_of_turn", "next_turn"):
            src = raw_card("src", [act("cost_reduce_hand", 1,
                                       duration=dur)])
            e.execute_compiled_branches(src, trigger="fanfare", owner=0)
        # perm+temp 疊加（pending 未生效）：5-2=3
        self.assertEqual(e._effective_cost(hand_card(e, "sp")), 3)
        self.assertTrue(e.step(158))
        self.assertTrue(e.step(158))  # pending 轉 temp，與 perm 疊加
        self.assertEqual(e._effective_cost(hand_card(e, "sp")), 3)
        self.assertTrue(e.step(158))  # temp 到期，只剩 perm
        self.assertEqual(e._effective_cost(hand_card(e, "sp")), 4)
        # 超額疊加下限 0；未知 duration 保守本回合而非永久
        e = make_env()
        e.hands[0] = [card("sp", cost=2, ctype="spell")]
        src = raw_card("src", [act("cost_reduce_hand", 5,
                                   duration="some_unknown_duration")])
        e.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual(e._effective_cost(hand_card(e, "sp")), 0)
        self.assertTrue(e.step(158))
        self.assertEqual(e._effective_cost(hand_card(e, "sp")), 2)

    def test_cost_filter_snapshot_and_clone_isolation(self):
        # 費用過濾減費：只減符合印刷費用者
        e = make_env()
        e.hands[0] = [card("cheap", cost=2, ctype="spell"),
                      card("big", cost=5, ctype="spell"),
                      card("red", ctype="spell",
                           text="手牌中所有費用為2以下的法術的費用-1。")]
        self.assertTrue(e.step(26))
        self.assertEqual(e._effective_cost(hand_card(e, "cheap")), 1)
        self.assertEqual(e._effective_cost(hand_card(e, "big")), 5)
        # 快照語意：減費後抽進的牌不受影響
        e = self._play_reducer("本回合中，手牌中所有卡片的費用-1。")
        e._draw_cards(0, 1)
        drawn = e.hands[0][-1]
        self.assertNotIn("cost_reduction_temp", drawn)
        # clone 隔離：clone 內減費/到期/生效不污染本體
        e = make_env()
        e.hands[0] = [card("sp", cost=3, ctype="spell")]
        clone = e.clone()
        src = raw_card("src", [act("cost_reduce_hand", 1,
                                   duration="next_turn")])
        clone.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertNotIn("cost_reduction_next_pending",
                         hand_card(e, "sp"))
        e.execute_compiled_branches(src, trigger="fanfare", owner=0)
        clone._activate_next_cost(0)
        self.assertIn("cost_reduction_next_pending", hand_card(e, "sp"))
        self.assertNotIn("cost_reduction_temp", hand_card(e, "sp"))

    def test_zone_change_resets_cost_mods(self):
        # 回手：打出時消耗的減費不被回手卡繼承
        e = make_env()
        body = card("body", cost=3)
        body["cost_reduction"] = 2
        body["cost_reduction_temp"] = 1
        e.boards[0] = [Follower(body)]
        e.hands[0] = [card("bounce", ctype="spell",
                           text="將1個自己的從者返回手牌。")]
        self.assertTrue(e.step(8))
        back = hand_card(e, "body")
        self.assertEqual(e._effective_cost(back), 3)
        # 複製進手不繼承減費
        e = make_env()
        src = card("src", cost=3, ctype="spell",
                   text="將此卡的複製加入手牌。")
        src["cost_reduction"] = 2
        e.hands[0] = [src]
        self.assertTrue(e.step(0))
        self.assertEqual(e._effective_cost(e.hands[0][0]), 3)
        # 抽牌/檢索進手重置牌庫殘留修正；洗回牌庫亦重置
        e = make_env()
        deck_card = card("decky", cost=3)
        deck_card["cost_reduction_temp"] = 2
        e.decks[0] = [deck_card]
        e._draw_cards(0, 1)
        self.assertEqual(e._effective_cost(e.hands[0][0]), 3)
        e = make_env()
        hand = card("handy", cost=3)
        hand["cost_reduction"] = 2
        e.hands[0] = [hand]
        src = raw_card("src", [act("shuffle_hand_to_deck", 1)])
        e.execute_compiled_branches(src, trigger="fanfare", owner=0)
        shuffled = next(c for c in e.decks[0] if c["name"] == "handy")
        self.assertNotIn("cost_reduction", shuffled)


if __name__ == "__main__":
    unittest.main()
