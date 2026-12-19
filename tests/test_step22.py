"""Step 22 測試：effects schema P2 擴充（target/WB/手牌操作/choose/變量/減費）。

執行：python3 tests/test_step22.py（在 step22/ 目錄下）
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

import numpy as np  # noqa: E402
from compile_effects_llm import compile_with_local_heuristic as C  # noqa: E402
from config import ACTION_SIZE, GLOBAL_DIM, ITEM_DIM, MAX_BOARD, MAX_HAND  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def card(name, cost=1, atk=2, hp=2, text="", ctype="follower"):
    c = {"id": name, "name": name, "type": ctype, "cost": cost, "atk": atk,
         "hp": hp, "target": "none", "keywords": [], "effects": {}}
    if text:
        comp = C(text)
        c["effects_v2"] = comp
        c["target"] = comp["target_mode"]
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
    e.decks = [[card(f"d{i}") for i in range(10)],
               [card(f"e{i}") for i in range(10)]]
    e.boards = [[], []]
    e.done, e.winner = False, -1
    e.last_illegal_action, e.illegal_count = None, 0
    e._ensure_state()
    e.rng.seed(7)
    return e


def acts(comp):
    return [a for b in comp["branches"] for a in b["actions"]]


class TestContractAndCompat(unittest.TestCase):
    def test_contract_unchanged(self):
        self.assertEqual((ACTION_SIZE, GLOBAL_DIM, ITEM_DIM), (246, 32, 24))
        self.assertEqual((MAX_HAND, MAX_BOARD), (9, 5))
        e = make_env()
        e.hands[0] = [card("a")]
        db = types.SimpleNamespace(
            card_to_feature_vector=lambda c: np.zeros(ITEM_DIM, dtype=np.float32))
        g, hand, my, opp, _ids = e.encode_structured_state(db)
        self.assertEqual(g.shape, (32,))
        self.assertEqual(hand.shape, (9, 24))
        self.assertEqual(my.shape, (5, 24))
        self.assertEqual(opp.shape, (5, 24))

    def test_old_format_action_strict_noop(self):
        e = make_env()
        e.boards[1] = [Follower(card("foe", hp=5))]
        old = card("o", ctype="spell")
        old["effects_v2"] = {
            "target_mode": "none", "keywords": [], "is_earth_sigil": False,
            "branches": [{"trigger": "fanfare", "condition_type": "none",
                          "condition_threshold": 0,
                          "actions": [{"action_type": "dmg_follower",
                                       "value": 3, "secondary_value": 0,
                                       "keyword": ""}]}]}
        e.hands[0] = [old]
        self.assertTrue(e.step(0))
        self.assertEqual(e.boards[1][0].hp, 5)

    def test_old_summon_hp_defaults_to_atk(self):
        e = make_env()
        old = card("o", ctype="spell")
        old["effects_v2"] = {
            "target_mode": "none", "keywords": [], "is_earth_sigil": False,
            "branches": [{"trigger": "fanfare", "condition_type": "none",
                          "condition_threshold": 0,
                          "actions": [{"action_type": "summon_follower",
                                       "value": 2, "secondary_value": 1,
                                       "keyword": "ward"}]}]}
        e.hands[0] = [old]
        self.assertTrue(e.step(0))
        f = e.boards[0][0]
        self.assertEqual((f.atk, f.hp, f.ward), (2, 2, True))

    def test_handbuilt_env_clone(self):
        e = make_env()
        e.evidence_count = [2, 1]
        c = e.clone()
        self.assertEqual(c.evidence_count, [2, 1])
        self.assertEqual(c.rng.random(), e.rng.random())


class TestCompilerP2(unittest.TestCase):
    def test_targets(self):
        cases = {
            "入場曲 給予隨機2個敵方從者各2點傷害。": "random_opp_follower",
            "給予所有從者3點傷害。": "all_followers",
            "給予敵方全體從者2點傷害。": "all_opp_followers",
            "給予雙方主戰者2點傷害。": "both_leaders",
            "給予自己的主戰者2點傷害，抽2張牌。": "my_leader",
            "自己的全體從者獲得【守護】。": "all_my_followers",
        }
        for text, tgt in cases.items():
            comp = C(text)
            self.assertFalse(comp["needs_llm"], text)
            self.assertIn(tgt, [a.get("target") for a in acts(comp)], text)
        rnd = acts(C("入場曲 給予隨機2個敵方從者各2點傷害。"))[0]
        self.assertEqual(rnd["target_count"], 2)

    def test_summon_hp_token_side(self):
        a = acts(C("在敵方場上召喚1個3/2並具有【守護】的騎士。"))[0]
        self.assertEqual((a["value"], a["hp_value"], a["side"], a["keyword"]),
                         (3, 2, "opp", "ward"))
        self.assertEqual(a["token_name"], "騎士")

    def test_choose_group_and_variable_and_cost(self):
        comp = C("選擇1個模式：抽2張牌；或給予敵方主戰者3點傷害。")
        self.assertEqual([b["choose_group"] for b in comp["branches"]], [1, 1])
        a = acts(C("給予敵方主戰者X點傷害。X為自己的場上從者數量。"))[0]
        self.assertEqual(a["value_source"], "my_board_count")
        a = acts(C("自己的手牌中所有法術的費用-1。"))[0]
        self.assertEqual((a["action_type"], a["filter_type"]),
                         ("cost_reduce_hand", "spell"))

    def test_wb_and_triggers_and_threshold(self):
        self.assertEqual(C("策動：抽1張牌。")["branches"][0]["trigger"], "act")
        self.assertEqual(C("證據_2：抽1張牌。")["branches"][0]["condition_type"],
                         "evidence")
        self.assertEqual(C("連携_3：抽1張牌。")["branches"][0]["condition_type"],
                         "rally")
        self.assertEqual(
            C("自己回合開始時，抽1張牌。")["branches"][0]["trigger"],
            "start_of_turn")
        br = C("入場曲 若自己的生命值為10以下，抽2張牌。")["branches"][0]
        self.assertEqual((br["condition_type"], br["condition_metric"],
                          br["condition_op"]), ("threshold", "my_hp", "<="))

    def test_static_flags_and_still_flagged(self):
        self.assertTrue(C("不能被指定為能力目標。")["untargetable"])
        self.assertTrue(C("此從者不能攻擊。")["cannot_attack"])
        for text in ("召喚1個「鋼鐵巨像」。",
                     "召喚與被破壞的從者相同攻擊力與生命值的衍生物。",
                     "抽等同於被破壞從者費用的牌。"):
            self.assertTrue(C(text)["needs_llm"], text)


class TestSimTargets(unittest.TestCase):
    def test_random_determinized_clone(self):
        e = make_env()
        e.boards[1] = [Follower(card(n, hp=5)) for n in "abc"]
        e.hands[0] = [card("s", ctype="spell",
                           text="入場曲 給予隨機1個敵方從者3點傷害。")]
        e2 = e.clone()
        self.assertTrue(e.step(0))
        self.assertTrue(e2.step(0))
        self.assertEqual([f.hp for f in e.boards[1]],
                         [f.hp for f in e2.boards[1]])
        self.assertEqual(sorted(f.hp for f in e.boards[1]), [2, 5, 5])

    def test_all_and_both_and_self(self):
        e = make_env()
        e.boards[0] = [Follower(card("mine", hp=4))]
        e.boards[1] = [Follower(card("foe", hp=4))]
        e.hands[0] = [card("s", ctype="spell", text="給予所有從者2點傷害。")]
        self.assertTrue(e.step(0))
        self.assertEqual((e.boards[0][0].hp, e.boards[1][0].hp), (2, 2))
        e.hands[0] = [card("s", ctype="spell",
                           text="給予自己的主戰者2點傷害，抽2張牌。")]
        e.cur_pp[0] = 5
        self.assertTrue(e.step(0))
        self.assertEqual((e.hp[0], len(e.hands[0])), (18, 2))

    def test_debuff_kills_and_heal_follower(self):
        e = make_env()
        e.boards[1] = [Follower(card("foe", atk=2, hp=2))]
        e.hands[0] = [card("s", ctype="spell", text="給予1個敵方從者-2/-2。")]
        self.assertTrue(e.step(2))
        self.assertEqual(len(e.boards[1]), 0)
        e.boards[0] = [Follower(card("mine", hp=5))]
        e.boards[0][0].hp = 2
        e.hands[0] = [card("s", ctype="spell",
                           text="回復1個自己的從者3點生命。")]
        e.cur_pp[0] = 5
        self.assertTrue(e.step(8))
        self.assertEqual(e.boards[0][0].hp, 5)


class TestSimHandOps(unittest.TestCase):
    def test_bounce_banish_transform_steal(self):
        e = make_env()
        e.boards[1] = [Follower(card("foe"))]
        e.hands[0] = [card("s", ctype="spell",
                           text="將1個敵方從者返回手牌。")]
        self.assertTrue(e.step(2))
        self.assertEqual((len(e.boards[1]), len(e.hands[1])), (0, 1))

        e = make_env()
        e.boards[1] = [Follower(card("foe", text="謝幕曲 抽1張牌。"))]
        e.hands[0] = [card("s", ctype="spell", text="將1個從者放逐。")]
        self.assertTrue(e.step(0))
        self.assertEqual((len(e.boards[1]), e.graveyard[1]), (0, 0))

        e = make_env()
        e.boards[1] = [Follower(card("big", atk=8, hp=8))]
        e.hands[0] = [card("s", ctype="spell",
                           text="使1個敵方從者變身為1/1的青蛙。")]
        self.assertTrue(e.step(2))
        self.assertEqual((e.boards[1][0].name, e.boards[1][0].atk), ("青蛙", 1))

        e = make_env()
        e.boards[1] = [Follower(card("foe"))]
        e.hands[0] = [card("s", ctype="spell",
                           text="奪取1個敵方從者的操控權。")]
        self.assertTrue(e.step(2))
        self.assertEqual((len(e.boards[0]), len(e.boards[1])), (1, 0))

    def test_tutor_add_copy(self):
        e = make_env()
        e.decks[0] = [card("x", cost=3), card("y", cost=2, ctype="spell"),
                      card("z", cost=2)]
        e.hands[0] = [card("s", ctype="spell",
                           text="從牌組中檢索1張費用為2的從者，加入手牌。")]
        self.assertTrue(e.step(0))
        self.assertEqual(e.hands[0][0]["name"], "z")

        e = make_env()
        e.graveyard[0] = 1
        e.hands[0] = [card("s", ctype="spell",
                           text="將隨機1張自己的從者從墓地加入手牌。")]
        self.assertTrue(e.step(0))
        # Step194：法術不計墓地，墓地 1 - 回收 1 = 0
        self.assertEqual((len(e.hands[0]), e.graveyard[0]), (1, 0))

        e = make_env()
        e.boards[0] = [Follower(card("mine", atk=3, hp=3))]
        e.hands[0] = [card("s", ctype="spell", text="複製1個自己的從者。")]
        self.assertTrue(e.step(8))
        self.assertEqual(len(e.boards[0]), 2)
        self.assertEqual(e.boards[0][1].atk, 3)

    def test_draw_variants_and_pp(self):
        e = make_env()
        e.hands[0] = [card("s", ctype="spell", text="雙方玩家各抽1張牌。")]
        self.assertTrue(e.step(0))
        self.assertEqual((len(e.hands[0]), len(e.hands[1])), (1, 1))
        e = make_env()
        e.cur_pp[0] = 3
        e.hands[0] = [card("s", ctype="spell", text="回復2點PP。")]
        self.assertTrue(e.step(0))
        self.assertEqual(e.cur_pp[0], 4)


class TestSimMechanics(unittest.TestCase):
    def test_choose_first_option_only(self):
        e = make_env()
        e.hands[0] = [card("s", ctype="spell",
                           text="選擇1個模式：抽2張牌；或給予敵方主戰者3點傷害。")]
        self.assertTrue(e.step(0))
        self.assertEqual((len(e.hands[0]), e.hp[1]), (2, 20))

    def test_threshold_and_variable(self):
        e = make_env()
        e.boards[0] = [Follower(card("a")), Follower(card("b"))]
        e.hands[0] = [card("s", ctype="spell",
                           text="給予敵方主戰者X點傷害。X為自己的場上從者數量。")]
        self.assertTrue(e.step(0))
        self.assertEqual(e.hp[1], 18)
        e = make_env()
        e.hp[0] = 15
        e.hands[0] = [card("s", ctype="spell",
                           text="入場曲 若自己的生命值為10以下，抽2張牌。")]
        self.assertTrue(e.step(0))
        self.assertEqual(len(e.hands[0]), 0)

    def test_cost_static_and_hand(self):
        e = make_env()
        e.graveyard[0] = 10
        c = card("big", cost=5, text="若自己的墓地有10張以上的卡片，此卡費用-2。")
        self.assertEqual(e._effective_cost(c), 3)
        e.graveyard[0] = 0
        self.assertEqual(e._effective_cost(c), 5)
        e.hands[0] = [card("sp", cost=3, ctype="spell"),
                      card("s", ctype="spell",
                           text="自己的手牌中所有法術的費用-1。")]
        self.assertTrue(e.step(13))
        self.assertEqual(e._effective_cost(e.hands[0][0]), 2)

    def test_wb_counters(self):
        e = make_env()
        e.rally_count[0] = 3
        e.hands[0] = [card("s", ctype="spell", text="連携_3：抽1張牌。")]
        self.assertTrue(e.step(0))
        self.assertEqual(len(e.hands[0]), 1)

        e = make_env()
        e.evidence_count[0] = 2
        e.hp[0] = 10
        e.hands[0] = [card("s", ctype="spell",
                           text="證據_2：回復自己的主戰者3點生命。")]
        self.assertTrue(e.step(0))
        self.assertEqual(e.hp[0], 13)

        e = make_env()
        e.hands[0] = [card("fodder", cost=2),
                      card("fus", atk=2, hp=2,
                           text="融合：將手牌中1張從者與此卡融合，自身獲得+2/+2。")]
        self.assertTrue(e.step(13))
        self.assertEqual((e.boards[0][0].atk, e.fusion_count[0]), (4, 1))
        e = make_env()
        e.hands[0] = [card("fus", atk=2, hp=2,
                           text="融合：將手牌中1張從者與此卡融合，自身獲得+2/+2。")]
        self.assertTrue(e.step(0))
        self.assertEqual(e.boards[0][0].atk, 2)

    def test_act_and_start_of_turn(self):
        e = make_env()
        e.hands[0] = [card("amu", ctype="amulet", text="策動：抽1張牌。")]
        self.assertTrue(e.step(0))
        self.assertEqual(len(e.pending_act[0]), 1)
        self.assertTrue(e.step(158))
        self.assertTrue(e.step(158))
        self.assertEqual(len(e.hands[0]), 2)

        e = make_env()
        e.hp[0] = 10
        e.boards[0] = [Follower(card(
            "healer", text="自己回合開始時，回復自己的主戰者2點生命。"))]
        self.assertTrue(e.step(158))
        self.assertTrue(e.step(158))
        self.assertEqual(e.hp[0], 12)

    def test_combat_triggers(self):
        e = make_env()
        atk = Follower(card("atk", atk=3, hp=5), summon_sick=False)
        dfn = Follower(card("dfn", atk=1, hp=5,
                            text="被攻擊時，給予攻擊者2點傷害。"),
                       summon_sick=False)
        e.boards[0], e.boards[1] = [atk], [dfn]
        self.assertTrue(e.step(127 + 1))
        self.assertEqual(atk.hp, 5 - 2 - 1)

        e = make_env()
        atk = Follower(card("atk", atk=3, hp=5,
                            text="攻擊並破壞敵方從者時，抽1張牌。"),
                       summon_sick=False)
        e.boards[0] = [atk]
        e.boards[1] = [Follower(card("dfn", atk=1, hp=2), summon_sick=False)]
        self.assertTrue(e.step(127 + 1))
        self.assertEqual(len(e.hands[0]), 1)

        e = make_env()
        e.boards[0] = [Follower(card("watcher",
                                     text="自己的從者被破壞時，抽1張牌。")),
                       Follower(card("victim", hp=1))]
        e.hands[0] = [card("s", ctype="spell",
                           text="給予自己的全體從者1點傷害。")]
        self.assertTrue(e.step(0))
        self.assertEqual(len(e.hands[0]), 1)

    def test_static_restrictions(self):
        e = make_env()
        e.boards[1] = [Follower(card("foe", text="不能被指定為能力目標。"))]
        e.hands[0] = [card("s", ctype="spell", text="破壞1個敵方從者。")]
        self.assertEqual(e.get_legal_mask()[2], 0.0)
        e.hands[0] = [card("s", ctype="spell", text="破壞隨機1個敵方從者。")]
        self.assertTrue(e.step(0))
        self.assertEqual(len(e.boards[1]), 0)

        e = make_env()
        e.boards[0] = [Follower(card("wall", text="此從者不能攻擊。"),
                                summon_sick=False)]
        self.assertEqual(e.get_legal_mask()[127], 0.0)

        e = make_env()
        f = Follower(card("dbl", atk=2, hp=5, text="此從者可以再次攻擊。"),
                     summon_sick=False)
        e.boards[0] = [f]
        self.assertTrue(e.step(127))
        self.assertTrue(f.can_attack)
        self.assertTrue(e.step(127))
        self.assertFalse(f.can_attack)
        self.assertEqual(e.hp[1], 16)

    def test_temp_keyword_expiry_and_max_hp(self):
        e = make_env()
        f = Follower(card("mine"))
        e.boards[0] = [f]
        e.hands[0] = [card("s", ctype="spell",
                           text="直到回合結束為止，自己的全體從者獲得【必殺】。")]
        self.assertTrue(e.step(0))
        self.assertTrue(f.bane)
        self.assertTrue(e.step(158))
        self.assertFalse(f.bane)

        e = make_env()
        e.hp[0] = 18
        e.hands[0] = [card("s", ctype="spell", text="自己的生命上限+5。")]
        self.assertTrue(e.step(0))
        self.assertEqual((e.max_hp_leader[0], e.hp[0]), (25, 23))


if __name__ == "__main__":
    unittest.main(verbosity=2)
