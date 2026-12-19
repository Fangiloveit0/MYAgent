"""Step26A 測試：board/hand 特徵通道補齊與 TOKEN_STAT_MAP。

執行：python3 tests/test_step26a.py（在 step26/ 目錄下）
契約不變：ACTION_SIZE=160、GLOBAL_DIM=18、hand (9,16)、board (5,16)。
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
from compile_effects_llm import (  # noqa: E402
    compile_with_local_heuristic as C, fill_token_stats)
from config import ACTION_SIZE, GLOBAL_DIM, ITEM_DIM, MAX_BOARD, MAX_HAND  # noqa: E402
from module_1_database import CardDatabase  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from token_stats import (  # noqa: E402
    AMBIGUOUS_TOKEN_NAMES, TOKEN_STAT_MAP, build_token_stat_map,
    lookup_token, unknown_token_names)


def card(name, cost=1, atk=2, hp=2, text="", ctype="follower",
         keywords=None, effects=None, v2_extra=None):
    c = {"id": name, "name": name, "type": ctype, "cost": cost, "atk": atk,
         "hp": hp, "target": "none", "keywords": keywords or [],
         "effects": effects or {}}
    if text:
        comp = C(text)
        c["effects_v2"] = comp
        c["target"] = comp["target_mode"]
        c["keywords"] = comp["keywords"]
    if v2_extra:
        c.setdefault("effects_v2", {"target_mode": "none", "keywords": [],
                                    "is_earth_sigil": False, "branches": []})
        c["effects_v2"].update(v2_extra)
    return c


def make_env():
    e = SVHeadlessEnv.__new__(SVHeadlessEnv)
    e.turn, e.active = 3, 0
    e.hp, e.max_pp, e.cur_pp = [20, 20], [5, 5], [5, 0]
    e.ep, e.sep = [2, 2], [2, 2]
    e.extra_pp_used = [False, False]
    e.combo_count, e.earth_sigils = [0, 0], [0, 0]
    e.graveyard, e.has_super_evolved = [0, 0], [False, False]
    e.hands, e.boards = [[], []], [[], []]
    e.decks = [[card(f"d{i}") for i in range(10)],
               [card(f"e{i}") for i in range(10)]]
    e.done, e.winner = False, -1
    e.last_illegal_action, e.illegal_count = None, 0
    e._ensure_state()
    e.rng.seed(7)
    return e


def acts(comp):
    return [a for b in comp["branches"] for a in b["actions"]]


class TestBoardEncoding(unittest.TestCase):
    def test_contract_and_shapes(self):
        self.assertEqual((ACTION_SIZE, GLOBAL_DIM, ITEM_DIM), (246, 32, 24))
        self.assertEqual((MAX_HAND, MAX_BOARD), (9, 5))
        e = make_env()
        db = CardDatabase.__new__(CardDatabase)
        db.cards, db.hash_index = {}, []
        e.hands[0] = [card("a")]
        e.boards[0] = [Follower(card("f"))]
        g, hand, my_b, opp_b, _ids = e.encode_structured_state(db)
        self.assertEqual((g.shape, hand.shape, my_b.shape, opp_b.shape),
                         ((32,), (9, 24), (5, 24), (5, 24)))
        self.assertTrue(np.all(opp_b == 0))  # 空位全零（mask 語意）

    def test_board_channels(self):
        f = Follower(card("x", cost=4, atk=3, hp=5,
                          keywords=["ward", "bane", "drain",
                                    "ambush", "intimidate"],
                          v2_extra={"untargetable": True,
                                    "cannot_attack": True,
                                    "double_attack": True,
                                    "immune_damage": True}),
                     summon_sick=False)
        f.hp = 2  # 受傷 3/5
        v = f.to_feature_vector()
        self.assertAlmostEqual(v[0], 0.4)          # 費用
        self.assertAlmostEqual(v[1], 3 / 12)
        self.assertAlmostEqual(v[2], 2 / 12)
        self.assertEqual(v[3], 1.0)                # 存在
        self.assertEqual((v[4], v[5]), (1.0, 1.0))  # 可打臉/可攻擊
        self.assertEqual((v[6], v[7], v[8]), (1.0, 1.0, 1.0))
        self.assertEqual((v[9], v[10]), (1.0, 1.0))  # 潛行/威壓
        self.assertEqual(v[11], 0.0)               # 未進化
        self.assertAlmostEqual(v[12], 1.0)         # (4+2+1)/7
        self.assertAlmostEqual(v[13], 0.6)         # 受傷比例
        self.assertEqual(v[14], 1.0)               # immune_damage

    def test_board_restriction_code_unique(self):
        codes = set()
        for bits in range(8):
            f = Follower(card("x", v2_extra={
                "untargetable": bool(bits & 4),
                "cannot_attack": bool(bits & 2),
                "double_attack": bool(bits & 1)}))
            codes.add(round(float(f.to_feature_vector()[12]), 6))
        self.assertEqual(len(codes), 8)
        # double_attack 已用掉額外攻擊 -> 不再計入
        f = Follower(card("x", v2_extra={"double_attack": True}))
        f.extra_attack_used = True
        self.assertEqual(f.to_feature_vector()[12], 0.0)

    def test_evolution_ordinal_and_clone(self):
        e = make_env()
        e.turn = 7  # 先手進化 >=5、超進化 >=7
        e.boards[0] = [Follower(card("a")), Follower(card("b"))]
        self.assertTrue(e.step(117))  # 進化第1格
        self.assertEqual(e.boards[0][0].to_feature_vector()[11], 0.5)
        # Step75：耗點進化/超進化每回合合計上限1次，同回合
        # 不可再超進化（原測試把 bug 寫成預期）；重置旗標
        # 模擬下一回合後再超進化第2格驗證編碼。
        self.assertFalse(e.step(123))
        e.evolved_this_turn[0] = False
        self.assertTrue(e.step(123))  # 超進化第2格
        v = e.boards[0][1].to_feature_vector()
        self.assertEqual((v[11], v[14]), (1.0, 1.0))  # 超進化+immune_turn
        cl = e.clone()
        self.assertTrue(cl.boards[0][1].super_evolved)
        self.assertTrue(cl.boards[0][0].evolved)
        self.assertFalse(cl.boards[0][0].super_evolved)

    def test_gain_keyword_ambush_intimidate_temp(self):
        f = Follower(card("x"))
        f.apply_keyword("ambush", "until_end_of_turn")
        f.apply_keyword("intimidate")
        v = f.to_feature_vector()
        self.assertEqual((v[9], v[10]), (1.0, 1.0))
        f.remove_temp_effects()
        v = f.to_feature_vector()
        self.assertEqual((v[9], v[10]), (0.0, 1.0))

    def test_atk_hp_clipped(self):
        f = Follower(card("big", atk=99, hp=99))
        v = f.to_feature_vector()
        self.assertAlmostEqual(v[1], 15 / 12)
        self.assertAlmostEqual(v[2], 15 / 12)


class TestHandEncoding(unittest.TestCase):
    def setUp(self):
        self.db = CardDatabase.__new__(CardDatabase)
        self.db.cards, self.db.hash_index = {}, []

    def test_type_code_nonzero(self):
        for ctype, code in (("follower", 1.0), ("amulet", 0.5),
                            ("spell", 0.25)):
            v = self.db.card_to_feature_vector(
                card("z", cost=0, atk=0, hp=0, ctype=ctype))
            self.assertEqual(v[3], code)
            self.assertGreater(np.abs(v).sum(), 0)  # 不被 mask 誤判空位

    def test_packed_ramp_ambush_intimidate(self):
        v = self.db.card_to_feature_vector(card(
            "x", keywords=["ambush", "intimidate"],
            effects={"ramp": 1}))
        self.assertAlmostEqual(v[13], 1.0)  # (4+2+1)/7
        v = self.db.card_to_feature_vector(card("y", keywords=["ambush"]))
        self.assertAlmostEqual(v[13], 2 / 7)
        v = self.db.card_to_feature_vector(
            card("w", effects={"ramp": 1}))
        self.assertAlmostEqual(v[13], 4 / 7)

    def test_packed_step22_flags_in_buff_channel(self):
        base = self.db.card_to_feature_vector(
            card("x", effects={"buff_atk": 2, "buff_hp": 1}))
        self.assertAlmostEqual(base[14], 3 / 8)
        flagged = self.db.card_to_feature_vector(card(
            "x", effects={"buff_atk": 2, "buff_hp": 1},
            v2_extra={"untargetable": True, "immune_damage": True,
                      "cannot_attack": True, "double_attack": True}))
        self.assertAlmostEqual(flagged[14], 3 / 8 + 15 / 128)
        # 偏移 < buff 量化步距：buff 整數部分可還原
        self.assertEqual(int(flagged[14] * 8), 3)
        # 快取鍵含旗標：同 id 不同旗標不回舊向量
        self.assertNotAlmostEqual(base[14], flagged[14])

    def test_keywords_from_effects_v2(self):
        c = card("x", v2_extra={"keywords": ["ambush"]})
        v = self.db.card_to_feature_vector(c)
        self.assertAlmostEqual(v[13], 2 / 7)


class TestTokenStatMap(unittest.TestCase):
    def test_static_map_sourced_only(self):
        self.assertEqual(
            (TOKEN_STAT_MAP["妖精"]["atk"], TOKEN_STAT_MAP["妖精"]["hp"]),
            (1, 1))
        self.assertEqual(
            (TOKEN_STAT_MAP["骷髏"]["atk"], TOKEN_STAT_MAP["骷髏"]["hp"]),
            (1, 1))
        self.assertEqual(
            (TOKEN_STAT_MAP["殭屍"]["atk"], TOKEN_STAT_MAP["殭屍"]["hp"]),
            (2, 2))
        # 語料衝突/未知不收表
        self.assertIsNone(lookup_token("騎士"))
        self.assertIsNone(lookup_token("鋼鐵巨像"))
        self.assertIn("騎士", AMBIGUOUS_TOKEN_NAMES)
        self.assertEqual(unknown_token_names(["妖精", "騎士", "鋼鐵巨像"]),
                         ["騎士", "鋼鐵巨像"])
        self.assertIsNotNone(lookup_token("「殭屍」"))  # 正規化

    def test_build_from_pool_unique_vs_ambiguous(self):
        pool = {
            "1": {"name": "騎士", "type": "follower", "cost": 2,
                  "atk": 2, "hp": 2, "keywords": []},
            "2": {"name": "騎士", "type": "follower", "cost": 2,
                  "atk": 2, "hp": 2, "keywords": []},  # 異畫同身材
            "3": {"name": "巨像", "type": "follower", "cost": 5,
                  "atk": 5, "hp": 5, "keywords": ["ward"]},
            "4": {"name": "巨像", "type": "follower", "cost": 6,
                  "atk": 6, "hp": 6, "keywords": []},  # 衝突
            "5": {"name": "土之印", "type": "amulet", "cost": 1,
                  "atk": 0, "hp": 0, "keywords": []},
        }
        stat_map, ambiguous = build_token_stat_map(pool)
        self.assertEqual(stat_map["騎士"]["atk"], 2)
        self.assertNotIn("巨像", stat_map)
        self.assertEqual(ambiguous, ["巨像"])
        self.assertNotIn("土之印", stat_map)
        # 卡池表優先於靜態表
        hit = lookup_token("妖精", {"妖精": {"atk": 9, "hp": 9,
                                             "cost": 9, "keywords": []}})
        self.assertEqual(hit["atk"], 9)


class TestCompileToken(unittest.TestCase):
    def test_named_summon_known(self):
        comp = C("入場曲 召喚1個「殭屍」。")
        self.assertFalse(comp["needs_llm"])
        a = acts(comp)[0]
        self.assertEqual((a["action_type"], a["value"], a["token_name"]),
                         ("summon_follower", 2, "殭屍"))

    def test_named_summon_unknown_needs_llm(self):
        comp = C("入場曲 召喚1個「鋼鐵巨像」。")
        self.assertTrue(comp["needs_llm"])
        a = acts(comp)[0]
        self.assertEqual((a["value"], a["token_name"]), (0, "鋼鐵巨像"))

    def test_named_summon_pool_map(self):
        pool_map = {"鋼鐵巨像": {"atk": 6, "hp": 6, "cost": 6,
                                 "keywords": ["ward"]}}
        comp = C("入場曲 召喚2個「鋼鐵巨像」。", token_stat_map=pool_map)
        self.assertFalse(comp["needs_llm"])
        a = acts(comp)[0]
        self.assertEqual((a["value"], a["secondary_value"], a["keyword"]),
                         (6, 2, "ward"))

    def test_named_add_to_hand(self):
        comp = C("入場曲 將1張「殭屍」加入自己的手牌。")
        self.assertFalse(comp["needs_llm"])
        a = acts(comp)[0]
        self.assertEqual((a["action_type"], a["secondary_value"],
                          a["hp_value"]), ("add_to_hand", 2, 2))
        comp = C("入場曲 將1張「鋼鐵巨像」加入自己的手牌。")
        self.assertTrue(comp["needs_llm"])  # 舊版靜默佔位，現標記

    def test_named_transform(self):
        comp = C("入場曲 使1個敵方從者變身為「骷髏」。")
        self.assertFalse(comp["needs_llm"])
        a = acts(comp)[0]
        self.assertEqual((a["action_type"], a["value"], a["hp_value"]),
                         ("transform_follower", 1, 1))
        self.assertTrue(C("入場曲 使1個敵方從者變身為「鋼鐵巨像」。")
                        ["needs_llm"])

    def test_explicit_stats_not_overridden(self):
        a = acts(C("入場曲 召喚1個3/2的殭屍。"))[0]
        self.assertEqual((a["value"], a["hp_value"]), (3, 2))

    def test_fill_token_stats_llm_result(self):
        compiled = {"branches": [{"actions": [
            {"action_type": "summon_follower", "value": 0,
             "secondary_value": 1, "keyword": "", "token_name": "殭屍"},
            {"action_type": "summon_follower", "value": 4,
             "secondary_value": 1, "keyword": "", "token_name": "殭屍"},
            {"action_type": "add_to_hand", "value": 1,
             "secondary_value": 0, "keyword": "", "token_name": "妖精"},
        ]}]}
        fill_token_stats(compiled)
        a0, a1, a2 = compiled["branches"][0]["actions"]
        self.assertEqual(a0["value"], 2)
        self.assertEqual(a1["value"], 4)  # 明文不覆寫
        self.assertEqual((a2["secondary_value"], a2["hp_value"]), (1, 1))


class TestSimToken(unittest.TestCase):
    def _play(self, text):
        e = make_env()
        e.cur_pp[0] = 10
        e.hands[0] = [card("s", cost=1, ctype="spell", text=text)]
        self.assertTrue(e.step(0))
        return e

    def test_summon_named_known_stats(self):
        e = self._play("入場曲 召喚2個「殭屍」。")
        self.assertEqual([(f.atk, f.hp) for f in e.boards[0]],
                         [(2, 2), (2, 2)])

    def test_summon_named_unknown_placeholder(self):
        e = self._play("入場曲 召喚1個「鋼鐵巨像」。")
        self.assertEqual([(f.atk, f.hp) for f in e.boards[0]], [(1, 1)])

    def test_summon_explicit_zero_atk_kept(self):
        # 明文 0/3 不被查表/佔位改成 1 攻
        e = self._play("入場曲 召喚1個0/3的殭屍。")
        self.assertEqual([(f.atk, f.hp) for f in e.boards[0]], [(0, 3)])

    def test_add_to_hand_named_stats(self):
        e = self._play("入場曲 將1張「殭屍」加入自己的手牌。")
        got = [c for c in e.hands[0] if c["name"] == "殭屍"]
        self.assertEqual(len(got), 1)
        self.assertEqual((got[0]["atk"], got[0]["hp"]), (2, 2))

    def test_transform_named(self):
        e = make_env()
        e.cur_pp[0] = 10
        e.boards[1] = [Follower(card("big", atk=8, hp=8))]
        e.hands[0] = [card("s", cost=1, ctype="spell",
                           text="入場曲 使1個敵方從者變身為「殭屍」。")]
        self.assertTrue(e.step(2))  # 指定敵第1格
        self.assertEqual([(f.name, f.atk, f.hp) for f in e.boards[1]],
                         [("殭屍", 2, 2)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
