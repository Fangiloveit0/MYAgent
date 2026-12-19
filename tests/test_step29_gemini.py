"""Step29 測試：Gemini 審查 Step28 採納修正的回歸。

涵蓋：#1 手牌特徵快取指紋補齊（effects/effects_v2 原地修改
失效）、#4 換牌 is_second 未知回 None、#5 lookup_token O(1)
直查 + 未正規化鍵容錯保留。#3 main --sims 夾下限為接線邏輯，
以原始碼檢查覆蓋（main 匯入需完整環境）。
執行：python3 tests/test_step29_gemini.py（在 step29/ 目錄下）
"""
import os
import sys
import types
import unittest

import numpy as np

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))

for _name in ("cv2", "httpx", "imagehash",
              "rapidocr_onnxruntime", "keyboard"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
sys.modules["cv2"].cvtColor = lambda img, code: img


# Step 107 A 組：不可寫成 Client = object——全 discover 執行時
# 此行會直接覆寫 test_step1.py 已安裝的共用 stub，後面
# test_step32_gemini 的 crawl_via_playwright 呼叫
# httpx.Client(timeout=15.0) 會 TypeError: object() takes
# no arguments。改用接受 kwargs、可作 context manager 的替身。
class _HttpxClient:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get(self, *a, **k):
        return None


sys.modules["httpx"].Client = _HttpxClient

from bench import synthetic_db  # noqa: E402
from module_2_simulator import SVHeadlessEnv  # noqa: E402
from mulligan import advise_mulligan, advise_mulligan_partial  # noqa: E402
from token_stats import lookup_token  # noqa: E402


def card(cid="c1", cost=3, atk=3, hp=4, effects=None, v2=None):
    c = {"id": cid, "name": cid, "class_id": 5, "cost": cost,
         "atk": atk, "hp": hp, "type": "follower", "target": "none",
         "keywords": [], "effects": dict(effects or {}), "phash": ""}
    if v2 is not None:
        c["effects_v2"] = v2
    return c


def make_env(hand0):
    env = SVHeadlessEnv.__new__(SVHeadlessEnv)
    env.turn, env.active = 6, 0
    env.hp = [16, 14]
    env.max_pp, env.cur_pp = [6, 6], [6, 0]
    env.ep, env.sep = [2, 2], [2, 2]
    env.extra_pp_used = [False, False]
    env.combo_count = [1, 0]
    env.earth_sigils = [2, 0]
    env.graveyard = [5, 7]
    env.has_super_evolved = [False, True]
    env.hands = [list(hand0), [card("o1")]]
    env.decks = [[card(f"d{i}") for i in range(10)],
                 [card(f"e{i}") for i in range(9)]]
    env.boards = [[], []]
    env.done, env.winner = False, -1
    env.last_illegal_action, env.illegal_count = None, 0
    env._ensure_state()
    env.evidence_count = [3, 2]
    env.rally_count = [4, 1]
    env.rally_this_turn = [2, 0]
    env.fusion_count = [1, 0]
    return env


class TestHandCacheFingerprint(unittest.TestCase):
    def _expected(self, db, env, c):
        vec = db.card_to_feature_vector(c)
        vec[0] = env._effective_cost(c) / 10.0
        return vec

    def test_effects_inplace_mutation_invalidates(self):
        db = synthetic_db()
        c = card("m1", effects={"draw": 1})
        env = make_env([c])
        _, hand1, _, _, _ids = env.encode_structured_state(db)
        c["effects"]["draw"] = 3  # 同 dict 原地修改，id 不變
        _, hand2, _, _, _ids = env.encode_structured_state(db)
        np.testing.assert_array_equal(
            hand2[0], self._expected(db, env, c))
        self.assertFalse(np.array_equal(hand1[0], hand2[0]))

    def test_effects_v2_inplace_mutation_invalidates(self):
        db = synthetic_db()
        v2 = {"keywords": [], "untargetable": False}
        c = card("m2", v2=v2)
        env = make_env([c])
        _, hand1, _, _, _ids = env.encode_structured_state(db)
        v2["keywords"].append("storm")  # v2 關鍵字原地新增
        v2["untargetable"] = True       # v2 旗標原地修改
        _, hand2, _, _, _ids = env.encode_structured_state(db)
        np.testing.assert_array_equal(
            hand2[0], self._expected(db, env, c))
        self.assertFalse(np.array_equal(hand1[0], hand2[0]))


def _deck():
    return [card(f"deck{i}", cost=1 + i % 5) for i in range(40)]


class TestMulliganSideUnknown(unittest.TestCase):
    def test_advise_unknown_is_second_none(self):
        hand = [card(f"h{i}", cost=1 + i) for i in range(4)]
        unknown = advise_mulligan(hand, _deck(), is_second=None)
        self.assertIsNone(unknown["is_second"])
        self.assertTrue(unknown["side_unknown"])
        known = advise_mulligan(hand, _deck(), is_second=False)
        self.assertIs(known["is_second"], False)
        known2 = advise_mulligan(hand, _deck(), is_second=True)
        self.assertIs(known2["is_second"], True)

    def test_partial_unknown_is_second_none(self):
        entries = [{"card": card(f"h{i}", cost=1 + i),
                    "uncertain": False} for i in range(4)]
        unknown = advise_mulligan_partial(
            entries, _deck(), is_second=None)
        self.assertIsNone(unknown["is_second"])
        self.assertTrue(unknown["side_assumed"])
        known = advise_mulligan_partial(
            entries, _deck(), is_second=True)
        self.assertIs(known["is_second"], True)


class TestLookupTokenFastPath(unittest.TestCase):
    def test_normalized_and_unnormalized_keys(self):
        stat = {"atk": 2, "hp": 2, "cost": 2, "keywords": [],
                "source": "test"}
        self.assertEqual(
            lookup_token("騎士", {"騎士": stat})["atk"], 2)
        # 未正規化鍵（引號/空白）仍命中（Step28A 容錯保留）
        self.assertEqual(
            lookup_token("騎士", {"「騎士」 ": stat})["atk"], 2)
        self.assertIsNone(lookup_token("不存在", {"騎士": stat}))


class TestMainSimsWiring(unittest.TestCase):
    def test_sims_none_check_with_floor(self):
        with open(os.path.join(SRC, "main.py"),
                  encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn("max(1, args.sims)", src)
        self.assertIn("args.sims is not None", src)
        self.assertNotIn("args.sims if args.sims else", src)


if __name__ == "__main__":
    unittest.main()
