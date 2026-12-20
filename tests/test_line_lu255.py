# -*- coding: utf-8 -*-
"""線LU255：DAG transposition 評估後改做 evaluator 快取。

全狀態 DAG 量測不值得（key 含 rng/牌庫序時轉置命中
近零、freeze 成本遠高於 encode，見 STATUS Step305）；
改 key=編碼狀態精確 bytes 的 evaluator 結果快取，
同 key <=> evaluator 輸入逐位元相同，逐值等價。
"""
import hashlib, os, random, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
import numpy as np  # noqa: E402
from module_2_simulator import SVHeadlessEnv, Follower  # noqa: E402
import alphazero_search as az  # noqa: E402


def _card(cid, cost=1, atk=3, hp=3, kw=None):
    return {"card_id": cid, "id": str(cid), "name": f"c{cid}",
            "type": "follower", "cost": cost, "atk": atk, "hp": hp,
            "keywords": kw or [],
            "effects_v2": {"branches": [], "keywords": kw or [],
                           "target_mode": "none"}}


def _env(seed=3):
    pool = [_card(100 + i, cost=1 + i % 7, atk=1 + i % 5,
                  hp=2 + i % 4,
                  kw=["rush"] if i % 5 == 0 else [])
            for i in range(40)]
    env = SVHeadlessEnv(list(pool), list(pool), seed=seed)
    env.turn = 6
    env.active = 0
    env.hp = [16, 14]
    env.cur_pp = [6, 0]
    env.max_pp = [6, 6]
    env.boards[0] = [Follower(_card(201, 2, 3, 3), summon_sick=False),
                     Follower(_card(202, 3, 4, 4), summon_sick=False)]
    env.boards[1] = [Follower(_card(204, 2, 2, 5, ["ward"]),
                              summon_sick=False)]
    env.hands[0] = [_card(301, 1, 2, 2), _card(302, 2, 3, 3),
                    _card(303, 3, 4, 3, ["rush"]), _card(304, 5, 6, 6)]
    return env, pool


def _db():
    def fv(c):
        v = np.zeros(24, np.float32)
        cid = int(c.get("id", 0))
        v[1] = (cid % 97) / 97.0
        v[3] = c.get("atk", 0) / 10.0
        v[4] = c.get("hp", 0) / 10.0
        return v
    return types.SimpleNamespace(cards={}, card_to_feature_vector=fv)


def _key(env):
    return az.encoded_state_key(env.encode_structured_state(_db()))


class KeyTest(unittest.TestCase):
    def test_key_changes_with_encoded_fields(self):
        env, _pool = _env()
        base = _key(env)
        mutators = [
            lambda e: e.hp.__setitem__(1, e.hp[1] - 1),
            lambda e: e.cur_pp.__setitem__(0, e.cur_pp[0] - 1),
            lambda e: e.combo_count.__setitem__(0, 2),
            lambda e: e.faith_count.__setitem__(0, 3),
            lambda e: e.emblems[0].append({"id": "x"}),
            lambda e: e.hands[0][0].__setitem__("cost", 4),
            lambda e: setattr(e.boards[0][0], "atk", 9),
            lambda e: setattr(e.boards[1][0], "hp", 1),
            lambda e: setattr(e, "active", 1),
            lambda e: setattr(e, "turn", e.turn + 1),
        ]
        for mutate in mutators:
            clone = env.clone()
            mutate(clone)
            self.assertNotEqual(_key(clone), base)

    def test_key_ignores_unencoded_fields_by_design(self):
        # evaluator 只看編碼：對手手牌身分/牌庫序/rng 不同
        # 但編碼相同 -> logits/value 本就相同，命中安全。
        env, _pool = _env()
        base = _key(env)
        clone = env.clone()
        clone.hands[1] = [_card(999, 9, 9, 9)] * len(clone.hands[1])
        clone.decks[0] = list(reversed(clone.decks[0]))
        clone.decks[1] = list(reversed(clone.decks[1]))
        clone.rng.setstate(123456789)
        clone.graveyard_cards[1] = [_card(888)]
        self.assertEqual(_key(clone), base)

    def test_transposition_attack_order_same_key(self):
        # 不同路徑同狀態：A/B 兩隻打臉順序互換。
        env, _pool = _env()
        env.boards[1][0].ward = False  # 守護擋打臉，先移除
        a = env.clone()
        self.assertTrue(a.step(127 + 0 * 6))  # 場0打臉
        self.assertTrue(a.step(127 + 1 * 6))  # 場1打臉
        b = env.clone()
        self.assertTrue(b.step(127 + 1 * 6))
        self.assertTrue(b.step(127 + 0 * 6))
        self.assertEqual(a.hp, b.hp)
        self.assertEqual(_key(a), _key(b))

    def test_key_none_for_non_array_state(self):
        self.assertIsNone(az.encoded_state_key(None))
        self.assertIsNone(az.encoded_state_key(123))


class CacheSearchTest(unittest.TestCase):
    def _counting_evaluator(self, counter):
        def evaluator(states):
            counter[0] += len(states)
            out_l, out_v = [], []
            for st in states:
                key = b"".join(
                    np.ascontiguousarray(x).tobytes() for x in st)
                h = int.from_bytes(
                    hashlib.sha256(key).digest()[:8], "little")
                rng = np.random.default_rng(h % (2 ** 31))
                out_l.append(rng.normal(0, 1, 246))
                out_v.append(rng.normal(0, 0.5))
            return np.array(out_l), np.array(out_v)
        return evaluator

    def test_cache_equivalent_and_saves_calls(self):
        env, pool = _env()
        calls_off, calls_on = [0], [0]
        pi_off, val_off, info_off = az.search_policy(
            env, _db(), self._counting_evaluator(calls_off),
            prior_cards=list(pool), sims=24, trees=2,
            rng=random.Random(7), eval_cache=False)
        pi_on, val_on, info_on = az.search_policy(
            env, _db(), self._counting_evaluator(calls_on),
            prior_cards=list(pool), sims=24, trees=2,
            rng=random.Random(7), eval_cache=True)
        # 逐值等價（含 Dirichlet 噪聲與 rng 消耗不變）
        np.testing.assert_array_equal(pi_on, pi_off)
        self.assertEqual(val_on, val_off)
        self.assertEqual(info_off["eval_cache_hits"], 0)
        self.assertGreater(info_on["eval_cache_hits"], 0)
        self.assertEqual(
            info_on["eval_cache_hits"]
            + info_on["eval_cache_misses"], calls_off[0])
        self.assertEqual(calls_on[0], info_on["eval_cache_misses"])
        self.assertLess(calls_on[0], calls_off[0])
        # 合法性不變
        mask = np.asarray(env.get_legal_mask())
        self.assertAlmostEqual(float(pi_on.sum()), 1.0, places=5)
        self.assertTrue(np.all(pi_on[mask <= 0] == 0))

    def test_cache_copies_evaluator_buffer(self):
        # evaluator 重用同一輸出陣列（torch buffers 模式）：
        # 快取存參照會被下一次前向覆寫，須存 copy。
        env, pool = _env()
        # Step360 葉批次後 evaluator 依批次契約回 len(states)
        # 列；緩衝仍重用同一陣列，快取 copy 意圖不變。
        buf = np.zeros((2, 246))
        val_buf = np.zeros(2)

        def evaluator(states):
            for row, st in enumerate(states):
                key = b"".join(
                    np.ascontiguousarray(x).tobytes()
                    for x in st)
                h = int.from_bytes(
                    hashlib.sha256(key).digest()[:8], "little")
                rng = np.random.default_rng(h % (2 ** 31))
                buf[row] = rng.normal(0, 1, 246)
                val_buf[row] = rng.normal(0, 0.5)
            return buf[:len(states)], val_buf[:len(states)]

        pi_off, val_off, _ = az.search_policy(
            env, _db(), evaluator, prior_cards=list(pool),
            sims=24, trees=2, rng=random.Random(7),
            eval_cache=False)
        pi_on, val_on, info_on = az.search_policy(
            env, _db(), evaluator, prior_cards=list(pool),
            sims=24, trees=2, rng=random.Random(7),
            eval_cache=True)
        self.assertGreater(info_on["eval_cache_hits"], 0)
        np.testing.assert_array_equal(pi_on, pi_off)
        self.assertEqual(val_on, val_off)

    def test_cache_capacity_cap_still_valid(self):
        env, pool = _env()
        old = az.EVAL_CACHE_MAX
        az.EVAL_CACHE_MAX = 2
        try:
            pi, value, info = az.search_policy(
                env, _db(), self._counting_evaluator([0]),
                prior_cards=list(pool), sims=24, trees=2,
                rng=random.Random(7))
        finally:
            az.EVAL_CACHE_MAX = old
        self.assertAlmostEqual(float(pi.sum()), 1.0, places=5)
        self.assertTrue(-1.0 <= value <= 1.0)


if __name__ == "__main__":
    unittest.main()
