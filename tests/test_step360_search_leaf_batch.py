# -*- coding: utf-8 -*-
"""Step360 搜尋葉批次推論：跨樹 lockstep 合批。

樹內 PUCT/chance/Dirichlet 順序不變，同種子 pi/value/
visits 與逐葉單狀態版逐值等價；evaluator 呼叫次數
下降、批次大小入 info。預設開，SV_SEARCH_LEAF_BATCH=0
回退。真 torch 速度待本機（本環境無 torch，mock 量測
只驗形狀/等價/計數）。
"""
import hashlib, os, random, sys, types, unittest
from unittest import mock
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


def _hash_evaluator(shapes=None):
    """編碼狀態純函式 mock：同狀態同 logits/value。"""
    def evaluator(states):
        if shapes is not None:
            shapes.append(len(states))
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


def _search(leaf_batch, shapes=None, trees=2, sims=24,
            eval_cache=True, deadline=None, seed=7):
    env, pool = _env()
    return az.search_policy(
        env, _db(), _hash_evaluator(shapes),
        prior_cards=list(pool), sims=sims, trees=trees,
        rng=random.Random(seed), eval_cache=eval_cache,
        leaf_batch=leaf_batch, deadline=deadline)


class KnobTest(unittest.TestCase):
    def test_default_on_and_explicit_off(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SV_SEARCH_LEAF_BATCH", None)
            self.assertTrue(az.leaf_batch_enabled())
        for off in ("0", "off", "FALSE", " no "):
            with mock.patch.dict(
                    os.environ, {"SV_SEARCH_LEAF_BATCH": off}):
                self.assertFalse(az.leaf_batch_enabled(), off)
        for on in ("1", "on", "true", "yes", "garbage"):
            with mock.patch.dict(
                    os.environ, {"SV_SEARCH_LEAF_BATCH": on}):
                self.assertTrue(az.leaf_batch_enabled(), on)

    def test_env_off_matches_explicit_single(self):
        pi_off, val_off, info_off = _search(False)
        env, pool = _env()
        with mock.patch.dict(
                os.environ, {"SV_SEARCH_LEAF_BATCH": "0"}):
            pi_env, val_env, info_env = az.search_policy(
                env, _db(), _hash_evaluator(),
                prior_cards=list(pool), sims=24, trees=2,
                rng=random.Random(7))
        np.testing.assert_array_equal(pi_env, pi_off)
        self.assertEqual(val_env, val_off)
        self.assertEqual(info_env["leaf_batch"], 0)
        self.assertEqual(info_off["leaf_batch"], 0)
        self.assertEqual(info_env["eval_batch_max"], 1)


class EquivalenceTest(unittest.TestCase):
    def test_batch_exact_equivalent_and_fewer_calls(self):
        shapes_off, shapes_on = [], []
        pi_off, val_off, info_off = _search(False, shapes_off)
        pi_on, val_on, info_on = _search(True, shapes_on)
        # 逐值等價：pi/value/sims/cache 口徑全同
        np.testing.assert_array_equal(pi_on, pi_off)
        self.assertEqual(val_on, val_off)
        for key in ("sims_done", "trees_done",
                    "eval_cache_hits", "eval_cache_misses",
                    "eval_states", "pi_argmax_visits",
                    "root_distinct", "root_max_n"):
            self.assertEqual(info_on[key], info_off[key], key)
        # 批次形狀：單狀態版全 1；批次版 <=樹數且有真批次
        self.assertTrue(all(n == 1 for n in shapes_off))
        self.assertTrue(all(1 <= n <= 2 for n in shapes_on))
        self.assertIn(2, shapes_on)
        self.assertEqual(info_on["eval_batch_max"], 2)
        self.assertEqual(info_off["eval_batch_max"], 1)
        self.assertEqual(info_on["eval_calls"], len(shapes_on))
        self.assertEqual(info_off["eval_calls"], len(shapes_off))
        self.assertEqual(info_on["eval_states"], sum(shapes_on))
        self.assertLess(info_on["eval_calls"],
                        info_off["eval_calls"])
        self.assertGreater(info_on["eval_batch_mean"], 1.0)
        self.assertEqual(info_on["leaf_batch"], 1)

    def test_batch_equivalent_without_eval_cache(self):
        pi_off, val_off, info_off = _search(
            False, eval_cache=False)
        pi_on, val_on, info_on = _search(
            True, eval_cache=False)
        np.testing.assert_array_equal(pi_on, pi_off)
        self.assertEqual(val_on, val_off)
        self.assertEqual(info_on["eval_states"],
                         info_off["eval_states"])
        self.assertEqual(info_on["eval_batch_max"], 2)
        self.assertLess(info_on["eval_calls"],
                        info_off["eval_calls"])

    def test_batch_equivalent_four_trees(self):
        shapes = []
        pi_off, val_off, info_off = _search(False, trees=4)
        pi_on, val_on, info_on = _search(True, shapes, trees=4)
        np.testing.assert_array_equal(pi_on, pi_off)
        self.assertEqual(val_on, val_off)
        self.assertTrue(all(n <= 4 for n in shapes))
        self.assertGreaterEqual(info_on["eval_batch_max"], 3)
        self.assertLess(info_on["eval_calls"],
                        info_off["eval_calls"])

    def test_batch_equivalent_gumbel_sh_and_fpu_root0(self):
        for env_patch in ({"SV_GUMBEL_SH": "1"},
                          {"SV_FPU_MODE": "root0"},
                          {"SV_FPU_MODE": "sqrt"}):
            with mock.patch.dict(os.environ, env_patch):
                pi_off, val_off, _ = _search(False)
                pi_on, val_on, info_on = _search(True)
            np.testing.assert_array_equal(pi_on, pi_off)
            self.assertEqual(val_on, val_off)
            self.assertLessEqual(info_on["eval_batch_max"], 2)

    def test_batch_deadline_already_passed_one_tree(self):
        pi_off, val_off, info_off = _search(
            False, deadline=0.0)
        pi_on, val_on, info_on = _search(True, deadline=0.0)
        np.testing.assert_array_equal(pi_on, pi_off)
        self.assertEqual(val_on, val_off)
        self.assertEqual(info_on["trees_done"], 1)
        self.assertEqual(info_off["trees_done"], 1)
        self.assertTrue(info_on["deadline_hit"])

    def test_batch_reused_evaluator_buffer(self):
        # evaluator 重用輸出緩衝（torch buffers 模式）：
        # 批次列在下一次 forward 前已 apply、快取存 copy。
        buf = np.zeros((4, 246))
        val_buf = np.zeros(4)
        base = _hash_evaluator()

        def evaluator(states):
            logits, values = base(states)
            buf[:len(states)] = logits
            val_buf[:len(states)] = values
            return buf[:len(states)], val_buf[:len(states)]

        env, pool = _env()
        pi_off, val_off, _ = az.search_policy(
            env, _db(), evaluator, prior_cards=list(pool),
            sims=24, trees=2, rng=random.Random(7),
            leaf_batch=False)
        env, pool = _env()
        pi_on, val_on, info_on = az.search_policy(
            env, _db(), evaluator, prior_cards=list(pool),
            sims=24, trees=2, rng=random.Random(7),
            leaf_batch=True)
        np.testing.assert_array_equal(pi_on, pi_off)
        self.assertEqual(val_on, val_off)
        self.assertEqual(info_on["eval_batch_max"], 2)


class MonitorPassthroughTest(unittest.TestCase):
    def test_monitor_format_leaf_batch_segment(self):
        import shared_model as sm
        text = sm.format_search_distill_monitor({
            "search_leaf_batch": 1, "search_eval_calls": 21.5,
            "search_eval_states": 36.0,
            "search_eval_batch_max": 2.0})
        self.assertIn("葉批=1(calls/q=21.5,states/q=36.0,"
                      "max批/q=2.0)", text)
        self.assertIn("葉批=0", sm.format_search_distill_monitor({}))

    def test_sandbox_metrics_carry_leaf_batch(self):
        import shared_model as sm
        cards = {f"1{i:04d}": {"name": f"c{i}", "cost": 1,
                                "class_id": 1, "type": 1,
                                "atk": 3, "hp": 3, "keywords": [],
                                "effects_v2": {"branches": [],
                                               "keywords": []}}
                 for i in range(60)}
        db = types.SimpleNamespace(
            cards=cards,
            card_to_feature_vector=lambda c: np.zeros(24, np.float32))
        deck = [f"1{i % 60:04d}" for i in range(40)]
        match = {"deck_ids_a": deck, "deck_ids_b": deck,
                 "a_is_first": True, "seed": 11}

        def evaluator(states):
            return (np.zeros((len(states), 246)),
                    np.zeros(len(states)))

        out = sm.play_model_games_batched(
            [match], cards, db, evaluator, batch_size=1,
            collect_training=True, search_distill_rate=1.0,
            search_distill_max=3, search_distill_sims=8,
            search_distill_trees=2)
        m = out["metrics"]
        self.assertEqual(m["search_distill_failed"], 0)
        self.assertGreater(m["search_distill_applied"], 0)
        self.assertEqual(m["search_leaf_batch"], 1)
        self.assertGreater(m["search_eval_calls"], 0)
        self.assertGreaterEqual(m["search_eval_states"],
                                m["search_eval_calls"])
        self.assertGreaterEqual(m["search_eval_batch_max"], 1)
        self.assertIn("葉批=1", sm.format_search_distill_monitor(m))


if __name__ == "__main__":
    unittest.main()
