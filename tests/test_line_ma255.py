# -*- coding: utf-8 -*-
"""線MA255：沙盒再加速（Nai 截圖第1輪16/420局問不能
再快一點，worker4=batch32）。

profile（synthetic真override、32局batch32、零evaluator）：
threat_assessment佔80%，_max_face_damage 119735次呼叫
約74%完全相同輸入重跑branch-and-bound。修：_max_face
跨呼叫精確快取、face鍵去排序、移除永不命中的visited、
comb快取、profile鍵改物件id序列、prior context逐
horizon共用、branch/classify快取、greedy初始下界、
DFS只迭代合法動作；枚舉閘門128->32明示近似擴大
（DP近似，truncated旗標照常）。
"""
import os, random, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
import opponent_model as om  # noqa: E402
from tests.test_line_lf255 import _env, _prior, BURN, STORM  # noqa: E402


def _opt(rng, i):
    atk = None
    if rng.random() < 0.6:
        atk = (rng.randint(0, 8), rng.random() < 0.2,
               rng.random() < 0.7, rng.random() < 0.2)
    return {"cost": rng.randint(0, 6), "space": rng.randint(0, 1),
            "direct": rng.randint(-2, 6),
            "buff": rng.randint(-2, 4), "attack": atk,
            "group": rng.choice([None, f"g{i // 2}", f"g{i}"]),
            "evo_key": f"k{i}",
            "evo_direct": rng.randint(0, 3),
            "sevo_direct": rng.randint(0, 3),
            "evo_buff": rng.randint(0, 2),
            "sevo_buff": rng.randint(0, 2),
            "sevo_face": rng.randint(0, 2)}


class MaxFaceCacheTest(unittest.TestCase):
    def setUp(self):
        om._MAX_FACE_CACHE.clear()

    def test_cache_matches_uncached_random(self):
        rng = random.Random(7)
        for _ in range(150):
            chosen = [_opt(rng, i)
                      for i in range(rng.randint(0, 9))]
            engage = [_opt(rng, 100 + i)
                      for i in range(rng.randint(0, 3))]
            attacks = [(rng.randint(0, 8), rng.random() < 0.2,
                        rng.random() < 0.8, rng.random() < 0.2,
                        f"p{i}")
                       for i in range(rng.randint(0, 5))]
            evo = {f"p{i}": {"evo_direct": rng.randint(0, 3),
                             "sevo_direct": rng.randint(0, 3),
                             "evo_buff": rng.randint(0, 2),
                             "sevo_buff": rng.randint(0, 2),
                             "sevo_face": rng.randint(0, 2)}
                   for i in range(len(attacks))}
            public = {"engage_options": engage,
                      "attacks": attacks, "evo_candidates": evo}
            pp, slots = rng.randint(0, 15), rng.randint(0, 5)
            wards = [rng.randint(1, 8)
                     for _ in range(rng.randint(0, 3))]
            ce, cs = rng.random() < 0.7, rng.random() < 0.7
            args = (public, chosen, pp, slots, wards, ce, cs)
            self.assertEqual(om._max_face_damage(*args),
                             om._max_face_damage_uncached(*args))
            # 第二次命中快取仍同值；改pp/wards不誤命中
            self.assertEqual(om._max_face_damage(*args),
                             om._max_face_damage_uncached(*args))
            self.assertEqual(
                om._max_face_damage(public, chosen, pp + 3,
                                    slots, wards, ce, cs),
                om._max_face_damage_uncached(
                    public, chosen, pp + 3, slots, wards, ce, cs))

    def test_cache_capacity_bounded(self):
        public = {"engage_options": [], "attacks": [],
                  "evo_candidates": {}}
        for pp in range(om._MAX_FACE_CACHE_MAX + 5):
            om._max_face_damage(public, [], pp, 0, [], False,
                                False)
        self.assertLessEqual(len(om._MAX_FACE_CACHE),
                             om._MAX_FACE_CACHE_MAX)


class CardCacheInvalidationTest(unittest.TestCase):
    def test_classify_atk_and_keyword_change(self):
        card = {"name": "疾馳", "type": "follower", "cost": 3,
                "atk": 3, "keywords": ["storm"],
                "effects_v2": {"branches": [], "keywords": []}}
        self.assertEqual(om.classify_card(card)["face"], 3.0)
        card["atk"] = 5
        self.assertEqual(om.classify_card(card)["face"], 5.0)
        card["keywords"] = ["ward"]
        got = om.classify_card(card)
        self.assertEqual(got["ward"], 1.0)
        self.assertEqual(got["face"], 0.0)
        # 回傳copy：改寫不污染快取
        got["ward"] = 99.0
        self.assertEqual(om.classify_card(card)["ward"], 1.0)

    def test_branch_buff_effects_replaced(self):
        card = {"name": "x", "effects_v2": {"branches": [
            {"trigger": "act", "condition_type": "none",
             "actions": [{"action_type": "dmg_face",
                          "target": "opp_leader", "value": 2}]}]}}
        self.assertEqual(
            om._branch_direct_buff(card, ("act",)), (2, 0))
        card["effects_v2"] = {"branches": [
            {"trigger": "act", "condition_type": "none",
             "actions": [{"action_type": "dmg_face",
                          "target": "opp_leader", "value": 5}]}]}
        self.assertEqual(
            om._branch_direct_buff(card, ("act",)), (5, 0))


class ThreatConsistencyTest(unittest.TestCase):
    def test_threat_repeatable_and_curve_monotone(self):
        env = _env(opp_board=[(5, 6, []), (3, 3, ["ward"])],
                   my_board=[(2, 4, ["ward"])], my_hp=14)
        prior = _prior((BURN, 3), (STORM, 3))
        first = om.threat_assessment(env, 0, prior)
        second = om.threat_assessment(env, 0, prior)
        self.assertEqual(first, second)
        curve = first["opp_lethal_curve"]
        probs = [c["probability"] for c in curve]
        self.assertEqual(probs, sorted(probs))

    def test_enumeration_gate_32(self):
        src = open(os.path.join(ROOT, "sv_ai_v2",
                                "opponent_model.py"),
                   encoding="utf-8").read()
        self.assertIn("_vectors > 32", src)
        self.assertIn("_MAX_FACE_CACHE", src)


if __name__ == "__main__":
    unittest.main()
