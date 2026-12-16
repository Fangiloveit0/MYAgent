# -*- coding: utf-8 -*-
"""線LS255 效能優化：opponent _max_face_damage branch-and-
bound 與舊全子集枚舉逐值等價、meaningful 向量化、
buffer validate 不複製、爆能 tiers 快取。語意不變鎖定。"""
import os, random, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
import numpy as np  # noqa: E402
import opponent_model as om  # noqa: E402
import shared_model as sm  # noqa: E402


def _brute_max_face(public, chosen_options, pp, free_slots,
                    wards, can_evo, can_sevo):
    """舊版全子集枚舉（等價對照基準，逐字語意）。"""
    all_opts = list(public["engage_options"]) + list(chosen_options)
    assert len(all_opts) <= 12
    best = 0
    n = len(all_opts)
    for bits in range(1 << n):
        chosen = [all_opts[i] for i in range(n) if bits >> i & 1]
        if sum(o["cost"] for o in chosen) > pp:
            continue
        if sum(o.get("space", 0) for o in chosen) > free_slots:
            continue
        groups = [o.get("group") for o in chosen
                  if o.get("group") is not None]
        if len(groups) != len(set(groups)):
            continue
        attacks = list(public["attacks"])
        direct = sum(o["direct"] for o in chosen)
        buff = sum(o["buff"] for o in chosen)
        evo_cands = dict(public["evo_candidates"])
        for idx, o in enumerate(chosen):
            if o.get("attack"):
                key = o.get("evo_key", f"hand{idx}")
                attacks.append(o["attack"] + (key,))
                evo_cands[key] = o
            elif o.get("evo_direct") or o.get("sevo_direct"):
                evo_cands[o.get("evo_key", f"hand{idx}")] = o
        assignments = [(None, 0)]
        if can_evo:
            assignments += [(k, 2) for k in evo_cands]
        if can_sevo:
            assignments += [(k, 3) for k in evo_cands]
        for evo_key, evo_atk in assignments:
            atk_list = []
            extra_direct = 0
            extra_buff = buff
            for a, ig, cf, bane, key in attacks:
                add = evo_atk if key == evo_key else 0
                atk_list.append((a + add, ig, cf, bane))
            if evo_key is not None:
                cand = evo_cands.get(evo_key) or {}
                if isinstance(cand, dict):
                    if evo_atk == 3:
                        extra_direct += cand.get(
                            "sevo_direct", 0) + cand.get(
                            "sevo_face", 0)
                        extra_buff += cand.get("sevo_buff", 0)
                    else:
                        extra_direct += cand.get("evo_direct", 0)
                        extra_buff += cand.get("evo_buff", 0)
            if extra_buff and atk_list:
                idx = max(range(len(atk_list)),
                          key=lambda i: atk_list[i][0]
                          if atk_list[i][2] else -1)
                a, ig, cf, bane = atk_list[idx]
                atk_list[idx] = (a + extra_buff, ig, cf, bane)
                extra_buff = 0
            dmg = om._face_after_wards(
                atk_list, direct + extra_direct
                + (extra_buff if atk_list else 0), wards)
            if dmg > best:
                best = dmg
    return best


class TestMaxFaceEquivalence(unittest.TestCase):
    def test_random_cases_match_brute_force(self):
        rng = random.Random(42)

        def opt(i):
            atk = None
            if rng.random() < 0.6:
                atk = (rng.randint(0, 8), rng.random() < 0.2,
                       rng.random() < 0.7, rng.random() < 0.2)
            return {"cost": rng.randint(0, 6),
                    "space": rng.randint(0, 1),
                    "direct": rng.randint(-2, 6),
                    "buff": rng.randint(-2, 4),
                    "attack": atk,
                    "group": rng.choice(
                        [None, f"g{i // 2}", f"g{i}"]),
                    "evo_key": f"k{i}",
                    "evo_direct": rng.randint(0, 3),
                    "sevo_direct": rng.randint(0, 3),
                    "evo_buff": rng.randint(0, 2),
                    "sevo_buff": rng.randint(0, 2),
                    "sevo_face": rng.randint(0, 2)}

        for _trial in range(120):
            chosen = [opt(i) for i in range(rng.randint(0, 9))]
            engage = [opt(100 + i)
                      for i in range(rng.randint(0, 3))]
            attacks = [(rng.randint(0, 8), rng.random() < 0.2,
                        rng.random() < 0.8, rng.random() < 0.2,
                        f"p{i}")
                       for i in range(rng.randint(0, 5))]
            evo = {f"p{i}": {
                "evo_direct": rng.randint(0, 3),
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
            self.assertEqual(
                om._max_face_damage(public, chosen, pp, slots,
                                    wards, ce, cs),
                _brute_max_face(public, chosen, pp, slots,
                                wards, ce, cs))

    def test_face_after_wards_cache_consistent(self):
        attacks = [(5, False, True, False), (3, False, True, True),
                   (4, True, True, False)]
        for wards in ([], [4], [6, 3]):
            first = om._face_after_wards(attacks, 2, wards)
            second = om._face_after_wards(
                list(reversed(attacks)), 2, list(wards))
            self.assertEqual(first, second)


class TestMeaningfulVectorized(unittest.TestCase):
    def test_ranges_and_bad_input(self):
        mask = np.zeros(246, np.float32)
        mask[[0, 116, 117, 127, 156, 157, 158, 160, 164,
              165, 245]] = 1.0
        self.assertEqual(sm.meaningful_actions(mask),
                         [0, 116, 127, 156, 160, 164])
        self.assertEqual(sm.meaningful_actions(None), [])
        self.assertEqual(sm.meaningful_actions("x"), [])
        nan_mask = np.full(246, np.nan)
        self.assertEqual(sm.meaningful_actions(nan_mask), [])


class TestBufferValidate(unittest.TestCase):
    def _arrays(self, n=8):
        pi = np.zeros((n, 246), np.float16); pi[:, 0] = 1
        return {"g": np.zeros((n, 32), np.float16),
                "hand": np.zeros((n, 9, 24), np.float16),
                "my_b": np.zeros((n, 5, 24), np.float16),
                "opp_b": np.zeros((n, 5, 24), np.float16),
                "pi": pi, "target": np.zeros(n, np.float32),
                "act": np.zeros(n, np.int16)}

    def test_valid_and_corrupt(self):
        self.assertTrue(sm._validate_arrays(self._arrays()))
        bad = self._arrays(); bad["g"][0, 0] = np.nan
        self.assertFalse(sm._validate_arrays(bad))
        bad = self._arrays(); bad["pi"][0, 159] = 1
        self.assertFalse(sm._validate_arrays(bad))
        bad = self._arrays(); bad["target"][0] = 2.0
        self.assertFalse(sm._validate_arrays(bad))


class TestEnhanceTiersCache(unittest.TestCase):
    def test_preview_unchanged(self):
        from module_2_simulator import SVHeadlessEnv
        deck = [{"card_id": i, "id": str(i), "name": f"c{i}",
                 "type": "follower", "cost": 1, "atk": 1,
                 "hp": 1, "keywords": [],
                 "effects_v2": {"branches": [],
                                "keywords": [],
                                "target_mode": "none"}}
                for i in range(40)]
        env = SVHeadlessEnv(list(deck), list(deck), seed=1)
        card = {"cost": 2, "effects_v2": {"branches": [
            {"trigger": "fanfare",
             "condition_type": "enhance",
             "condition_threshold": 5, "actions": []},
            {"trigger": "fanfare",
             "condition_type": "enhance",
             "condition_threshold": 8, "actions": []}]}}
        env.cur_pp[env.active] = 6
        self.assertEqual(
            env._play_cost_preview(card, env.active), 5)
        env.cur_pp[env.active] = 9
        self.assertEqual(
            env._play_cost_preview(card, env.active), 8)
        env.cur_pp[env.active] = 3
        self.assertEqual(
            env._play_cost_preview(card, env.active), 2)


if __name__ == "__main__":
    unittest.main()
