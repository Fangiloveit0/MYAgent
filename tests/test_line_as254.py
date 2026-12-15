"""線AS254：沙盒配對/賽程/outcome 稽核守衛。

- 奇數名單 bye 輪替，局數差 <=1（原低 CR 者局數減半）。
- pair_agents 壞紀錄/缺 id/同 id 不崩潰、不自己打自己。
- 指紋順序無關、張數敏感、int/str id 同指紋。
- worker 數解析/夾值（上限 16、保留 1 核）。
"""
import collections
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "sv_ai_v2"))

import ladder_sandbox as ls  # noqa: E402


def _agents(n):
    return [{"id": i, "cr": 1500 + i * 10,
             "archetype": f"a{i}", "first_games": 0}
            for i in range(n)]


class TestByeRotation(unittest.TestCase):
    def test_odd_roster_games_balanced(self):
        for seed in range(3):
            schedule = ls.schedule_round(
                _agents(7), 6, rng=random.Random(seed))
            counts = collections.Counter(
                [m["a_id"] for m in schedule]
                + [m["b_id"] for m in schedule])
            self.assertEqual(len(counts), 7)
            self.assertLessEqual(
                max(counts.values()) - min(counts.values()), 1,
                (seed, dict(counts)))

    def test_even_roster_unchanged_full_games(self):
        schedule = ls.schedule_round(
            _agents(8), 6, rng=random.Random(0))
        counts = collections.Counter(
            [m["a_id"] for m in schedule]
            + [m["b_id"] for m in schedule])
        self.assertEqual(set(counts.values()), {6})
        for match in schedule:
            self.assertNotEqual(match["a_id"], match["b_id"])


class TestPairRobustness(unittest.TestCase):
    def test_bad_and_duplicate_ids(self):
        pairs, byes = ls.pair_agents(
            [{"id": 1, "cr": 1500}, {"id": 1, "cr": 1600},
             {"cr": 1500}, None, "x", {"id": 2, "cr": 1500}],
            rng=random.Random(0))
        self.assertEqual([(a["id"], b["id"]) for a, b in pairs],
                         [(1, 2)])
        self.assertEqual(byes, [])


class TestFingerprintAndWorkers(unittest.TestCase):
    def test_fingerprint(self):
        self.assertEqual(ls.deck_fingerprint([2, 10, 2]),
                         ls.deck_fingerprint(["10", "2", "2"]))
        self.assertNotEqual(ls.deck_fingerprint([2, 10]),
                            ls.deck_fingerprint([2, 10, 2]))

    def test_workers_clamped(self):
        self.assertEqual(ls.parse_sandbox_workers("自動"), -1)
        info = ls.resolve_sandbox_workers(100, cpu_count=32)
        self.assertEqual(info["effective"], 16)
        info = ls.resolve_sandbox_workers(-1, cpu_count=4)
        self.assertEqual(info["effective"], 3)
        with self.assertRaises(ValueError):
            ls.parse_sandbox_workers(0)


if __name__ == "__main__":
    unittest.main()
