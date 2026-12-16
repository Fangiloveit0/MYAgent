"""線LX255：低CR配對多樣性（PFSP/league 精神）。

舊版線性 CR 差+同原型罰30：14套x10副本、套牌均分
1050..1750 時鏡像約10%、低CR(<1200)對手只來自最弱
5套；單套墊底(1050 vs 其餘1450+)時 30/30 全鏡像。
修後：鏡像<5%、低CR對手套牌種類>=9、平均CR差
<90（仍近分優先、非全隨機）。
"""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                       / "sv_ai_v2"))
import ladder_sandbox as ls  # noqa: E402


def _agents(means, copies=10):
    agents = []
    for d, mean in enumerate(means):
        for i in range(copies):
            agents.append({
                "id": f"d{d}_{i}", "archetype": f"deck{d}",
                "cr": mean + random.Random(d * 10 + i).gauss(0, 25),
                "games": 200, "first_games": 100})
    return agents


def _stats(agents, sched):
    by = {a["id"]: a for a in agents}
    mirror = sum(by[s["a_id"]]["archetype"]
                 == by[s["b_id"]]["archetype"] for s in sched)
    low = [s for s in sched
           if min(by[s["a_id"]]["cr"], by[s["b_id"]]["cr"]) < 1200]
    kinds = set()
    for s in low:
        kinds.add(by[s["a_id"]]["archetype"])
        kinds.add(by[s["b_id"]]["archetype"])
    diffs = [abs(by[s["a_id"]]["cr"] - by[s["b_id"]]["cr"])
             for s in sched]
    return mirror / len(sched), kinds, sum(diffs) / len(diffs)


class TestPairingDiversity(unittest.TestCase):
    def test_spread_decks_low_cr_not_isolated(self):
        agents = _agents([1050 + d * 54 for d in range(14)])
        sched = ls.schedule_round(agents, 6, rng=random.Random(0))
        self.assertEqual(len(sched), 420)
        mirror_rate, kinds, avg_diff = _stats(agents, sched)
        self.assertLess(mirror_rate, 0.05)
        self.assertGreaterEqual(len(kinds), 9)
        self.assertLess(avg_diff, 90.0)

    def test_single_weak_deck_not_all_mirror(self):
        agents = _agents([1050] + [1450 + d * 25
                                    for d in range(13)])
        sched = ls.schedule_round(agents, 6, rng=random.Random(0))
        by = {a["id"]: a for a in agents}
        weak = [s for s in sched
                if "deck0" in (by[s["a_id"]]["archetype"],
                               by[s["b_id"]]["archetype"])]
        mirror = sum(by[s["a_id"]]["archetype"]
                     == by[s["b_id"]]["archetype"] for s in weak)
        # 舊版 30/30 全鏡像；修後鏡像局 < 半數
        self.assertLess(mirror, len(weak) / 2)
        kinds = {by[s["a_id"]]["archetype"] for s in weak} | \
            {by[s["b_id"]]["archetype"] for s in weak}
        self.assertGreaterEqual(len(kinds), 8)

    def test_cr_cost_soft_cap_monotonic(self):
        costs = [ls._pairing_cr_cost(d)
                 for d in (0, 20, 100, 400, 1000)]
        self.assertEqual(costs, sorted(costs))
        self.assertLess(costs[-1], 141.0)
        self.assertGreater(costs[1], 0.0)

    def test_everyone_plays_equal_games(self):
        agents = _agents([1050 + d * 54 for d in range(14)])
        sched = ls.schedule_round(agents, 6, rng=random.Random(1))
        from collections import Counter
        played = Counter()
        for s in sched:
            played[s["a_id"]] += 1
            played[s["b_id"]] += 1
            self.assertNotEqual(s["a_id"], s["b_id"])
        self.assertEqual(set(played.values()), {6})


if __name__ == "__main__":
    unittest.main()
