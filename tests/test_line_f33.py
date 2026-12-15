# -*- coding: utf-8 -*-
"""線F33 沙盒三輪（base Step250，皆探測重現）：
worker 上限對齊 Step249、outcome 壞值雙敗、賽程同 id
自打/first_games 壞值、相近 CR 壞值、展示/排行榜格式守衛。"""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
import ladder_sandbox as L  # noqa: E402


def agent(i, **kw):
    a = {"id": i, "name": i, "class_id": 1, "cr": 1600.0,
         "games": 10, "wins": 5, "losses": 5, "draws": 0,
         "deck_ids": [str(x) for x in range(40)],
         "fingerprint": i}
    a.update(kw)
    return a


class TestF33(unittest.TestCase):
    def test_worker_cap_aligned_16(self):
        self.assertEqual(L.MAX_SANDBOX_WORKERS, 16)
        self.assertEqual(
            L.resolve_sandbox_workers(-1, cpu_count=32)["effective"],
            16)
        self.assertIn("12/16", L.SANDBOX_HINT)

    def test_record_bad_outcome_no_mutation(self):
        for oc in (float("nan"), float("inf"), None, True, "x"):
            a, b = agent("a"), agent("b")
            with self.assertRaises(ValueError):
                L._record_result(a, b, oc)
            self.assertEqual((a["games"], a["losses"], a["cr"]),
                             (10, 5, 1600.0))
            self.assertEqual((b["games"], b["losses"]), (10, 5))
        # 符號正規化與 run_round 一致
        a, b = agent("a"), agent("b")
        L._record_result(a, b, 2)
        self.assertEqual((a["wins"], b["losses"]), (6, 6))

    def test_record_self_rejected(self):
        with self.assertRaises(ValueError):
            L._record_result(agent("a"), agent("a"), 1)

    def test_schedule_dup_and_bad_first_games(self):
        sched = L.schedule_round(
            [agent("a", first_games="x"), agent("a"),
             agent("b", first_games=-5), "junk", {"name": "noid"}],
            2, rng=random.Random(1))
        self.assertEqual(len(sched), 2)
        self.assertTrue(all(m["a_id"] != m["b_id"] for m in sched))
        pairs, _ = L.pair_agents(
            [agent("a"), agent("b")],
            recent_pairs=[("a",), "ab", None, ("a", "b")])
        self.assertEqual(len(pairs), 1)

    def test_similar_cr_bad_values(self):
        cands, _width = L.similar_cr_candidates(
            {"agents": [agent("a", cr=1500), agent("c", cr=None),
                        agent("d", cr="x"), "junk"]},
            float("nan"), window=-5, min_candidates="x")
        self.assertEqual([a["id"] for a in cands], ["a", "c", "d"])

    def test_showcase_and_format_guards(self):
        pair = L._showcase_pair({"agents": [
            {"name": "x", "cr": 1700},
            agent("a", cr=1650, class_id="x"),
            agent("b", class_id=2)]})
        self.assertEqual([a["id"] for a in pair], ["a", "b"])
        text = L.format_leaderboard(
            {"round": "x", "total_games": float("nan"),
             "agents": [agent("a")]}, top_n=-1)
        self.assertIn("顯示上限為 0", text)
        self.assertNotIn("尚無沙盒 AI", text)
        rows = L.user_deck_rankings(
            {"agents": []},
            user_decks=["x", {"name": "n", "deck_ids": "x" * 40}])
        self.assertEqual([r["name"] for r in rows], ["n"])
        summary = L.format_showcase_summary({
            "ok": True, "outcome": "x", "agent_a": "A",
            "agent_b": {"name": "B", "cr": "y"},
            "match": {"selected_cr_known": True, "target_cr": "z",
                      "window": float("inf"), "candidates": 3,
                      "cr_diff": float("nan")}})
        self.assertIn("窗寬 全部", summary)
        self.assertNotIn("inf", summary)


if __name__ == "__main__":
    unittest.main()
