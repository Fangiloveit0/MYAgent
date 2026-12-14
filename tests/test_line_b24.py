"""線B24：沙盒二輪壞輸入守衛。"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
import ladder_sandbox as L  # noqa: E402

DECK = [str(i) for i in range(40)]


def agent(**kw):
    a = {"id": "a1", "name": "A", "class_id": 1, "cr": 1600.0,
         "games": 10, "wins": 5, "losses": 5, "draws": 0,
         "deck_ids": list(DECK)}
    a.update(kw)
    return a


class TestB24(unittest.TestCase):
    def test_parse_inf(self):
        with self.assertRaises(ValueError):
            L.parse_agents_per_class(float("inf"))
        with self.assertRaises(ValueError):
            L.parse_sandbox_workers(float("inf"))
        self.assertEqual(L.default_max_eliminations(float("inf")), 3)

    def test_winrate_and_diff(self):
        self.assertIsNone(L.agent_winrate({"games": "x"}))
        self.assertEqual(L.agent_winrate({"games": 2, "wins": 5}), 1.0)
        with self.assertRaises(ValueError):
            L.apply_deck_diff(["a"], {"remove": {"a": -2}})
        self.assertEqual(L.deck_diff_size({"add": {"b": -3}}), 0)
        self.assertEqual(L.filter_user_decks([None], {"a"}), [])
        self.assertEqual(L.filter_meta_pool([None], {"a"}), [])

    def test_dedup_none_id(self):
        st = L.default_state()
        st["agents"] = [agent(id=None, cr=1600), agent(id=None, cr=1500)]
        removed = L.deduplicate_agents(st)
        self.assertEqual(len(removed), 1)
        self.assertEqual(len(st["agents"]), 1)
        self.assertEqual(st["agents"][0]["cr"], 1600)

    def test_load_state_corrupt(self):
        cases = [
            {"agents": [agent(cr="x", class_id="x")],
             "cr_scale_version": "x"},
            {"agents": [agent(cr=float("nan"))], "cr_scale_version": 4},
            {"agents": ["junk", agent(games="x")],
             "cr_scale_version": 4, "round": "x",
             "next_agent_seq": "x"},
        ]
        for data in cases:
            with tempfile.TemporaryDirectory() as d:
                path = L.state_path(d)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(data, f)
                state = L.load_state(d)
                self.assertIsNotNone(state)
                self.assertEqual(len(state["agents"]), 1)
                self.assertTrue(state["agents"][0]["cr"]
                                == state["agents"][0]["cr"])
                self.assertNotEqual(state["agents"][0]["cr"], 100.0)
        # NaN CR 回退起始分而非 100（不被下一輪淘汰）
        with tempfile.TemporaryDirectory() as d:
            path = L.state_path(d)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(cases[1], f)
            self.assertEqual(L.load_state(d)["agents"][0]["cr"],
                             L.INITIAL_CR)

    def test_record_and_leaderboard(self):
        a, b = agent(cr=float("nan"), games="x", vs_class="junk"), \
            agent(id="b")
        L._record_result(a, b, 1)
        self.assertTrue(a["cr"] == a["cr"])
        self.assertEqual(a["games"], 1)
        st = {"agents": [agent(), agent(id="a2", cr=float("nan"))]}
        self.assertEqual([r["cr"] for r in L.leaderboard(st)],
                         [1600.0, 1500.0])
        self.assertEqual(L.leaderboard(st, limit=-1), [])
        self.assertEqual(len(L.leaderboard(st, limit=float("inf"))), 2)
        self.assertEqual(
            L.cr_class_distribution(st, float("nan"))["threshold"],
            1800.0)

    def test_run_sandbox_bad_params(self):
        for kwargs in ({"hours": float("inf")},
                       {"hours": float("nan")},
                       {"hours": 1, "games_per_agent": float("inf")},
                       {"hours": 1, "max_rounds": float("inf")}):
            result = L.run_sandbox(**kwargs)
            self.assertFalse(result["ok"])
            self.assertTrue(result["error"])


if __name__ == "__main__":
    unittest.main()
