"""CJ255：match_report/replay_query 損壞欄位稽核（CC255 JSONL 讀檔外）。

損壞型別（非 dict/list、字串數字、NaN/inf/bool、負 actor、
缺 hp）不得崩潰、不得污染統計、不得捏造血量變化；
有效資料行為不變。
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

import match_report as mr
import replay_query as rq

NAN = float("nan")
INF = float("inf")


class TestMatchReportCorrupt(unittest.TestCase):
    def test_malformed_fields_skipped(self):
        s = mr.summarize_matches([
            1, "x", None,
            {"result": "win", "opp_archetypes": {"name": "A"},
             "recognition": [1, 2], "analysis_avg_ms": NAN,
             "final_turn": True},
            {"result": "lose", "opp_archetypes": [{"name": "B"}],
             "recognition": {"high": 2, "bad": NAN},
             "analysis_avg_ms": 100, "final_turn": 9},
        ])
        self.assertEqual(s["total"], 2)
        self.assertEqual(s["winrate"], 0.5)
        self.assertEqual(s["analysis_avg_ms"], 100.0)
        self.assertEqual(s["avg_final_turn"], 9.0)
        self.assertEqual(s["recognition"], {"high": 2})
        self.assertIn(("B", 1), s["opp_archetypes"])

    def test_format_malformed_summary(self):
        text = mr.format_match_report(
            {"total": 1, "winrate": NAN, "opp_archetypes": "x",
             "recognition": [1]})
        self.assertIn("無已判定局", text)


class TestReplayQueryCorrupt(unittest.TestCase):
    def test_filter_sort_summarize(self):
        replays = [{"meta": "x", "outcome": "win", "turns": "x",
                    "score": NAN, "player_names": "AB"},
                   {"outcome": 1, "turns": 10, "score": 5,
                    "meta": {"round": "a"}}]
        self.assertEqual(len(rq.filter_replays(replays, outcome=1)), 1)
        self.assertEqual(rq.filter_replays(replays, agent_name="A"), [])
        self.assertEqual(len(rq.sort_replays([1] + replays)), 2)
        s = rq.summarize_replays(replays)
        self.assertEqual(s["total"], 2)
        self.assertEqual(s["score_max"], 5.0)  # NaN 不計入
        self.assertEqual(s["rounds"], ["a"])

    def test_state_and_jump(self):
        self.assertEqual(rq.replay_state_at({"steps": "abc"}, 0),
                         {"empty": True})
        st = rq.replay_state_at({"steps": [1, {"turn": "x"}]}, "x")
        self.assertEqual(st["total_steps"], 2)
        self.assertEqual(rq.replay_turn_map({"steps": [1, {}]})[0]["steps"], 2)
        self.assertEqual(
            rq.jump_to_turn({"steps": [{}], "initial": "x"}, 5), 0)

    def test_timeline_no_fabricated_hp(self):
        tl = rq.replay_event_timeline({
            "player_names": ["A", "B"],
            "initial": {"players": [{"hp": 20, "board": []},
                                    {"hp": 20, "board": []}]},
            "steps": [{"action": "x", "actor": -1,
                       "snapshot": {"players": [{"board": "abc"}, 2]}}]})
        kinds = [e["kind"] for e in tl["events"]]
        self.assertNotIn("leader_damage", kinds)
        self.assertEqual(tl["events"][0]["actor"], 0)
        self.assertEqual(tl["events"][0]["actor_name"], "A")

    def test_timeline_valid_hp_still_derived(self):
        tl = rq.replay_event_timeline({
            "player_names": ["A", "B"],
            "initial": {"players": [{"hp": 20, "board": []},
                                    {"hp": 20, "board": []}]},
            "steps": [{"action": 158, "turn": 1, "actor": 0,
                       "snapshot": {"players": [{"hp": 18, "board": []},
                                                {"hp": 20, "board": []}]}}]})
        self.assertIn("leader_damage", [e["kind"] for e in tl["events"]])

    def test_eval_and_match_nan(self):
        s = rq.eval_summary([{"vs_old": "x"},
                             {"vs_old": {"winrate": NAN}, "loss": 1},
                             {"vs_old": {"winrate": 0.5}, "loss": 0.5}])
        self.assertEqual(s["first_vs_old"], 0.5)
        self.assertEqual(rq.regression_decision_mirror(
            {"winrate": 0.5, "games": "x"}), "unknown")
        m = rq.match_winrate_summary(
            [{"result": "win", "final_turn": INF}])
        self.assertIsNone(m["avg_final_turn"])

    def test_export_and_format(self):
        self.assertIn("{1}", rq.export_replay_json({"x": {1}}))
        self.assertIn("尚無事件",
                      rq.format_event_timeline({"events": "abc"}))


if __name__ == "__main__":
    unittest.main()
