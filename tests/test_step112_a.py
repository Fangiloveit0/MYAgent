"""Step112 A 線測試：回放後端查詢／檢核（replay_query）＋
快照護符／紋章（sandbox_replay Step112 A 新增欄位）。

覆蓋：對局清單查詢與篩選、排序與指定對局、聚合統計、
逐步狀態還原、指定回合跳轉、關鍵事件時間線、train_eval／
match_log 趨勢檢核（勝率釘住 50% 偵測、loss 缺口明示）、
JSONL 唯讀載入、單局匯出（JSON／文字／寫檔），以及唯讀性
（來源訓練紀錄檔位元組不被改動）與舊格式相容（無護符／
紋章鍵的舊快照不崩潰、不補假資料）。

狀態：已撰寫、未執行（依 Step112 任務要求，tests 寫好不跑）。
執行（由協調員執行）：python3 tests/test_step112_a.py
（在 step112/ 目錄下）
"""
import hashlib
import json
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)

import replay_query as rq  # noqa: E402
import sandbox_replay as sr  # noqa: E402


# ------------------------------------------------------------------
# 假資料：單局回放（6 步，回合 1/1/2/2/3/6）
# ------------------------------------------------------------------

def _player(hp=20, cur_pp=1, max_pp=1, hand=None, board=None,
            amulets=None, emblems=None, deck_count=35):
    return {"hp": hp, "cur_pp": cur_pp, "max_pp": max_pp,
            "ep": 2, "sep": 2,
            "hand": hand or [], "hand_count": len(hand or []),
            "board": board or [],
            "amulets": amulets if amulets is not None else [],
            "emblems": emblems if emblems is not None else [],
            "deck_count": deck_count, "graveyard": 0,
            "combo": 0, "earth_sigils": 0, "evidence": 0,
            "rally": 0, "fusion": 0}


def _snapshot(turn, active, p0, p1, done=False, winner=-1):
    return {"turn": turn, "active": active, "done": done,
            "winner": winner, "players": [p0, p1]}


def _follower(name, card_id, atk, hp, max_hp, keywords=None,
              can_attack=False):
    return {"card_id": card_id, "name": name, "atk": atk, "hp": hp,
            "max_hp": max_hp, "can_attack": can_attack,
            "can_face": can_attack, "keywords": keywords or []}


def _hand_card(card_id, name, cost):
    return {"card_id": card_id, "name": name, "cost": cost,
            "atk": 2, "hp": 2, "type": 1}


def make_replay():
    """6 步回放：出牌→結束→出牌→進化→打臉→打臉致死。"""
    cheap = _hand_card("c1", "便宜從者", 1)
    guard = _hand_card("c2", "敵方守衛", 2)
    initial = _snapshot(
        1, 0,
        _player(hand=[cheap]),
        _player(cur_pp=0, max_pp=0, hand=[guard], deck_count=36))
    initial["players"][0]["emblems"] = [
        {"card_id": "emblem", "name": "紋章：測試", "countdown": None}]
    steps = [
        {"index": 0, "turn": 1, "actor": 0, "actor_name": "皇家冠軍",
         "action": 0, "label": "打出：便宜從者（1費）",
         "illegal": False,
         "snapshot": _snapshot(
             1, 0,
             _player(cur_pp=0, hand=[],
                     board=[_follower("便宜從者", "c1", 2, 2, 2)]),
             _player(cur_pp=0, max_pp=0, hand=[guard],
                     deck_count=36))},
        {"index": 1, "turn": 1, "actor": 0, "actor_name": "皇家冠軍",
         "action": 158, "label": "結束回合", "illegal": False,
         "snapshot": _snapshot(
             1, 1,
             _player(cur_pp=0, hand=[],
                     board=[_follower("便宜從者", "c1", 2, 2, 2)]),
             _player(cur_pp=1, max_pp=1, hand=[guard],
                     deck_count=36))},
        {"index": 2, "turn": 2, "actor": 1, "actor_name": "巫師變體",
         "action": 0, "label": "打出：敵方守衛（2費）",
         "illegal": False,
         "snapshot": _snapshot(
             2, 1,
             _player(cur_pp=0, max_pp=1, hand=[],
                     board=[_follower("便宜從者", "c1", 2, 2, 2,
                                      can_attack=True)]),
             _player(cur_pp=0, max_pp=2, hand=[],
                     board=[_follower("敵方守衛", "c2", 1, 4, 4,
                                      keywords=["守護"])],
                     deck_count=36))},
        {"index": 3, "turn": 2, "actor": 1, "actor_name": "巫師變體",
         "action": 117, "label": "進化：敵方守衛", "illegal": False,
         "snapshot": _snapshot(
             2, 1,
             _player(cur_pp=0, max_pp=1, hand=[],
                     board=[_follower("便宜從者", "c1", 2, 2, 2,
                                      can_attack=True)]),
             _player(cur_pp=0, max_pp=2, hand=[],
                     board=[_follower("敵方守衛", "c2", 3, 6, 6,
                                      keywords=["守護", "進化"])],
                     amulets=[{"card_id": "am1", "name": "月影指環",
                               "countdown": 2}],
                     emblems=[{"card_id": "emblem",
                               "name": "紋章：威武行軍",
                               "countdown": 2}],
                     deck_count=36))},
        {"index": 4, "turn": 3, "actor": 0, "actor_name": "皇家冠軍",
         "action": 127, "label": "攻擊：便宜從者 → 敵方主戰者",
         "illegal": False,
         "snapshot": _snapshot(
             3, 0,
             _player(cur_pp=2, max_pp=3, hand=[],
                     board=[_follower("便宜從者", "c1", 2, 2, 2)]),
             _player(hp=18, cur_pp=0, max_pp=2, hand=[],
                     board=[_follower("敵方守衛", "c2", 3, 6, 6,
                                      keywords=["守護", "進化"])],
                     amulets=[{"card_id": "am1", "name": "月影指環",
                               "countdown": 2}],
                     emblems=[{"card_id": "emblem",
                               "name": "紋章：威武行軍",
                               "countdown": 2}],
                     deck_count=36))},
        {"index": 5, "turn": 6, "actor": 0, "actor_name": "皇家冠軍",
         "action": 127, "label": "攻擊：便宜從者 → 敵方主戰者",
         "illegal": False,
         "snapshot": _snapshot(
             6, 0,
             _player(cur_pp=5, max_pp=6, hand=[],
                     board=[_follower("便宜從者", "c1", 2, 2, 2)]),
             _player(hp=0, cur_pp=0, max_pp=2, hand=[],
                     board=[_follower("敵方守衛", "c2", 3, 6, 6,
                                      keywords=["守護", "進化"])],
                     deck_count=36),
             done=True, winner=0)},
    ]
    return {
        "id": "replay_a", "version": 1, "seed": 7,
        "a_is_first": True,
        "player_names": ["皇家冠軍", "巫師變體"],
        "initial": initial, "steps": steps,
        "outcome": 1, "winner_name": "皇家冠軍", "turns": 6,
        "score": 55.5, "seq": 3,
        "recorded_at": "2026-12-13T10:00:00",
        "meta": {"round": 2, "agent_a_id": "a1",
                 "agent_b_id": "b2",
                 "agent_a_name": "皇家冠軍",
                 "agent_b_name": "巫師變體",
                 "class_a_name": "皇家", "class_b_name": "巫師",
                 "cr_a": 1900.0, "cr_b": 1750.0, "featured": True,
                 "featured_reason": "冠軍對局（皇家冠軍 為職業第1名）"},
    }


def make_mini_replay(replay_id, outcome, winner_name, turns,
                     steps_n, recorded_at, score, round_no,
                     names, classes, featured=False):
    return {
        "id": replay_id, "version": 1, "seed": 1,
        "a_is_first": True, "player_names": list(names),
        "initial": _snapshot(1, 0, _player(), _player()),
        "steps": [{"index": i, "turn": 1, "actor": 0,
                   "actor_name": names[0], "action": 158,
                   "label": "結束回合", "illegal": False,
                   "snapshot": _snapshot(1, 0, _player(),
                                         _player())}
                  for i in range(steps_n)],
        "outcome": outcome, "winner_name": winner_name,
        "turns": turns, "score": score, "seq": 1,
        "recorded_at": recorded_at,
        "meta": {"round": round_no,
                 "agent_a_name": names[0], "agent_b_name": names[1],
                 "class_a_name": classes[0],
                 "class_b_name": classes[1], "featured": featured},
    }


def make_replay_list():
    return [
        make_replay(),
        make_mini_replay("replay_b", -1, "巫師變體", 4, 3,
                         "2026-12-12T09:00:00", 20.0, 2,
                         ("皇家冠軍", "巫師變體"), ("皇家", "巫師")),
        make_mini_replay("replay_c", 0, None, 10, 5,
                         "2026-12-13T15:00:00", 30.0, 3,
                         ("精靈冠軍", "吸血鬼變體"),
                         ("精靈", "吸血鬼")),
    ]


def make_illegal_replay():
    replay = make_replay()
    replay["steps"] = [{
        "index": 0, "turn": 1, "actor": 0, "actor_name": "皇家冠軍",
        "action": 116, "label": "打出：手牌9（非法，未執行）",
        "illegal": True,
        "snapshot": replay["initial"],
    }]
    replay["outcome"] = 0
    replay["winner_name"] = None
    replay["turns"] = 1
    return replay


def make_eval_records_flat():
    return [
        {"time": "2026-12-13T10:00:00", "episodes": 100,
         "vs_old": {"games": 30, "wins": 15, "losses": 15,
                    "draws": 0, "winrate": 0.5},
         "vs_random": {"games": 30, "wins": 27, "losses": 3,
                       "draws": 0, "winrate": 0.9},
         "regression": False},
        {"time": "2026-12-13T11:00:00", "episodes": 200,
         "vs_old": {"games": 30, "wins": 15, "losses": 15,
                    "draws": 0, "winrate": 0.5},
         "vs_random": {"games": 30, "wins": 28, "losses": 2,
                       "draws": 0, "winrate": 0.9333},
         "regression": False},
        {"time": "2026-12-13T12:00:00", "episodes": 300,
         "vs_old": {"games": 30, "wins": 15, "losses": 15,
                    "draws": 0, "winrate": 0.5},
         "vs_random": {"games": 30, "wins": 29, "losses": 1,
                       "draws": 0, "winrate": 0.9667},
         "regression": False},
    ]


def make_eval_records_trend():
    return [
        {"time": "2026-12-13T10:00:00", "episodes": 100,
         "vs_old": {"games": 30, "wins": 12, "losses": 18,
                    "draws": 0, "winrate": 0.4},
         "vs_random": {"games": 30, "wins": 20, "losses": 10,
                       "draws": 0, "winrate": 0.6667},
         "regression": False},
        {"time": "2026-12-13T11:00:00", "episodes": 200,
         "vs_old": {"games": 30, "wins": 15, "losses": 15,
                    "draws": 0, "winrate": 0.5},
         "vs_random": {"games": 30, "wins": 24, "losses": 6,
                       "draws": 0, "winrate": 0.8},
         "regression": False},
        {"time": "2026-12-13T12:00:00", "episodes": 300,
         "vs_old": {"games": 120, "wins": 72, "losses": 48,
                    "draws": 0, "winrate": 0.6},
         "vs_random": {"games": 30, "wins": 28, "losses": 2,
                       "draws": 0, "winrate": 0.9333},
         "regression": False},
        {"time": "2026-12-13T13:00:00", "episodes": 400,
         "vs_old": {"games": 120, "wins": 48, "losses": 72,
                    "draws": 0, "winrate": 0.4},
         "vs_random": {"games": 30, "wins": 25, "losses": 5,
                       "draws": 0, "winrate": 0.8333},
         "regression": True},
    ]


def make_match_records():
    return [
        {"match_id": 1, "result": "win", "final_turn": 8},
        {"match_id": 2, "result": "win", "final_turn": 10},
        {"match_id": 3, "result": "lose", "final_turn": 6},
        {"match_id": 4, "result": "unknown", "final_turn": None},
    ]


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ------------------------------------------------------------------
# 快照護符／紋章（sandbox_replay Step112 A）
# ------------------------------------------------------------------

class TestSnapshotAmuletsEmblems(unittest.TestCase):
    def test_snapshot_amulet_fields(self):
        snap = sr.snapshot_amulet(
            {"card": {"id": "am1", "name": "月影指環"},
             "countdown": 2})
        self.assertEqual(
            (snap["card_id"], snap["name"], snap["countdown"]),
            ("am1", "月影指環", 2))
        # 無倒數護符：countdown 為 None，不捏造 -1
        snap = sr.snapshot_amulet(
            {"card": {"id": "am2", "name": "海賊旗"},
             "countdown": None})
        self.assertIsNone(snap["countdown"])
        self.assertEqual(sr.snapshot_amulet({})["name"], "未知卡")

    def test_snapshot_emblem_fields(self):
        snap = sr.snapshot_emblem(
            {"id": "emblem", "name": "紋章：威武行軍",
             "countdown": 2})
        self.assertEqual(
            (snap["card_id"], snap["name"], snap["countdown"]),
            ("emblem", "紋章：威武行軍", 2))
        # 紋章型法術卡（無 countdown 鍵）：None，不捏造
        snap = sr.snapshot_emblem(
            {"id": "10841130", "name": "掌海精靈"})
        self.assertIsNone(snap["countdown"])
        self.assertEqual(sr.snapshot_emblem({})["name"], "紋章")

    def test_snapshot_env_with_amulets_emblems(self):
        env = types.SimpleNamespace(
            hp=[20, 18], cur_pp=[3, 0], max_pp=[3, 2],
            ep=[2, 2], sep=[2, 2], combo_count=[0, 0],
            earth_sigils=[0, 0], graveyard=[0, 0],
            evidence_count=[0, 0], rally_count=[0, 0],
            fusion_count=[0, 0],
            hands=[[{"id": "x", "name": "火球術", "cost": 2}],
                   []],
            boards=[[types.SimpleNamespace(
                name="我方騎士", card_id="a", atk=3, hp=3, max_hp=3,
                can_attack=True, can_face=True)], []],
            decks=[[], []], turn=3, active=0, done=False,
            winner=-1,
            amulet_entities=[
                [{"card": {"id": "am1", "name": "月影指環"},
                  "countdown": 2}], []],
            emblems=[
                [{"id": "emblem", "name": "紋章：威武行軍",
                  "countdown": 2}], []])
        snap = sr.snapshot_env(env)
        self.assertEqual(
            snap["players"][0]["amulets"][0]["name"], "月影指環")
        self.assertEqual(
            snap["players"][0]["amulets"][0]["countdown"], 2)
        self.assertEqual(
            snap["players"][0]["emblems"][0]["name"],
            "紋章：威武行軍")
        self.assertEqual(
            snap["players"][0]["emblems"][0]["countdown"], 2)
        self.assertEqual(snap["players"][1]["amulets"], [])
        self.assertEqual(snap["players"][1]["emblems"], [])
        json.dumps(snap, ensure_ascii=False)  # JSON 可序列化

    def test_snapshot_env_without_amulets_emblems(self):
        # 舊 env 無此屬性：空列，不崩潰、不補假資料
        env = types.SimpleNamespace(
            hp=[20, 20], cur_pp=[1, 0], max_pp=[1, 0],
            ep=[2, 2], sep=[2, 2], combo_count=[0, 0],
            earth_sigils=[0, 0], graveyard=[0, 0],
            evidence_count=[0, 0], rally_count=[0, 0],
            fusion_count=[0, 0], hands=[[], []], boards=[[], []],
            decks=[[], []], turn=1, active=0, done=False,
            winner=-1)
        snap = sr.snapshot_env(env)
        self.assertEqual(snap["players"][0]["amulets"], [])
        self.assertEqual(snap["players"][0]["emblems"], [])

    def test_format_step_shows_amulets_emblems(self):
        text = sr.format_replay_step(make_replay(), 3)
        self.assertIn("護符：月影指環（倒數 2）", text)
        self.assertIn("紋章：威武行軍（倒數 2）", text)
        # 無倒數紋章：只顯示名稱，不捏造倒數
        text = sr.format_replay_step(make_replay(), -1)
        self.assertIn("紋章：測試", text)
        self.assertNotIn("紋章：測試（倒數", text)

    def test_format_step_old_snapshot_no_fake_lines(self):
        replay = make_replay()
        for player in replay["initial"]["players"]:
            player.pop("amulets", None)
            player.pop("emblems", None)
        for step in replay["steps"]:
            for player in step["snapshot"]["players"]:
                player.pop("amulets", None)
                player.pop("emblems", None)
        text = sr.format_replay_step(replay, 3)
        self.assertNotIn("護符：", text)
        self.assertNotIn("紋章：", text)

    def test_board_view_amulets_emblems(self):
        view = sr.replay_board_view(make_replay(), 3)
        top = view["top"]
        self.assertEqual(top["amulets"][0]["name"], "月影指環")
        self.assertEqual(top["amulets"][0]["countdown"], 2)
        self.assertEqual(top["emblems"][0]["name"],
                         "紋章：威武行軍")
        # 舊快照：空列，不崩潰
        replay = make_replay()
        for player in replay["initial"]["players"]:
            player.pop("amulets", None)
            player.pop("emblems", None)
        view = sr.replay_board_view(replay, -1)
        self.assertEqual(view["bottom"]["amulets"], [])
        self.assertEqual(view["bottom"]["emblems"], [])


# ------------------------------------------------------------------
# 對局清單查詢與篩選
# ------------------------------------------------------------------

class TestFilterReplays(unittest.TestCase):
    def setUp(self):
        self.replays = make_replay_list()

    def test_filter_outcome(self):
        self.assertEqual(
            [r["id"] for r in rq.filter_replays(
                self.replays, outcome=1)], ["replay_a"])
        self.assertEqual(
            [r["id"] for r in rq.filter_replays(
                self.replays, outcome=0)], ["replay_c"])
        self.assertEqual(
            [r["id"] for r in rq.filter_replays(
                self.replays, outcome=-1)], ["replay_b"])

    def test_filter_winner_name(self):
        self.assertEqual(
            [r["id"] for r in rq.filter_replays(
                self.replays, winner_name="巫師變體")],
            ["replay_b"])
        # 和局 winner_name 為 None：以 "和局" 篩不到
        self.assertEqual(rq.filter_replays(
            self.replays, winner_name="和局"), [])

    def test_filter_agent_and_class(self):
        self.assertEqual(
            [r["id"] for r in rq.filter_replays(
                self.replays, agent_name="皇家冠軍")],
            ["replay_a", "replay_b"])
        self.assertEqual(
            [r["id"] for r in rq.filter_replays(
                self.replays, class_name="巫師")],
            ["replay_a", "replay_b"])
        self.assertEqual(
            [r["id"] for r in rq.filter_replays(
                self.replays, class_name="精靈")], ["replay_c"])
        self.assertEqual(rq.filter_replays(
            self.replays, agent_name="不存在的智能體"), [])

    def test_filter_round_featured_turns_score(self):
        self.assertEqual(
            [r["id"] for r in rq.filter_replays(
                self.replays, round_no=2)],
            ["replay_a", "replay_b"])
        self.assertEqual(
            [r["id"] for r in rq.filter_replays(
                self.replays, featured_only=True)], ["replay_a"])
        self.assertEqual(
            [r["id"] for r in rq.filter_replays(
                self.replays, min_turns=6)],
            ["replay_a", "replay_c"])
        self.assertEqual(
            [r["id"] for r in rq.filter_replays(
                self.replays, max_turns=5)], ["replay_b"])
        self.assertEqual(
            [r["id"] for r in rq.filter_replays(
                self.replays, min_turns=5, max_turns=7)],
            ["replay_a"])
        self.assertEqual(
            [r["id"] for r in rq.filter_replays(
                self.replays, min_score=30.0)],
            ["replay_a", "replay_c"])

    def test_filter_date_range(self):
        self.assertEqual(
            [r["id"] for r in rq.filter_replays(
                self.replays, date_from="2026-12-13")],
            ["replay_a", "replay_c"])
        self.assertEqual(
            [r["id"] for r in rq.filter_replays(
                self.replays, date_to="2026-12-12T23:59:59")],
            ["replay_b"])
        self.assertEqual(
            [r["id"] for r in rq.filter_replays(
                self.replays, date_from="2026-12-13T00:00:00",
                date_to="2026-12-13T12:00:00")], ["replay_a"])

    def test_filter_combined_and_no_criteria(self):
        self.assertEqual(
            [r["id"] for r in rq.filter_replays(
                self.replays, outcome=1, featured_only=True)],
            ["replay_a"])
        self.assertEqual(
            [r["id"] for r in rq.filter_replays(
                self.replays, outcome=1, class_name="精靈")], [])
        all_ids = [r["id"] for r in rq.filter_replays(self.replays)]
        self.assertEqual(all_ids, ["replay_a", "replay_b", "replay_c"])

    def test_filter_does_not_mutate_input(self):
        before = [r["id"] for r in self.replays]
        rq.filter_replays(self.replays, outcome=1)
        rq.sort_replays(self.replays, sort_by="score")
        self.assertEqual([r["id"] for r in self.replays], before)


class TestSortFindSummarize(unittest.TestCase):
    def setUp(self):
        self.replays = make_replay_list()

    def test_sort_by_score_recorded_turns(self):
        self.assertEqual(
            [r["id"] for r in rq.sort_replays(
                self.replays, sort_by="score")],
            ["replay_a", "replay_c", "replay_b"])
        self.assertEqual(
            [r["id"] for r in rq.sort_replays(
                self.replays, sort_by="recorded")],
            ["replay_c", "replay_a", "replay_b"])
        self.assertEqual(
            [r["id"] for r in rq.sort_replays(
                self.replays, sort_by="turns")],
            ["replay_c", "replay_a", "replay_b"])
        self.assertEqual(
            [r["id"] for r in rq.sort_replays(
                self.replays, sort_by="turns", reverse=False)],
            ["replay_b", "replay_a", "replay_c"])

    def test_sort_by_steps(self):
        self.assertEqual(
            [r["id"] for r in rq.sort_replays(
                self.replays, sort_by="steps")],
            ["replay_a", "replay_c", "replay_b"])

    def test_find_replay(self):
        found = rq.find_replay(self.replays, "replay_a")
        self.assertIsNotNone(found)
        self.assertEqual(found["winner_name"], "皇家冠軍")
        self.assertIsNone(rq.find_replay(self.replays, "replay_x"))
        self.assertIsNone(rq.find_replay([], "replay_a"))

    def test_summarize_replays(self):
        summary = rq.summarize_replays(self.replays)
        self.assertEqual(summary["total"], 3)
        self.assertEqual(summary["wins_by_name"],
                         {"皇家冠軍": 1, "巫師變體": 1})
        self.assertEqual(summary["draws"], 1)
        self.assertEqual(summary["featured_count"], 1)
        self.assertEqual(summary["rounds"], [2, 3])
        self.assertEqual(summary["avg_turns"], 6.7)
        self.assertEqual(summary["avg_steps"], 4.7)
        self.assertEqual(summary["score_max"], 55.5)
        self.assertEqual(summary["score_min"], 20.0)

    def test_summarize_empty(self):
        summary = rq.summarize_replays([])
        self.assertEqual(summary["total"], 0)
        self.assertIsNone(summary["avg_turns"])
        self.assertIsNone(summary["score_max"])


# ------------------------------------------------------------------
# 逐步狀態還原與跳轉
# ------------------------------------------------------------------

class TestReplayStateAt(unittest.TestCase):
    def test_initial_and_mid(self):
        replay = make_replay()
        state = rq.replay_state_at(replay, -1)
        self.assertFalse(state["empty"])
        self.assertEqual(state["index"], -1)
        self.assertEqual(state["turn"], 1)
        self.assertEqual(state["label"], "開局")
        self.assertFalse(state["finished"])
        self.assertEqual(
            state["snapshot"]["players"][0]["hand_count"], 1)
        mid = rq.replay_state_at(replay, 3)
        self.assertEqual(mid["index"], 3)
        self.assertEqual(mid["turn"], 2)
        self.assertEqual(mid["label"], "進化：敵方守衛")
        self.assertFalse(mid["finished"])
        self.assertEqual(
            mid["snapshot"]["players"][1]["board"][0]["atk"], 3)

    def test_final_and_clamp(self):
        replay = make_replay()
        final = rq.replay_state_at(replay, 5)
        self.assertTrue(final["finished"])
        self.assertEqual(final["snapshot"]["players"][1]["hp"], 0)
        self.assertEqual(rq.replay_state_at(replay, 999)["index"], 5)
        self.assertEqual(rq.replay_state_at(replay, -99)["index"], -1)

    def test_empty_replay(self):
        self.assertTrue(rq.replay_state_at({})["empty"])
        self.assertTrue(rq.replay_state_at(None)["empty"])
        self.assertTrue(
            rq.replay_state_at({"steps": []})["empty"])

    def test_returned_snapshot_is_deep_copy(self):
        replay = make_replay()
        state = rq.replay_state_at(replay, 5)
        state["snapshot"]["players"][1]["hp"] = 99
        state["step"]["label"] = "竄改"
        self.assertEqual(
            replay["steps"][5]["snapshot"]["players"][1]["hp"], 0)
        self.assertEqual(
            replay["steps"][5]["label"],
            "攻擊：便宜從者 → 敵方主戰者")


class TestJumpToTurn(unittest.TestCase):
    def test_jump_exact_and_missing_turn(self):
        replay = make_replay()
        self.assertEqual(rq.jump_to_turn(replay, 1), -1)  # 開局回合
        self.assertEqual(rq.jump_to_turn(replay, 2), 2)
        self.assertEqual(rq.jump_to_turn(replay, 3), 4)
        # 回合 4、5 無步驟：跳到下一個更大回合的第一步
        self.assertEqual(rq.jump_to_turn(replay, 4), 5)
        self.assertEqual(rq.jump_to_turn(replay, 5), 5)
        self.assertEqual(rq.jump_to_turn(replay, 6), 5)
        # 超過最後回合：最後一步；無效輸入：開局
        self.assertEqual(rq.jump_to_turn(replay, 99), 5)
        self.assertEqual(rq.jump_to_turn(replay, 0), -1)
        self.assertIsInstance(rq.jump_to_turn(replay, "x"), int)
        self.assertEqual(rq.jump_to_turn(replay, "x"), -1)
        self.assertEqual(rq.jump_to_turn({"steps": []}, 3), -1)

    def test_replay_turn_map(self):
        mapping = rq.replay_turn_map(make_replay())
        self.assertEqual(mapping, [
            {"turn": 1, "first_index": 0, "last_index": 1,
             "steps": 2},
            {"turn": 2, "first_index": 2, "last_index": 3,
             "steps": 2},
            {"turn": 3, "first_index": 4, "last_index": 4,
             "steps": 1},
            {"turn": 6, "first_index": 5, "last_index": 5,
             "steps": 1},
        ])
        self.assertEqual(rq.replay_turn_map({}), [])
        # 跳轉與狀態還原一致：跳到的步其回合正確
        replay = make_replay()
        index = rq.jump_to_turn(replay, 2)
        self.assertEqual(rq.replay_state_at(replay, index)["turn"], 2)


# ------------------------------------------------------------------
# 關鍵事件時間線
# ------------------------------------------------------------------

class TestEventTimeline(unittest.TestCase):
    def test_action_kinds_present(self):
        timeline = rq.replay_event_timeline(make_replay())
        kinds = [e["kind"] for e in timeline["events"]]
        for kind in ("play", "evolve", "attack_leader",
                     "end_turn", "follower_summoned",
                     "leader_damage", "game_end"):
            self.assertIn(kind, kinds)
        # 超進化不在本局：不應出現，不捏造
        self.assertNotIn("super_evolve", kinds)
        self.assertTrue(timeline["derived_only"])
        self.assertEqual(timeline["total_steps"], 6)

    def test_event_counts_and_order(self):
        timeline = rq.replay_event_timeline(make_replay())
        events = timeline["events"]
        # step0: play+summoned；step1: end_turn；step2: play+summoned；
        # step3: evolve；step4: attack_leader+damage；
        # step5: attack_leader+damage；game_end
        self.assertEqual(len(events), 11)
        self.assertEqual(events[0]["kind"], "play")
        self.assertEqual(events[0]["step_index"], 0)
        self.assertEqual(events[1]["kind"], "follower_summoned")
        self.assertEqual(events[1]["player"], 0)
        self.assertEqual(events[5]["kind"], "evolve")
        self.assertEqual(events[5]["step_index"], 3)
        self.assertEqual(events[-1]["kind"], "game_end")
        self.assertEqual(events[-1]["extra"]["winner_name"],
                         "皇家冠軍")
        self.assertTrue(events[-1]["extra"]["lethal"])

    def test_leader_damage_details(self):
        timeline = rq.replay_event_timeline(make_replay())
        damages = [e for e in timeline["events"]
                   if e["kind"] == "leader_damage"]
        self.assertEqual(len(damages), 2)
        self.assertEqual(
            (damages[0]["player"], damages[0]["delta"],
             damages[0]["extra"]["hp_from"],
             damages[0]["extra"]["hp_to"]), (1, -2, 20, 18))
        self.assertEqual(
            (damages[1]["player"], damages[1]["delta"],
             damages[1]["extra"]["hp_from"],
             damages[1]["extra"]["hp_to"]), (1, -18, 18, 0))
        self.assertIn("血量 20→18", damages[0]["text"])

    def test_illegal_event(self):
        timeline = rq.replay_event_timeline(make_illegal_replay())
        kinds = [e["kind"] for e in timeline["events"]]
        self.assertIn("illegal", kinds)
        illegal = [e for e in timeline["events"]
                   if e["kind"] == "illegal"][0]
        self.assertTrue(illegal["extra"]["illegal"])
        self.assertEqual(illegal["step_index"], 0)
        # 無勝者、無血量歸零：不應有 game_end
        self.assertNotIn("game_end", kinds)

    def test_unrecorded_kinds_documented(self):
        kinds = rq.unrecorded_event_kinds()
        for kind in ("crest_trigger", "last_words",
                     "fanfare_chain", "amulet_trigger",
                     "damage_source"):
            self.assertIn(kind, kinds)
        timeline = rq.replay_event_timeline(make_replay())
        self.assertEqual(timeline["unrecorded_kinds"], kinds)
        # 時間線文字版明示未記錄種類，不假裝完整
        text = rq.format_event_timeline(timeline)
        self.assertIn("關鍵事件時間線（11 則", text)
        self.assertIn("未記錄（儲存格式無此欄位", text)
        self.assertIn("crest_trigger", text)
        self.assertEqual(
            rq.format_event_timeline({"events": []}),
            "尚無事件：回放無步驟紀錄。")


# ------------------------------------------------------------------
# 訓練成果檢核（train_eval / match_log）
# ------------------------------------------------------------------

class TestEvalTrend(unittest.TestCase):
    def test_eval_points_fields(self):
        points = rq.eval_points(make_eval_records_trend())
        self.assertEqual(len(points), 4)
        self.assertEqual(
            (points[0]["episodes"], points[0]["vs_old"],
             points[0]["vs_random"], points[0]["games"],
             points[0]["decision"]),
            (100, 0.4, 0.6667, 30, "extend"))
        self.assertEqual(points[2]["decision"], "pass")
        self.assertEqual(points[3]["decision"], "regression")
        self.assertTrue(points[3]["regression"])

    def test_regression_decision_mirror_edges(self):
        self.assertEqual(rq.regression_decision_mirror(None),
                         "unknown")
        self.assertEqual(rq.regression_decision_mirror({}),
                         "unknown")
        self.assertEqual(rq.regression_decision_mirror(
            {"games": 0, "winrate": 0.5}), "unknown")
        # 30 局 45% 恰好通過；119 局 44% 待加跑
        self.assertEqual(rq.regression_decision_mirror(
            {"games": 30, "winrate": 0.45}), "pass")
        self.assertEqual(rq.regression_decision_mirror(
            {"games": 119, "winrate": 0.44}), "extend")
        # 120 局 43% 恰好通過、42% 退步
        self.assertEqual(rq.regression_decision_mirror(
            {"games": 120, "winrate": 0.43}), "pass")
        self.assertEqual(rq.regression_decision_mirror(
            {"games": 120, "winrate": 0.42}), "regression")

    def test_detect_flat_winrate_pinned_at_half(self):
        result = rq.detect_flat_winrate(make_eval_records_flat())
        self.assertTrue(result["flat"])
        self.assertEqual(result["value"], 0.5)
        self.assertEqual(result["points"], 3)
        self.assertTrue(result["pinned_at_half"])

    def test_detect_flat_winrate_not_flat_and_edges(self):
        result = rq.detect_flat_winrate(make_eval_records_trend())
        self.assertFalse(result["flat"])
        self.assertIsNone(result["value"])
        self.assertEqual(result["points"], 4)
        self.assertFalse(result["pinned_at_half"])
        self.assertFalse(rq.detect_flat_winrate([])["flat"])
        single = rq.detect_flat_winrate(
            make_eval_records_flat()[:1])
        self.assertFalse(single["flat"])
        self.assertEqual(single["points"], 1)
        self.assertEqual(single["value"], 0.5)

    def test_eval_summary_trend(self):
        summary = rq.eval_summary(make_eval_records_trend())
        self.assertEqual(summary["points"], 4)
        self.assertEqual(summary["first_vs_old"], 0.4)
        self.assertEqual(summary["latest_vs_old"], 0.4)
        self.assertEqual(summary["best_vs_old"], 0.6)
        self.assertEqual(summary["worst_vs_old"], 0.4)
        self.assertEqual(summary["delta_vs_old"], 0.0)
        self.assertEqual(summary["regressions"], 1)
        self.assertFalse(summary["flat_winrate"]["flat"])
        # loss 缺口：明確不可用，不以勝率冒充
        self.assertFalse(summary["loss_available"])
        self.assertIn("無 loss 欄位", summary["loss_note"])

    def test_eval_summary_flat(self):
        summary = rq.eval_summary(make_eval_records_flat())
        self.assertEqual(summary["delta_vs_old"], 0.0)
        self.assertTrue(
            summary["flat_winrate"]["pinned_at_half"])
        self.assertEqual(summary["regressions"], 0)

    def test_eval_summary_empty(self):
        summary = rq.eval_summary([])
        self.assertEqual(summary["points"], 0)
        self.assertIsNone(summary["first_vs_old"])
        self.assertIsNone(summary["delta_vs_old"])
        self.assertFalse(summary["loss_available"])

    def test_match_winrate_summary(self):
        summary = rq.match_winrate_summary(make_match_records())
        self.assertEqual(
            (summary["total"], summary["win"], summary["lose"],
             summary["unknown"]),
            (4, 2, 1, 1))
        self.assertEqual(summary["winrate"], 0.6667)
        self.assertEqual(summary["avg_final_turn"], 8.0)
        empty = rq.match_winrate_summary([])
        self.assertIsNone(empty["winrate"])
        self.assertIsNone(empty["avg_final_turn"])
        # 只有未判定局：勝率 None，不臆測
        unknown_only = rq.match_winrate_summary(
            [{"match_id": 9, "result": "unknown",
              "final_turn": 5}])
        self.assertIsNone(unknown_only["winrate"])

    def test_training_progress_summary(self):
        summary = rq.training_progress_summary(
            make_eval_records_trend(), make_match_records())
        self.assertEqual(summary["eval"]["points"], 4)
        self.assertEqual(summary["match"]["winrate"], 0.6667)
        self.assertFalse(summary["loss_available"])
        self.assertIn("loss", summary["loss_note"])


# ------------------------------------------------------------------
# JSONL 唯讀載入
# ------------------------------------------------------------------

class TestLoadJsonl(unittest.TestCase):
    def _write_jsonl(self, directory, name, lines):
        path = os.path.join(directory, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        return path

    def test_load_eval_records_skips_bad_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_jsonl(tmp, "train_eval.jsonl", [
                json.dumps({"episodes": 100, "vs_old": {
                    "games": 30, "winrate": 0.5}}, ensure_ascii=False),
                "{損壞行",
                "",
                json.dumps({"episodes": 200, "vs_old": {
                    "games": 30, "winrate": 0.6}}, ensure_ascii=False),
                "[1, 2, 3]",  # 非 dict 行亦計壞行
            ])
            records, bad = rq.load_eval_records(path=path)
            self.assertEqual(len(records), 2)
            self.assertEqual(bad, 2)
            self.assertEqual(records[1]["episodes"], 200)

    def test_load_match_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_jsonl(tmp, "match_log.jsonl", [
                json.dumps({"match_id": 1, "result": "win",
                            "final_turn": 8}, ensure_ascii=False),
                json.dumps({"match_id": 2, "result": "lose",
                            "final_turn": 6}, ensure_ascii=False),
            ])
            records, bad = rq.load_match_records(path=path)
            self.assertEqual(len(records), 2)
            self.assertEqual(bad, 0)
            summary = rq.match_winrate_summary(records)
            self.assertEqual(summary["winrate"], 0.5)

    def test_load_missing_file(self):
        records, bad = rq.load_eval_records(
            path="/nonexistent_dir_xyz/train_eval.jsonl")
        self.assertEqual((records, bad), ([], 0))
        records, bad = rq.load_match_records(
            path="/nonexistent_dir_xyz/match_log.jsonl")
        self.assertEqual((records, bad), ([], 0))


# ------------------------------------------------------------------
# 匯出單局紀錄
# ------------------------------------------------------------------

class TestExportReplay(unittest.TestCase):
    def test_export_replay_json_roundtrip(self):
        replay = make_replay()
        text = rq.export_replay_json(replay)
        restored = json.loads(text)
        self.assertEqual(restored, replay)
        self.assertIn("皇家冠軍", text)

    def test_export_replays_index(self):
        index = rq.export_replays_index(make_replay_list())
        self.assertEqual(len(index), 3)
        self.assertEqual(index[0]["id"], "replay_a")
        self.assertIn("皇家冠軍", index[0]["label"])
        self.assertIsInstance(index[0]["steps"], int)
        # 索引不含逐步快照（輕量）
        self.assertNotIn("initial", index[0])
        self.assertEqual(rq.export_replays_index([]), [])

    def test_export_replay_text(self):
        text = rq.export_replay_text(make_replay())
        self.assertIn("皇家冠軍 vs 巫師變體", text)
        self.assertIn("開局", text)
        self.assertIn("第 1/6 步", text)
        self.assertIn("第 6/6 步", text)
        self.assertIn("對局結束：勝者 皇家冠軍", text)
        self.assertIn("關鍵事件時間線", text)
        self.assertIn("未記錄（儲存格式無此欄位", text)

    def test_write_replay_export_json_and_text(self):
        replay = make_replay()
        with tempfile.TemporaryDirectory() as tmp:
            json_path = rq.write_replay_export(
                replay, os.path.join(tmp, "sub", "game.json"))
            self.assertEqual(
                json.load(open(json_path, encoding="utf-8")),
                replay)
            text_path = rq.write_replay_export(
                replay, os.path.join(tmp, "game.txt"), fmt="text")
            content = open(text_path, encoding="utf-8").read()
            self.assertIn("皇家冠軍 vs 巫師變體", content)
            with self.assertRaises(ValueError):
                rq.write_replay_export(replay, os.path.join(
                    tmp, "game.bin"), fmt="bin")

    def test_write_export_does_not_touch_source(self):
        replay = make_replay()
        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, "sandbox_replays.json")
            with open(source, "w", encoding="utf-8") as f:
                json.dump({"version": 1, "replays": [replay]}, f,
                          ensure_ascii=False)
            before = _sha256(source)
            rq.write_replay_export(
                replay, os.path.join(tmp, "out.json"))
            self.assertEqual(_sha256(source), before)


# ------------------------------------------------------------------
# 唯讀性：來源訓練紀錄檔位元組不被改動
# ------------------------------------------------------------------

class TestReadOnly(unittest.TestCase):
    def test_read_functions_leave_files_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_path = os.path.join(tmp, "train_eval.jsonl")
            match_path = os.path.join(tmp, "match_log.jsonl")
            for path, records in (
                    (eval_path, make_eval_records_trend()),
                    (match_path, make_match_records())):
                with open(path, "w", encoding="utf-8") as f:
                    for rec in records:
                        f.write(json.dumps(rec, ensure_ascii=False)
                                + "\n")
            before = {p: _sha256(p)
                      for p in (eval_path, match_path)}
            eval_records, _ = rq.load_eval_records(path=eval_path)
            match_records, _ = rq.load_match_records(path=match_path)
            rq.eval_summary(eval_records)
            rq.detect_flat_winrate(eval_records)
            rq.match_winrate_summary(match_records)
            rq.training_progress_summary(eval_records, match_records)
            rq.eval_points(eval_records)
            for path in (eval_path, match_path):
                self.assertEqual(_sha256(path), before[path])

    def test_query_functions_do_not_mutate_replays(self):
        replays = make_replay_list()
        snapshot_before = json.dumps(replays, ensure_ascii=False,
                                     sort_keys=True)
        rq.filter_replays(replays, outcome=1)
        rq.sort_replays(replays, sort_by="score")
        rq.summarize_replays(replays)
        rq.replay_event_timeline(replays[0])
        rq.replay_turn_map(replays[0])
        rq.jump_to_turn(replays[0], 3)
        rq.export_replay_json(replays[0])
        rq.export_replay_text(replays[0])
        rq.export_replays_index(replays)
        self.assertEqual(
            json.dumps(replays, ensure_ascii=False, sort_keys=True),
            snapshot_before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
