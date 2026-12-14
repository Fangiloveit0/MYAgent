# -*- coding: utf-8 -*-
"""Step160：回放選取已匯入牌組配相近段位＋場面/抽牌動畫。

- similar_cr_candidates 窗寬放寬、排除同指紋；隨機挑選
  只落在相近段位候選內。
- run_showcase_game(selected_deck=...) 以選取牌組對隨機
  相近 CR 對手推演、回放 meta 帶 match、不改沙盒狀態；
  選取牌組無 CR 紀錄明示段位未知以中位配對；非 40 張
  明示失敗。
- board_changes/animation_frames：進場/離場/攻防變化/
  護符/抽牌（牌庫減少量內）vs 加入手牌，change/draw
  影格與橫幅；無變化維持既有影格序列。
- control_panel：已匯入牌組清單（只列 user 40 張）、
  UI 接線原始碼檢查。
"""
import copy
import json
import os
import random
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_pil = types.ModuleType("PIL")
_pil.Image = types.ModuleType("PIL.Image")
_pil.Image.Image = type("Image", (), {})
sys.modules.setdefault("PIL", _pil)
sys.modules.setdefault("PIL.Image", _pil.Image)

import ladder_sandbox as ls  # noqa: E402
import sandbox_replay as sr  # noqa: E402
from test_step61 import make_db_and_pool  # noqa: E402


def _state_with_crs(crs):
    agents = []
    for i, cr in enumerate(crs):
        agents.append({
            "id": f"agent_{i:04d}", "name": f"AI{i}",
            "class_id": 1 + i % 7, "cr": float(cr),
            "deck_ids": [str(i)] * 40,
            "fingerprint": ls.deck_fingerprint([str(i)] * 40),
            "games": 0, "wins": 0, "losses": 0, "draws": 0,
            "status": "active"})
    return {"agents": agents, "round": 1}


class TestSimilarCr(unittest.TestCase):
    def test_window_and_exclude_self(self):
        state = _state_with_crs([1000, 1450, 1500, 1550, 2000])
        cands, width = ls.similar_cr_candidates(state, 1500)
        self.assertEqual(width, 100.0)
        self.assertEqual([a["cr"] for a in cands],
                         [1450.0, 1500.0, 1550.0])
        fp = state["agents"][2]["fingerprint"]
        cands, width = ls.similar_cr_candidates(
            state, 1500, exclude_fingerprint=fp)
        self.assertNotIn(fp, [a["fingerprint"] for a in cands])
        # 候選不足放寬窗寬
        cands, width = ls.similar_cr_candidates(state, 1000)
        self.assertGreater(width, 100.0)
        self.assertGreaterEqual(len(cands), 3)

    def test_random_pick_within_candidates(self):
        state = _state_with_crs([1000, 1450, 1500, 1550, 2000])
        for seed in range(20):
            agent, width, count = \
                ls.pick_random_similar_cr_opponent(
                    state, 1500, rng=random.Random(seed))
            self.assertIn(agent["cr"], (1450.0, 1500.0, 1550.0))
            self.assertEqual(count, 3)


class TestSelectedDeckShowcase(unittest.TestCase):
    def _setup(self):
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, agents_per_class=2,
            rng=random.Random(1))
        for i, agent in enumerate(state["agents"]):
            agent["cr"] = 1200.0 + i * 50
        return db, pool, state

    def test_selected_deck_matches_similar_cr(self):
        db, pool, state = self._setup()
        # 選取牌組 = 某 agent 同套（有 CR 紀錄）
        target = state["agents"][5]
        selected = {"name": "我的匯入牌組",
                    "deck_ids": list(target["deck_ids"]),
                    "class_id": target["class_id"]}
        before = copy.deepcopy(state)
        with tempfile.TemporaryDirectory() as tmp:
            result = ls.run_showcase_game(
                db=db, state=state, base_dir=tmp, seed=7,
                selected_deck=selected)
        self.assertTrue(result["ok"], result)
        match = result["match"]
        self.assertTrue(match["selected_cr_known"])
        self.assertEqual(match["target_cr"], target["cr"])
        self.assertLessEqual(match["cr_diff"], match["window"])
        self.assertNotEqual(result["agent_b"]["fingerprint"],
                            target["fingerprint"])
        self.assertEqual(result["agent_a"]["name"], "我的匯入牌組")
        self.assertTrue(result["replay"]["steps"])
        self.assertIn("相近段位", result["text"])
        self.assertEqual(state, before)

    def test_selected_deck_unknown_cr_honest(self):
        db, pool, state = self._setup()
        ids = [f"1{i:04d}" for i in range(30, 44) for _ in range(3)][:40]
        selected = {"name": "新匯入", "deck_ids": ids, "class_id": 1}
        with tempfile.TemporaryDirectory() as tmp:
            result = ls.run_showcase_game(
                db=db, state=state, base_dir=tmp, seed=3,
                selected_deck=selected)
        self.assertTrue(result["ok"], result)
        self.assertFalse(result["match"]["selected_cr_known"])
        self.assertIn("段位未知", result["text"])

    def test_selected_deck_not_40_fails_honestly(self):
        db, pool, state = self._setup()
        result = ls.run_showcase_game(
            db=db, state=state, seed=1,
            selected_deck={"name": "半套", "deck_ids": ["1"] * 10})
        self.assertFalse(result["ok"])
        self.assertIn("40 張", result["error"])


def _player(board=(), hand=(), amulets=(), deck=30, hp=20):
    return {"hp": hp, "cur_pp": 5, "max_pp": 5, "ep": 2, "sep": 2,
            "hand": list(hand), "hand_count": len(hand),
            "board": list(board), "amulets": list(amulets),
            "deck_count": deck, "graveyard": 0, "combo": 0,
            "earth_sigils": 0, "evidence": 0, "rally": 0,
            "fusion": 0}


def _follower(name, atk=2, hp=2, keywords=()):
    return {"name": name, "atk": atk, "hp": hp, "max_hp": hp,
            "keywords": list(keywords), "can_attack": False,
            "can_face": False}


def _snap(p0, p1=None):
    return {"turn": 5, "active": 0, "done": False, "winner": -1,
            "players": [p0, p1 or _player()]}


class TestBoardChangesAnimation(unittest.TestCase):
    def test_entered_changed_left_and_draw(self):
        before = _snap(_player(
            board=[_follower("甲"), _follower("乙")],
            hand=[{"name": "手牌A", "cost": 1}], deck=30))
        after = _snap(_player(
            board=[_follower("甲", atk=4, hp=1),
                   _follower("丙", atk=3, hp=3)],
            hand=[{"name": "手牌A", "cost": 1},
                  {"name": "抽到的牌", "cost": 2},
                  {"name": "生成的牌", "cost": 0}],
            amulets=[{"name": "神域的物證", "countdown": None}],
            deck=29))
        changes = sr.board_changes(before, after)
        kinds = {(c["zone"], c["kind"], c["name"]) for c in changes}
        self.assertIn(("board", "entered", "丙"), kinds)
        self.assertIn(("board", "left", "乙"), kinds)
        self.assertIn(("board", "changed", "甲"), kinds)
        self.assertIn(("amulet", "entered", "神域的物證"), kinds)
        # 牌庫只少 1：第一張新手牌=抽牌，第二張=加入手牌
        self.assertIn(("hand", "drawn", "抽到的牌"), kinds)
        self.assertIn(("hand", "added", "生成的牌"), kinds)

    def test_animation_frames_change_and_draw_phases(self):
        before = _snap(_player(deck=30))
        after = _snap(_player(
            board=[_follower("丙")],
            hand=[{"name": "抽到的牌", "cost": 2}], deck=29))
        replay = {"player_names": ["我方", "對手"],
                  "a_is_first": True, "initial": before,
                  "steps": [{"actor": 0, "actor_name": "我方",
                             "action": 158, "label": "結束回合",
                             "turn": 5, "snapshot": after}],
                  "turns": 5, "winner_name": "我方"}
        frames = sr.animation_frames(replay, 0)
        phases = [f["phase"] for f in frames]
        self.assertEqual(phases, ["highlight", "change", "draw",
                                  "settle"])
        change_frame = frames[1]
        self.assertIn("場面變化", change_frame["banner"])
        self.assertIn("進場：丙", change_frame["banner"])
        draw_frame = frames[2]
        self.assertIn("抽牌：抽到的牌", draw_frame["banner"])
        self.assertEqual(draw_frame["drawn"][0]["name"], "抽到的牌")
        self.assertEqual(draw_frame["drawn"][0]["index"], 0)

    def test_no_change_keeps_legacy_phases(self):
        snap = _snap(_player())
        replay = {"player_names": ["我方", "對手"],
                  "a_is_first": True, "initial": snap,
                  "steps": [{"actor": 0, "actor_name": "我方",
                             "action": 158, "label": "結束回合",
                             "turn": 5, "snapshot": snap}],
                  "turns": 5, "winner_name": "我方"}
        phases = [f["phase"] for f in sr.animation_frames(replay, 0)]
        self.assertEqual(phases, ["highlight", "settle"])


class TestControlPanelWiring(unittest.TestCase):
    def test_imported_deck_list_and_ui_source(self):
        # 先裝 Qt stub 再 import，避免污染後續 UI 測試模組快取
        import test_step62 as t62
        cp = t62._install_qt_stubs()
        with tempfile.TemporaryDirectory() as tmp:
            decks_dir = os.path.join(tmp, "data", "decks")
            os.makedirs(decks_dir)
            with open(os.path.join(decks_dir, "mine.json"), "w",
                      encoding="utf-8") as fh:
                json.dump({"name": "我的牌組",
                           "deck_ids": ["100001"] * 40}, fh)
            with open(os.path.join(decks_dir, "half.json"), "w",
                      encoding="utf-8") as fh:
                json.dump({"name": "半套",
                           "deck_ids": ["100001"] * 10}, fh)
            entries = cp.list_imported_decks_for_replay(tmp)
            self.assertEqual([e["name"] for e in entries],
                             ["我的牌組"])
            self.assertEqual(
                cp.list_imported_decks_for_replay(
                    os.path.join(tmp, "empty")), [])
        source = open(os.path.join(
            SRC, "control_panel.py"), encoding="utf-8").read()
        for needle in ("用此牌組配對相近段位推演",
                       "_on_sandbox_deck_showcase",
                       "_refresh_replay_deck_selector",
                       "followerCardChanged", "handCardDrawn",
                       "amuletCardChanged",
                       "尚無已匯入牌組"):
            self.assertIn(needle, source)


if __name__ == "__main__":
    unittest.main()
