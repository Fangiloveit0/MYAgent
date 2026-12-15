# -*- coding: utf-8 -*-
"""線H254：回放變化行護符/紋章/證據呈現。

此前 _delta_lines 只報血量/PP/手牌/牌庫/場面隻數，
board_changes 動畫變化缺紋章增減與證據數變化。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import sandbox_replay as sr  # noqa


def _player(amulets=(), emblems=(), evidence=0):
    return {"hp": 20, "cur_pp": 2, "max_pp": 2, "ep": 0, "sep": 0,
            "hand": [], "hand_count": 0, "board": [],
            "amulets": list(amulets), "emblems": list(emblems),
            "deck_count": 30, "graveyard": 0, "combo": 0,
            "earth_sigils": 0, "evidence": evidence, "rally": 0,
            "fusion": 0, "mulligan": {}}


def _snap(p0, p1=None):
    return {"turn": 3, "active": 0, "done": False,
            "players": [p0, p1 or _player()]}


REPLAY = {"player_names": ["我方", "敵方"]}


class TestDeltaLines(unittest.TestCase):
    def test_amulet_emblem_evidence_changes(self):
        before = _snap(_player(
            amulets=[{"name": "月影指環", "countdown": 2},
                     {"name": "神域的物證", "countdown": None}],
            emblems=[{"name": "紋章：紋章：扭轉厄運", "countdown": 3}],
            evidence=1))
        after = _snap(_player(
            amulets=[{"name": "神域的物證", "countdown": None},
                     {"name": "新護符", "countdown": 4}],
            emblems=[{"name": "紋章：扭轉厄運", "countdown": 2},
                     {"name": "紋章：威武行軍", "countdown": None}],
            evidence=3))
        lines = sr._delta_lines(REPLAY, before, after)
        self.assertEqual(len(lines), 1)
        text = lines[0]
        self.assertIn("我方護符進場：新護符", text)
        self.assertIn("我方護符消失：月影指環", text)
        self.assertIn("我方紋章進場：威武行軍", text)
        self.assertIn("扭轉厄運 倒數 3→2", text)
        self.assertNotIn("紋章：紋章", text)
        self.assertIn("我方證據 1→3", text)

    def test_emblem_left_and_no_change(self):
        before = _snap(_player(
            emblems=[{"name": "紋章：焦灰", "countdown": None}]))
        after = _snap(_player())
        text = sr._delta_lines(REPLAY, before, after)[0]
        self.assertIn("我方紋章消失：焦灰", text)
        self.assertEqual(sr._delta_lines(REPLAY, after, after), [])

    def test_countdown_pairing_not_index(self):
        # 前方護符消失造成位移，後方同名倒數仍正確配對
        before = _snap(_player(amulets=[
            {"name": "甲護符", "countdown": None},
            {"name": "月影指環", "countdown": 2}]))
        after = _snap(_player(amulets=[
            {"name": "月影指環", "countdown": 1}]))
        text = sr._delta_lines(REPLAY, before, after)[0]
        self.assertIn("護符消失：甲護符", text)
        self.assertIn("月影指環 倒數 2→1", text)


class TestBoardChanges(unittest.TestCase):
    def test_emblem_and_evidence_changes(self):
        before = _snap(_player(
            emblems=[{"name": "紋章：紋章：焦灰", "countdown": 2}],
            evidence=2))
        after = _snap(_player(
            emblems=[{"name": "紋章：焦灰", "countdown": 1},
                     {"name": "紋章：威武行軍", "countdown": None}],
            evidence=1))
        changes = sr.board_changes(before, after)
        kinds = {(c["zone"], c["kind"], c["name"]) for c in changes}
        self.assertIn(("emblem", "entered", "威武行軍"), kinds)
        self.assertIn(("emblem", "changed", "焦灰"), kinds)
        self.assertIn(("counter", "evidence_changed", "證據"), kinds)
        texts = [c["text"] for c in changes]
        self.assertIn("紋章進場：威武行軍", texts)
        self.assertIn("紋章：焦灰 倒數 2→1", texts)
        self.assertIn("證據 2→1", texts)
        self.assertFalse(any("紋章：紋章" in t for t in texts))

    def test_emblem_left(self):
        before = _snap(_player(
            emblems=[{"name": "紋章：焦灰", "countdown": 1}]))
        after = _snap(_player())
        changes = sr.board_changes(before, after)
        self.assertIn(("emblem", "left", "焦灰"),
                      {(c["zone"], c["kind"], c["name"])
                       for c in changes})


if __name__ == "__main__":
    unittest.main()
