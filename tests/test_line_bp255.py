"""線BP255：回放動畫影格/變化行完整性。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(n, types.ModuleType(n))
pil = types.ModuleType("PIL"); pil.Image = types.ModuleType("PIL.Image")
pil.Image.Image = type("Image", (), {})
sys.modules.setdefault("PIL", pil); sys.modules.setdefault("PIL.Image", pil.Image)
import sandbox_replay as sr

def P(**kw):
    d = dict(hp=20, hand=[], board=[], amulets=[], emblems=[],
             deck_count=30, graveyard=0, evidence=0)
    d.update(kw); return d
def S(p0, p1=None): return {"players": [p0, p1 or P()]}
def R(before, after, action=158, **step):
    return {"initial": before, "steps": [
        dict(actor=0, action=action, snapshot=after, **step)]}

class TestHighlightKinds(unittest.TestCase):
    def test_engage_fusion_reserved_unknown(self):
        before = S(P(board=[{"name": "F"}],
                     amulets=[{"name": "神域的物證"}]))
        f = sr.animation_frames(R(before, before, 160), 0)
        self.assertEqual(f[0]["kind"], "engage")
        self.assertEqual(f[0]["highlight"]["source"],
                         {"zone": "board", "player": 0, "index": 0})
        f = sr.animation_frames(R(before, before, 161), 0)
        self.assertEqual(f[0]["highlight"]["source"],
                         {"zone": "amulet", "player": 0, "index": 0})
        f = sr.animation_frames(R(before, before, 165 + 2 * 9 + 3), 0)
        self.assertEqual(f[0]["kind"], "fusion")
        self.assertEqual(f[0]["highlight"]["source"]["index"], 2)
        self.assertEqual(f[0]["highlight"]["target"]["index"], 3)
        for action, kind in ((157, "extra_pp"), (158, "end_turn"),
                             (159, "reserved"), (246, "unknown")):
            f = sr.animation_frames(R(before, before, action), 0)
            self.assertEqual(f[0]["kind"], kind, action)

class TestBoardChanges(unittest.TestCase):
    def test_shift_still_reports_changed(self):
        b = S(P(board=[{"name": "A", "atk": 1, "hp": 1, "keywords": []},
                       {"name": "B", "atk": 2, "hp": 2, "keywords": []}],
                amulets=[{"name": "X", "countdown": 1},
                         {"name": "Y", "countdown": 3}]))
        a = S(P(board=[{"name": "B", "atk": 2, "hp": 1, "keywords": []}],
                amulets=[{"name": "Y", "countdown": 2}]))
        texts = [c["text"] for c in sr.board_changes(b, a)]
        self.assertIn("B 2/2→2/1", texts)
        self.assertIn("Y 倒數 3→2", texts)
    def test_keyword_only_and_max_hp_change(self):
        b = S(P(board=[{"name": "A", "atk": 1, "hp": 1, "max_hp": 1,
                        "keywords": []}]))
        a = S(P(board=[{"name": "A", "atk": 1, "hp": 1, "max_hp": 3,
                        "keywords": ["守護"]}]))
        changes = sr.board_changes(b, a)
        self.assertEqual([c["kind"] for c in changes], ["changed"])
        self.assertIn("守護", changes[0]["text"])
    def test_hand_cost_change_not_banish_plus_add(self):
        b = S(P(hand=[{"name": "A", "cost": 5}]))
        a = S(P(hand=[{"name": "A", "cost": 2}]))
        changes = sr.board_changes(b, a)
        self.assertEqual([(c["kind"], c["text"]) for c in changes],
                         [("cost_changed", "費用變化：A 5費→2費")])
        # 同名新卡加入（原卡保留）仍是 added，非費用變化
        a2 = S(P(hand=[{"name": "A", "cost": 2},
                       {"name": "A", "cost": 5}]))
        kinds = [c["kind"] for c in sr.board_changes(b, a2)]
        self.assertEqual(kinds, ["added"])
    def test_banner_truncation_and_impact_overflow(self):
        board = [{"name": f"F{i}", "atk": 1, "hp": 1, "keywords": []}
                 for i in range(5)]
        b, a = S(P()), S(P(board=board), P(hp=19))
        frames = sr.animation_frames(
            R(b, a, 0, vanished=[{"player": 0, "name": "V",
                                  "via": "召喚"}]), 0)
        change = next(f for f in frames if f["phase"] == "change")
        self.assertIn("另1項", change["banner"])
        destroy = next(f for f in frames
                       if f["phase"] == "destroy")
        self.assertIn("滿場消失：V", destroy["banner"])
        impact = next(f for f in frames if f["phase"] == "impact")
        self.assertIn("overflow_vanished",
                      [c["kind"] for c in impact["changes"]])

if __name__ == "__main__":
    unittest.main()
