"""線MD255 回放長動畫與連接線。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(n, types.ModuleType(n))
import sandbox_replay as sr


def player(hp=20, board=(), hand=(), deck=30, grave=0):
    return {"hp": hp, "cur_pp": 5, "max_pp": 5, "ep": 2,
            "sep": 2, "hand": list(hand), "hand_count": len(hand),
            "board": list(board), "amulets": [], "emblems": [],
            "deck_count": deck, "graveyard": grave, "combo": 0,
            "earth_sigils": 0, "evidence": 0, "rally": 0,
            "fusion": 0}


def snap(p0=None, p1=None):
    return {"turn": 5, "active": 0, "done": False, "winner": -1,
            "players": [p0 or player(), p1 or player()]}


def replay(before, after, action, label="動作"):
    return {"player_names": ["我方", "對手"], "a_is_first": True,
            "initial": before, "turns": 5, "winner_name": "我方",
            "steps": [{"actor": 0, "actor_name": "我方",
                       "action": action, "label": label,
                       "turn": 5, "snapshot": after}]}


def follower(name, atk=3, hp=3):
    return {"name": name, "atk": atk, "hp": hp, "max_hp": hp,
            "keywords": []}


class TestLongAnimation(unittest.TestCase):
    def test_attack_follower_link_and_long(self):
        before = snap(player(board=[follower("甲")]),
                      player(board=[follower("乙")]))
        after = snap(player(board=[follower("甲", hp=0)]),
                     player(board=[]))
        frames = sr.animation_frames(
            replay(before, after, 127 + 1), 0)
        self.assertGreaterEqual(frames[0]["duration_ms"], 1000)
        self.assertIn("甲", frames[0]["link"]["text"])
        self.assertIn("乙", frames[0]["link"]["text"])
        self.assertIn("▶", frames[0]["link"]["text"])
        phases = [f["phase"] for f in frames]
        self.assertIn("destroy", phases)
        destroy = frames[phases.index("destroy")]
        self.assertGreaterEqual(destroy["duration_ms"], 1200)

    def test_attack_leader_link(self):
        before = snap(player(board=[follower("甲")]))
        after = snap(player(board=[follower("甲")]),
                     player(hp=16))
        frames = sr.animation_frames(
            replay(before, after, 127), 0)
        self.assertEqual(frames[0]["link"]["to"]["zone"],
                         "leader")
        self.assertIn("對手", frames[0]["link"]["text"])
        impact = [f for f in frames
                  if f["phase"] == "impact"][0]
        self.assertIn("傷害", impact["banner"])
        self.assertGreaterEqual(impact["duration_ms"], 1000)

    def test_draw_and_cost_long(self):
        before = snap(player(hand=[{"name": "貴牌", "cost": 8}],
                             deck=30))
        after = snap(player(
            hand=[{"name": "貴牌", "cost": 8,
                   "effective_cost": 2},
                  {"name": "新牌", "cost": 1}], deck=29))
        frames = sr.animation_frames(
            replay(before, after, 158), 0)
        phases = [f["phase"] for f in frames]
        self.assertIn("cost", phases)
        self.assertIn("draw", phases)
        for f in frames:
            if f["phase"] in ("cost", "draw"):
                self.assertGreaterEqual(f["duration_ms"], 1000)

    def test_key_action_banners(self):
        cases = [(0, "打出：甲", "出牌"),
                 (0, "打出：甲（爆能強化1，總付1PP）", "爆能"),
                 (160, "策動", "策動"),
                 (165, "融合", "融合"),
                 (117, "進化", "進化"),
                 (122, "超進化", "超進化")]
        for action, label, word in cases:
            frames = sr.animation_frames(
                replay(snap(), snap(), action, label), 0)
            self.assertIn(word, frames[0]["banner"], label)
            self.assertGreaterEqual(
                frames[0]["duration_ms"], 800, label)

    def test_heal_impact_and_total(self):
        frames = sr.animation_frames(
            replay(snap(player(hp=10)), snap(player(hp=15)),
                   158), 0)
        impact = [f for f in frames
                  if f["phase"] == "impact"][0]
        self.assertIn("回復", impact["banner"])
        total = sr.animation_total_ms(frames, 1.0)
        self.assertEqual(total, sum(
            f["duration_ms"] for f in frames))
        self.assertLess(sr.animation_total_ms(frames, 2.0),
                        total)

    def test_ui_link_styles_source(self):
        src = open(os.path.join(
            ROOT, "sv_ai_v2", "control_panel.py"),
            encoding="utf-8").read()
        for token in ("boardAttackLink", "followerCardAttacker",
                      "followerCardTarget",
                      "handCardCostChanged",
                      "animation_total_ms"):
            self.assertIn(token, src)


if __name__ == "__main__":
    unittest.main()
