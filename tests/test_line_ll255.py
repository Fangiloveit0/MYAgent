import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import sandbox_replay as sr

def replay(turn=6, used=(False, False), cur=1, maxpp=6):
    snap = {"turn": turn, "active": 1, "players": [
        {"hp": 20, "cur_pp": 1, "max_pp": 6, "ep": 2, "sep": 2,
         "hand": [], "hand_count": 3, "board": [], "deck_count": 30,
         "graveyard": 4, "extra_pp_used": None},
        {"hp": 18, "cur_pp": cur, "max_pp": maxpp, "ep": 2, "sep": 2,
         "hand": [], "hand_count": 3, "board": [], "deck_count": 28,
         "graveyard": 9, "extra_pp_used": list(used) if used else None}]}
    return {"player_names": ["先攻方", "後攻方"], "a_is_first": True,
            "initial": snap, "steps": []}

class TestLL255(unittest.TestCase):
    def test_screenshot_turn6_available(self):
        v = sr.replay_board_view(replay(), -1)
        players = v.get("players") or [v.get("top"), v.get("bottom")]
        labels = [p.get("extra_pp_label") for p in players if p]
        self.assertIn("+PP可用（剩2）", labels)
        self.assertIn("", labels)  # 先攻不誤標
    def test_used_states(self):
        self.assertEqual(sr.extra_pp_label({"extra_pp_used":[True,False]},1,3), "+PP已用（後段剩1）")
        self.assertEqual(sr.extra_pp_label({"extra_pp_used":[True,False]},1,6), "+PP可用（剩1）")
        self.assertEqual(sr.extra_pp_label({"extra_pp_used":[True,True]},1,6), "+PP已用")
        self.assertEqual(sr.extra_pp_label({"extra_pp_used":[False,False]},0,6), "")
        self.assertEqual(sr.extra_pp_label({},1,6), "")  # 舊快照不捏造
    def test_text_lines(self):
        text = sr.format_replay_step(replay(), -1)
        self.assertIn("PP 1/6 +PP可用（剩2）", text)
    def test_snapshot_env(self):
        class E: pass
        e=E(); e.turn=6; e.active=1; e.hp=[20,18]; e.cur_pp=[1,1]; e.max_pp=[6,6]
        e.ep=[2,2]; e.sep=[2,2]; e.hands=[[],[]]; e.boards=[[],[]]; e.decks=[[],[]]
        e.extra_pp_used=[True,False]
        snap=sr.snapshot_env(e)
        self.assertIsNone(snap["players"][0]["extra_pp_used"])
        self.assertEqual(snap["players"][1]["extra_pp_used"],[True,False])
    def test_leader_bar_source(self):
        src=open(os.path.join(os.path.dirname(__file__),"..","sv_ai_v2","control_panel.py")).read()
        self.assertIn("extra_pp_label", src)

if __name__=="__main__": unittest.main()
