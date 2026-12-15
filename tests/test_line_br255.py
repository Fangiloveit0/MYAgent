"""線BR255：回放 PP/EP/墓地計數器變化顯示。

稽核結論（base 0ed7843 實測）：快照含 cur_pp/max_pp/ep/sep/
graveyard/證據/連携/融合/連擊/土印，主戰者列靜態顯示正常；
但變化行（_delta_lines）原只列血量/PP/手牌/牌庫/場面隻數，
動畫影格只有 hp_deltas——進化扣 EP、超進化扣 SEP、BPP 漲
PP 上限、破壞進墓地、計數器增減在回放上看不出變化。
修正：counter_deltas() 統一計算，變化行補齊欄位，highlight
影格掛 counter_deltas 並併入橫幅（不新增影格）。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(n, types.ModuleType(n))
pil = types.ModuleType("PIL"); pil.Image = types.ModuleType("PIL.Image")
pil.Image.Image = type("Image", (), {})
sys.modules.setdefault("PIL", pil); sys.modules.setdefault("PIL.Image", pil.Image)
import sandbox_replay as sr


def player(**kw):
    p = {"hp": 20, "cur_pp": 5, "max_pp": 5, "ep": 2, "sep": 2,
         "hand": [], "hand_count": 0, "board": [],
         "deck_count": 30, "graveyard": 0, "combo": 0,
         "earth_sigils": 0, "evidence": 0, "rally": 0, "fusion": 0}
    p.update(kw)
    return p


def snap(p0, p1=None):
    return {"turn": 5, "active": 0, "done": False, "winner": -1,
            "players": [p0, p1 or player()]}


def replay(before, after, action=158):
    return {"player_names": ["我方", "對手"], "a_is_first": True,
            "initial": before, "turns": 5, "winner_name": "我方",
            "steps": [{"actor": 0, "actor_name": "我方",
                       "action": action, "label": "動作", "turn": 5,
                       "snapshot": after}]}


class TestCounterDeltas(unittest.TestCase):
    def test_evolve_ep_and_super_sep_in_delta_and_banner(self):
        r = replay(snap(player()), snap(player(ep=1)), action=118)
        self.assertIn("我方EP 2→1", sr.replay_board_view(r, 0)["delta_text"])
        frames = sr.animation_frames(r, 0)
        self.assertEqual([f["phase"] for f in frames],
                         ["highlight", "settle"])  # 不新增影格
        self.assertIn("✦ 進化 ✦", frames[0]["banner"])
        self.assertIn("我方EP 2→1", frames[0]["banner"])
        self.assertEqual(frames[0]["counter_deltas"][0]["key"], "ep")
        r = replay(snap(player()), snap(player(sep=1)), action=124)
        self.assertIn("我方SEP 2→1",
                      sr.replay_board_view(r, 0)["delta_text"])
        self.assertIn("我方SEP 2→1",
                      sr.animation_frames(r, 0)[0]["banner"])

    def test_bpp_max_pp_shown(self):
        r = replay(snap(player()),
                   snap(player(cur_pp=6, max_pp=6)), action=157)
        delta = sr.replay_board_view(r, 0)["delta_text"]
        self.assertIn("我方PP 5→6", delta)
        self.assertIn("我方PP上限 5→6", delta)
        banner = sr.animation_frames(r, 0)[0]["banner"]
        self.assertIn("我方PP上限 5→6", banner)

    def test_graveyard_and_counters_shown_both_players(self):
        r = replay(
            snap(player(graveyard=3, evidence=2, rally=4),
                 player(graveyard=1, combo=0)),
            snap(player(graveyard=5, evidence=1, rally=5, fusion=1),
                 player(graveyard=2, combo=2, earth_sigils=1)))
        delta = sr.replay_board_view(r, 0)["delta_text"]
        for text in ("我方墓地 3→5", "我方證據 2→1", "我方連携 4→5",
                     "我方融合 0→1", "對手墓地 1→2", "對手連擊 0→2",
                     "對手土印 0→1"):
            self.assertIn(text, delta)
        keys = {(d["player"], d["key"]) for d in
                sr.animation_frames(r, 0)[0]["counter_deltas"]}
        self.assertIn((0, "graveyard"), keys)
        self.assertIn((1, "earth_sigils"), keys)

    def test_no_change_banner_and_delta_unchanged(self):
        r = replay(snap(player()), snap(player()), action=118)
        self.assertEqual(sr.replay_board_view(r, 0)["delta_text"], "")
        frames = sr.animation_frames(r, 0)
        self.assertEqual(frames[0]["banner"], "✦ 進化 ✦")
        self.assertEqual(frames[0]["counter_deltas"], [])
        self.assertTrue(all("counter_deltas" in f for f in frames))

    def test_old_snapshot_missing_keys_no_fake_delta(self):
        before = snap(player())
        for key in ("graveyard", "ep", "evidence"):
            del before["players"][0][key]
        r = replay(before, snap(player(graveyard=2, ep=1, evidence=1)))
        delta = sr.replay_board_view(r, 0)["delta_text"]
        self.assertNotIn("None", delta)
        self.assertNotIn("墓地", delta)
        self.assertEqual(
            sr.counter_deltas(before, r["steps"][0]["snapshot"]), [])

    def test_text_format_step_includes_counter_delta(self):
        r = replay(snap(player(ep=2, graveyard=0)),
                   snap(player(ep=1, graveyard=2)), action=118)
        text = sr.format_replay_step(r, 0)
        self.assertIn("變化：", text)
        self.assertIn("我方EP 2→1", text)
        self.assertIn("我方墓地 0→2", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
