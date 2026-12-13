"""Step76：清理屎山 + 回放動畫（高亮/血量/進化特效/自動播放）。"""
import os, sys, tempfile, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(n, types.ModuleType(n))
pil = types.ModuleType("PIL"); pil.Image = types.ModuleType("PIL.Image")
pil.Image.Image = type("Image", (), {})
sys.modules.setdefault("PIL", pil); sys.modules.setdefault("PIL.Image", pil.Image)
import sandbox_replay as sr

def player(hp=20, board=()):
    return {"hp": hp, "cur_pp": 5, "max_pp": 5, "ep": 2, "sep": 2,
            "hand": [], "hand_count": 0, "board": list(board),
            "deck_count": 30, "graveyard": 0, "combo": 0,
            "earth_sigils": 0, "evidence": 0, "rally": 0, "fusion": 0}

def snap(hp0=20, hp1=20):
    return {"turn": 5, "active": 0, "done": False, "winner": -1,
            "players": [player(hp0), player(hp1)]}

def replay(steps):
    return {"player_names": ["我方", "對手"], "a_is_first": True,
            "initial": snap(), "steps": steps, "turns": 5,
            "winner_name": "我方"}

def step(action, after, actor=0):
    return {"actor": actor, "actor_name": "我方", "action": action,
            "label": "動作", "turn": 5, "snapshot": after}

class TestAnimationFrames(unittest.TestCase):
    def test_attack_face_highlight_and_damage(self):
        r = replay([step(127, snap(hp1=16))])  # 攻擊者0 -> 主戰者
        frames = sr.animation_frames(r, 0)
        self.assertEqual([f["phase"] for f in frames],
                         ["highlight", "impact", "settle"])
        hl = frames[0]["highlight"]
        self.assertEqual(hl["kind"], "attack")
        self.assertEqual(hl["source"],
                         {"zone": "board", "player": 0, "index": 0})
        self.assertEqual(hl["target"]["zone"], "leader")
        self.assertEqual(frames[1]["hp_deltas"],
                         [{"player": 1, "delta": -4,
                           "kind": "damage", "text": "▼-4"}])
        self.assertIsNone(frames[2]["highlight"])

    def test_evolve_and_super_banner_no_impact(self):
        for action, kind, banner in ((118, "evolve", "✦ 進化 ✦"),
                                     (124, "super_evolve",
                                      "✦✦ 超進化 ✦✦")):
            frames = sr.animation_frames(replay([step(action, snap())]), 0)
            self.assertEqual(frames[0]["kind"], kind)
            self.assertEqual(frames[0]["banner"], banner)
            self.assertEqual(frames[0]["highlight"]["source"]["index"],
                             action - (117 if kind == "evolve" else 122))
            self.assertEqual([f["phase"] for f in frames],
                             ["highlight", "settle"])

    def test_play_target_and_heal_and_end_turn(self):
        # 打出手牌1指定敵方場地0；我方回血
        frames = sr.animation_frames(
            replay([step(1 * 13 + 2, snap(hp0=20))]), 0)
        self.assertEqual(frames[0]["highlight"]["target"],
                         {"zone": "board", "player": 1, "index": 0})
        r = replay([step(158, snap(hp0=18))])
        r["initial"] = snap(hp0=15)
        frames = sr.animation_frames(r, 0)
        self.assertEqual(frames[0]["kind"], "end_turn")
        self.assertEqual(frames[1]["hp_deltas"][0]["kind"], "heal")
        self.assertEqual(frames[1]["hp_deltas"][0]["text"], "▲+3")

    def test_opening_and_out_of_range_empty(self):
        r = replay([step(158, snap())])
        self.assertEqual(sr.animation_frames(r, -1), [])
        self.assertEqual(sr.animation_frames(r, 5), [])
        self.assertEqual(sr.animation_frames(None, 0), [])

class TestCleanup(unittest.TestCase):
    def test_dead_code_removed_and_junk_absent(self):
        src = os.path.join(ROOT, "sv_ai_v2")
        self.assertNotIn("def _unique_name",
                         open(os.path.join(src, "ladder_sandbox.py"),
                              encoding="utf-8").read())
        self.assertNotIn("def _label_value",
                         open(os.path.join(src, "module_1_database.py"),
                              encoding="utf-8").read())
        for junk in ("STEP75_REPORT.md", "GEMINI_STEP75_REVIEW.md",
                     os.path.join("effects_inventory", "results.json")):
            self.assertFalse(os.path.exists(os.path.join(ROOT, junk)),
                             junk)
        # 保留：測試語料與牌組資料
        self.assertTrue(os.path.exists(os.path.join(
            ROOT, "effects_inventory", "corpus.json")))

class TestAutoplayUI(unittest.TestCase):
    def test_play_button_qss_and_toggle(self):
        sys.path.insert(0, os.path.join(ROOT, "tests"))
        import test_step62 as t62
        cp = t62._install_qt_stubs()
        for sel in ("QLabel#boardBanner", "QLabel#followerCardHighlight",
                    "QLabel#followerCardEvolve", "QLabel#leaderBarHit",
                    "QLabel#leaderBarHeal", "QLabel#handCardHighlight"):
            self.assertIn(sel, cp.LIGHT_THEME_QSS)
        with tempfile.TemporaryDirectory() as tmp:
            manager = types.SimpleNamespace(
                db=types.SimpleNamespace(cards={}),
                active_deck_name=None, active_deck_ids=[])
            panel = cp.ControlPanel(base_dir=tmp, deck_manager=manager,
                                    auto_check_update=False)
            self.assertTrue(hasattr(panel, "sandbox_replay_play_btn"))
            sr.append_replays([t62.make_replay()], base_dir=tmp)
            panel.refresh_sandbox_replays()
            self.assertTrue(panel._toggle_replay_autoplay())
            # stub QTimer 不排程：已推進一步且按鈕顯示暫停
            self.assertEqual(panel._sandbox_replay_index, 0)
            self.assertIn("暫停", panel.sandbox_replay_play_btn.text())
            self.assertFalse(panel._toggle_replay_autoplay())
            self.assertIn("播放", panel.sandbox_replay_play_btn.text())
            # 手動步進暫停自動播放
            panel._toggle_replay_autoplay()
            panel._on_sandbox_replay_step(1)
            self.assertFalse(panel._replay_autoplay)

if __name__ == "__main__":
    unittest.main(verbosity=2)
