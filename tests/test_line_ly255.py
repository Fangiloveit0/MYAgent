# -*- coding: utf-8 -*-
"""線LY255（Step309）：只清 CR，保留模型/buffer。

背景：Nai 選「清 CR 分數，模型保留」，但舊「重設AI
牌組+清變體」（reset_all_agent_decks）會刪沙盒訓練
buffer、回放、全部變體與兩模式狀態，超出授權。
新 reset_cr_only 只改指定模式狀態檔的 CR/個人戰績/
淘汰紀錄；UI 加「只清CR（保留模型/buffer）」按鈕，
並修 _on_reset_sandbox 未傳 sandbox_mode（meta_only
下封存錯模式）。
"""
import glob
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sv_ai_v2"))
import ladder_sandbox as ls  # noqa: E402

RECORD_KEYS = ("games", "wins", "losses", "draws",
               "first_games", "first_wins")


def _agent(seq, archetype, slug, class_id, cr):
    deck = [str(10000000 + seq * 100 + i) for i in range(40)]
    return {
        "id": f"agent_{seq:04d}", "name": f"{archetype}#{seq}",
        "class_id": class_id, "class_name": "巫師",
        "archetype": archetype, "slug": slug,
        "origin": "representative", "parent_names": [],
        "generation": 2, "deck_ids": deck,
        "fingerprint": ls.deck_fingerprint(deck),
        "cr": cr, "games": 321, "wins": 123, "losses": 190,
        "draws": 8, "first_games": 160, "first_wins": 70,
        "vs_class": {"3": {"games": 50, "wins": 20,
                           "losses": 28, "draws": 2}},
        "created_round": 200, "status": "active",
    }


def _write_state(base, mode):
    state = ls.default_state(mode)
    state.update({
        "agents_per_class": 20, "round": 265,
        "total_games": 112844, "next_agent_seq": 999,
        "agents": [_agent(1, "咒術巫師", "spellboost", 3, 1050.0),
                   _agent(2, "咒術巫師", "spellboost", 3, 1750.0),
                   _agent(3, "護符主教", "amulet", 6, 2400.0)],
        "eliminated": [{"name": "舊淘汰者", "cr": 900.0,
                        "eliminated_round": 100}],
        "history": [{"round": 265, "games": 420,
                     "top_cr": 2400.0}],
        "shared_model": {"fingerprint": "model-fp-abc"},
    })
    ls.save_state(state, base, mode)
    return state


def _sentinels(base):
    """假 buffer/模型/變體/回放檔，回 {路徑: 位元組}。"""
    files = {
        os.path.join(base, "data",
                     "sandbox_training_buffer.npz"):
            b"buffer-bytes\x00\x01",
        os.path.join(base, "data", "sv_eval_model_v2.pt"):
            b"model-weights",
        os.path.join(base, "data", "sandbox_replays.json"):
            b'{"replays": [1]}',
        os.path.join(base, "meta_decks", "variants", "x",
                     "variant.txt"): b"variant deck",
    }
    for path, data in files.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
    return files


def _bytes(path):
    with open(path, "rb") as f:
        return f.read()


class ResetCrOnlyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = self.tmp.name

    def _assert_reset(self, mode, other_mode):
        _write_state(self.base, mode)
        sentinels = _sentinels(self.base)
        other_path = ls.state_path(self.base, other_mode)
        os.makedirs(os.path.dirname(other_path), exist_ok=True)
        with open(other_path, "wb") as f:
            f.write(b"other-mode-state-untouched")
        state_path = ls.state_path(self.base, mode)
        original = _bytes(state_path)
        before_names = set()
        for root, _dirs, names in os.walk(self.base):
            for name in names:
                before_names.add(os.path.relpath(
                    os.path.join(root, name), self.base))

        result = ls.reset_cr_only(self.base, mode)

        self.assertTrue(result["ok"], result["message"])
        self.assertTrue(result["reset"])
        self.assertEqual(result["agents"], 3)
        self.assertEqual(result["sandbox_mode"], mode)
        # 備份存在且內容為原狀態位元組
        self.assertTrue(os.path.exists(result["backup"]))
        self.assertIn(".bak-cr-", result["backup"])
        self.assertEqual(_bytes(result["backup"]), original)
        # 只多出備份檔，沒有其他新檔（tmp 已清）
        after_names = set()
        for root, _dirs, names in os.walk(self.base):
            for name in names:
                after_names.add(os.path.relpath(
                    os.path.join(root, name), self.base))
        self.assertEqual(
            after_names - before_names,
            {os.path.relpath(result["backup"], self.base)})
        # buffer/模型/變體/回放/另一模式位元組不變
        for path, data in sentinels.items():
            self.assertEqual(_bytes(path), data, path)
        self.assertEqual(_bytes(other_path),
                         b"other-mode-state-untouched")
        # 重讀：CR/戰績歸零，名單/牌組/累計保留
        state = ls.load_state(self.base, mode)
        self.assertEqual(len(state["agents"]), 3)
        self.assertEqual(
            [a["name"] for a in state["agents"]],
            ["咒術巫師#1", "咒術巫師#2", "護符主教#3"])
        for agent in state["agents"]:
            self.assertEqual(agent["cr"], 1500.0)
            for key in RECORD_KEYS:
                self.assertEqual(agent[key], 0, key)
            self.assertEqual(agent["vs_class"], {})
            self.assertEqual(len(agent["deck_ids"]), 40)
            self.assertEqual(agent["created_round"], 200)
            self.assertEqual(agent["generation"], 2)
        self.assertEqual(state["eliminated"], [])
        self.assertEqual(state["round"], 265)
        self.assertEqual(state["total_games"], 112844)
        self.assertEqual(state["agents_per_class"], 20)
        self.assertEqual(state["next_agent_seq"], 999)
        self.assertEqual(state["shared_model"],
                         {"fingerprint": "model-fp-abc"})
        self.assertEqual(len(state["history"]), 1)

    def test_meta_only_reset_cr_only(self):
        self._assert_reset("meta_only", "general")

    def test_general_reset_cr_only_mode_isolation(self):
        self._assert_reset("general", "meta_only")

    def test_missing_state_no_fabrication(self):
        result = ls.reset_cr_only(self.base, "meta_only")
        self.assertTrue(result["ok"])
        self.assertFalse(result["reset"])
        self.assertIn("無需清 CR", result["message"])
        self.assertFalse(os.path.exists(
            ls.state_path(self.base, "meta_only")))
        self.assertEqual(glob.glob(os.path.join(
            self.base, "data", "*.bak-cr-*")), [])

    def test_corrupt_state_untouched(self):
        path = ls.state_path(self.base, "meta_only")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"{not json")
        result = ls.reset_cr_only(self.base, "meta_only")
        self.assertFalse(result["ok"])
        self.assertFalse(result["reset"])
        self.assertIn("未動", result["message"])
        self.assertEqual(_bytes(path), b"{not json")

    def test_backup_failure_aborts_without_write(self):
        _write_state(self.base, "meta_only")
        path = ls.state_path(self.base, "meta_only")
        original = _bytes(path)
        with mock.patch("shutil.copy2",
                        side_effect=OSError("disk full")):
            result = ls.reset_cr_only(self.base, "meta_only")
        self.assertFalse(result["ok"])
        self.assertIn("備份", result["message"])
        self.assertIn("中止", result["message"])
        self.assertEqual(_bytes(path), original)

    def test_write_failure_restores_original(self):
        _write_state(self.base, "meta_only")
        sentinels = _sentinels(self.base)
        path = ls.state_path(self.base, "meta_only")
        original = _bytes(path)
        with mock.patch.object(ls, "save_state",
                               side_effect=OSError("io error")):
            result = ls.reset_cr_only(self.base, "meta_only")
        self.assertFalse(result["ok"])
        self.assertIn("未半清", result["message"])
        self.assertEqual(_bytes(path), original)
        self.assertTrue(os.path.exists(result["backup"]))
        self.assertFalse(os.path.exists(path + ".tmp"))
        for sentinel, data in sentinels.items():
            self.assertEqual(_bytes(sentinel), data, sentinel)
        state = ls.load_state(self.base, "meta_only")
        self.assertEqual(state["agents"][0]["cr"], 1050.0)


class _FakeBox:
    def __init__(self):
        self.lines = []
        self.plain = ""

    def append(self, text):
        self.lines.append(text)

    def setPlainText(self, text):
        self.plain = text


class _FakeBtn:
    def __init__(self):
        self.text = ""

    def setText(self, text):
        self.text = text


class UiWiringTest(unittest.TestCase):
    def setUp(self):
        for name in ("cv2", "httpx", "imagehash", "keyboard"):
            sys.modules.setdefault(name, types.ModuleType(name))
        if "pydantic" not in sys.modules:
            pydantic = types.ModuleType("pydantic")
            pydantic.BaseModel = object
            pydantic.Field = lambda *a, **k: None
            sys.modules["pydantic"] = pydantic
        import control_panel as cp
        self.cp = cp
        self._had_qmb = hasattr(cp, "QMessageBox")
        self._old_qmb = getattr(cp, "QMessageBox", None)
        cp.QMessageBox = None  # 無對話框 -> 兩段式確認
        self.addCleanup(self._restore_qmb)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = self.tmp.name

    def _restore_qmb(self):
        if self._had_qmb:
            self.cp.QMessageBox = self._old_qmb
        else:
            del self.cp.QMessageBox

    def _panel(self, mode="meta_only", running=False):
        panel = types.SimpleNamespace(
            base_dir=self.base,
            sandbox_log_box=_FakeBox(),
            sandbox_reset_cr_btn=_FakeBtn(),
            sandbox_reset_btn=_FakeBtn(),
            _sandbox_thread=types.SimpleNamespace(
                is_alive=lambda: running) if running else None,
            _selected_sandbox_mode=lambda: mode,
            refresh_sandbox=lambda: None,
        )
        panel._confirm_step = (
            lambda *a: self.cp.ControlPanel._confirm_step(
                panel, *a))
        return panel

    def test_button_and_handler_source(self):
        src = (ROOT / "sv_ai_v2" / "control_panel.py").read_text(
            encoding="utf-8")
        self.assertIn('"只清CR（保留模型/buffer）"', src)
        self.assertIn("button_row.addWidget("
                      "self.sandbox_reset_cr_btn)", src)
        self.assertIn("reset_cr_only(base_dir=self.base_dir,",
                      src)
        self.assertIn("sandbox_mode=mode)", src)
        # _on_reset_sandbox 修傳目前模式（原封存錯模式）
        self.assertIn("sandbox_mode=self._selected_sandbox_mode())",
                      src)

    def test_two_step_confirm_resets_current_mode_only(self):
        _write_state(self.base, "meta_only")
        sentinels = _sentinels(self.base)
        panel = self._panel("meta_only")
        first = self.cp.ControlPanel._on_reset_cr_only(panel)
        self.assertIsNone(first)  # 第一按只武裝
        self.assertIn("再按一次確認",
                      panel.sandbox_reset_cr_btn.text)
        state = ls.load_state(self.base, "meta_only")
        self.assertEqual(state["agents"][0]["cr"], 1050.0)
        result = self.cp.ControlPanel._on_reset_cr_only(panel)
        self.assertTrue(result["ok"], result["message"])
        state = ls.load_state(self.base, "meta_only")
        self.assertTrue(all(a["cr"] == 1500.0
                            for a in state["agents"]))
        for path, data in sentinels.items():
            self.assertEqual(_bytes(path), data, path)
        self.assertIn("已只清", panel.sandbox_log_box.plain)

    def test_running_sandbox_refused(self):
        _write_state(self.base, "meta_only")
        panel = self._panel("meta_only", running=True)
        result = self.cp.ControlPanel._on_reset_cr_only(panel)
        self.assertIsNone(result)
        self.assertTrue(any("請先停止" in line
                            for line in panel.sandbox_log_box.lines))
        state = ls.load_state(self.base, "meta_only")
        self.assertEqual(state["agents"][0]["cr"], 1050.0)

    def test_reset_sandbox_archives_selected_mode(self):
        # 舊 bug：_on_reset_sandbox 未傳模式，meta_only 下
        # 封存 general 狀態檔；修後只封存 meta_only
        _write_state(self.base, "meta_only")
        _write_state(self.base, "general")
        panel = self._panel("meta_only")
        self.cp.ControlPanel._on_reset_sandbox(panel)
        self.cp.ControlPanel._on_reset_sandbox(panel)
        self.assertFalse(os.path.exists(
            ls.state_path(self.base, "meta_only")))
        self.assertTrue(os.path.exists(
            ls.state_path(self.base, "general")))


if __name__ == "__main__":
    unittest.main()
