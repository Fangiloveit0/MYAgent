"""Step128：沙盒頁刪除模型。python tests/test_step128.py"""
import os, sys, tempfile, threading, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
import model_registry as mr

# control_panel 需 Qt stub（沿用既有測試作法：無 Qt 時模組自行降級）
import control_panel as cp


class FakeLabel:
    def __init__(self): self.text = ""
    def setText(self, t): self.text = t


class FakeBtn:
    def __init__(self): self.enabled = None; self.label = ""
    def setEnabled(self, v): self.enabled = v
    def setText(self, t): self.label = t


class FakeCombo:
    def __init__(self, path): self._path = path
    def currentData(self): return self._path


def make_panel(base, selected):
    panel = cp.ControlPanel.__new__(cp.ControlPanel)
    panel.base_dir = base
    panel.sandbox_model_combo = FakeCombo(selected)
    panel.sandbox_model_hint = FakeLabel()
    panel.sandbox_model_delete_btn = FakeBtn()
    panel.live_model_hint = FakeLabel()
    panel._sandbox_thread = None
    panel._live_running_weights = None
    panel._live_status = lambda: {"state": "stopped"}
    panel._confirm_step = lambda *a, **k: True
    panel.refreshed = []
    panel._refresh_sandbox_model_combo = \
        lambda: panel.refreshed.append("sandbox")
    panel._refresh_live_model_combo = \
        lambda: panel.refreshed.append("live")
    return panel


class T(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.base, "data"))
        self.cur = mr.current_weights_path(self.base)
        open(self.cur, "wb").write(b"weights")
        self.bak = mr.backup_current_model(
            self.base, custom_name="自訂模型")

    def test_delete_selected_backup_resets_to_current(self):
        mr.save_sandbox_selected_model(self.bak, self.base)
        panel = make_panel(self.base, self.bak)
        panel._update_sandbox_model_delete_enabled()
        self.assertTrue(panel.sandbox_model_delete_btn.enabled)
        r = panel._on_delete_sandbox_model()
        self.assertTrue(r["ok"], r)
        self.assertFalse(os.path.exists(self.bak))
        self.assertEqual(
            mr.load_sandbox_selected_model(self.base), self.cur)
        self.assertEqual(panel.refreshed, ["sandbox", "live"])

    def test_current_and_running_protected(self):
        panel = make_panel(self.base, self.cur)
        panel._update_sandbox_model_delete_enabled()
        self.assertFalse(panel.sandbox_model_delete_btn.enabled)
        self.assertFalse(panel._on_delete_sandbox_model()["ok"])
        self.assertTrue(os.path.exists(self.cur))
        # 沙盒運行中選定不可刪
        panel = make_panel(self.base, self.bak)
        ev = threading.Event()
        panel._sandbox_thread = threading.Thread(
            target=ev.wait, daemon=True)
        panel._sandbox_thread.start()
        try:
            panel._update_sandbox_model_delete_enabled()
            self.assertFalse(
                panel.sandbox_model_delete_btn.enabled)
            self.assertFalse(
                panel._on_delete_sandbox_model()["ok"])
        finally:
            ev.set(); panel._sandbox_thread.join(2)
        self.assertTrue(os.path.exists(self.bak))
        # 助手運行中選定不可刪
        panel = make_panel(self.base, self.bak)
        panel._live_status = lambda: {"state": "running"}
        panel._live_running_weights = self.bak
        panel._update_sandbox_model_delete_enabled()
        self.assertFalse(panel.sandbox_model_delete_btn.enabled)
        self.assertFalse(panel._on_delete_sandbox_model()["ok"])
        self.assertTrue(os.path.exists(self.bak))

    def test_wiring(self):
        src = open(os.path.join(
            ROOT, "sv_ai_v2", "control_panel.py"),
            encoding="utf-8").read()
        self.assertIn('QPushButton("刪除模型")', src)
        self.assertIn("_on_delete_sandbox_model", src)
        self.assertIn("sandbox_model_row.addWidget(\n"
                      "            self.sandbox_model_delete_btn)",
                      src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
