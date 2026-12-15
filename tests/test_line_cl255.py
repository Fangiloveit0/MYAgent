"""線CL255：模型下拉清單內建改名/刪除/備份。

Nai 需求：刪除與命名內建在拉表裡，舊外部按鈕不好用。
python tests/test_line_cl255.py
"""
import os, sys, tempfile, threading, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
import model_registry as mr
import control_panel as cp


class FakeLabel:
    def __init__(self): self.text = ""
    def setText(self, t): self.text = t


class FakeCombo:
    def __init__(self, items, index=0):
        self.items = list(items); self.index = index
    def count(self): return len(self.items)
    def itemData(self, i): return self.items[i][1]
    def currentData(self):
        return self.items[self.index][1] if self.items else None
    def setCurrentIndex(self, i): self.index = i
    def clear(self): self.items = []; self.index = 0
    def addItem(self, label, data=None):
        self.items.append((label, data))
    def blockSignals(self, v): pass
    def setEnabled(self, v): pass


def make_panel(base):
    panel = cp.ControlPanel.__new__(cp.ControlPanel)
    panel.base_dir = base
    panel.sandbox_model_hint = FakeLabel()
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


class RegistryT(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.base, "data"))
        self.cur = mr.current_weights_path(self.base)
        open(self.cur, "wb").write(b"weights")
        self.bak = mr.backup_current_model(
            self.base, custom_name="舊模型")

    def test_rename_exact_name_and_selected_follows(self):
        mr.save_sandbox_selected_model(self.bak, self.base)
        r = mr.rename_model_backup(self.bak, "我的強模型", self.base)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["name"], "我的強模型.pt")
        self.assertFalse(os.path.exists(self.bak))
        self.assertTrue(os.path.isfile(r["path"]))
        # selected 同步指向新路徑，不回退現役
        self.assertEqual(mr.load_sandbox_selected_model(self.base),
                         os.path.abspath(r["path"]))
        # 改名後仍可刪（資格放寬至備份目錄 .pt）
        self.assertTrue(mr.is_deletable_backup(r["path"], self.base))
        self.assertTrue(mr.delete_model_backup(
            r["path"], self.base)["ok"])

    def test_rename_guards(self):
        # 現役不可改
        self.assertFalse(mr.rename_model_backup(
            self.cur, "x", self.base)["ok"])
        # 使用中（protected）不可改
        self.assertFalse(mr.rename_model_backup(
            self.bak, "x", self.base,
            protected_paths=[self.bak])["ok"])
        # 非法字元/路徑穿越/保留字/空白拒絕明示
        for bad in ("a/b", "..\\evil", "x:y", "CON", "  ", ""):
            r = mr.rename_model_backup(self.bak, bad, self.base)
            self.assertFalse(r["ok"], bad)
            self.assertTrue(r["error"])
        self.assertTrue(os.path.isfile(self.bak))
        # .pt 尾綴自動保留不重複
        r = mr.rename_model_backup(self.bak, "新名.pt", self.base)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["name"], "新名.pt")
        # 重名拒絕（含大小寫不分）
        other = mr.backup_current_model(
            self.base, custom_name="other")
        r = mr.rename_model_backup(other, "新名", self.base)
        self.assertFalse(r["ok"])
        self.assertIn("同名", r["error"])
        r = mr.rename_model_backup(other, "Other", self.base)
        self.assertTrue(r["ok"], r)
        r = mr.rename_model_backup(r["path"], "OTHER", self.base)
        self.assertTrue(r["ok"], r)  # 僅大小寫變更可改
        r = mr.rename_model_backup(r["path"], "OTHER", self.base)
        self.assertTrue(r["ok"] and r.get("unchanged"), r)
        # 舊 .bak-*（data/ 下）可改/刪（EU255 Nai 實機修正，
        # 改名移入 model_backups/；詳 test_line_eu255）
        legacy = os.path.join(
            self.base, "data", "sv_eval_model_v2.bak-20261215.pt")
        open(legacy, "wb").write(b"old")
        r = mr.rename_model_backup(legacy, "舊備份", self.base)
        self.assertTrue(r["ok"], r)
        self.assertTrue(mr.delete_model_backup(
            r["path"], self.base)["ok"])

    def test_build_model_rows(self):
        rows = mr.build_model_rows(
            mr.list_model_options(self.base), self.base,
            protected_paths=[self.bak])
        by_path = {r["path"]: r for r in rows}
        self.assertFalse(by_path[self.cur]["can_delete"])
        self.assertIn("現役", by_path[self.cur]["reason"])
        self.assertFalse(by_path[self.bak]["can_rename"])
        self.assertIn("使用中", by_path[self.bak]["reason"])
        rows = mr.build_model_rows(
            mr.list_model_options(self.base), self.base)
        bak_row = [r for r in rows if r["path"] == self.bak][0]
        self.assertTrue(bak_row["can_rename"]
                        and bak_row["can_delete"])


class PanelT(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.base, "data"))
        self.cur = mr.current_weights_path(self.base)
        open(self.cur, "wb").write(b"weights")
        self.bak = mr.backup_current_model(
            self.base, custom_name="備份甲")
        self.bak2 = mr.backup_current_model(
            self.base, custom_name="備份乙")

    def test_row_delete_without_selecting(self):
        # 選著現役，也能直接刪清單中另一列
        panel = make_panel(self.base)
        panel.sandbox_model_combo = FakeCombo(
            [("現役", self.cur), ("甲", self.bak)], 0)
        panel.live_model_combo = FakeCombo(
            [("現役", self.cur)], 0)
        r = panel._on_delete_model("sandbox", self.bak)
        self.assertTrue(r["ok"], r)
        self.assertFalse(os.path.exists(self.bak))
        self.assertEqual(panel.refreshed, ["sandbox", "live"])
        # 現役列刪除被拒
        r = panel._on_delete_model("live", self.cur)
        self.assertFalse(r["ok"])
        self.assertTrue(os.path.exists(self.cur))

    def test_row_delete_running_protected(self):
        panel = make_panel(self.base)
        panel.sandbox_model_combo = FakeCombo(
            [("甲", self.bak)], 0)
        panel.live_model_combo = FakeCombo(
            [("現役", self.cur)], 0)
        ev = threading.Event()
        panel._sandbox_thread = threading.Thread(
            target=ev.wait, daemon=True)
        panel._sandbox_thread.start()
        try:
            # 沙盒運行中的選定模型不可刪（任一頁清單皆然）
            self.assertFalse(panel._on_delete_model(
                "live", self.bak)["ok"])
            self.assertFalse(panel._on_rename_model(
                "live", self.bak, "新名")["ok"])
            # 非運行中的其他備份可刪
            self.assertTrue(panel._on_delete_model(
                "live", self.bak2)["ok"])
        finally:
            ev.set(); panel._sandbox_thread.join(2)
        self.assertTrue(os.path.exists(self.bak))

    def test_row_rename_and_backup(self):
        panel = make_panel(self.base)
        panel.sandbox_model_combo = FakeCombo(
            [("現役", self.cur), ("甲", self.bak)], 0)
        panel.live_model_combo = FakeCombo(
            [("甲", self.bak), ("現役", self.cur)], 0)
        r = panel._on_rename_model("live", self.bak, "改名後")
        self.assertTrue(r["ok"], r)
        self.assertEqual(panel.refreshed, ["live", "sandbox"])
        # 備份：命名與空名自動時間
        r = panel._on_backup_model("live", "手動備份")
        self.assertTrue(r["ok"], r)
        self.assertIn("手動備份", os.path.basename(r["path"]))
        r = panel._on_backup_model("sandbox", "")
        self.assertTrue(r["ok"], r)
        # 非法備份名明示失敗
        r = panel._on_backup_model("live", "a/b")
        self.assertFalse(r["ok"])

    def test_wiring(self):
        src = open(os.path.join(
            ROOT, "sv_ai_v2", "control_panel.py"),
            encoding="utf-8").read()
        for t in ("_ModelComboBox", "＋備份目前模型",
                  "_on_rename_model", "_on_delete_model",
                  "_on_backup_model", "_wire_model_combo",
                  "改名", "刪除"):
            self.assertIn(t, src)
        # 外部舊按鈕/備份名稱列已移除
        for gone in ('QPushButton("刪除模型")',
                     'QPushButton("刪除舊模型")',
                     'QPushButton("備份模型")',
                     "sandbox_model_name_edit = QLineEdit()",
                     "live_model_name_edit = QLineEdit()"):
            self.assertNotIn(gone, src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
