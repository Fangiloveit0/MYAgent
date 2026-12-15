# -*- coding: utf-8 -*-
"""線EU255：舊 .bak 備份刪不了（Nai 實機截圖）。

sv_eval_model_v2.bak-20261215-025709.pt /
.bak-20261213-085444.pt 在 data/（舊慣例）清單列出但
改名/刪除全灰。修：舊 pattern 精確放行，改名移入
model_backups/；現役/運行中/穿越/symlink/data 其他檔仍拒。
python tests/test_line_eu255.py
"""
import os, sys, tempfile, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
import model_registry as mr


class Eu255T(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.base, "data"))
        self.cur = mr.current_weights_path(self.base)
        open(self.cur, "wb").write(b"weights")
        self.legacy = []
        for name in ("sv_eval_model_v2.bak-20261215-025709.pt",
                     "sv_eval_model_v2.bak-20261213-085444.pt"):
            p = os.path.join(self.base, "data", name)
            open(p, "wb").write(b"old-weights")
            self.legacy.append(p)

    def test_rows_enabled_and_delete_legacy(self):
        rows = mr.build_model_rows(
            mr.list_model_options(self.base), self.base)
        by = {os.path.basename(r["path"]): r for r in rows}
        for p in self.legacy:
            r = by[os.path.basename(p)]
            self.assertTrue(r["can_rename"] and r["can_delete"], r)
        self.assertFalse(by["sv_eval_model_v2.pt"]["can_delete"])
        # 實際刪除舊備份
        self.assertTrue(mr.delete_model_backup(
            self.legacy[0], self.base)["ok"])
        self.assertFalse(os.path.exists(self.legacy[0]))
        self.assertTrue(os.path.isfile(self.cur))

    def test_rename_legacy_moves_to_backup_dir(self):
        mr.save_sandbox_selected_model(self.legacy[1], self.base)
        r = mr.rename_model_backup(
            self.legacy[1], "舊強模型", self.base)
        self.assertTrue(r["ok"], r)
        self.assertEqual(os.path.dirname(os.path.abspath(r["path"])),
                         os.path.abspath(mr.backup_dir(self.base)))
        self.assertFalse(os.path.exists(self.legacy[1]))
        # 清單續列、selected 同步、改名後仍可刪
        labels = [o["path"] for o in
                  mr.list_model_options(self.base)]
        self.assertIn(r["path"], labels)
        self.assertEqual(mr.load_sandbox_selected_model(self.base),
                         os.path.abspath(r["path"]))
        self.assertTrue(mr.delete_model_backup(
            r["path"], self.base)["ok"])

    def test_model_backups_bak_name_also_ok(self):
        os.makedirs(mr.backup_dir(self.base), exist_ok=True)
        p = os.path.join(mr.backup_dir(self.base),
                         "sv_eval_model_v2.bak-20261215-025709.pt")
        open(p, "wb").write(b"x")
        self.assertTrue(mr.is_deletable_backup(p, self.base))
        self.assertTrue(mr.delete_model_backup(p, self.base)["ok"])

    def test_guards_still_reject(self):
        # 現役 / 運行中 protected
        self.assertFalse(mr.is_deletable_backup(self.cur, self.base))
        self.assertFalse(mr.delete_model_backup(
            self.legacy[0], self.base,
            protected_paths=[self.legacy[0]])["ok"])
        self.assertFalse(mr.rename_model_backup(
            self.legacy[0], "x", self.base,
            protected_paths=[self.legacy[0]])["ok"])
        rows = mr.build_model_rows(
            mr.list_model_options(self.base), self.base,
            protected_paths=[self.legacy[0]])
        row = [r for r in rows if r["path"] == self.legacy[0]][0]
        self.assertFalse(row["can_delete"])
        self.assertIn("使用中", row["reason"])
        # data/ 其他檔案、子目錄、穿越不放行
        for rel in ("data/other.pt", "data/evil.bak-1.pt",
                    "data/sub/sv_eval_model_v2.bak-1.pt",
                    "sv_eval_model_v2.bak-1.pt"):
            p = os.path.join(self.base, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "wb").write(b"x")
            self.assertFalse(
                mr.is_deletable_backup(p, self.base), rel)
            self.assertFalse(
                mr.delete_model_backup(p, self.base)["ok"], rel)
        trav = os.path.join(
            self.base, "data", "model_backups", "..",
            "sv_eval_model_v2.pt")
        self.assertFalse(mr.is_deletable_backup(trav, self.base))
        # symlink 拒（指向舊備份亦拒，不刪本體）
        link = os.path.join(
            self.base, "data",
            "sv_eval_model_v2.bak-20261214-000000.pt")
        try:
            os.symlink(self.legacy[0], link)
        except (OSError, NotImplementedError):
            self.skipTest("no symlink")
        self.assertFalse(mr.is_deletable_backup(link, self.base))
        self.assertFalse(mr.delete_model_backup(
            link, self.base)["ok"])
        self.assertTrue(os.path.isfile(self.legacy[0]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
