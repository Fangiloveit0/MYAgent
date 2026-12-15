"""Step130：主流中文名/沙盒模型命名/匯入獨立勾選。
python tests/test_step130.py"""
import json, os, sys, tempfile, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
import ladder_sandbox as ls
SRC = open(os.path.join(ROOT, "sv_ai_v2", "control_panel.py"),
           encoding="utf-8").read()

def deck(s): return [str(s + i) for i in range(40)]
class DB: pass
def make_db():
    db = DB(); db.cards = {}
    for cid in range(7):
        for i in range(200):
            k = str((cid + 1) * 1000 + i)
            db.cards[k] = {"class_id": cid + 1,
                           "is_include_rotation": True,
                           "name": k, "cost": 1, "deck_enabled_num": 3}
    return db
META = [{"name": f"Meta{c}", "slug": f"m{c}", "class_id": c,
         "deck_ids": deck(c * 1000), "prior": 1.0} for c in range(1, 8)]

class T(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.base, "data", "decks"))
        self.db = make_db()
    def save(self, name, ids, mtime):
        p = os.path.join(self.base, "data", "decks", name + ".json")
        json.dump({"name": name, "deck_ids": ids}, open(p, "w"))
        os.utime(p, (mtime, mtime))
    def test_meta_chinese_names(self):
        self.assertEqual(len(ls.META_NAME_ZH), 14)
        self.assertEqual(ls.meta_name_zh("clue_swordcraft"), "線索皇家")
        self.assertEqual(ls.meta_name_zh("amulet_havencraft"), "護符主教")
        self.assertEqual(ls.meta_name_zh("artifact_portalcraft"),
                         "AF超越者")
        self.assertIn("meta_name_zh(slug, name)", SRC)
    def test_selected_imported_only_in_roster(self):
        self.save("AI世一", deck(2100), 2000)
        self.save("另一套", deck(2150), 1000)
        ls.save_selected_user_decks(self.base, ["AI世一"])
        self.assertEqual(ls.load_selected_user_decks(self.base),
                         {"AI世一"})
        state, _ = ls.create_sandbox_state(
            self.db, meta_pool=META, agents_per_class=3,
            base_dir=self.base)
        names = [a["name"] for a in state["agents"]]
        self.assertIn("AI世一", names)
        self.assertNotIn("另一套", names)
        # 全不選合法，與無設定區分
        ls.save_selected_user_decks(self.base, [])
        self.assertEqual(ls.load_selected_user_decks(self.base), set())
        state, _ = ls.create_sandbox_state(
            self.db, meta_pool=META, agents_per_class=2,
            base_dir=self.base)
        self.assertFalse(any(a["origin"] == "user_imported"
                             for a in state["agents"]))
    def test_ui_wiring(self):
        for t in ("匯入牌組（勾選進沙盒訓練）",
                  "_build_sandbox_import_selector",
                  "已選 {n}/{len(checks)} 套匯入 ▾",
                  "_ModelComboBox",
                  "_on_backup_sandbox_model",
                  "backup_model_file"):
            self.assertIn(t, SRC)
        # 線CL255：備份內建下拉清單底部，訓練模型列只剩下拉+提示
        seg = SRC[SRC.index("sandbox_model_row = QHBoxLayout()"):
                  SRC.index("agents_hint = QLabel(")]
        self.assertIn("_ModelComboBox", seg)
        self.assertIn("改名/刪除", seg)
        self.assertIn("＋備份目前模型", SRC)

if __name__ == "__main__":
    unittest.main(verbosity=2)
