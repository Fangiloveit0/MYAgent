"""Step125：匯入/使用中牌組進沙盒名單。python tests/test_step125.py"""
import json, os, sys, tempfile, time, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
import ladder_sandbox as ls

def deck(start): return [str(start + i) for i in range(40)]
class DB: pass
def make_db():
    db = DB(); db.cards = {}
    for cid in range(7):
        for i in range(200):
            k = str((cid + 1) * 1000 + i)
            db.cards[k] = {"class_id": cid + 1, "is_include_rotation": True,
                           "name": k, "cost": 1, "deck_enabled_num": 3}
    return db
META = [{"name": f"Meta{c}", "slug": f"m{c}", "class_id": c,
         "deck_ids": deck(c * 1000), "prior": 1.0} for c in range(1, 8)]

class TestUserDecksInSandbox(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.base, "data", "decks"))
        self.db = make_db()
    def save(self, name, ids, mtime):
        p = os.path.join(self.base, "data", "decks", name + ".json")
        json.dump({"name": name, "deck_ids": ids}, open(p, "w"))
        os.utime(p, (mtime, mtime))
    def test_active_first_and_imported_in_roster(self):
        self.save("舊匯入", deck(2050), 1000)
        self.save("皇家_20261214", deck(2100), 2000)  # 最新=使用中
        state, info = ls.create_sandbox_state(
            self.db, meta_pool=META, agents_per_class=3,
            base_dir=self.base)
        royal = [a for a in state["agents"] if a["class_id"] == 2]
        self.assertEqual([a["name"] for a in royal[:2]],
                         ["皇家_20261214", "舊匯入"])
        self.assertTrue(all(a["origin"] == "user_imported"
                            for a in royal[:2]))
        self.assertEqual(ls.origin_label(royal[0]), "使用者匯入")
    def test_quota_one_keeps_active(self):
        self.save("皇家_20261214", deck(2100), 2000)
        state, _ = ls.create_sandbox_state(
            self.db, meta_pool=META, agents_per_class=1,
            base_dir=self.base)
        royal = [a for a in state["agents"] if a["class_id"] == 2]
        self.assertEqual(royal[0]["name"], "皇家_20261214")
    def test_illegal_and_duplicate_skipped(self):
        bad = deck(2150); self.db.cards[bad[0]]["is_include_rotation"] = False
        self.save("非輪替", bad, 3000)
        self.save("與主流相同", deck(2000), 2000)
        self.save("短牌", deck(2120)[:39], 1000)
        state, info = ls.create_sandbox_state(
            self.db, meta_pool=META, agents_per_class=3,
            base_dir=self.base)
        names = [a["name"] for a in state["agents"]]
        self.assertNotIn("非輪替", names); self.assertNotIn("短牌", names)
        self.assertEqual(names.count("與主流相同"), 1)
        self.assertTrue(any("非輪替" in w for w in info["warnings"]))
    def test_reset_keeps_and_rerun_reincludes(self):
        self.save("皇家_20261214", deck(2100), 2000)
        os.makedirs(os.path.join(self.base, "meta_decks", "variants", "x"))
        open(os.path.join(self.base, "meta_decks", "variants", "x",
                          "v.txt"), "w").write("x")
        with open(os.path.join(self.base, "data",
                               "sv_eval_model_v2.pt"), "wb") as f:
            f.write(b"x" * 8)
        ls.save_state(ls.default_state(), self.base)
        result = ls.reset_all_agent_decks(self.base)
        self.assertTrue(result["ok"], result)
        self.assertTrue(os.path.exists(os.path.join(
            self.base, "data", "decks", "皇家_20261214.json")))
        state = ls.load_state(self.base)
        out = ls.regenerate_variants_from_meta(
            state, self.db, meta_pool=META, agents_per_class=2,
            base_dir=self.base)
        self.assertIn("皇家_20261214",
                      [a["name"] for a in state["agents"]])
    def test_ui_hint_mentions_imported(self):
        src = open(os.path.join(ROOT, "sv_ai_v2", "control_panel.py"),
                   encoding="utf-8").read()
        self.assertIn("已匯入與使用中牌組", src)
        self.assertIn("使用中優先保留", ls.SANDBOX_HINT)

if __name__ == "__main__":
    unittest.main(verbosity=2)
