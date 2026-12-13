"""Step126：來源配色+主流勾選。python tests/test_step126.py"""
import json, os, sys, tempfile, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
import ladder_sandbox as ls
from test_step125 import META, make_db, deck

class T(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.base, "data", "decks"))
        self.db = make_db()
    def test_colors_distinct_imported_bold(self):
        cols = {o: ls.origin_color(o) for o in
                ("user_imported","representative","variant","generated_mutant")}
        self.assertEqual(len({c[0] for c in cols.values()}), 4)
        self.assertTrue(cols["user_imported"][2])
        src = open(os.path.join(ROOT,"sv_ai_v2","control_panel.py"),encoding="utf-8").read()
        for t in ("★使用者匯入","選擇主流牌組訓練","全選","全不選","setBackground"):
            self.assertIn(t, src)
    def test_selected_only_and_imported_unaffected(self):
        p=os.path.join(self.base,"data","decks","我的皇家.json")
        json.dump({"name":"我的皇家","deck_ids":deck(2100)},open(p,"w"))
        ls.save_selected_meta(self.base, ["m1"])  # 只選精靈主流
        self.assertEqual(ls.load_selected_meta(self.base), {"m1"})
        state,_ = ls.create_sandbox_state(self.db, meta_pool=META,
            agents_per_class=2, base_dir=self.base)
        slugs={a.get("slug") for a in state["agents"] if a["origin"]!="user_imported"}
        self.assertTrue(slugs <= {"m1", None}, slugs)
        self.assertIn("我的皇家",[a["name"] for a in state["agents"]])
        row=[r for r in ls.leaderboard(state) if r["name"]=="我的皇家"][0]
        self.assertEqual(row["origin_color"], ls.origin_color("user_imported"))
    def test_at_least_one_and_regen_removes_unselected(self):
        with self.assertRaises(ValueError):
            ls.save_selected_meta(self.base, [])
        state,_ = ls.create_sandbox_state(self.db, meta_pool=META,
            agents_per_class=1, base_dir=self.base)
        self.assertTrue(any(a.get("slug")=="m2" for a in state["agents"]))
        ls.save_selected_meta(self.base, ["m1"])
        ls.regenerate_variants_from_meta(state,self.db,meta_pool=META,
            agents_per_class=1,base_dir=self.base)
        self.assertFalse(any(a.get("slug")=="m2" for a in state["agents"]))

if __name__ == "__main__":
    unittest.main(verbosity=2)
