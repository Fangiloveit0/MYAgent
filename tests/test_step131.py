"""Step131：匯入排名區塊+匯入必進沙盒約束。
python tests/test_step131.py"""
import os, sys, unittest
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
        for i in range(300):
            k = str((cid + 1) * 1000 + i)
            db.cards[k] = {"class_id": cid + 1,
                           "is_include_rotation": True,
                           "name": k, "cost": 1, "deck_enabled_num": 3}
    return db
META = [{"name": f"Meta{c}", "slug": f"m{c}", "class_id": c,
         "deck_ids": deck(c * 1000), "prior": 1.0,
         "variants": [{"name": "v1", "deck_ids": deck(c*1000+100),
                       "weight": 1.0}]} for c in range(1, 8)]
USER = [{"name": "AI世一", "deck_ids": deck(2100),
         "class_id": 2, "is_active": True}]

class T(unittest.TestCase):
    def setUp(self): self.db = make_db()
    def state(self):
        return ls.default_state()
    def test_overlap_variant_converted(self):
        # 變體同指紋佔位 -> 轉匯入身分保留 CR
        st = self.state()
        ls.ensure_roster(st, self.db, META, agents_per_class=2,
                         base_dir="/nonexistent", user_decks=[])
        var = next(a for a in st["agents"]
                   if a["fingerprint"] == ls.deck_fingerprint(deck(2100)))
        var["cr"] = 1700; var["games"] = 10; var["wins"] = 7
        ls.ensure_roster(st, self.db, META, agents_per_class=2,
                         base_dir="/nonexistent", user_decks=USER)
        users = [a for a in st["agents"]
                 if a["origin"] == "user_imported"]
        self.assertEqual(len(users), 1)
        self.assertEqual(users[0]["cr"], 1700)
        self.assertEqual(users[0]["name"], "AI世一")
        rows = ls.user_deck_rankings(st, USER)
        self.assertTrue(rows[0]["in_roster"])
        self.assertIsNotNone(rows[0]["rank"])
        self.assertEqual(rows[0]["wins"], 7)
    def test_full_roster_displaces_variant(self):
        st = self.state()
        ls.ensure_roster(st, self.db, META, agents_per_class=2,
                         base_dir="/nonexistent", user_decks=[])
        user2 = [{"name": "我的牌", "deck_ids": deck(2200),
                  "class_id": 2, "is_active": True}]
        ls.ensure_roster(st, self.db, META, agents_per_class=2,
                         base_dir="/nonexistent", user_decks=user2)
        names = [a["name"] for a in st["agents"]
                 if a["origin"] == "user_imported"]
        self.assertIn("我的牌", names)
        self.assertEqual(
            len([a for a in st["agents"] if a["class_id"] == 2]), 2)
    def test_elimination_protects_imported(self):
        st = self.state()
        ls.ensure_roster(st, self.db, META, agents_per_class=2,
                         base_dir="/nonexistent", user_decks=USER)
        for a in st["agents"]:
            a["cr"] = 1000; a["games"] = 50
        ls.eliminate_and_refill(st, self.db, META,
                                agents_per_class=2,
                                base_dir="/nonexistent")
        self.assertTrue(any(a["origin"] == "user_imported"
                            for a in st["agents"]))
    def test_rankings_empty_and_ui(self):
        rows = ls.user_deck_rankings(self.state(), USER)
        self.assertFalse(rows[0]["in_roster"])
        self.assertIn("匯入牌組排名", SRC)
        self.assertIn("sandbox_user_table", SRC)
        self.assertIn("user_deck_rankings", SRC)

if __name__ == "__main__":
    unittest.main()
