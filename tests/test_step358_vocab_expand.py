import json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np
import card_vocab as cv

class ExpandTest(unittest.TestCase):
    def test_expand_append_only_and_persist(self):
        with tempfile.TemporaryDirectory() as d:
            vpath = os.path.join(d, "vocab.json")
            base = cv.generate_vocab()
            json.dump(base, open(vpath, "w"))
            cards = {"10009999": {"id": "10009999", "name": "測試卡"},
                     "10001210": {"id": "10001210", "name": "舊卡"}}
            cpath = os.path.join(d, "cards.json")
            json.dump(cards, open(cpath, "w"))
            added = cv.expand_vocab_from_cards(cpath, vpath)
            self.assertEqual(added, 1)
            out = json.load(open(vpath))
            self.assertEqual(out["mapping"]["10001210"],
                             base["mapping"]["10001210"])
            self.assertEqual(out["mapping"]["10009999"],
                             base["vocab_size"])
            # 再跑無新卡回 0
            self.assertEqual(
                cv.expand_vocab_from_cards(cpath, vpath), 0)

    def test_unknown_rate_present_only(self):
        self.assertAlmostEqual(
            cv.unknown_rate(np.array([[0, 0, 1, 5]])), 0.5)
        self.assertIsNone(cv.unknown_rate(np.zeros((2, 19))))

if __name__ == "__main__":
    unittest.main()
