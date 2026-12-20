# -*- coding: utf-8 -*-
"""速度批次（base 22ccc00）：branches 指紋快取等價性。

branches_fingerprint 須與 hash(repr(branches)) 逐值相同，
append 後長度驗證須失效重算；非 list 走原路徑。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from effect_features import branches_fingerprint  # noqa: E402


class TestBranchesFingerprint(unittest.TestCase):
    def test_equals_hash_repr(self):
        branches = [{"trigger": "fanfare",
                     "actions": [{"action_type": "draw", "n": 2}]}]
        self.assertEqual(branches_fingerprint(branches),
                         hash(repr(branches)))
        # 第二次命中快取仍逐值相同
        self.assertEqual(branches_fingerprint(branches),
                         hash(repr(branches)))

    def test_append_invalidates(self):
        branches = [{"trigger": "fanfare", "actions": []}]
        before = branches_fingerprint(branches)
        branches.append({"trigger": "last_words", "actions": []})
        self.assertEqual(branches_fingerprint(branches),
                         hash(repr(branches)))
        self.assertNotEqual(before, branches_fingerprint(branches))

    def test_non_list_passthrough(self):
        self.assertEqual(branches_fingerprint(None),
                         hash(repr(None)))
        self.assertEqual(branches_fingerprint([]),
                         hash(repr([])))

    def test_distinct_lists_distinct_fp(self):
        a = [{"trigger": "fanfare", "actions": []}]
        b = [{"trigger": "last_words", "actions": []}]
        self.assertNotEqual(branches_fingerprint(a),
                            branches_fingerprint(b))


if __name__ == "__main__":
    unittest.main()
