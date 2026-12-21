# -*- coding: utf-8 -*-
"""對照評估鏡像錨開跑前攔截（2026-12-21 實測教訓）。

起始備份 030 同時是 A 臂訓練原地覆寫的主體檔，下拉
預選它當錨，600 局跑完才跳鏡像警告、複合假過線。
攔截須在開跑前：同檔或同 fingerprint 直接擋並給改選
指示；正常錨（前一個備份）不擋；缺檔不猜、不擋。
"""
import os
import sys
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)


class TestAnchorBlockReason(unittest.TestCase):
    def _fn(self, mapping):
        return lambda path: mapping.get(os.path.basename(path))

    def test_same_file_as_a_blocked(self):
        from parallel_arms import compare_eval_anchor_block_reason
        reason = compare_eval_anchor_block_reason(
            "/x/data/model_backups/030_20261220_2053.pt",
            "/x/data_arm_b/model_backups/030_20261220_2053.pt",
            "/x/data/model_backups/030_20261220_2053.pt",
            fingerprint_fn=self._fn({}))
        self.assertIn("A 臂主體是同一個檔", reason)
        self.assertIn("前一個備份", reason)

    def test_same_fingerprint_as_b_blocked(self):
        from parallel_arms import compare_eval_anchor_block_reason
        reason = compare_eval_anchor_block_reason(
            "/x/data/model_backups/a.pt",
            "/x/data_arm_b/model_backups/b.pt",
            "/x/data/model_backups/anchor_copy.pt",
            fingerprint_fn=self._fn(
                {"a.pt": "aaaa", "b.pt": "bbbb",
                 "anchor_copy.pt": "bbbb"}))
        self.assertIn("B 臂主體同權重（鏡像", reason)

    def test_previous_backup_anchor_allowed(self):
        from parallel_arms import compare_eval_anchor_block_reason
        reason = compare_eval_anchor_block_reason(
            "/x/data/model_backups/030_20261220_2053.pt",
            "/x/data_arm_b/model_backups/030_20261220_2053.pt",
            "/x/data/model_backups/029_prev.pt",
            fingerprint_fn=self._fn(
                {"030_20261220_2053.pt": "aaaa",
                 "029_prev.pt": "cccc"}))
        self.assertIsNone(reason)

    def test_missing_fingerprint_not_blocked(self):
        from parallel_arms import compare_eval_anchor_block_reason
        reason = compare_eval_anchor_block_reason(
            "/x/a.pt", "/x/b.pt", "/x/anchor.pt",
            fingerprint_fn=lambda path: None)
        self.assertIsNone(reason)

    def test_no_snapshot_not_blocked(self):
        from parallel_arms import compare_eval_anchor_block_reason
        self.assertIsNone(compare_eval_anchor_block_reason(
            "/x/a.pt", "/x/b.pt", None,
            fingerprint_fn=lambda path: "aaaa"))


if __name__ == "__main__":
    unittest.main()
