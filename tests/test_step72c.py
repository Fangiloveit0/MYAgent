"""Step72 子任務 C 測試：合成語料擴大（222 -> 332 例）。

涵蓋：語料結構（schema exact/approx/gap、expect_flag=(schema==gap)、
id/text 唯一、approx 欄位同步）、新增 110 例類別配比（條件丟棄/
未知觸發/替代形態/沉默/紋章倒數/交換手牌/具名 token/X 依數量/
選擇模式/多段複合/WB 機制/對抗性雜項）、WB 機制關鍵字覆蓋、
靜默誤解析與過度標記不超出 Step72C 已知清單（編譯器修正後清單
可縮小；出現清單外新靜默即失敗）。
執行：python3 tests/test_step72c.py（在 step72/ 目錄下）
"""
import collections
import json
import os
import sys
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "effects_inventory"))
try:
    import pydantic  # noqa: F401
except ModuleNotFoundError:
    _stub = types.ModuleType("pydantic")

    class _BM:
        def __init__(self, **k):
            self.__dict__.update(k)

        def model_dump(self):
            return dict(self.__dict__)

    _stub.BaseModel = _BM
    _stub.Field = lambda default=None, default_factory=None, description="": \
        default_factory() if default_factory else default
    sys.modules["pydantic"] = _stub

from compile_effects_llm import compile_with_local_heuristic as C  # noqa: E402
import inventory  # noqa: E402

with open(os.path.join(ROOT, "effects_inventory", "corpus.json"),
          encoding="utf-8") as f:
    ENTRIES = json.load(f)["entries"]
NEW = [e for e in ENTRIES if e.get("src") == "step72c"]

# Step72C 盤點發現（2026-12-13，inventory.py 實跑）；本輪不改編譯器，
# 清單交主代理修正。修正後可自清單移除，新增靜默/過度標記須先入列。
KNOWN_SILENT = set()  # Step72 整合後靜默誤解析歸零
KNOWN_OVER = set()  # Step72 整合後過度標記歸零


class TestCorpusStructure(unittest.TestCase):
    def test_size_and_uniqueness(self):
        self.assertGreaterEqual(len(ENTRIES), 320)
        self.assertEqual(len(ENTRIES), 332)
        self.assertEqual(len(NEW), 110)
        self.assertEqual(len({e["id"] for e in ENTRIES}), len(ENTRIES))
        self.assertEqual(len({e["text"] for e in ENTRIES}), len(ENTRIES))

    def test_schema_and_expect_flag(self):
        for e in ENTRIES:
            self.assertIn(e["schema"], ("exact", "approx", "gap"), e["id"])
            self.assertIsInstance(e["expect_flag"], bool, e["id"])
            self.assertEqual(e["expect_flag"], e["schema"] == "gap", e["id"])
            self.assertEqual(bool(e.get("approx")),
                             e["schema"] == "approx", e["id"])
            self.assertTrue(e["text"].strip(), e["id"])
            self.assertTrue(e["cat"].strip(), e["id"])
        dist = collections.Counter(e["schema"] for e in ENTRIES)
        self.assertEqual(dist, {"exact": 210, "approx": 69, "gap": 53})

    def test_new_category_quotas(self):
        cats = collections.Counter(e["cat"] for e in NEW)
        self.assertEqual(cats, {
            "條件丟棄": 10, "未知觸發": 10, "替代形態": 8,
            "沉默/失去能力": 6, "紋章/倒數": 6, "交換手牌/手牌干擾": 6,
            "具名token": 8, "X點依數量變化": 12, "選擇模式": 6,
            "多段複合": 10, "WB機制(策動/證據/融合/連携)": 18,
            "對抗性雜項": 10})

    def test_wb_mechanism_coverage(self):
        blob = "\n".join(e["text"] for e in ENTRIES)
        for kw in ("策動", "證據", "融合", "連携", "信仰", "奧義",
                   "解放奧義", "爆能強化", "協作", "土之秘術", "死靈術",
                   "葬送", "覺醒", "連擊", "亡者召還", "魔力增幅",
                   "土之印", "激奏", "結晶", "進化", "超進化"):
            self.assertIn(kw, blob, kw)

    def test_adversarial_coverage(self):
        blob = "\n".join(e["text"] for e in NEW)
        for kw in ("捨棄", "紋章", "倒數", "交換手牌", "失去所有能力",
                   "選擇2個模式", "否則"):
            self.assertIn(kw, blob, kw)


class TestInventoryOutcomes(unittest.TestCase):
    def test_outcome_classifier(self):
        self.assertEqual(inventory.outcome({"expect_flag": True}, True),
                         "correctly_flagged")
        self.assertEqual(inventory.outcome({"expect_flag": True}, False),
                         "silent_misparse")
        self.assertEqual(inventory.outcome({"expect_flag": False}, True),
                         "over_flagged")
        self.assertEqual(inventory.outcome({"expect_flag": False}, False),
                         "ok_parsed")

    def test_no_unknown_silent_or_over(self):
        silent, over, needs = set(), set(), 0
        for e in ENTRIES:
            flagged = C(e["text"])["needs_llm"]
            needs += flagged
            if e["expect_flag"] and not flagged:
                silent.add(e["id"])
            if not e["expect_flag"] and flagged:
                over.add(e["id"])
        self.assertLessEqual(silent, KNOWN_SILENT,
                             f"新靜默誤解析: {sorted(silent - KNOWN_SILENT)}")
        self.assertLessEqual(over, KNOWN_OVER,
                             f"新過度標記: {sorted(over - KNOWN_OVER)}")
        # needs_llm = 正確標記 + 過度標記；gap 總數 = 正確標記 + 靜默
        gap_n = sum(e["schema"] == "gap" for e in ENTRIES)
        self.assertEqual(needs, gap_n - len(silent) + len(over))


if __name__ == "__main__":
    unittest.main(verbosity=2)
