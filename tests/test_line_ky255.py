"""線KY255 監控警戒判讀。

Nai 截圖主流專用：費用利用0.23-0.39、有牌空過0.31-0.39、
平均17.9-20.9回合、entropy0.38-0.46、探索0.05、步數37008。
synthetic 14套364局基線：啟發式 pp0.59/pass0.051/avg6.0/
fullPP0.012，隨機 pp0.64/pass0.015/avg7.5。
結論：原門檻(0.75/0.05/12)不可能恆警戒須校準；校準後
Nai模型值仍全警戒=真拖延（guard退火至0後學成保留），
guard保留下限0.25。
"""
import os, sys, types, unittest
import numpy as np
for n in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
          "pytesseract", "keyboard", "win32gui", "win32ui",
          "win32con"):
    sys.modules.setdefault(n, types.ModuleType(n))
p = types.ModuleType("pydantic"); p.BaseModel = object
p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", p)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
import shared_model as sm


class T(unittest.TestCase):
    def test_heuristic_baseline_passes_general(self):
        h = sm.training_health(
            {"entropy": 0.46, "pp_utilization": 0.59,
             "pass_with_play_rate": 0.051,
             "full_pp_pass_rate": 0.012, "avg_end_turn": 6.0})
        self.assertTrue(h["ok"], h)

    def test_nai_model_values_still_alert_meta(self):
        # Nai 截圖值校準後仍警戒，非調門檻消音
        h = sm.training_health(
            {"entropy": 0.42, "pp_utilization": 0.33,
             "pass_with_play_rate": 0.35,
             "avg_end_turn": 19.0}, sandbox_mode="meta_only")
        self.assertFalse(h["ok"])
        self.assertEqual(len(h["alerts"]), 3, h)

    def test_meta_thresholds_looser_than_general(self):
        m = {"entropy": 0.5, "pp_utilization": 0.47,
             "pass_with_play_rate": 0.11, "avg_end_turn": 15.0}
        self.assertTrue(sm.training_health(
            m, sandbox_mode="meta_only")["ok"])
        self.assertFalse(sm.training_health(m)["ok"])

    def test_full_pp_pass_alert(self):
        h = sm.training_health(
            {"entropy": 0.5, "pp_utilization": 0.6,
             "pass_with_play_rate": 0.05,
             "full_pp_pass_rate": 0.08, "avg_end_turn": 9.0})
        self.assertFalse(h["ok"])
        self.assertTrue(any("滿PP" in a for a in h["alerts"]))

    def test_guard_floor(self):
        self.assertEqual(sm.guard_strength(37008), sm.GUARD_MIN)
        self.assertEqual(sm.guard_strength(10 ** 9), sm.GUARD_MIN)
        self.assertEqual(sm.guard_strength(0), 1.0)
        # 弱偏好空過（邊際1<3.75）被遮罩，強意圖（邊際10）可空過
        mask = np.zeros(246); mask[0] = 1; mask[158] = 1
        logits = np.zeros(246); logits[158] = 1.0
        self.assertEqual(sm.choose_model_action(
            logits, mask, guard=sm.GUARD_MIN), 0)
        logits[158] = 10.0
        self.assertEqual(sm.choose_model_action(
            logits, mask, guard=sm.GUARD_MIN), 158)

    def test_ladder_passes_mode(self):
        src = open(os.path.join(
            ROOT, "sv_ai_v2", "ladder_sandbox.py"),
            encoding="utf-8").read()
        self.assertIn("_th(_m, sandbox_mode=mode)", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
