# -*- coding: utf-8 -*-
"""線D26：compile 選擇句式二輪稽核。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa


def _groups(text):
    r = C(text, "測試")
    return r, [(b["choose_group"],
                [a["action_type"] for a in b["actions"]])
               for b in r["branches"]]


class TestD26(unittest.TestCase):
    def test_period_and_comma_header(self):
        for text in ("入場曲 選擇1項。抽1張卡片。回復2點生命值",
                     "入場曲 選擇1項，抽1張卡片或回復2點生命值"):
            r, g = _groups(text)
            self.assertEqual(g, [(1, ["draw"]), (1, ["heal"])], text)
            self.assertFalse(r["needs_llm"], text)

    def test_from_below_choose_one(self):
        for text in ("入場曲 從下列效果中任選1個：抽1張卡片；回復2點生命值",
                     "入場曲 從以下效果中選擇1個：抽1張卡片；回復2點生命值"):
            r, g = _groups(text)
            self.assertEqual(g, [(1, ["draw"]), (1, ["heal"])], text)
            self.assertFalse(r["needs_llm"], text)

    def test_implicit_or(self):
        for text in ("入場曲 抽1張卡片，或回復2點生命值",
                     "入場曲 抽1張卡片或者回復2點生命值"):
            r, g = _groups(text)
            self.assertEqual(g, [(1, ["draw"]), (1, ["heal"])], text)
            self.assertFalse(r["needs_llm"], text)
        r, g = _groups("【融合】「甲」或「乙」。入場曲 抽1張卡片")
        self.assertEqual(g, [(0, ["draw"])])

    def test_buff_keyword_or(self):
        r, g = _groups("入場曲 給予1個自己的從者+1/+0或+0/+1")
        self.assertEqual(g, [(1, ["buff_ally"]), (1, ["buff_ally"])])
        r, g = _groups("入場曲 給予1個自己的從者【疾馳】或【守護】")
        self.assertEqual(g, [(1, ["gain_keyword"]),
                             (1, ["gain_keyword"])])
        self.assertFalse(r["needs_llm"])

    def test_target_type_or(self):
        for text in ("入場曲 選擇1個敵方從者或1個敵方護符，將其破壞",
                     "入場曲 破壞1個敵方從者或1個敵方護符"):
            r, g = _groups(text)
            self.assertEqual(
                g, [(1, ["destroy_opp_follower"]),
                    (1, ["destroy_amulet"])], text)
            self.assertFalse(r["needs_llm"], text)

    def test_chosen_target_or_no_comma(self):
        r, g = _groups("入場曲 選擇1個敵方從者，給予其2點傷害或將其破壞")
        self.assertEqual(g, [(1, ["dmg_follower"]),
                             (1, ["destroy_opp_follower"])])
        self.assertFalse(r["needs_llm"])

    def test_pre_choose_effect_kept_and_slash(self):
        r, g = _groups(
            "入場曲 抽1張卡片。選擇1項：回復2點生命值；"
            "給予敵方主戰者2點傷害")
        self.assertEqual(g, [(0, ["draw"]), (1, ["heal"]),
                             (1, ["dmg_face"])])
        self.assertFalse(r["needs_llm"])
        r, g = _groups("入場曲 選擇1項：抽1張卡片／回復2點生命值")
        self.assertEqual(g, [(1, ["draw"]), (1, ["heal"])])
        self.assertFalse(r["needs_llm"])


if __name__ == "__main__":
    unittest.main()
