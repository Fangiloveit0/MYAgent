"""線BN255：token tribes 補齊二輪（BH255 一輪之後的其餘）。

查證（2026-12-15，GameWith JP / Game8 / AppMedia 卡頁 Type 欄）：
擊針看守 Type=アーティファクト（創造物 14）；其餘 14 張
Type=-/空，明示 tribes=[]（無特徵，與未知缺欄位區分，
BH255 傳播後 [] 為權威、不走名稱子字串誤判，如勇烈的
士兵名含「士兵」但無兵士特徵）。
未知不補：殭屍（WB 無此獨立 token，僅腐臭的殭屍）、
費心的雜役（未查得 Type 明文）、天晶的魔手（Type=
アサイラント，repo 無對應 tribe 編號）。
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "sv_ai_v2"))
from token_stats import lookup_token  # noqa: E402


class TestTokenTribesRound2(unittest.TestCase):
    def test_verified_tribes(self):
        expected = {
            "擊針看守": [14],
            "純真的報童": [], "好奇的探鼠": [], "心契的犬伴": [],
            "巨化熊": [], "地害之兔": [], "無心虐殺者‧菲亞": [],
            "神聖獵鷹": [], "伊萬里的小鬼": [], "魅力飛怪": [],
            "迷人的傑作": [], "天命子彈‧峇妮＆峇儂": [],
            "狂樂的襲擊者": [], "入神的實驗體": [],
            "勇烈的士兵": [],
        }
        for name, tribes in expected.items():
            hit = lookup_token(name)
            self.assertIsNotNone(hit, name)
            self.assertEqual(hit.get("tribes"), tribes, name)
            self.assertIn("Type", hit.get("source", ""), name)

    def test_unknown_not_guessed(self):
        # 線JV255 官方API查證：費心的雜役 tribes[]、天晶的魔手[19]
        self.assertEqual(lookup_token("費心的雜役")["tribes"], [])
        self.assertEqual(lookup_token("天晶的魔手")["tribes"], [19])


if __name__ == "__main__":
    unittest.main()
