import os, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = open(os.path.join(ROOT, "sv_ai_v2", "control_panel.py"),
           encoding="utf-8").read()

class Step122(unittest.TestCase):
    def test_button_in_control_row(self):
        # 按鈕建立在 button_row（啟動/先跑一輪/停止/重設參數同排），
        # 且在 header 加入版面前，排行榜之前常駐可見
        btn = SRC.index('QPushButton("重設AI牌組+清變體")')
        self.assertLess(SRC.index("sandbox_reset_params_btn ="), btn)
        self.assertLess(btn, SRC.index("header_layout.addLayout(button_row)"))
        self.assertLess(btn, SRC.index("排行榜（全部現役"))
        self.assertIn("button_row.addWidget(self.sandbox_reset_all_btn)", SRC)
        self.assertEqual(SRC.count("sandbox_reset_all_btn = QPushButton"), 1)

    def test_wiring_calls_backend(self):
        self.assertIn("lambda checked=False: "
                      "self._on_reset_all_agent_decks()", SRC)
        self.assertIn("from ladder_sandbox import reset_all_agent_decks", SRC)
        self.assertIn("reset_all_agent_decks(base_dir=self.base_dir)", SRC)

    def test_confirm_dialog_text(self):
        for needle in ("模型參數備份", "高分主流構築", "匯入的牌組",
                       "全部變體", "僅輪替合法卡", "_confirm_step"):
            self.assertIn(needle, SRC)

if __name__ == "__main__":
    unittest.main()
