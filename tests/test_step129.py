"""Step129：主流選擇下拉選單。python tests/test_step129.py"""
import os, unittest
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
SRC=open(os.path.join(ROOT,"sv_ai_v2","control_panel.py"),encoding="utf-8").read()
class T(unittest.TestCase):
    def test_dropdown_not_checkbox_row(self):
        for t in ("QToolButton","QMenu","QWidgetAction","InstantPopup",
                  "已選 {n}/{len(checks)} 套 ▾","_refresh_meta_button_text",
                  "全選","全不選","至少勾選 1 套"):
            self.assertIn(t,SRC)
        seg=SRC[SRC.index("def _build_sandbox_meta_selector"):SRC.index("def _set_all_meta")]
        self.assertNotIn("row.addWidget(box)",seg)  # 不再一排核取方塊
        self.assertIn("menu.addAction(wa)",seg)
    def test_persistence_unchanged(self):
        self.assertIn("load_selected_meta(self.base_dir)",SRC)
        self.assertIn("save_selected_meta(self.base_dir, slugs)",SRC)
if __name__=="__main__":
    unittest.main(verbosity=2)
