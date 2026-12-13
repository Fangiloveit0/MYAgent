"""Step120 回放彈窗可調大小。待本機: python tests/test_step120.py 預期5項。"""
import os,sys,unittest
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."));SRC=os.path.join(ROOT,"sv_ai_v2");sys.path.insert(0,SRC)
import control_panel as cp
class T(unittest.TestCase):
 def test_defaults(self):
  self.assertEqual(cp.REPLAY_DIALOG_DEFAULT_SIZE,(960,640));self.assertEqual(cp.REPLAY_DIALOG_MIN_SIZE,(640,480))
 def test_clamp(self):
  self.assertEqual(cp.clamp_replay_dialog_size(100,100),(640,480));self.assertEqual(cp.clamp_replay_dialog_size(1200,800),(1200,800));self.assertEqual(cp.clamp_replay_dialog_size("x",None),(960,640))
 def test_wiring(self):
  src=open(os.path.join(SRC,"control_panel.py"),encoding="utf-8").read()
  for k in ("setSizeGripEnabled(True)","QSettings","_restored_size","_save_size","resizeEvent","setWidgetResizable(True)","board_scroll"):self.assertIn(k,src)
 def test_no_fixed_big(self):
  src=open(os.path.join(SRC,"control_panel.py"),encoding="utf-8").read();self.assertNotIn("resize(1280, 860)",src)
 def test_close_saves(self):
  src=open(os.path.join(SRC,"control_panel.py"),encoding="utf-8").read();seg=src[src.index("def closeEvent"):];self.assertIn("self._save_size()",seg[:400])
if __name__=="__main__":unittest.main()
