"""Step121 刪除舊模型。待本機: python tests/test_step121.py 預期7項。"""
import os,sys,tempfile,unittest
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."));SRC=os.path.join(ROOT,"sv_ai_v2");sys.path.insert(0,SRC)
import model_registry as mr
class T(unittest.TestCase):
 def setUp(self):
  self.d=tempfile.mkdtemp();os.makedirs(os.path.join(self.d,"data","model_backups"))
  self.cur=os.path.join(self.d,"data","sv_eval_model_v2.pt");open(self.cur,"wb").write(b"cur")
  self.bak=os.path.join(self.d,"data","model_backups","sv_eval_model_v2_20261213_120000.pt");open(self.bak,"wb").write(b"old")
 def test_delete_backup(self):
  r=mr.delete_model_backup(self.bak,self.d);self.assertTrue(r["ok"]);self.assertFalse(os.path.exists(self.bak));self.assertIn("size_mb",r);self.assertIn("mtime",r)
 def test_current_refused(self):
  self.assertFalse(mr.delete_model_backup(self.cur,self.d)["ok"]);self.assertTrue(os.path.exists(self.cur))
 def test_protected_refused(self):
  self.assertFalse(mr.delete_model_backup(self.bak,self.d,protected_paths=[self.bak])["ok"]);self.assertTrue(os.path.exists(self.bak))
 def test_traversal_refused(self):
  evil=os.path.join(self.d,"data","model_backups","..","sv_eval_model_v2_20261213_120000.pt")
  self.assertFalse(mr.is_deletable_backup(evil,self.d))
 def test_wrong_name_refused(self):
  # 線CL255：改名後檔名無時間後綴，備份目錄 .pt 皆可刪；
  # 目錄外/穿越仍拒（test_traversal_refused）
  p=os.path.join(self.d,"data","model_backups","other.pt");open(p,"wb").write(b"x")
  self.assertTrue(mr.delete_model_backup(p,self.d)["ok"]);self.assertFalse(os.path.exists(p))
 def test_missing(self):self.assertFalse(mr.delete_model_backup(os.path.join(self.d,"nope.pt"),self.d)["ok"])
 def test_ui_wiring(self):
  src=open(os.path.join(SRC,"control_panel.py"),encoding="utf-8").read()
  # 線CL255：刪除內建下拉清單每列，外部按鈕已移除
  for k in ("_ModelComboBox","_on_delete_model","_on_delete_live_model","_live_running_weights","_refresh_live_model_combo()","大小：","時間："):self.assertIn(k,src)
if __name__=="__main__":unittest.main()
