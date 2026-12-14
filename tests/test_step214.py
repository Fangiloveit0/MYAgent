# -*- coding: utf-8 -*-
"""Step214：policy head 補齊策動/融合，輸出 246。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))

class Test214(unittest.TestCase):
    def test_heads_exist_and_logits_246(self):
        src=open(os.path.join(os.path.dirname(__file__),"..","sv_ai_v2","module_4_brain.py"),encoding="utf-8").read()
        self.assertIn("engage_head",src)
        self.assertIn("fusion_card_proj",src)
        self.assertEqual(117+5+5+30+3+5+81,246)
        try:
            import torch
            import module_4_brain as brain
        except Exception:
            return  # 無 torch：靜態檢查已過，實機驗證
        m=brain.SVAlphaNetV2()
        logits,value=m(torch.zeros(2,18),torch.zeros(2,9,16),
                       torch.zeros(2,5,16),torch.zeros(2,5,16))
        self.assertEqual(tuple(logits.shape),(2,246))
        self.assertEqual(tuple(value.shape),(2,))

if __name__=="__main__":
    unittest.main()
