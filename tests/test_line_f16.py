# -*- coding: utf-8 -*-
"""線F16 compile 回手/消失句式。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from compile_effects_llm import _extract_actions  # noqa

def acts(t):
    a,_=_extract_actions(t)
    return [(x["action_type"],x.get("target"),x.get("side")) for x in a]

class TestF16(unittest.TestCase):
    def test_vanish_follower(self):
        self.assertEqual(acts("使1個敵方從者消失。"),
            [("banish_follower","chosen_opp_follower",None)])
        self.assertEqual(acts("使敵方全體從者消失。"),
            [("banish_follower","all_opp_followers",None)])
        self.assertEqual(acts("使1個自己的從者消失。"),
            [("banish_follower","chosen_my_follower",None)])
    def test_amulet_card_bounce_banish(self):
        self.assertEqual(acts("將1個敵方護符返回手牌。"),
            [("bounce_follower","chosen_opp_card",None)])
        self.assertEqual(acts("將1個卡片返回手牌。"),
            [("bounce_follower","chosen_any_card",None)])
        self.assertEqual(acts("使1個敵方護符消失。"),
            [("banish_follower","chosen_opp_card",None)])
        self.assertEqual(acts("使全部敵方護符消失。"),
            [("banish_amulet",None,"opp")])
    def test_no_double_banish(self):
        self.assertEqual(len(acts("將1個敵方從者放逐。")),1)

if __name__=="__main__":
    unittest.main()
