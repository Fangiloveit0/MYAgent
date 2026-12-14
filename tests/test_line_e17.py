# -*- coding: utf-8 -*-
"""線E17 攻擊權二輪：_innate_attack_count 漏合併崩潰。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import Follower  # noqa

def mk(kw=None,sick=False,extra=None):
    c={"name":"x","type":"follower","cost":2,"atk":2,"hp":2,
       "keywords":kw or []};c.update(extra or {})
    return Follower(c,summon_sick=sick)

class TestE17(unittest.TestCase):
    def test_remove_innate_double_triple_no_crash(self):
        f=mk(["double_attack"]);f.remove_keyword("double_attack")
        self.assertEqual(f.attack_count,1)
        f=mk(["triple_attack"]);f.remove_keyword("triple_attack")
        self.assertEqual(f.attack_count,1)
    def test_temp_expire_keeps_innate_count(self):
        f=mk(extra={"attack_count":2})
        f.apply_keyword("double_attack",duration="until_end_of_turn")
        f.remove_temp_effects();self.assertEqual(f.attack_count,2)
        f=mk();f.apply_keyword("triple_attack",
                                duration="until_end_of_turn")
        f.remove_temp_effects();self.assertEqual(f.attack_count,1)
    def test_grant_remove_regrant(self):
        f=mk();f.attacks_used=1;f.can_attack=False
        f.attacked_this_turn=True
        f.apply_keyword("double_attack");self.assertTrue(f.can_attack)
        f.remove_keyword("double_attack")
        self.assertFalse(f.can_attack);self.assertEqual(f.attack_count,1)
        f.apply_keyword("double_attack");self.assertTrue(f.can_attack)

if __name__=="__main__":
    unittest.main()
