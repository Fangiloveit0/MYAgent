# -*- coding: utf-8 -*-
"""線F10：條件判定全表稽核。"""
import json, os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa

def _env():
    e=SVHeadlessEnv([],[],seed=10)
    e.hands=[[],[]];e.boards=[[],[]];e.decks=[[],[]]
    e.hp=[20,20];e.cur_pp=[10,10];e.max_pp=[10,10]
    return e

def _run(br):
    e=_env()
    card={"name":"x","cost":1,"effects_v2":{"branches":[br]}}
    e.execute_compiled_branches(card,trigger="fanfare",owner=0)
    return e

_ACT=[{"action_type":"dmg_face","value":3}]

class TestF10(unittest.TestCase):
    def test_unknown_metric_op_not_fire(self):
        for metric,op,th in (("bogus","<=",0),("bogus","==",0),
                             ("","<=",0),("my_hp","!=",1),
                             ("named_on_board__count",">=",0),
                             ("my_board_original_cost_x_count","<=",0)):
            e=_run({"trigger":"fanfare","condition_type":"threshold",
                    "condition_metric":metric,"condition_op":op,
                    "condition_threshold":th,"actions":_ACT})
            self.assertEqual(e.hp[1],20,(metric,op))
        # 已知 metric/op 照常
        e=_run({"trigger":"fanfare","condition_type":"threshold",
                "condition_metric":"my_hp","condition_op":">=",
                "condition_threshold":10,"actions":_ACT})
        self.assertEqual(e.hp[1],17)
        e=_run({"trigger":"fanfare","condition_type":"threshold",
                "condition_metric":"my_board_original_cost_1_count",
                "condition_op":"<=","condition_threshold":0,
                "actions":_ACT})
        self.assertEqual(e.hp[1],17)

    def test_negative_consumption_no_gain(self):
        e=_run({"trigger":"fanfare","condition_type":"faith",
                "condition_threshold":-5,"actions":_ACT})
        self.assertEqual(e.faith_count[0],0)
        e=_run({"trigger":"fanfare","condition_type":"earth_rite",
                "condition_threshold":-2,"actions":_ACT})
        self.assertEqual(e.earth_sigils[0],0)
        e=_run({"trigger":"fanfare","condition_type":"enhance",
                "condition_threshold":0,"actions":_ACT})
        self.assertEqual(e.cur_pp[0],10)

    def test_threshold_none_no_crash(self):
        e=_run({"trigger":"fanfare","condition_type":"combo",
                "condition_threshold":None,"actions":_ACT})
        self.assertEqual(e.hp[1],17)

    def test_override_metrics_all_known(self):
        path=os.path.join(os.path.dirname(__file__),"..",
                          "sv_ai_v2","effect_overrides.json")
        d=json.load(open(path,encoding="utf-8"))
        for v in d["overrides"]:
            for b in v["effects"].get("branches",[]):
                if b.get("condition_type")=="threshold":
                    self.assertTrue(
                        SVHeadlessEnv._metric_known(
                            b.get("condition_metric","")),
                        (v.get("names"),b.get("condition_metric")))

if __name__=="__main__":
    unittest.main()
