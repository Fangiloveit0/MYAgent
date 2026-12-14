# -*- coding: utf-8 -*-
"""線B17：沙盒對局蒐集防護。"""
import os, random, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard",
           "rapidocr_onnxruntime"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
import numpy as np  # noqa
import ladder_sandbox as ls  # noqa
import shared_model as sm  # noqa

class TestB17(unittest.TestCase):
    def test_max_steps_nonpositive_not_all_draw(self):
        cards={f"1{i:04d}":{"name":str(i),"cost":1,"class_id":1,
                            "type":1,"atk":3,"hp":3}
               for i in range(60)}
        db=types.SimpleNamespace(
            cards=cards,
            card_to_feature_vector=lambda c: np.zeros(24,np.float32))
        deck=[f"1{i%60:04d}" for i in range(40)]
        def ok(states):
            l=np.zeros((len(states),246));l[:,158]=10
            return l,np.zeros(len(states))
        out=sm.play_model_games_batched(
            [{"deck_ids_a":deck,"deck_ids_b":deck,
              "a_is_first":True,"seed":1}],
            cards,db,ok,max_steps=0)
        self.assertGreater(out["evaluator_calls"],0)

    def test_schedule_bad_games_per_agent(self):
        agents=[{"id":i,"cr":1500,"first_games":0}
                for i in range(4)]
        for bad in (float("nan"),float("inf"),"x",None):
            sched=ls.schedule_round(agents,bad,
                                    rng=random.Random(1))
            self.assertEqual(
                len(sched),
                2*ls.DEFAULT_GAMES_PER_AGENT_PER_ROUND)
        self.assertEqual(len(ls.schedule_round(
            agents,0,rng=random.Random(1))),2)

    def test_pair_nan_cr_finite(self):
        agents=[{"id":1,"cr":float("nan")},
                {"id":2,"cr":float("inf")},
                {"id":3,"cr":1490},{"id":4,"cr":1510}]
        pairs,byes=ls.pair_agents(agents,rng=random.Random(1))
        self.assertEqual(len(pairs),2);self.assertEqual(byes,[])
        ids=sorted(x["id"] for pair in pairs for x in pair)
        self.assertEqual(ids,[1,2,3,4])

    def test_run_round_invalid_outcome_skipped(self):
        # 注入 play_fn 回 NaN：不記錄 CR/局數、不誤判和局
        db,pool=_db_pool()
        state,_=ls.create_sandbox_state(
            db,meta_pool=pool,rng=random.Random(1))
        summary=ls.run_round(
            state,db,meta_pool=pool,games_per_agent=1,
            agents_per_class=10,rng=random.Random(2),
            play_fn=lambda a,b,f,s: float("nan"),workers=1)
        self.assertEqual(summary["games"],0)
        self.assertTrue(all(a["games"]==0
                            for a in state["agents"]))

def _db_pool():
    cards={}
    for cls in range(8):
        for i in range(60):
            cards[f"{cls}{i:04d}"]={
                "name":f"卡{cls}-{i}","cost":1,"class_id":cls,
                "type":1,"atk":2,"hp":2,
                "is_include_rotation":True}
    db=types.SimpleNamespace(cards=cards)
    def deck(cls,off):
        ids=[]
        for i in range(14):
            ids+=[f"{cls}{(off+i)%60:04d}"]*3
        return ids[:40]
    pool=[]
    for cls in range(1,8):
        for a in range(2):
            pool.append({"name":f"主流{cls}-{a}",
                         "slug":f"arch{cls}_{a}",
                         "class_id":cls,"prior":0.5,
                         "deck_ids":deck(cls,a*7),
                         "variants":[{"name":f"變體{j}",
                                      "weight":1.0,
                                      "deck_ids":deck(cls,a*7+j+1)}
                                     for j in range(2)]})
    return db,pool

if __name__=="__main__":
    unittest.main()
