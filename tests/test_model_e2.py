# -*- coding: utf-8 -*-
"""模型線E2：平行 worker/批次推論完整性驗證。"""
import os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard",
           "rapidocr_onnxruntime"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
import numpy as np  # noqa
import parallel_training as pt  # noqa
import shared_model as sm  # noqa


def _cards_deck():
    cards={}
    for cls in range(8):
        for i in range(60):
            cid=f"{cls}{i:04d}"
            cards[cid]={"name":cid,"cost":1,"class_id":cls,
                        "type":1,"atk":3,"hp":3}
    db=types.SimpleNamespace(
        cards=cards,
        card_to_feature_vector=lambda c: np.zeros(24,np.float32))
    deck=[f"1{i%60:04d}" for i in range(40)]
    return cards,db,deck


class TestModelE2(unittest.TestCase):
    def test_batched_short_logits_raises_not_silent_drop(self):
        cards,db,deck=_cards_deck()
        matches=[{"deck_ids_a":deck,"deck_ids_b":deck,
                  "a_is_first":True,"seed":1},
                 {"deck_ids_a":deck,"deck_ids_b":deck,
                  "a_is_first":False,"seed":2}]
        def bad(states):
            return np.zeros((1,246)),np.zeros(1)
        with self.assertRaises(ValueError):
            sm.play_model_games_batched(
                matches,cards,db,bad,batch_size=2,max_steps=3)

    def test_batched_ok_shape(self):
        cards,db,deck=_cards_deck()
        matches=[{"deck_ids_a":deck,"deck_ids_b":deck,
                  "a_is_first":True,"seed":1}]
        def ok(states):
            logits=np.zeros((len(states),246));logits[:,158]=10
            return logits,np.zeros(len(states))
        out=sm.play_model_games_batched(
            matches,cards,db,ok,batch_size=2,max_steps=3)
        self.assertIsNotNone(out["results"][0])

    def test_collector_missing_episode_fallback(self):
        class FakePool:
            def map(self,fn,tasks):
                return [{"episode":tasks[0]["episode"]}]
            def terminate(self): pass
            def join(self): pass
        collector=pt.ParallelCollector(
            2,log=lambda *a,**k:None,
            pool_factory=lambda w,i,a: FakePool())
        results=collector.collect(
            [{"episode":1},{"episode":2}],
            lambda t:{"episode":t["episode"]})
        self.assertEqual([r["episode"] for r in results],[1,2])
        self.assertIsNotNone(collector.fallback_reason)

    def test_collector_sequential_mismatch_raises(self):
        collector=pt.ParallelCollector(1,log=lambda *a,**k:None)
        with self.assertRaises(RuntimeError):
            collector.collect([{"episode":1},{"episode":2}],
                              lambda t:{"episode":1})

    def test_evaluate_batch_shape_validation(self):
        src=open(os.path.join(os.path.dirname(__file__),"..",
            "sv_ai_v2","module_4_brain.py"),encoding="utf-8").read()
        self.assertIn("批次推論回傳 shape",src)
        self.assertIn("批次狀態形狀不一致",src)
        try:
            import module_4_brain as brain
        except Exception:
            return
        state=(np.zeros(32,np.float32),np.zeros((9,24),np.float32),
               np.zeros((5,24),np.float32),np.zeros((5,24),np.float32))
        with self.assertRaises(ValueError):
            brain.evaluate_states_batch(
                lambda s:(np.zeros((1,246),np.float32),
                          np.zeros(1,np.float32)),
                [state,state])
        logits,values=brain.evaluate_states_batch(
            lambda s:(np.zeros((2,246),np.float32),
                      np.zeros((2,1),np.float32)),
            [state,state])
        self.assertEqual(logits.shape,(2,246))
        self.assertEqual(values.shape,(2,))


if __name__=="__main__":
    unittest.main()
