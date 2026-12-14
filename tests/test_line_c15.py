# -*- coding: utf-8 -*-
"""線C15 推論批次：正規形狀/dtype/非有限/壞參數。"""
import contextlib, os, sys, types, unittest
for _n in ("cv2","httpx","imagehash","keyboard",
           "rapidocr_onnxruntime"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
if "torch" not in sys.modules:
    _t=types.ModuleType("torch");_nn=types.ModuleType("torch.nn")
    class _M:
        def __call__(self,*a,**k): raise NotImplementedError
        def to(self,d): return self
        def eval(self): return self
        def parameters(self): return []
    class _L:
        def __init__(self,*a,**k): pass
        def __call__(self,x): return x
    _nn.Module=_M;_nn.Sequential=_L;_nn.Linear=_L
    _nn.LayerNorm=_L;_nn.GELU=_L;_nn.Tanh=_L
    _f=types.ModuleType("torch.nn.functional")
    _f.gelu=lambda x:x;_f.softmax=lambda x,dim=-1:x
    _f.log_softmax=lambda x,dim=-1:x;_f.mse_loss=lambda a,b:0.0
    _nn.functional=_f;_t.nn=_nn;_t.Tensor=object
    _t.device=lambda n:n
    _t.cuda=types.SimpleNamespace(is_available=lambda:False)
    _t.no_grad=contextlib.nullcontext
    _t.from_numpy=lambda a:a
    _t.tensor=lambda a,device=None:a
    _t.optim=types.SimpleNamespace(AdamW=lambda *a,**k:
        types.SimpleNamespace(zero_grad=lambda:None,step=lambda:None))
    _t.load=lambda *a,**k:{};_t.save=lambda *a,**k:None
    sys.modules.setdefault("torch",_t)
    sys.modules.setdefault("torch.nn",_nn)
    sys.modules.setdefault("torch.nn.functional",_f)
_qw=types.ModuleType("PyQt6.QtWidgets")
_qw.QApplication=object;_qw.QWidget=object
_q=types.ModuleType("PyQt6");_q.QtWidgets=_qw
sys.modules.setdefault("PyQt6",_q)
sys.modules.setdefault("PyQt6.QtWidgets",_qw)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
import numpy as np  # noqa
import shared_model as sm  # noqa
from module_4_brain import evaluate_states_batch  # noqa

def _st(v=0.0):
    return (np.full(32,v,np.float32),np.zeros((9,24),np.float32),
            np.zeros((5,24),np.float32),np.zeros((5,24),np.float32))
def _fwd(stacked):
    return (np.zeros((len(stacked[0]),246),np.float32),
            np.zeros(len(stacked[0]),np.float32))

class TestC15(unittest.TestCase):
    def test_old_shape_rejected_list_and_int_normalized(self):
        old=(np.zeros(18,np.float32),np.zeros((9,16),np.float32),
             np.zeros((5,16),np.float32),np.zeros((5,16),np.float32))
        with self.assertRaises(ValueError):
            evaluate_states_batch(_fwd,[old])
        buffers=[None]*4
        seen=[]
        def fwd(s):
            seen.append([x.dtype for x in s]); return _fwd(s)
        for _ in range(2):  # list 第二輪原 .shape 崩潰
            logits,_=evaluate_states_batch(
                fwd,[tuple(x.tolist() for x in _st())],buffers)
            self.assertEqual(logits.shape,(1,246))
        evaluate_states_batch(
            fwd,[tuple(x.astype(np.int64) for x in _st())],buffers)
        self.assertTrue(all(d==np.float32 for d in seen[-1]))
        # 壞 buffers 型別不崩潰
        evaluate_states_batch(_fwd,[_st()],(None,)*4)

    def test_nonfinite_in_out_sanitized(self):
        bad=list(_st()); bad[0]=bad[0].copy(); bad[0][0]=np.nan
        def fwd(s):
            self.assertTrue(np.isfinite(s[0]).all())
            logits=np.full((1,246),np.nan); logits[0,3]=np.inf
            return logits,np.array([np.inf])
        logits,values=evaluate_states_batch(fwd,[tuple(bad)])
        self.assertTrue(np.isfinite(logits).all())
        self.assertGreater(logits[0,3],logits[0,0])
        self.assertEqual(float(values[0]),1.0)

    def test_batch_size_bad_values_fallback(self):
        for bad in ("x",float("nan"),float("inf")):
            self.assertEqual(sm.model_batch_size_for_workers(8,bad),64)
        self.assertEqual(
            sm.model_batch_size_for_workers(float("inf")),64)
        self.assertEqual(sm.model_batch_size_for_workers(2,16),16)

    def test_play_batched_bad_params_and_values_shape(self):
        cards={f"1{i:04d}":{"name":f"c{i}","cost":1,"class_id":1,
               "type":1,"atk":3,"hp":3} for i in range(60)}
        db=types.SimpleNamespace(
            cards=cards,
            card_to_feature_vector=lambda c:np.zeros(24,np.float32))
        deck=[f"1{i%60:04d}" for i in range(40)]
        m=[{"deck_ids_a":deck,"deck_ids_b":deck,
            "a_is_first":True,"seed":1,
            "sample_weight":float("nan")}]
        def ok(s):
            logits=np.zeros((len(s),246));logits[:,158]=10
            return logits,np.zeros(len(s))
        out=sm.play_model_games_batched(
            m,cards,db,ok,batch_size="x",max_steps=float("nan"))
        self.assertIsNotNone(out["results"][0])
        def badval(s):
            logits=np.zeros((len(s),246));logits[:,158]=10
            return logits,np.zeros(99)
        with self.assertRaises(ValueError):
            sm.play_model_games_batched(
                m,cards,db,badval,batch_size=1,max_steps=2)

if __name__=="__main__":
    unittest.main()
