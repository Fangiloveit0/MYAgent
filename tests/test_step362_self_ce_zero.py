import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np
import shared_model as sm
import parallel_arms as pa

def test_coef_weights():
    w = sm.pi_ce_coef_weights(np.array([0,1,0,1],dtype=np.int8), self_coef=0.0)
    assert list(w) == [0.0, 0.15, 0.0, 0.15]
    w = sm.pi_ce_coef_weights(np.array([0,1],dtype=np.int8))
    assert list(w) == [sm.SELF_CE_COEF, 0.15]
    assert sm.SELF_CE_COEF == 0.0  # Step365 預設歸零

def _sample(src):
    state = tuple(np.zeros(sh, dtype=np.float32) for sh in sm._STATE_SHAPES) + (np.zeros(19,dtype=np.int16),)
    pi = np.zeros(246, dtype=np.float32); pi[0]=1.0
    return (state, pi, 1.0, 0, src)

def test_buffer_roundtrip(tmp_path=None):
    import tempfile
    d = tempfile.mkdtemp()
    path = os.path.join(d, "buf.npz")
    info = sm.append_training_samples([_sample(0), _sample(1)], path=path)
    assert info["ok"], info
    arrays, meta = sm.load_buffer_arrays(path=path)
    assert list(arrays["pi_src"]) == [0,1]
    samples, _ = sm.load_training_samples(path=path)
    assert [s[4] for s in samples] == [0,1]

def test_old_buffer_no_src():
    # 無 pi_src 欄位舊檔：load 補全 0
    import tempfile, json
    d = tempfile.mkdtemp(); path=os.path.join(d,"old.npz")
    arr = sm._samples_to_arrays([_sample(1)])
    arr.pop("pi_src")
    np.savez(path, meta=np.asarray(json.dumps({"schema": sm.BUFFER_SCHEMA, "cumulative_added":1, "samples":1})), **arr)
    arrays, _ = sm.load_buffer_arrays(path=path)
    assert list(arrays["pi_src"]) == [0]

def test_knob_restore():
    # Step365：預設已 0，選項改回退對照 0.15
    k = pa.knob_by_key("self_ce_restore")
    assert k["env"] == {"SV_SELF_CE_COEF": "0.15"}
    assert pa.common_env_for_knob(k) == {}

def test_monitor():
    line = sm.format_search_distill_monitor({"self_ce_coef":0.0,"ext_ce_coef":0.15,"pi_src_ext_rate":0.02})
    assert "self_ce=0.0" in line and "外部片率=0.02" in line
