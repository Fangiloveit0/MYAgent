# -*- coding: utf-8 -*-
"""Step365 self_ce 預設歸零併主線。

證據：雙臂長段新錨029複合+3.50pp、新seed20261221
複驗複合+1.25pp>0（checkpoint級）。預設0、env可回
0.15、外部片0.15不變、B下拉改回退對照防劑量搞反。
"""
import os, subprocess, sys
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
sys.path.insert(0, os.path.join(ROOT,"sv_ai_v2"))
import numpy as np
import shared_model as sm
import parallel_arms as pa

def _coef_in_subprocess(env_extra):
    env={k:v for k,v in os.environ.items() if k!="SV_SELF_CE_COEF"}
    env.update(env_extra)
    out=subprocess.check_output(
        [sys.executable,"-c",
         "import sys; sys.path.insert(0,'sv_ai_v2');"
         "import shared_model as sm; print(sm.SELF_CE_COEF)"],
        cwd=ROOT, env=env, text=True)
    return float(out.strip().splitlines()[-1])

def test_default_zero():
    assert _coef_in_subprocess({}) == 0.0

def test_env_override_restore():
    assert _coef_in_subprocess({"SV_SELF_CE_COEF":"0.15"}) == 0.15

def test_ext_coef_unchanged():
    w=sm.pi_ce_coef_weights(np.array([0,1],dtype=np.int8), self_coef=0.0)
    assert list(w)==[0.0,0.15]
    assert sm.PI_DISTILL_COEF==0.15

def test_knob_is_restore_not_zero():
    k=pa.knob_by_key("self_ce_restore")
    assert k["env"]=={"SV_SELF_CE_COEF":"0.15"}
    assert "回退" in k["label"]
    assert pa.knob_by_key("self_ce_zero") is None

def test_monitor_dose_line():
    line=sm.format_search_distill_monitor(
        {"self_ce_coef":0.0,"ext_ce_coef":0.15,"pi_src_ext_rate":0.04})
    assert "self_ce=0.0" in line and "ext_coef=0.15" in line
