# Step363 cross-attention 靜態測試（無 torch，真前向待本機）
import pathlib, re
ROOT = pathlib.Path(__file__).resolve().parents[1]
BRAIN = (ROOT/"sv_ai_v2/module_4_brain.py").read_text(encoding="utf-8")
ARMS = (ROOT/"sv_ai_v2/parallel_arms.py").read_text(encoding="utf-8")
SHARED = (ROOT/"sv_ai_v2/shared_model.py").read_text(encoding="utf-8")

def test_knob_default_off_and_first_option():
    assert 'os.environ.get("SV_CROSS_ATTN", "0") == "1"' in BRAIN
    first = ARMS.split("KNOB_OPTIONS = (",1)[1]
    assert first.index('"cross_attn"') < first.index('"self_ce_restore"')
    assert '"SV_CROSS_ATTN": "1"' in ARMS

def test_identity_zero_init():
    assert "self.out.weight.zero_()" in BRAIN
    assert "self.ffn2.weight.zero_()" in BRAIN
    assert "if self.cross_attn_enabled:" in BRAIN

def test_shapes_and_mask():
    assert "heads: int = 4" in BRAIN
    assert "torch.cat([my_items, opp_items], dim=1)" in BRAIN
    assert "attn.masked_fill(key_mask <= 0, -1e9)" in BRAIN
    # 參數帳：q/k/v/out 4*(64*64+64)+ffn(64*128+128+128*64+64)+norm2*128
    assert 4*(64*64+64)+(64*128+128+128*64+64)+256 == 33472

def test_load_compat_and_arch_detection():
    assert BRAIN.count('"cross_attn."') >= 3
    assert "model.cross_attn_enabled = True" in BRAIN
    assert '"arch": ("cross_attn"' in ARMS

def test_monitor_dose_line():
    assert "cross_attn_wo_norm" in SHARED and "attn_entropy" in SHARED
    assert "cross_attn_monitor_stats" in BRAIN
