"""進化盛行率儀器純函式測試（零語意計數）。"""
import os
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "sv_ai_v2"))

from shared_model import (
    aggregate_evolution_instrument,
    format_search_distill_monitor,
    record_evolution_instrument_decision,
    record_evolution_instrument_search,
    record_evolution_instrument_teacher)


def test_decision_strata_and_rates():
    m = {}
    # lo：合法、門擋、raw 未進化、最終進化
    record_evolution_instrument_decision(
        m, -0.9, True, 1, 158, 118,
        masked=2, masked_after_attack=1)
    # lo：合法、門通過、raw/最終都進化
    record_evolution_instrument_decision(
        m, -0.6, True, 5, 122, 122)
    # hi：不合法
    record_evolution_instrument_decision(
        m, 0.4, False, 5, 158, 158)
    # 壞 V 不計
    assert record_evolution_instrument_decision(
        m, "bad", True, 0, 117, 117) is None
    agg = aggregate_evolution_instrument(m)
    assert agg["evo_inst_decisions_lo"] == 2
    assert agg["evo_inst_legal_rate_lo"] == 1.0
    assert agg["evo_inst_gate_blocked_rate_lo"] == 0.5
    assert agg["evo_inst_taken_raw_rate_lo"] == 0.5
    assert agg["evo_inst_taken_final_rate_lo"] == 1.0
    assert agg["evo_inst_masked_after_attack_rate_lo"] == 0.5
    assert agg["evo_inst_legal_rate_hi"] == 0.0
    assert agg["evo_inst_taken_final_rate_hi"] is None


def test_search_and_teacher():
    m = {}
    record_evolution_instrument_search(m, -0.9, 0.30, 0.10)
    record_evolution_instrument_search(m, -0.8, 0.20, 0.10)
    record_evolution_instrument_teacher(m, -0.9, 119)
    record_evolution_instrument_teacher(m, -0.9, 158)
    agg = aggregate_evolution_instrument(m)
    assert agg["evo_inst_search_applied_lo"] == 2
    assert abs(agg["evo_inst_spi_diff_avg_lo"] - 0.15) < 1e-9
    assert agg["evo_inst_teacher_evo_rate_lo"] == 0.5


def test_monitor_format_contains_evo_segment():
    m = {}
    record_evolution_instrument_decision(
        m, -0.9, True, 1, 158, 118)
    mon = aggregate_evolution_instrument(m)
    s = format_search_distill_monitor(mon)
    assert "進化儀器劣合法=100.0%" in s
    assert "門擋=100.0%" in s
