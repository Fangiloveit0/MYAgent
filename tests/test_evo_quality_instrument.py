"""進化品質儀器純函式測試（逐回合 opportunity）。"""
import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "sv_ai_v2"))

from shared_model import (
    aggregate_evo_quality, evo_trade_available,
    format_search_distill_monitor,
    record_evo_quality_decision)


def _f(atk, hp, used=0):
    return NS(atk=atk, hp=hp, attacks_used=used,
              attack_count=1)


def test_trade_available_static():
    env = NS(boards=[[_f(3, 3)], [_f(5, 5)]])
    mask = [0.0] * 159
    mask[117] = 1.0  # 進化後 5 攻可擊破 5 血
    assert evo_trade_available(env, 0, mask)
    env.boards[1] = [_f(6, 6)]
    assert not evo_trade_available(env, 0, mask)
    env.boards[0] = [_f(3, 3, used=1)]  # 已攻完
    env.boards[1] = [_f(5, 5)]
    assert not evo_trade_available(env, 0, mask)
    assert not evo_trade_available(None, 0, mask)


def test_per_turn_opportunity_and_missed_trade():
    m, st = {}, {}
    # lo 回合5：機會、貿易可、沒進化、結束仍有 EP
    record_evo_quality_decision(
        m, st, 5, -0.9, True, True, True, 0.10, 130, 130)
    record_evo_quality_decision(
        m, st, 5, -0.9, True, True, True, 0.10, 158, 158)
    # lo 回合6：進化 idx0 後貿易 tgt1
    record_evo_quality_decision(
        m, st, 6, -0.8, True, True, True, 0.20, 117, 117)
    record_evo_quality_decision(
        m, st, 6, -0.8, False, False, False, 0.0,
        127 + 1, 127 + 1)
    record_evo_quality_decision(
        m, st, 6, -0.8, False, False, False, 0.0, 158, 158)
    agg = aggregate_evo_quality(m)
    assert agg["evo_q_opp_lo"] == 2  # 逐回合非逐決策
    assert agg["evo_q_missed_trade_lo"] == 1
    assert agg["evo_q_missed_trade_rate_lo"] == 0.5
    assert agg["evo_q_trade_taken_lo"] == 1
    assert agg["evo_q_trade_taken_rate_lo"] == 1.0
    assert agg["evo_q_evolve_before_attack_lo"] == 1
    assert abs(agg["evo_q_pi_evo_mass_avg_lo"] - 0.15) < 1e-9


def test_fully_masked_and_face_after():
    m, st = {}, {}
    # hi：遮罩前合法、遮罩後全遮
    record_evo_quality_decision(
        m, st, 7, 0.3, True, False, False, 0.05, 158, 158)
    # hi：先攻後進化、進化後打臉
    record_evo_quality_decision(
        m, st, 8, 0.3, True, True, False, 0.05, 132, 132)
    record_evo_quality_decision(
        m, st, 8, 0.3, True, True, False, 0.05, 118, 118)
    record_evo_quality_decision(
        m, st, 8, 0.3, False, False, False, 0.0,
        127 + 6 + 5, 127 + 6 + 5)
    record_evo_quality_decision(
        m, st, 8, 0.3, False, False, False, 0.0, 158, 158)
    agg = aggregate_evo_quality(m)
    assert agg["evo_q_fully_masked_hi"] == 1
    assert agg["evo_q_attack_before_evolve_hi"] == 1
    assert agg["evo_q_face_after_evolve_hi"] == 1


def test_monitor_segment():
    m, st = {}, {}
    record_evo_quality_decision(
        m, st, 5, -0.9, True, True, True, 0.1, 158, 158)
    mon = aggregate_evo_quality(m)
    mon.update({"cb_value_mean": -0.1,
                "cb_value_boundary_share": 0.2})
    s = format_search_distill_monitor(mon)
    assert "進化品質劣opp=1" in s
    assert "漏貿易=100.0%" in s
    assert "cap尾>=26=" in s
