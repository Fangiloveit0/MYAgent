"""輸入別名探針純函式測試（盛行率 x 超額 Brier）。"""
import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "sv_ai_v2"))

from shared_model import (
    aggregate_alias_probe, alias_probe_flags,
    flush_alias_probe, format_search_distill_monitor,
    record_alias_probe_decision)


def _env(entered=None, emblems=None, amulets=None):
    return NS(
        entered_name_counts=[entered or {}, {}],
        emblems=emblems or [[], []],
        amulet_entities=amulets or [[], []])


def test_flags_channels():
    f = alias_probe_flags(_env(
        entered={"a": 2},
        emblems=[[ {"is_faith": True}], [{"name": "x"}]],
        amulets=[[{"card": {}}], []]), 0)
    assert f == {"entered": True, "faith": True,
                 "emblem": True, "amulet": True,
                 "any": True}
    f2 = alias_probe_flags(_env(entered={"a": 1, "b": 1}), 0)
    assert not any(f2.values())
    # distinct>=5 觸發 entered
    f3 = alias_probe_flags(_env(
        entered={c: 1 for c in "abcde"}), 0)
    assert f3["entered"] and f3["any"]
    assert not any(alias_probe_flags(None, 0).values())


def test_excess_brier_and_prevalence():
    m, pending = {}, []
    # mid 層 V=0：別名局全敗（brier .25）、非別名全勝
    # 同 brier .25 -> 超額 0，先驗證口徑不捏造
    for _ in range(10):
        record_alias_probe_decision(
            pending, _env(entered={"a": 3}), 0, 0.0)
    assert flush_alias_probe(m, pending, 1) == 10
    pending = []
    for _ in range(10):
        record_alias_probe_decision(
            pending, _env(), 0, 0.0)
    assert flush_alias_probe(m, pending, 0) == 10
    agg = aggregate_alias_probe(m)
    assert agg["alias_total_n"] == 20
    assert agg["alias_entered_n"] == 10
    assert agg["alias_entered_prevalence"] == 0.5
    assert agg["alias_entered_excess_brier"] == 0.0
    assert agg["alias_any_score"] == 0.0


def test_excess_positive_when_v_wrong_on_alias():
    m, pending = {}, []
    # hi 層 V=0.8（p=.9）：別名局敗 brier .81，
    # 非別名局勝 brier .01 -> 超額 .80
    for _ in range(10):
        record_alias_probe_decision(
            pending, _env(emblems=[[{"is_faith": True}], []]),
            0, 0.8)
    flush_alias_probe(m, pending, 1)
    pending = []
    for _ in range(10):
        record_alias_probe_decision(pending, _env(), 0, 0.8)
    flush_alias_probe(m, pending, 0)
    agg = aggregate_alias_probe(m)
    assert abs(agg["alias_faith_excess_brier"] - 0.8) < 1e-9
    assert abs(agg["alias_faith_score"] - 0.4) < 1e-9
    # null 超額有值且量級遠小於真超額
    assert agg["alias_faith_null_excess_brier"] is not None
    assert abs(agg["alias_faith_null_excess_brier"]) < 0.8


def test_truncated_and_monitor_string():
    m, pending = {}, []
    record_alias_probe_decision(pending, _env(), 0, 0.0)
    assert flush_alias_probe(m, pending, 2) == 0  # 截斷局
    assert aggregate_alias_probe(m)["alias_total_n"] == 0
    pending = []
    record_alias_probe_decision(
        pending, _env(entered={"a": 2}), 0, -0.9)
    flush_alias_probe(m, pending, 0)
    mon = format_search_distill_monitor(
        aggregate_alias_probe(m))
    assert "別名探針n=1" in mon
    assert "入場盛行=100.0%" in mon
    assert "護符對照盛行=無" not in mon  # 0% 正常印
