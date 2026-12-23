"""輸入別名探針純函式測試（盛行率 x 超額 Brier）。"""
import glob
import json
import os
import sys
import tempfile
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "sv_ai_v2"))

from shared_model import (
    aggregate_alias_probe, alias_probe_cumulative_path,
    alias_probe_flags, flush_alias_probe,
    format_search_distill_monitor,
    load_alias_probe_cumulative, merge_alias_probe_metrics,
    record_alias_probe_decision,
    update_alias_probe_cumulative)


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


def _env_turn(turn, **kw):
    e = _env(**kw)
    e.turn = turn
    return e


def test_turn_composition_confound_standardized_away():
    # 回合混雜玩具：V=0 恆定，晚回合局全敗、早回合全勝
    # （brier 同為 .25 其實無差）改用 V=0.6：勝 brier .04
    # 敗 .64。on 組多晚回合、off 多早回合，格內 on/off
    # 勝負相同 -> 標準化超額應 0；舊口徑（只分 V）會
    # 讀出正超額冒充別名代價。
    m = {}
    faith = dict(emblems=[[{"is_faith": True,
                             "name": "信仰：甲"}], []])
    # on: 晚 30 敗 + 早 10 勝；off: 晚 10 敗 + 早 30 勝
    for env, winner, cnt in (
            (_env_turn(12, **faith), 1, 30),
            (_env_turn(4, **faith), 0, 10),
            (_env_turn(12), 1, 10),
            (_env_turn(4), 0, 30)):
        pending = []
        for _ in range(cnt):
            record_alias_probe_decision(pending, env, 0, 0.6)
        flush_alias_probe(m, pending, winner)
    agg = aggregate_alias_probe(m)
    assert agg["alias_faith_excess_brier"] == 0.0
    assert agg["alias_faith_coverage"] == 1.0


def test_missing_cell_coverage_not_silent_zero():
    # on 全在無 off 對照的格子：超額 None、cov=0，
    # 不得默默算零冒充「無代價」。
    m, pending = {}, []
    for _ in range(10):
        record_alias_probe_decision(
            pending,
            _env_turn(12, emblems=[[{"is_faith": True}], []]),
            0, 0.6)
    flush_alias_probe(m, pending, 1)
    pending = []
    for _ in range(10):
        record_alias_probe_decision(
            pending, _env_turn(4), 0, 0.6)
    flush_alias_probe(m, pending, 0)
    agg = aggregate_alias_probe(m)
    assert agg["alias_faith_excess_brier"] is None
    assert agg["alias_faith_coverage"] == 0.0
    assert agg["alias_faith_score"] is None


def test_identity_residual_cancellation_visible():
    # 兩信仰身分 residual 正負抵銷：甲全勝（y-p=+.2）、
    # 乙全敗（-.8）V=0.6。聚合超額可近零，但身分
    # residual 最大組須把乙挑出來（n>=30）。
    m = {}
    for name, winner in (("信仰：甲", 0), ("信仰：乙", 1)):
        pending = []
        env = _env_turn(8, emblems=[[{"is_faith": True,
                                       "name": name}], []])
        for _ in range(40):
            record_alias_probe_decision(pending, env, 0, 0.6)
        flush_alias_probe(m, pending, winner)
    agg = aggregate_alias_probe(m)
    assert agg["alias_faith_id_resid_label"] == "own:信仰：乙"
    assert abs(agg["alias_faith_id_resid_max"] + 0.8) < 1e-9
    assert agg["alias_faith_id_resid_n"] == 40
    mon = format_search_distill_monitor(agg)
    assert "cov=" in mon and "身分resid=" in mon


def _faith_block(on_turn, off_turn, count=10):
    m = {}
    faith = dict(emblems=[[{"is_faith": True,
                             "name": "信仰：甲"}], []])
    for env, winner in ((_env_turn(on_turn, **faith), 1),
                        (_env_turn(off_turn), 0)):
        pending = []
        for _ in range(count):
            record_alias_probe_decision(pending, env, 0, 0.6)
        flush_alias_probe(m, pending, winner)
    return m


def test_cumulative_merge_recomputes_from_raw_cells():
    # 兩 block 各自只有一半 on 有 off 對照；合併原始
    # cell 後 coverage 應回到 1.0，超額以合併計數重算
    # （on 全敗 brier .64、off 全勝 .04 -> +.60），
    # 不是平均兩 block 的超額或只看最新 block。
    first = _faith_block(12, 4)
    second = _faith_block(4, 12)
    assert aggregate_alias_probe(first)[
        "alias_faith_coverage"] == 0.0
    merged = merge_alias_probe_metrics(first, second)
    agg = aggregate_alias_probe(merged)
    assert agg["alias_total_n"] == 40
    assert agg["alias_faith_coverage"] == 1.0
    assert abs(agg["alias_faith_excess_brier"] - 0.6) < 1e-9
    # seq 是播種後終值，合併取大不相加
    assert merged["alias2_seq"] == max(
        first["alias2_seq"], second["alias2_seq"])


def test_cumulative_persistence_roundtrip_and_format():
    with tempfile.TemporaryDirectory() as tmp:
        merged, error, meta = update_alias_probe_cumulative(
            _faith_block(12, 4), base_dir=tmp)
        assert error is None
        assert merged["alias2_total_n"] == 20
        merged, error, meta = update_alias_probe_cumulative(
            _faith_block(4, 12), base_dir=tmp)
        assert error is None
        loaded, error = load_alias_probe_cumulative(tmp)
        assert error is None
        assert loaded["alias2_total_n"] == 40
        agg = aggregate_alias_probe(loaded)
        mon_input = dict(agg)
        for key, value in agg.items():
            mon_input["alias_cum_" + key[len("alias_"):]] = value
        mon = format_search_distill_monitor(mon_input)
        assert "別名探針n=40" in mon
        assert "別名探針累計n=40" in mon


def test_cumulative_corrupt_file_quarantined_not_overwritten():
    with tempfile.TemporaryDirectory() as tmp:
        path = alias_probe_cumulative_path(tmp)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("{壞掉")
        loaded, error = load_alias_probe_cumulative(tmp)
        assert loaded == {}
        assert "隔離" in error
        assert glob.glob(path + ".corrupt-*")
        # 隔離後可重新累積，壞檔證據仍保留
        merged, error, meta = update_alias_probe_cumulative(
            _faith_block(12, 4), base_dir=tmp)
        assert error is None
        assert merged["alias2_total_n"] == 20
        with open(path, encoding="utf-8") as f:
            assert json.load(f)["version"] == 2


def test_production_entrypoints_enable_cumulative_probe():
    root = os.path.join(os.path.dirname(__file__), "..",
                        "sv_ai_v2")
    for name in ("control_panel.py", "main.py",
                 "ladder_sandbox.py"):
        text = open(os.path.join(root, name),
                    encoding="utf-8").read()
        assert "alias_probe_persist" in text, name
    for name in ("control_panel.py", "main.py"):
        text = open(os.path.join(root, name),
                    encoding="utf-8").read()
        assert "alias_probe_persist=True" in text, name


def test_cumulative_segment_reset_quarantines_old():
    with tempfile.TemporaryDirectory() as tmp:
        merged, error, meta = update_alias_probe_cumulative(
            _faith_block(12, 4), base_dir=tmp,
            total_steps=101136)
        assert error is None
        assert meta["first_total_steps"] == 101136
        # 步數倒退=換段/重置：舊累計封存、自零重開不混段
        merged, error, meta = update_alias_probe_cumulative(
            _faith_block(4, 12), base_dir=tmp,
            total_steps=1000)
        assert merged["alias2_total_n"] == 20
        assert meta["first_total_steps"] == 1000
        assert "換段" in error
        path = alias_probe_cumulative_path(tmp)
        assert glob.glob(path + ".segment-*")
