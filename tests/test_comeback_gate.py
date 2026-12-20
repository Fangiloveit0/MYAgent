# -*- coding: utf-8 -*-
"""翻盤能力第一刀：搜尋資格門 meaningful v2＋劣勢切片儀器。

v2 只改搜尋資格門（法術/進化/融合計入），guard/教師/
meaningful 共用定義不連帶；儀器 metrics-only 依 V 分層
記門通過率（v1/v2 兩口徑）、guard 遮 end、搜尋標籤
劣佔比，教師糾正三拆。預設關、A 臂逐字不變。
"""
import os
import subprocess
import sys
import types
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None  # noqa: E731
sys.modules.setdefault("pydantic", _p)

import numpy as np  # noqa: E402
import parallel_arms  # noqa: E402
import shared_model as sm  # noqa: E402


def _mask(*acts):
    m = np.zeros(246)
    m[list(acts)] = 1.0
    return m


def _knob_in_subprocess(env_value):
    env = {k: v for k, v in os.environ.items()
           if k != "SV_MEANINGFUL_V2"}
    if env_value is not None:
        env["SV_MEANINGFUL_V2"] = env_value
    out = subprocess.run(
        [sys.executable, "-c",
         "import shared_model as sm; "
         "print(sm.SEARCH_MEANINGFUL_V2)"],
        env=env, cwd=os.path.join(_ROOT, "sv_ai_v2"),
        capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        raise AssertionError(out.stderr)
    return float(out.stdout.strip())


class ComebackGateTest(unittest.TestCase):
    def test_knob_default_off_and_env(self):
        self.assertEqual(_knob_in_subprocess(None), 0.0)
        self.assertEqual(_knob_in_subprocess("1"), 1.0)
        self.assertEqual(_knob_in_subprocess("abc"), 0.0)
        self.assertEqual(_knob_in_subprocess("99"), 1.0)
        self.assertEqual(_knob_in_subprocess("-1"), 0.0)

    def test_knob_first_option(self):
        key, label, env = parallel_arms.KNOB_OPTIONS[0]
        self.assertEqual(key, "meaningful_v2")
        self.assertIn("meaningful v2", label)
        self.assertEqual(env, {"SV_MEANINGFUL_V2": "1"})

    def test_v2_includes_spell_evolve_fusion(self):
        # slot0 法術出牌0、進化117、超進化122、融合165/166
        m = _mask(0, 117, 122, 165, 166, 158)
        self.assertEqual(
            sm.meaningful_actions(m, ["spell"]), [])
        self.assertEqual(
            sm.search_gate_actions(m, ["spell"], v2=True),
            [0, 117, 122, 165, 166])
        # 劣勢翻盤型：空場僅清場法術+融合，v1 門恆擋、
        # v2 過門（>=3）
        self.assertLess(
            len(sm.search_gate_actions(
                m, ["spell"], v2=False)), 3)
        self.assertGreaterEqual(
            len(sm.search_gate_actions(
                m, ["spell"], v2=True)), 3)

    def test_v1_unchanged_and_exclusions(self):
        # 從者13、攻擊127、策動160 維持；+PP157/結束158/
        # 保留159 v2 仍不算
        m = _mask(13, 127, 160, 157, 158, 159)
        types = ["spell", "follower"]
        self.assertEqual(
            sm.search_gate_actions(m, types, v2=False),
            sm.meaningful_actions(m, types))
        self.assertEqual(
            sm.search_gate_actions(m, types, v2=True),
            [13, 127, 160])
        # 型別未知（None）出牌本已全算，v2 不重複不捏造
        m2 = _mask(0, 117, 158)
        self.assertEqual(
            sm.search_gate_actions(m2, None, v2=True),
            [0, 117])
        # hand_types 未涵蓋的 slot 不捏造型別
        m3 = _mask(26, 158)  # slot2，types 僅 1 格
        self.assertEqual(
            sm.search_gate_actions(m3, ["spell"], v2=True),
            [])
        # 壞 mask 回空
        self.assertEqual(
            sm.search_gate_actions(None, ["spell"], v2=True),
            [])
        self.assertEqual(
            sm.search_gate_actions("x", ["spell"], v2=True),
            [])

    def test_guard_and_teacher_not_coupled(self):
        # 僅法術/進化/融合可動：guard 不遮結束（留牌/
        # 保留資源合法性不因 v2 改變）
        logits = np.zeros(246)
        logits[158] = 10.0
        m = _mask(0, 117, 165, 158)
        self.assertFalse(sm.guard_masks_end(
            logits, m, guard=1.0, hand_types=["spell"]))
        self.assertEqual(sm.choose_model_action(
            logits, m, guard=1.0, hand_types=["spell"]), 158)
        # 從者可舖仍遮
        self.assertTrue(sm.guard_masks_end(
            logits, _mask(0, 158), guard=1.0,
            hand_types=["follower"]))
        # 教師空過查詢：僅法術/融合不查（定義未連帶）
        class Env:
            turn = 6
            first_player = 0
            cur_pp = [6, 6]
            max_pp = [6, 6]
            hands = [[{"type": "spell", "cost": 3}], []]
        self.assertFalse(
            sm.teacher_query_state(Env(), 0, m))

    def test_guard_margin_semantics(self):
        # guard=0.25 下限：end 邊際 <3.75 遮、>3.75 放行
        m = _mask(13, 158)
        logits = np.zeros(246)
        logits[158] = 3.0
        self.assertTrue(sm.guard_masks_end(
            logits, m, guard=0.25,
            hand_types=["spell", "follower"]))
        logits[158] = 4.0
        self.assertFalse(sm.guard_masks_end(
            logits, m, guard=0.25,
            hand_types=["spell", "follower"]))
        logits[158] = 100.0
        self.assertFalse(sm.guard_masks_end(
            logits, m, guard=0.0,
            hand_types=["spell", "follower"]))

    def test_value_stratum_boundaries(self):
        self.assertEqual(sm.value_stratum(-0.51), "lo")
        self.assertEqual(sm.value_stratum(-0.5), "mid")
        self.assertEqual(sm.value_stratum(0.0), "mid")
        self.assertEqual(sm.value_stratum(0.01), "hi")
        self.assertEqual(
            sm.value_stratum(np.float64(-0.9)), "lo")
        for bad in (None, "x", True, float("nan"),
                    float("inf")):
            self.assertIsNone(sm.value_stratum(bad), bad)

    def test_record_decision_strata(self):
        metrics = {}
        # 劣勢：v1 門擋、v2 過、guard 未遮
        self.assertEqual(sm.record_comeback_decision(
            metrics, -0.8, 1, 5, False), "lo")
        # 劣勢：兩門都過、guard 遮
        sm.record_comeback_decision(metrics, -0.6, 4, 6, True)
        # 均勢/優勢各一
        sm.record_comeback_decision(metrics, -0.2, 4, 4, True)
        sm.record_comeback_decision(metrics, 0.7, 0, 1, False)
        # 壞 V 不計
        self.assertIsNone(sm.record_comeback_decision(
            metrics, float("nan"), 9, 9, True))
        self.assertEqual(metrics["cb_decisions_lo"], 2)
        self.assertEqual(metrics["cb_gate_v1_pass_lo"], 1)
        self.assertEqual(metrics["cb_gate_v2_pass_lo"], 2)
        self.assertEqual(metrics["cb_guard_masked_lo"], 1)
        self.assertEqual(metrics["cb_decisions_mid"], 1)
        self.assertEqual(metrics["cb_guard_masked_mid"], 1)
        self.assertEqual(metrics["cb_decisions_hi"], 1)
        self.assertNotIn("cb_gate_v2_pass_hi", metrics)

    def test_record_search_strata(self):
        metrics = {}
        sm.record_comeback_search(metrics, -0.8, applied=False)
        sm.record_comeback_search(
            metrics, -0.8, applied=True, root_distinct=7,
            query=False)
        sm.record_comeback_search(metrics, 0.3, applied=False)
        sm.record_comeback_search(
            metrics, 0.3, applied=True, root_distinct=3,
            query=False)
        self.assertEqual(metrics["cb_search_queries_lo"], 1)
        self.assertEqual(metrics["cb_search_applied_lo"], 1)
        self.assertEqual(
            metrics["cb_search_root_distinct_sum_lo"], 7.0)
        self.assertEqual(
            metrics["cb_search_root_distinct_n_lo"], 1)
        self.assertEqual(metrics["cb_search_applied_hi"], 1)

    def test_monitor_line(self):
        text = sm.format_search_distill_monitor({
            "comeback_gate_v2": 1,
            "cb_decisions_lo": 100, "cb_decisions_mid": 200,
            "cb_decisions_hi": 50,
            "cb_gate_v1_rate_lo": 0.10,
            "cb_gate_v2_rate_lo": 0.60,
            "cb_gate_v1_rate_mid": 0.50,
            "cb_gate_v2_rate_mid": 0.80,
            "cb_gate_v1_rate_hi": 0.70,
            "cb_gate_v2_rate_hi": 0.90,
            "cb_guard_rate_lo": 0.05,
            "cb_guard_rate_mid": 0.20,
            "cb_guard_rate_hi": 0.30,
            "cb_search_label_lo_share": 0.25,
            "cb_search_applied_lo": 5,
            "cb_search_applied_total": 20,
            "cb_search_root_distinct_lo": 6.5,
            "teacher_corrections_face": 3,
            "teacher_corrections_pass": 2,
            "teacher_corrections_general": 7,
            "teacher_exit_scale": 0.83,
        })
        self.assertIn("翻盤門v2=1", text)
        self.assertIn("劣門v1=10.0%/v2=60.0%(n=100", text)
        self.assertIn("guard遮=5.0%", text)
        self.assertIn("標籤劣佔=25.0%(5/20", text)
        self.assertIn("教師糾正拆打臉3/空過2/一般7", text)
        self.assertIn("exit=0.83", text)
        # 無儀器資料不崩、率顯示無
        text2 = sm.format_search_distill_monitor({})
        self.assertIn("翻盤門v2=None", text2)
        self.assertIn("劣門v1=無/v2=無", text2)

    def test_batched_integration_instruments(self):
        # 假 evaluator V 恆 -0.8（全劣勢層）：儀器應記
        # 決策/搜尋標籤全落 lo、教師三拆和=總糾正。
        import types
        cards = {f"1{i:04d}": {"name": f"c{i}", "cost": 1,
                                "class_id": 1, "type": 1,
                                "atk": 3, "hp": 3,
                                "keywords": [],
                                "effects_v2": {"branches": [],
                                               "keywords": []}}
                 for i in range(60)}
        db = types.SimpleNamespace(
            cards=cards,
            card_to_feature_vector=lambda c: np.zeros(
                24, np.float32))
        deck = [f"1{i % 60:04d}" for i in range(40)]
        match = {"deck_ids_a": deck, "deck_ids_b": deck,
                 "a_is_first": True, "seed": 11}

        def _evaluator(states):
            logits = np.zeros((len(states), 246))
            logits[:, 158] = -5.0
            return logits, np.full(len(states), -0.8)

        out = sm.play_model_games_batched(
            [match], cards, db, _evaluator, batch_size=1,
            collect_training=True, search_distill_rate=1.0,
            search_distill_max=3, search_distill_sims=8,
            search_distill_trees=1)
        m = out["metrics"]
        self.assertEqual(m["comeback_gate_v2"], 0)
        self.assertGreater(m["cb_decisions_lo"], 0)
        self.assertEqual(m["cb_decisions_mid"], 0)
        self.assertEqual(m["cb_decisions_hi"], 0)
        self.assertGreater(m["cb_search_applied_lo"], 0)
        self.assertEqual(m["cb_search_label_lo_share"], 1.0)
        self.assertEqual(
            m["teacher_corrections_face"]
            + m["teacher_corrections_pass"]
            + m["teacher_corrections_general"],
            m["teacher_corrections"])
        self.assertIn("翻盤門v2=0",
                      sm.format_search_distill_monitor(m))

    def test_wiring_source(self):
        with open(os.path.join(
                _ROOT, "sv_ai_v2", "shared_model.py"),
                encoding="utf-8") as f:
            src = f.read()
        # 資格門用 search 專用清單、教師一般查詢仍用
        # meaningful（不連帶）、儀器與 V 接線存在
        self.assertIn("len(_gate_acts) >= 3", src)
        self.assertIn("len(_meaningful_acts) >= 2", src)
        self.assertIn("record_comeback_decision(", src)
        self.assertIn("record_comeback_search(", src)
        self.assertIn("teacher_corrections_face", src)
        self.assertIn("logits_batch, _values", src)


if __name__ == "__main__":
    unittest.main()


class Step359InstrumentFixes(unittest.TestCase):
    """巡查 05:08/05:23/05:38/05:53 代碼修。"""

    def test_weak_turn_v2only_and_value_stats(self):
        m = {}
        sm.record_comeback_decision(
            m, -0.8, 1, 5, True, weak=True, turn=4)
        sm.record_comeback_decision(
            m, -0.45, 4, 4, False, weak=False, turn=7)
        sm.record_comeback_decision(
            m, 0.2, 0, 0, False, weak=False, turn=10)
        self.assertEqual(m["cb_decisions_lo_weak"], 1)
        self.assertEqual(m["cb_gate_v2only_lo_weak"], 1)
        self.assertEqual(m["cb_decisions_lo_t35"], 1)
        self.assertEqual(m["cb_decisions_mid_t68"], 1)
        self.assertEqual(m["cb_decisions_hi_t9p"], 1)
        self.assertEqual(m["cb_value_n"], 3)
        self.assertEqual(m["cb_value_boundary_n"], 1)

    def test_applied_three_thresholds(self):
        m = {}
        for v in (-0.7, -0.55, -0.45, 0.1):
            sm.record_comeback_search(
                m, v, applied=True, query=False)
        self.assertEqual(m["cb_applied_v_lt_m04"], 3)
        self.assertEqual(m["cb_applied_v_lt_m05"], 2)
        self.assertEqual(m["cb_applied_v_lt_m06"], 1)


class Step359BenchAndEnv(unittest.TestCase):
    def test_b_env_clears_residual_knobs(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            old = dict(os.environ)
            os.environ["SV_CARD_ID_MASKED"] = "1"
            os.environ["SV_CARD_ID"] = "1"
            os.environ["SV_MEANINGFUL_V2"] = "1"
            try:
                _cmd, env = parallel_arms.build_arm_b_command(
                    base_dir=d)
            finally:
                os.environ.clear()
                os.environ.update(old)
            self.assertNotIn("SV_CARD_ID_MASKED", env)
            self.assertEqual(env["SV_CARD_ID"], "0")
            self.assertNotIn("SV_MEANINGFUL_V2", env)

    def test_eval_mutex_source(self):
        with open(os.path.join(
                _ROOT, "sv_ai_v2", "control_panel.py"),
                encoding="utf-8") as f:
            src = f.read()
        self.assertEqual(
            src.count("先停 A 沙盒再評估"), 4)
