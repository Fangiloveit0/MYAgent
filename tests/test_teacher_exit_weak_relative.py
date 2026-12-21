import os, sys, types, unittest
for n in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
          "pytesseract", "keyboard", "win32gui", "win32ui",
          "win32con"):
    sys.modules.setdefault(n, types.ModuleType(n))
p = types.ModuleType("pydantic")
p.BaseModel = object
p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", p)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
import shared_model as sm
import curriculum as cu
import parallel_arms as pa


class TeacherExit(unittest.TestCase):
    def test_default_off_unchanged(self):
        d = sm.teacher_exit_doses(77584, enabled=False)
        self.assertEqual(d["enabled"], 0)
        self.assertAlmostEqual(
            d["general_rate"], sm.teacher_distill_rate(77584))
        self.assertAlmostEqual(d["search_supplement"], 0.0)
        self.assertAlmostEqual(
            d["search_rate"], sm.SEARCH_DISTILL_RATE)

    def test_on_zeroes_general_keeps_correction(self):
        d = sm.teacher_exit_doses(77584, enabled=True)
        self.assertEqual(d["general_rate"], 0.0)
        self.assertAlmostEqual(
            d["correction_rate"],
            sm.teacher_correction_rate(77584))
        self.assertGreater(d["correction_rate"], 0.0)

    def test_search_supplement_dose(self):
        d = sm.teacher_exit_doses(77584, enabled=True)
        # 被移除一般率上限 0.05*(1-77584/100000)=1.1208%
        self.assertAlmostEqual(
            d["search_supplement"], 0.011208, places=6)
        self.assertAlmostEqual(
            d["search_rate"],
            sm.SEARCH_DISTILL_RATE + 0.011208, places=6)

    def test_supplement_decays_to_zero(self):
        d = sm.teacher_exit_doses(200000, enabled=True)
        self.assertAlmostEqual(d["search_supplement"], 0.0)
        self.assertAlmostEqual(
            d["search_rate"], sm.SEARCH_DISTILL_RATE)

    def test_bad_search_base_falls_back(self):
        d = sm.teacher_exit_doses(
            0, enabled=True, search_base_rate="bad")
        self.assertAlmostEqual(
            d["search_rate"], sm.SEARCH_DISTILL_RATE + 0.05)

    def test_knob_default_off_and_wiring(self):
        self.assertEqual(sm.TEACHER_EXIT_KNOB, 0.0)
        src = open(os.path.join(
            ROOT, "sv_ai_v2", "shared_model.py"),
            encoding="utf-8").read()
        self.assertIn("TEACHER_EXIT_KNOB <= 0", src)
        self.assertIn("teacher_exit=", src)
        knob = pa.knob_by_key("teacher_exit")
        self.assertEqual(knob["env"]["SV_TEACHER_EXIT"], "1")
        self.assertEqual(
            knob["env"]["SV_TEACHER_EXIT_SUPPLEMENT_SCALE"],
            "1.0")
        self.assertEqual(
            knob["env"]["SV_EVAL_HEURISTIC_PERTURBED"], "1")
        # Step362 自我 CE 歸零置首選，老師退場退居第二
        self.assertEqual(pa.KNOB_OPTIONS[0][0], "cross_attn")  # Step363 起首選
        self.assertEqual(pa.KNOB_OPTIONS[2][0], "teacher_exit")  # cross/self_ce_restore 在前
        knob2 = pa.knob_by_key("teacher_exit_v2pool")
        self.assertEqual(knob2["env"]["SV_MEANINGFUL_V2"], "1")
        self.assertAlmostEqual(
            float(knob2["env"][
                "SV_TEACHER_EXIT_SUPPLEMENT_SCALE"]),
            63.5 / 77.6, places=3)


class WeakRelative(unittest.TestCase):
    CFG = {"weight": 2.0, "slugs": ["spellboost_runecraft"],
           "winrate_threshold": 0.40, "min_games": 30}

    def boost(self, wr, games=100, slug="fusion_portalcraft"):
        return cu.weak_deck_boost(
            {"slug": slug, "winrate": wr, "games": games},
            self.CFG)

    def test_graded_boundaries(self):
        self.assertAlmostEqual(self.boost(0.50), 1.0)
        self.assertAlmostEqual(self.boost(0.55), 1.0)
        self.assertAlmostEqual(self.boost(0.485), 1.15)
        self.assertAlmostEqual(self.boost(0.468), 1.32)
        self.assertAlmostEqual(self.boost(0.40), 2.0)
        self.assertAlmostEqual(self.boost(0.325), 2.0)

    def test_slug_full_and_sample_guard(self):
        self.assertAlmostEqual(
            self.boost(0.60, slug="spellboost_runecraft"), 2.0)
        self.assertAlmostEqual(self.boost(0.30, games=29), 1.0)
        self.assertAlmostEqual(self.boost("bad"), 1.0)
        self.assertAlmostEqual(
            cu.weak_deck_boost(
                {"slug": "x", "winrate": 0.3, "games": 100},
                {**self.CFG, "weight": 1.0}), 1.0)

    def test_is_weak_relative(self):
        e = {"slug": "fusion_portalcraft", "winrate": 0.468,
             "games": 100}
        self.assertTrue(cu.is_weak_deck(e, self.CFG))
        self.assertFalse(cu.is_weak_deck(
            {**e, "winrate": 0.50}, self.CFG))
        self.assertFalse(cu.is_weak_deck(
            e, {**self.CFG, "winrate_threshold": 0.0,
                "slugs": []}))

    def test_threshold_zero_disables_graded(self):
        self.assertAlmostEqual(
            cu.weak_deck_boost(
                {"slug": "x", "winrate": 0.3, "games": 100},
                {**self.CFG, "winrate_threshold": 0.0,
                 "slugs": []}), 1.0)


class SupplementScale(unittest.TestCase):
    def test_pool_ratio_scale(self):
        d = sm.teacher_exit_doses(
            77584, enabled=True, supplement_scale=63.5 / 77.6)
        self.assertAlmostEqual(
            d["search_supplement"],
            0.011208 * 63.5 / 77.6, places=6)
        self.assertAlmostEqual(
            d["search_rate"],
            sm.SEARCH_DISTILL_RATE + 0.011208 * 63.5 / 77.6,
            places=6)

    def test_bad_scale_falls_back(self):
        d = sm.teacher_exit_doses(
            77584, enabled=True, supplement_scale="bad")
        self.assertAlmostEqual(
            d["search_supplement"], 0.011208, places=6)


class PerturbedExaminer(unittest.TestCase):
    def test_deterministic_and_sd0_is_orig(self):
        import evolution as ev
        w1 = ev.perturbed_heuristic_weights(sd=0.3)
        w2 = ev.perturbed_heuristic_weights(sd=0.3)
        self.assertEqual(w1, w2)
        self.assertEqual(
            ev.perturbed_heuristic_weights(sd=0),
            ev._HEURISTIC_BASE_WEIGHTS)
        # 擾動真的動了權重與打臉加分
        self.assertTrue(any(
            abs(w1[k] - ev._HEURISTIC_BASE_WEIGHTS[k]) > 1e-9
            for k in w1))
        self.assertNotAlmostEqual(
            w1["face_bonus"],
            ev._HEURISTIC_BASE_WEIGHTS["face_bonus"])

    def test_eval_env_wiring(self):
        src = open(os.path.join(
            ROOT, "sv_ai_v2", "model_progress.py"),
            encoding="utf-8").read()
        self.assertIn("SV_EVAL_HEURISTIC_PERTURBED", src)
        self.assertIn("perturbed_examiner_smoke", src)
        # 訓練端教師不讀擾動 env
        for f in ("shared_model.py", "ladder_sandbox.py"):
            src = open(os.path.join(
                ROOT, "sv_ai_v2", f), encoding="utf-8").read()
            self.assertNotIn(
                "SV_EVAL_HEURISTIC_PERTURBED", src)


class WeakTableFreeze(unittest.TestCase):
    CFG = WeakRelative.CFG

    def test_build_and_lookup(self):
        entries = [
            {"slug": "fusion_portalcraft", "winrate": 0.468,
             "games": 100},
            {"slug": "spellboost_runecraft", "winrate": 0.60,
             "games": 100},
            {"slug": "tempo_forestcraft", "winrate": 0.55,
             "games": 100}]
        table = cu.build_weak_table(entries, self.CFG)
        boost, weak = cu.weak_table_lookup(
            table, "fusion_portalcraft", self.CFG)
        self.assertAlmostEqual(boost, 1.32)
        self.assertTrue(weak)
        # slug 全額不變、強套不加權、新 slug 不吃加權
        self.assertEqual(cu.weak_table_lookup(
            table, "spellboost_runecraft", self.CFG),
            (2.0, True))
        self.assertEqual(cu.weak_table_lookup(
            table, "tempo_forestcraft", self.CFG),
            (1.0, False))
        self.assertEqual(cu.weak_table_lookup(
            table, "new_deck", self.CFG), (1.0, False))
        self.assertEqual(cu.weak_table_lookup(
            None, "spellboost_runecraft", self.CFG),
            (2.0, True))

    def test_frozen_table_ignores_later_winrate(self):
        # 表建好後勝率變強，lookup 仍回凍結值
        table = cu.build_weak_table(
            [{"slug": "fusion_portalcraft", "winrate": 0.468,
              "games": 100}], self.CFG)
        boost, _ = cu.weak_table_lookup(
            table, "fusion_portalcraft", self.CFG)
        self.assertAlmostEqual(boost, 1.32)


class OsfpFreeze(unittest.TestCase):
    def test_freeze_env_skips_snapshot(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "data"))
            w = os.path.join(td, "data", "w.pt")
            with open(w, "wb") as f:
                f.write(b"x" * 16)
            old = os.environ.get("SV_OSFP_FREEZE_POOL")
            os.environ["SV_OSFP_FREEZE_POOL"] = "1"
            try:
                info = sm.osfp_maybe_snapshot(
                    base_dir=td, weights_path=w,
                    total_steps=100000)
            finally:
                if old is None:
                    os.environ.pop("SV_OSFP_FREEZE_POOL", None)
                else:
                    os.environ["SV_OSFP_FREEZE_POOL"] = old
            self.assertTrue(info.get("frozen"))
            self.assertFalse(info["snapshotted"])
            self.assertEqual(sm.osfp_pool_paths(td), [])


class JudgementComposite(unittest.TestCase):
    def _rec(self, heur, snap, outcomes=None):
        rec = {"opponents": {
            "heuristic": {"winrate": heur},
            "snapshot": {"winrate": snap}}}
        if outcomes:
            for k, outs in outcomes.items():
                rec["opponents"][k]["outcomes"] = outs
        return rec

    def test_composite_line_paired(self):
        def outs(results):
            return [{"g": i, "game_seed": 100 + i,
                     "model_deck": 0, "opp_deck": 1,
                     "model_first": True, "outcome": r}
                    for i, r in enumerate(results)]
        a = self._rec(0.50, 0.52, {
            "heuristic": outs(["win", "lose"]),
            "snapshot": outs(["win", "lose"])})
        b = self._rec(0.55, 0.57, {
            "heuristic": outs(["win", "win"]),
            "snapshot": outs(["win", "win"])})
        lines = pa.judgement_composite_lines(a, b)
        self.assertIn("判準複合（啟發式+錨)/2", lines[0])
        self.assertIn("配對差 B-A +50.00pp", lines[0])

    def test_composite_missing_axis(self):
        lines = pa.judgement_composite_lines(
            {"opponents": {}}, {"opponents": {}})
        self.assertIn("缺軸", lines[0])


class CommonEnvGuard(unittest.TestCase):
    """16:53 小修：sd 入 manifest、common_env A 啟動 guard。"""

    def test_common_env_derivation(self):
        self.assertEqual(
            pa.common_env_for_knob(pa.knob_by_key("teacher_exit")),
            {"SV_WEAK_TABLE_FREEZE": "1",
             "SV_OSFP_FREEZE_POOL": "1"})
        self.assertEqual(
            pa.common_env_for_knob(
                pa.knob_by_key("teacher_exit_v2pool")),
            {"SV_WEAK_TABLE_FREEZE": "1",
             "SV_OSFP_FREEZE_POOL": "1",
             "SV_MEANINGFUL_V2": "1"})
        # meaningful_v2 單獨成臂是處置，不入 common
        self.assertEqual(pa.common_env_for_knob(
            pa.knob_by_key("meaningful_v2")), {})
        self.assertEqual(pa.common_env_for_knob(None), {})

    def test_guard_missing_and_mismatch_refuse(self):
        man = {"common_env": {"SV_WEAK_TABLE_FREEZE": "1",
                              "SV_OSFP_FREEZE_POOL": "1"}}
        r = pa.check_common_env(man, environ={})
        self.assertFalse(r["ok"])
        self.assertIn("SV_WEAK_TABLE_FREEZE 缺失", r["message"])
        self.assertIn("拒絕啟動 A 沙盒", r["message"])
        r = pa.check_common_env(man, environ={
            "SV_WEAK_TABLE_FREEZE": "1",
            "SV_OSFP_FREEZE_POOL": "0"})
        self.assertFalse(r["ok"])
        self.assertIn("SV_OSFP_FREEZE_POOL=0", r["message"])
        r = pa.check_common_env(man, environ={
            "SV_WEAK_TABLE_FREEZE": "1",
            "SV_OSFP_FREEZE_POOL": "1"})
        self.assertTrue(r["ok"])

    def test_guard_old_manifest_not_blocked(self):
        self.assertTrue(pa.check_common_env(None, {})["ok"])
        self.assertTrue(pa.check_common_env({}, {})["ok"])
        self.assertTrue(pa.check_common_env(
            {"env": {}}, {})["ok"])

    def test_guard_meaningful_import_stale(self):
        man = {"common_env": {"SV_MEANINGFUL_V2": "1"}}
        env = {"SV_MEANINGFUL_V2": "1"}
        orig = sm.SEARCH_MEANINGFUL_V2
        try:
            sm.SEARCH_MEANINGFUL_V2 = 0.0
            r = pa.check_common_env(man, environ=env)
            self.assertFalse(r["ok"])
            self.assertIn("import", r["message"])
            sm.SEARCH_MEANINGFUL_V2 = 1.0
            self.assertTrue(
                pa.check_common_env(man, environ=env)["ok"])
        finally:
            sm.SEARCH_MEANINGFUL_V2 = orig

    def _create(self, knob_key, sd=None):
        import tempfile
        tmp = tempfile.mkdtemp()
        os.makedirs(os.path.join(tmp, "data"))
        weights = os.path.join(tmp, "w.pt")
        with open(weights, "wb") as f:
            f.write(b"x")
        old = os.environ.get("SV_EVAL_HEURISTIC_SD")
        try:
            if sd is None:
                os.environ.pop("SV_EVAL_HEURISTIC_SD", None)
            else:
                os.environ["SV_EVAL_HEURISTIC_SD"] = sd
            return pa.create_arm_b(
                base_dir=tmp, knob_key=knob_key,
                weights_path=weights)
        finally:
            if old is None:
                os.environ.pop("SV_EVAL_HEURISTIC_SD", None)
            else:
                os.environ["SV_EVAL_HEURISTIC_SD"] = old

    def test_sd_and_common_env_into_manifest(self):
        r = self._create("teacher_exit_v2pool", sd="0.2")
        self.assertTrue(r["ok"], r["message"])
        man = r["manifest"]
        self.assertEqual(
            man["env"]["SV_EVAL_HEURISTIC_SD"], "0.2")
        self.assertEqual(man["common_env"]["SV_MEANINGFUL_V2"],
                         "1")
        r = self._create("teacher_exit")
        self.assertTrue(r["ok"], r["message"])
        self.assertEqual(
            r["manifest"]["env"]["SV_EVAL_HEURISTIC_SD"],
            "0.3")
        self.assertNotIn("SV_MEANINGFUL_V2",
                         r["manifest"]["common_env"])

    def test_bad_sd_refuses_create(self):
        r = self._create("teacher_exit", sd="bad")
        self.assertFalse(r["ok"])
        self.assertIn("SV_EVAL_HEURISTIC_SD", r["message"])

    def test_eval_and_guard_wiring(self):
        src = open(os.path.join(
            ROOT, "sv_ai_v2", "control_panel.py"),
            encoding="utf-8").read()
        self.assertIn("check_common_env", src)
        self.assertIn('_b_env.get("SV_EVAL_HEURISTIC_SD")', src)


if __name__ == "__main__":
    unittest.main()
