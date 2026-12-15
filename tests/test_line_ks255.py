# -*- coding: utf-8 -*-
"""線KS255：回放文字裁切再修（Nai截圖現場推演結果框）。

根因：showcase/replay/summary 框 setMaximumHeight(110)，
14px字+padding只容約4行，結果文5視覺行第5行裁一半+右滾輪；
彈窗訊息框固定80px+15px字只容3行，折行第4行被裁。
修：文字框依文件實際高度自動適高、彈窗訊息104px+14px字。
"""
import os, random, re, sys, tempfile, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
import control_panel as cp  # noqa: E402
SRC = open(os.path.join(ROOT, "sv_ai_v2", "control_panel.py"),
           encoding="utf-8").read()


class _Size:
    def __init__(self, h): self._h = h
    def height(self): return self._h


class _Doc:
    def __init__(self, h): self._h = h; self.width = None
    def setTextWidth(self, w): self.width = w
    def size(self): return _Size(self._h)
    def documentLayout(self): raise AttributeError("stub")


class _Viewport:
    def width(self): return 1000


class _Box:
    def __init__(self, doc_h):
        self._doc = _Doc(doc_h); self.fixed = None
        self.min_h = self.max_h = None
        self.textChanged = types.SimpleNamespace(
            connect=lambda fn: setattr(self, "_on_text", fn))
    def document(self): return self._doc
    def viewport(self): return _Viewport()
    def setFixedHeight(self, h): self.fixed = h
    def setMinimumHeight(self, h): self.min_h = h
    def setMaximumHeight(self, h): self.max_h = h
    def setVerticalScrollBarPolicy(self, v): self.vpol = v
    def setHorizontalScrollBarPolicy(self, v): self.hpol = v


class TestHeights(unittest.TestCase):
    def test_showcase_fits_five_visual_lines(self):
        # Nai截圖結果文5視覺行，舊110必裁，新下限須容6行
        self.assertGreater(cp.SHOWCASE_BOX_MIN_HEIGHT, 110)
        self.assertGreaterEqual(
            cp.SHOWCASE_BOX_MIN_HEIGHT,
            cp.result_box_height_for_lines(6))
        self.assertGreaterEqual(
            cp.result_box_height_for_lines(5), 5 * 22 + 24)

    def test_fit_clamps(self):
        self.assertEqual(cp.fit_result_box_height(50, 156, 280), 156)
        self.assertEqual(cp.fit_result_box_height(200, 156, 280), 200)
        self.assertEqual(cp.fit_result_box_height(999, 156, 280), 280)
        self.assertEqual(cp.fit_result_box_height(None, 156, 280), 156)

    def test_no_hard_110_cap_on_replay_boxes(self):
        # 只剩註解提及舊值，實際呼叫不得再有
        calls = [l for l in SRC.splitlines()
                 if "setMaximumHeight(110)" in l
                 and not l.strip().startswith(("取代", "#"))]
        self.assertEqual(calls, [])
        for name in ("sandbox_showcase_box", "sandbox_replay_box",
                     "sandbox_replay_summary_box",
                     "sandbox_replay_timeline_box"):
            self.assertIn(f"self._auto_fit_result_box(\n            "
                          f"self.{name}", SRC, name)

    def test_auto_fit_resizes_to_document(self):
        panel = cp.ControlPanel.__new__(cp.ControlPanel)
        box = _Box(doc_h=110)  # 5行文件高
        panel._auto_fit_result_box(box, 156, 280)
        self.assertEqual(box.fixed, 156)  # 下限容6行
        box2 = _Box(doc_h=220)
        panel._auto_fit_result_box(box2, 156, 280)
        self.assertEqual(box2.fixed, 244)  # 220+padding24
        box3 = _Box(doc_h=999)
        panel._auto_fit_result_box(box3, 156, 280)
        self.assertEqual(box3.fixed, 280)  # 超上限才捲動

    def test_dialog_message_fits_four_lines(self):
        self.assertGreaterEqual(cp.REPLAY_MESSAGE_BOX_HEIGHT, 104)
        m = re.search(r"QTextEdit#replayMessage \{([^}]*)\}",
                      cp.LIGHT_THEME_QSS)
        self.assertIsNotNone(m)
        font = int(re.search(r"font-size:(\d+)px", m.group(1)).group(1))
        pad = 2 * int(re.search(r"padding:(\d+)px", m.group(1)).group(1))
        self.assertGreaterEqual(
            cp.REPLAY_MESSAGE_BOX_HEIGHT,
            4 * int(font * 1.5) + pad + 2)
        self.assertIn('setObjectName("replayMessage")', SRC)
        # 固定比例無滾輪定版不回退
        self.assertEqual(cp.REPLAY_DIALOG_FIXED_SIZE, (1260, 882))


class TestMetaOnlyShowcasePairing(unittest.TestCase):
    """主流專用現場推演只配主流代表（Nai截圖匯入vs變體）。"""

    def _polluted_state(self):
        import ladder_sandbox as ls
        from test_step61 import make_db_and_pool
        db, pool = make_db_and_pool()
        state, _ = ls.create_sandbox_state(
            db, meta_pool=pool, rng=random.Random(1),
            sandbox_mode="meta_only")
        reps = [a for a in state["agents"]
                if a.get("origin") == "representative"]
        self.assertGreaterEqual(len(reps), 2)
        for i, a in enumerate(state["agents"]):
            a["cr"] = 1500.0 + i
        # 匯入牌組與變體 CR 最高（一般模式會被挑中）
        for j, (name, origin) in enumerate((
                ("皇家_20261214", "user_imported"),
                ("Ramp Dragoncraft-新變體3519",
                 "generated_mutant"))):
            fake = dict(reps[j])
            fake.update({"id": f"fake_{j}", "name": name,
                         "origin": origin, "cr": 2400.0 - j,
                         "slug": f"fake{j}"})
            state["agents"].append(fake)
        return db, pool, state, reps

    def test_pair_meta_only_reps_only_general_unchanged(self):
        import ladder_sandbox as ls
        _db, _pool, state, _reps = self._polluted_state()
        a, b = ls._showcase_pair(state, sandbox_mode="meta_only")
        self.assertEqual(a["origin"], "representative")
        self.assertEqual(b["origin"], "representative")
        self.assertNotIn("變體", a["name"] + b["name"])
        self.assertNotIn("20261214", a["name"] + b["name"])
        # 一般模式維持原行為：最高 CR 匯入牌組被挑中
        a2, _b2 = ls._showcase_pair(state, sandbox_mode="general")
        self.assertEqual(a2["name"], "皇家_20261214")

    def test_similar_cr_meta_only_reps_only(self):
        import ladder_sandbox as ls
        _db, _pool, state, _reps = self._polluted_state()
        cands, _w = ls.similar_cr_candidates(
            state, 2400, sandbox_mode="meta_only")
        self.assertTrue(cands)
        self.assertTrue(all(
            c["origin"] == "representative" for c in cands))

    def test_run_showcase_meta_only_mainstream_vs_mainstream(self):
        import ladder_sandbox as ls
        db, _pool, state, _reps = self._polluted_state()
        with tempfile.TemporaryDirectory() as tmp:
            result = ls.run_showcase_game(
                db=db, state=state, base_dir=tmp, seed=5,
                sandbox_mode="meta_only")
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["sandbox_mode"], "meta_only")
        for key in ("agent_a", "agent_b"):
            self.assertNotIn("變體", result[key]["name"])
            self.assertNotIn("20261214", result[key]["name"])
        self.assertIn("主流專用", result["text"])

    def test_ui_passes_selected_mode(self):
        self.assertIn(
            "sandbox_mode=self._selected_sandbox_mode()", SRC)
        self.assertIn("sandbox_mode=sandbox_mode", SRC)


if __name__ == "__main__":
    unittest.main()
