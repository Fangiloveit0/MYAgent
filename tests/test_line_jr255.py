# -*- coding: utf-8 -*-
"""線JR255：天劍的深淵爆能「改為3傷」必須單段同目標。

Nai 截圖實證（2026-12-15）：0費天劍、PP1爆能指定一張鐵甲騎士，
敵方兩張鐵甲騎士同時死亡。根因：override 編成基礎1傷
（condition none）+爆能額外2傷（condition enhance）兩段，
第一段殺不死2/2（剩1血）後第二段重新選目標打另一張。
修法：基礎段 enhance_below 1 / value1，爆能段 enhance 1 /
value3 單段（既有 F254 機制；F254 只用合成卡驗機制，
真 override 未套用，本線補上並鎖定真條目）。
"""
import copy, json, os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _env(pp=0):
    env = SVHeadlessEnv([], [], seed=255)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]
    env.active = 0; env.turn = 8
    env.cur_pp = [pp, 7]; env.max_pp = [8, 7]
    env.hp = [20, 20]
    return env


def _knight(name):
    return Follower(
        {"name": name, "type": "follower", "cost": 1,
         "atk": 2, "hp": 2, "keywords": [],
         "effects_v2": {"branches": [], "keywords": [],
                        "target_mode": "none"}},
        summon_sick=False)


def _depths_from_override():
    path = os.path.join(ROOT, "sv_ai_v2", "effect_overrides.json")
    with open(path, encoding="utf-8") as fh:
        entries = json.load(fh)["overrides"]
    hit = [e for e in entries if "天劍的深淵" in e["names"]]
    assert len(hit) == 1
    entry = hit[0]
    return {"name": "天劍的深淵", "type": "spell", "cost": 0,
            "atk": 0, "hp": 0, "keywords": [],
            "effects_v2": copy.deepcopy(entry["effects"])}, entry


class TestDepthsEnhanceSingleSegment(unittest.TestCase):
    def test_enhanced_kills_only_chosen_knight(self):
        # Nai 截圖場景：指定騎士剩1血、另一張2/2，付1PP爆能。
        # 分段編碼下基礎1傷先擊殺指定者，索引位移使爆能段
        # 2傷改打下一張（兩張全死）；單段3傷只死指定者。
        env = _env(pp=1)
        chosen, other = _knight("鐵甲騎士A"), _knight("鐵甲騎士B")
        chosen.hp = 1
        env.boards[1] = [chosen, other]
        card, _ = _depths_from_override()
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0, chosen_opp=0)
        self.assertEqual(env.cur_pp[0], 0)  # 爆能總付1
        self.assertNotIn(chosen, env.boards[1])  # 3傷擊殺指定者
        self.assertIn(other, env.boards[1])
        self.assertEqual(other.hp, 2)  # 另一張滿血，未被第二段誤傷

    def test_unenhanced_one_damage_only(self):
        env = _env(pp=0)
        chosen, other = _knight("鐵甲騎士A"), _knight("鐵甲騎士B")
        env.boards[1] = [chosen, other]
        card, _ = _depths_from_override()
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0, chosen_opp=0)
        self.assertEqual(chosen.hp, 1)  # 基礎1傷
        self.assertEqual(other.hp, 2)
        self.assertEqual(len(env.boards[1]), 2)

    def test_override_encoding_is_single_segment(self):
        _, entry = _depths_from_override()
        branches = entry["effects"]["branches"]
        self.assertEqual(len(branches), 2)
        base, enh = branches
        self.assertEqual(base["condition_type"], "enhance_below")
        self.assertEqual(base["condition_threshold"], 1)
        self.assertEqual(base["actions"][0]["value"], 1)
        self.assertEqual(enh["condition_type"], "enhance")
        self.assertEqual(enh["condition_threshold"], 1)
        self.assertEqual(enh["actions"][0]["value"], 3)


if __name__ == "__main__":
    unittest.main()


class TestEnhanceCostLabel(unittest.TestCase):
    """爆能標示與實際扣費一致（通用機制，非天劍硬編碼）。"""

    def _sr(self):
        import sandbox_replay as sr
        return sr

    def test_snapshot_and_hand_label_show_tier(self):
        sr = self._sr()
        card, _ = _depths_from_override()
        snap = sr.snapshot_hand_card(card)
        self.assertEqual(snap["cost"], 0)
        self.assertEqual(snap["enhance_tiers"], [1])
        self.assertIn("0費・爆能1", sr._format_hand([snap]))
        self.assertEqual(sr.enhance_cost_label(card), "0費・爆能1")

    def test_action_label_enhanced_matches_deduction(self):
        sr = self._sr()
        env = _env(pp=1)
        chosen, other = _knight("鐵甲騎士A"), _knight("鐵甲騎士B")
        chosen.hp = 1
        env.boards[1] = [chosen, other]
        card, _ = _depths_from_override()
        env.hands[0] = [card]
        label = sr.describe_replay_action(env, 2)  # 手牌0指定敵格0
        self.assertIn("天劍的深淵（0費・爆能強化1，總付1PP）", label)
        self.assertTrue(env.step(2))
        self.assertEqual(env.cur_pp[0], 0)  # 實際總付1，與標示一致
        self.assertEqual([f.name for f in env.boards[1]],
                         ["鐵甲騎士B"])

    def test_action_label_unenhanced_base_cost(self):
        sr = self._sr()
        env = _env(pp=0)
        env.boards[1] = [_knight("鐵甲騎士A")]
        card, _ = _depths_from_override()
        env.hands[0] = [card]
        label = sr.describe_replay_action(env, 2)
        self.assertIn("（0費，未爆能（爆能1））", label)
        self.assertTrue(env.step(2))
        self.assertEqual(env.cur_pp[0], 0)

    def test_panel_hand_text_shows_tier(self):
        import control_panel as cp
        text = cp.ControlPanel._hand_card_text({
            "cost": 0, "short_name": "天劍的深淵",
            "enhance_tiers": [1], "type_label": "法術"})
        self.assertIn("0費・爆能1 天劍的深淵", text)
        plain = cp.ControlPanel._hand_card_text({
            "cost": 2, "short_name": "純真的報童",
            "type_label": "法術"})
        self.assertIn("2費 純真的報童", plain)
        self.assertNotIn("爆能", plain)


class TestNoChosenSplitEnhance(unittest.TestCase):
    def test_no_override_chosen_base_plus_enhance_split(self):
        # 指定目標 base(none)+enhance 同 action 分段會重選目標
        path = os.path.join(ROOT, "sv_ai_v2", "effect_overrides.json")
        entries = json.load(open(path, encoding="utf-8"))["overrides"]
        bad = []
        for e in entries:
            brs = (e.get("effects") or {}).get("branches") or []
            base = [b for b in brs if b.get("trigger") == "fanfare"
                    and b.get("condition_type") in (None, "none")]
            enh = [b for b in brs if b.get("trigger") == "fanfare"
                   and b.get("condition_type") == "enhance"]
            for b in base:
                for a in b.get("actions") or []:
                    if not str(a.get("target") or "").startswith("chosen"):
                        continue
                    for eb in enh:
                        for ea in eb.get("actions") or []:
                            if (ea.get("action_type") == a.get("action_type")
                                    and ea.get("target") == a.get("target")):
                                bad.append((e.get("names") or ["?"])[0])
        self.assertEqual(bad, [])

    def test_compile_replace_enhance_is_exclusive(self):
        from compile_effects_llm import compile_card_rule_based
        out = compile_card_rule_based({
            "name": "測試", "type": 4, "cost": 1, "keywords": [],
            "skill_text": "抽1張卡。爆能強化_7：改為抽3張卡。"})
        got = [(b["condition_type"], b["condition_threshold"],
                b["actions"][0]["value"]) for b in out["branches"]]
        self.assertEqual(got, [("enhance_below", 7, 1),
                               ("enhance", 7, 3)])
        out2 = compile_card_rule_based({
            "name": "測試", "type": 4, "cost": 1, "keywords": [],
            "skill_text": "抽1張卡。爆能強化_7：額外抽2張卡。"})
        got2 = [(b["condition_type"], b["actions"][0]["value"])
                for b in out2["branches"]]
        self.assertEqual(got2, [("none", 1), ("enhance", 2)])


class TestRotationNeedsRegression(unittest.TestCase):
    def test_six_cards_compile_or_override(self):
        # JO/JP/JQ 整合回歸：同名召喚 token 身分 + 模式 override
        from compile_effects_llm import compile_card_rule_based
        from effect_overrides import load_overrides, find_override
        entries = load_overrides()
        self.assertEqual(len(entries), 453)
        for cid in (10031110, 10852310):
            self.assertIsNotNone(find_override(
                {"card_id": cid, "name": ""}, entries), cid)
        for txt in (
                "【入場曲】【連擊_5】召喚1張『新銳搭檔』到自己的戰場上。使其與這張卡片進化。",
                "【入場曲】召喚1張『拙劣的人偶』到自己的戰場上。使其與這張卡片進化。",
                "【入場曲】召喚1張『情念毒棘‧莉柯瑞絲』到自己的戰場上。使自己戰場上全部的從者卡獲得【障壁】。",
        ):
            out = compile_card_rule_based(
                {"name": "測試", "type": 1, "skill_text": txt})
            self.assertFalse(out["needs_llm"], out["unparsed_segments"])
