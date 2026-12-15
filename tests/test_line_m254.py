# -*- coding: utf-8 -*-
"""線M254：融合/融合素材具名生成與回手身分遺失守衛。

- 未來/過往之核具名生成須為 1費創造物護符（無法使用、
  被當素材變身留手），不是 1/1 從者佔位；且能融進
  進攻/堡壘的創造物（tribes 14，不靠卡名子字串）。
- 創造物 token（解析/古老/絢爛/進攻/堡壘/α/β/γ/Ω）
  生成與模板攜帶 tribes[14]/class_id 7，解析費用 1。
- 變身 α 回手保留費用/fusion_target/tribes/class。
- 融合卡 override 條目帶 identity（供通用生成身分機制）。
"""
import json
import os
import sys
import types
import unittest

for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))

from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _env(hand):
    env = SVHeadlessEnv([], [], seed=254)
    env.hands = [hand, []]
    env.decks = [[], []]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.cur_pp = [10, 10]
    env.max_pp = [10, 10]
    return env


def _gen(name):
    return _env([])._generated_card(
        {"token_name": name, "source": "generated", "value": 1})


class TestCoreGenerated(unittest.TestCase):
    def test_cores_are_amulet_unusable(self):
        for name, target in (("未來之核", "進攻的創造物"),
                             ("過往之核", "堡壘的創造物")):
            card = _gen(name)
            self.assertEqual(card["type"], "amulet", name)
            self.assertEqual((card["cost"], card["atk"], card["hp"]),
                             (1, 0, 0), name)
            self.assertEqual(card["tribes"], [14], name)
            v2 = card["effects_v2"]
            self.assertTrue(v2["unusable"], name)
            self.assertEqual(v2["fusion_target"], "創造物‧護符卡")
            acts = v2["branches"][0]["actions"]
            self.assertEqual(acts[0]["token_name"], target)

    def test_generated_core_fuses_and_transforms(self):
        # 生成核融進進攻的創造物：核變身為進攻留手，
        # 融合目標 fused_count 照算
        env = _env([_gen("進攻的創造物"), _gen("未來之核")])
        self.assertTrue(env._fusion_legal(0, 0, 1))
        self.assertTrue(env._do_fusion(0, 0, 1))
        names = [c["name"] for c in env.hands[0]]
        self.assertEqual(names.count("進攻的創造物"), 2)
        for card in env.hands[0]:
            self.assertEqual(card["tribes"], [14])
            self.assertEqual(card["class_id"], 7)


class TestArtifactIdentity(unittest.TestCase):
    NAMES = ("解析的創造物", "古老的創造物", "絢爛的創造物",
             "進攻的創造物", "堡壘的創造物", "破滅的創造物α",
             "破滅的創造物β", "破滅的創造物γ", "卓絕的創造物Ω")

    def test_generated_and_template_carry_identity(self):
        env = _env([])
        for name in self.NAMES:
            gen = _gen(name)
            self.assertEqual(gen["tribes"], [14], name)
            self.assertEqual(gen["class_id"], 7, name)
            tpl = env._token_template(
                {"token_name": name}, 0, "", "x")
            self.assertEqual(tpl["tribes"], [14], name)
            self.assertEqual(tpl["class_id"], 7, name)

    def test_analytical_cost_one(self):
        self.assertEqual(_gen("解析的創造物")["cost"], 1)

    def test_bounce_alpha_keeps_identity(self):
        env = _env([])
        tpl = env._token_template(
            {"token_name": "破滅的創造物α",
             "value": 3, "hp_value": 5}, 3, "", "x")
        env.boards[0] = [Follower(tpl)]
        spell = {"name": "回手測試", "type": "spell", "cost": 1,
                 "atk": 0, "hp": 0, "keywords": [],
                 "effects_v2": {"target_mode": "none",
                                "keywords": [], "branches": [{
                                    "trigger": "fanfare",
                                    "condition_type": "none",
                                    "actions": [{
                                        "action_type":
                                            "bounce_follower",
                                        "target":
                                            "chosen_my_follower"}]}]}}
        env.hands[0] = [spell]
        env.execute_compiled_branches(
            spell, trigger="fanfare", owner=0)
        back = [c for c in env.hands[0]
                if c["name"] == "破滅的創造物α"]
        self.assertEqual(len(back), 1)
        self.assertEqual(back[0]["cost"], 5)
        self.assertEqual(back[0]["tribes"], [14])
        self.assertEqual(back[0]["class_id"], 7)
        self.assertEqual(
            back[0]["effects_v2"]["fusion_target_names"],
            ["破滅的創造物β", "破滅的創造物γ"])


class TestOverrideIdentity(unittest.TestCase):
    def test_fusion_entries_have_identity(self):
        path = os.path.join(ROOT, "sv_ai_v2",
                            "effect_overrides.json")
        entries = json.load(open(path, encoding="utf-8"))["overrides"]
        fusion = [e for e in entries
                  if (e.get("effects") or {}).get("fusion_target")]
        self.assertEqual(len(fusion), 10)
        for entry in fusion:
            self.assertIn("identity", entry, entry["names"][0])
            self.assertIn(entry["identity"]["type"],
                          ("follower", "spell", "amulet"))


if __name__ == "__main__":
    unittest.main()
