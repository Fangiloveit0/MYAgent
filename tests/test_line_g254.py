# -*- coding: utf-8 -*-
"""線G254：具名生成卡未知身分守衛（清單只減不增）。

全量掃描 effect_overrides 具名 add_to_hand/add_to_deck：
未知身分＝無 filter_type、token 表查不到、非 sim 特例、
非同名自複製、生成物無效果分支（落入 1費1/1 佔位）。
清單見 sv_ai_v2/GENERATED_IDENTITY_UNKNOWN.md（base 0ed7843：
20 種/31 處）。修復後以子集判定，只減不增。
第二層：已明示 filter_type 但效果分支遺失（15 種/20 處）。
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
_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(_ROOT, "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa
from token_stats import lookup_token  # noqa

KNOWN_UNKNOWN = {
    "亡命者的槍擊", "凍劍冰晶‧伊芙", "天刀的深淵", "天劍的深淵",
    "天斧的深淵", "天槍的深淵", "宏大的回歸", "改良型‧懸絲人偶",
    "森林的奧祕", "滄海虎鯨", "聽取遺言", "蒼奏之四", "赤色奔流",
    "鐵甲騎士", "閃耀的金幣", "馬納歷亞魔彈", "黃金之杯",
    "黃金之靴", "黃金短劍", "黃金首飾",
}
KNOWN_UNKNOWN_ROWS = 31
KNOWN_NO_BRANCH_ROWS = 20
SPECIAL = ("召喚真理", "神域的物證")


def _walk(x):
    if isinstance(x, dict):
        if x.get("action_type") in ("add_to_hand", "add_to_deck") \
                and x.get("token_name"):
            yield x
        for v in x.values():
            yield from _walk(v)
    elif isinstance(x, list):
        for v in x:
            yield from _walk(v)


def _scan():
    env = SVHeadlessEnv.__new__(SVHeadlessEnv)
    with open(os.path.join(_ROOT, "sv_ai_v2",
                           "effect_overrides.json"),
              encoding="utf-8") as f:
        items = json.load(f)["overrides"]
    unknown, no_branch = [], []
    for entry in items:
        src = (entry.get("names") or ["?"])[0]
        for act in _walk(entry.get("effects") or {}):
            name = act["token_name"]
            gen = env._generated_card(
                dict(act),
                {"name": src, "effects_v2": entry.get("effects")})
            branches = (gen.get("effects_v2") or {}).get("branches")
            if branches or name in SPECIAL or name == src:
                continue
            if not act.get("filter_type") and not lookup_token(name):
                unknown.append((name, src))
            elif act.get("filter_type"):
                no_branch.append((name, src))
    return unknown, no_branch


class TestG254(unittest.TestCase):
    def test_unknown_identity_only_shrinks(self):
        unknown, _ = _scan()
        names = {n for n, _ in unknown}
        self.assertLessEqual(
            names, KNOWN_UNKNOWN,
            f"新增未知身分生成物: {sorted(names - KNOWN_UNKNOWN)}")
        self.assertLessEqual(len(unknown), KNOWN_UNKNOWN_ROWS)

    def test_no_branch_only_shrinks(self):
        _, no_branch = _scan()
        self.assertLessEqual(len(no_branch), KNOWN_NO_BRANCH_ROWS)

    def test_list_document_exists(self):
        path = os.path.join(
            _ROOT, "sv_ai_v2", "GENERATED_IDENTITY_UNKNOWN.md")
        self.assertTrue(os.path.exists(path))
        with open(path, encoding="utf-8") as f:
            text = f.read()
        for name in KNOWN_UNKNOWN:
            self.assertIn(name, text)


if __name__ == "__main__":
    unittest.main()
