# -*- coding: utf-8 -*-
"""線D253：override 具名生成法術/護符身分稽核修正。

add_to_hand 具名生成缺 filter_type 時，_generated_card 預設
1費1/1從者佔位（天劍的深淵截圖同型）。本線只修證據充分、
非深淵線的法術/護符生成：補 filter_type 與有證據的費用，
生成物不再進場站場。效果分支仍為空，待身分查表機制線。
"""
import json, os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(_ROOT, "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa

# token_name -> (應有 type, 有效費用或 None=費用未知不臆測)
EXPECTED = {
    "亡命者的槍擊": ("spell", None),
    "宏大的回歸": ("spell", 1),
    "蒼奏之四": ("spell", 1),
    "森林的奧祕": ("spell", 0),
    "赤色奔流": ("spell", 1),
    "閃耀的金幣": ("spell", 0),
    "馬納歷亞魔彈": ("spell", 1),
    "黃金之杯": ("spell", None),   # 渦潮砲手1費/千金紋章0費，逐動作驗
    "黃金之靴": ("spell", 1),
    "黃金短劍": ("spell", 0),
    "黃金首飾": ("spell", None),   # 波濤副船長0費/珠寶淑女1費，逐動作驗
    "神域的物證": ("amulet", 1),
}


def _actions():
    path = os.path.join(_ROOT, "sv_ai_v2", "effect_overrides.json")
    with open(path, encoding="utf-8") as fh:
        items = json.load(fh)["overrides"]

    def walk(obj, src):
        if isinstance(obj, dict):
            if (obj.get("action_type") in ("add_to_hand", "add_to_deck")
                    and obj.get("token_name") in EXPECTED):
                yield src, obj
            for v in obj.values():
                yield from walk(v, src)
        elif isinstance(obj, list):
            for v in obj:
                yield from walk(v, src)

    for it in items:
        yield from walk(it.get("effects") or {},
                        (it.get("names") or ["?"])[0])


class TestD253(unittest.TestCase):
    def test_named_spell_amulet_generation_identity(self):
        env = SVHeadlessEnv.__new__(SVHeadlessEnv)
        seen = 0
        for src, act in _actions():
            # 綠傘會雙主力/越獄逃脫/馬納歷亞書記等既有正確寫法亦涵蓋
            name = act["token_name"]
            want_type, want_cost = EXPECTED[name]
            self.assertEqual(act.get("filter_type"), want_type,
                             f"{src} -> {name} 缺 filter_type")
            gen = env._generated_card(dict(act))
            # add_to_hand 呼叫端以 generated_cost 覆寫費用
            if int(act.get("generated_cost", -1)) >= 0:
                gen["cost"] = int(act["generated_cost"])
            self.assertEqual(gen["type"], want_type, f"{src} -> {name}")
            if want_cost is not None:
                self.assertEqual(gen["cost"], want_cost,
                                 f"{src} -> {name} 費用")
            seen += 1
        # 本線修正25處 + 既有正確寫法 + 線JP255煙管玉女1 + 線JQ255吉祥蛙閃耀1
        self.assertEqual(seen, 40)

    def test_evidence_amulet_keeps_act_branch(self):
        env = SVHeadlessEnv.__new__(SVHeadlessEnv)
        gen = env._generated_card(
            {"action_type": "add_to_hand", "filter_type": "amulet",
             "token_name": "神域的物證", "value": 1})
        self.assertEqual(gen["type"], "amulet")
        self.assertEqual(gen["tribes"], [21])
        self.assertTrue(gen["effects_v2"]["branches"])


if __name__ == "__main__":
    unittest.main()
