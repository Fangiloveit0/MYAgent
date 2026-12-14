# -*- coding: utf-8 -*-
"""線H11：護符/紋章/倒數稽核。

修：紋章雙重前綴同名去重失效、destroy_amulet
target_count=0 仍破壞 1 張、破壞全部護符誤拆謝幕曲
新召喚護符（快照）、紋章倒數實體化/欄位防呆。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _env():
    return SVHeadlessEnv([], [], seed=11)


def _run(e, act):
    card = {"name": "來源", "type": "spell", "cost": 1,
            "effects_v2": {"branches": [{
                "trigger": "fanfare", "condition_type": "none",
                "actions": [act]}]}}
    e.execute_compiled_branches(card, trigger="fanfare", owner=0)


def _gain(e, token, cd=-1):
    _run(e, {"action_type": "gain_emblem", "token_name": token,
             "emblem_countdown": cd, "emblem_branches": []})


def _amulet(name, lw=None):
    br = [{"trigger": "last_words", "condition_type": "none",
           "actions": lw}] if lw else []
    return {"name": name, "type": "amulet", "cost": 1,
            "effects_v2": {"branches": br}}


class TestLineH11(unittest.TestCase):
    def test_emblem_double_prefix_dedupe(self):
        e = _env()
        _gain(e, "紋章：威武行軍", 2)
        _gain(e, "紋章：威武行軍", 2)
        _gain(e, "威武行軍", 2)
        self.assertEqual([x["name"] for x in e.emblems[0]],
                         ["紋章：威武行軍"])
        # 打出路徑與 gain 路徑互認同名
        self.assertFalse(e._add_emblem(0, {"name": "紋章：威武行軍"}))
        self.assertEqual(len(e.emblems[0]), 1)

    def test_destroy_amulet_target_count_zero(self):
        e = _env()
        e._enter_amulet_entity(0, _amulet("護符A"), countdown=3)
        _run(e, {"action_type": "destroy_amulet",
                 "target": "chosen_my_card", "target_count": 0})
        self.assertEqual(len(e.amulet_entities[0]), 1)
        _run(e, {"action_type": "destroy_amulet",
                 "target": "chosen_my_card", "target_count": -1})
        self.assertEqual(len(e.amulet_entities[0]), 1)
        # 無 target_count 維持破壞 1 張
        _run(e, {"action_type": "destroy_amulet",
                 "target": "chosen_my_card"})
        self.assertEqual(len(e.amulet_entities[0]), 0)

    def test_destroy_all_amulets_snapshot(self):
        e = _env()
        summon = [{"action_type": "summon_follower",
                   "filter_type": "amulet", "token_name": "新護符",
                   "secondary_value": 1, "value": 0}]
        e._enter_amulet_entity(0, _amulet("舊1"), countdown=3)
        e._enter_amulet_entity(0, _amulet("舊2", summon),
                               countdown=3)
        _run(e, {"action_type": "destroy_amulet",
                 "target": "all_my_followers"})
        self.assertEqual(
            [x["card"]["name"] for x in e.amulet_entities[0]],
            ["新護符"])
        self.assertEqual(e.amulet_count[0], 1)

    def test_emblem_countdown_materialize_and_guard(self):
        e = _env()
        emb = {"name": "紋章：丙", "type": "spell", "cost": 1,
               "effects_v2": {"is_emblem": True, "countdown": 2,
                              "branches": []}}
        self.assertTrue(e._add_emblem(0, emb))
        self.assertEqual(emb["countdown"], 2)
        # emblem_countdown 非數值不崩潰、視為無倒數
        _gain(e, "丁", "x")
        self.assertNotIn("countdown", e.emblems[0][-1])


if __name__ == "__main__":
    unittest.main()
