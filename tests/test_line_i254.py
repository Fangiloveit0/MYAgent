# -*- coding: utf-8 -*-
"""線I254：具名護符 token 召喚不得建成 1/1 從者。

稽核結論（base 0ed7843）：override 具名 summon/transform
165 處／70 種，其中護符 5 種（神域的物證、戰慄的海賊旗、
月影指環、新約‧黑/白之章）皆已帶 filter_type=amulet
（心契的犬伴一處原缺，靠 sim 名稱特例）；但 compile 具名
召喚查不到身材時不產 filter_type，sim 亦只特例神域的
物證，其餘護符經 compile/舊資料召喚會落入 1/1 從者佔位。
本檔鎖三層：override 全量分類、compile 產出、sim 裸召喚。
"""
import json, os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import SVHeadlessEnv  # noqa
from token_stats import AMULET_TOKEN_NAMES, is_amulet_token  # noqa


def _env():
    env = SVHeadlessEnv([], [], seed=254)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]
    return env


def _named_actions():
    path = os.path.join(os.path.dirname(__file__), "..",
                        "sv_ai_v2", "effect_overrides.json")
    with open(path, encoding="utf-8") as fh:
        entries = json.load(fh)["overrides"]
    rows = []

    def walk(x, entry):
        if isinstance(x, dict):
            if x.get("action_type") in (
                    "summon_follower", "transform_follower",
                    "transform_self_in_hand") and x.get("token_name"):
                rows.append((entry, x))
            for v in x.values():
                walk(v, entry)
        elif isinstance(x, list):
            for v in x:
                walk(v, entry)

    for e in entries:
        walk(e.get("effects"), e)
    return rows


class OverrideAuditTest(unittest.TestCase):
    def test_amulet_tokens_all_filter_amulet(self):
        rows = _named_actions()
        self.assertGreaterEqual(len(rows), 165)
        for entry, act in rows:
            if is_amulet_token(act["token_name"]):
                self.assertEqual(
                    act.get("filter_type"), "amulet",
                    f"{entry['names'][0]} 召喚 {act['token_name']}"
                    " 缺 filter_type=amulet")
            if act["action_type"].startswith("transform"):
                self.assertNotIn(act["token_name"],
                                 AMULET_TOKEN_NAMES)


class CompileAmuletSummonTest(unittest.TestCase):
    def test_named_amulet_summon_filter(self):
        for name in sorted(AMULET_TOKEN_NAMES):
            r = C(f"【入場曲】召喚1張「{name}」到自己的戰場上。",
                  "測試卡")
            acts = [a for b in r["branches"]
                    for a in b["actions"]
                    if a["action_type"] == "summon_follower"]
            self.assertEqual(len(acts), 1, name)
            self.assertEqual(acts[0].get("filter_type"), "amulet",
                             name)
            self.assertEqual(acts[0].get("token_name"), name)


class SimBareAmuletSummonTest(unittest.TestCase):
    def test_bare_summon_registers_amulet_not_follower(self):
        for name in sorted(AMULET_TOKEN_NAMES):
            env = _env()
            card = {"id": "src", "name": "召喚源",
                    "type": "follower", "cost": 2, "atk": 2,
                    "hp": 2, "keywords": [],
                    "effects_v2": {"keywords": [], "branches": [{
                        "trigger": "fanfare",
                        "condition_type": "none",
                        "actions": [{
                            "action_type": "summon_follower",
                            "value": 0, "secondary_value": 1,
                            "hp_value": 0, "side": "my",
                            "token_name": name}]}]}}
            env.execute_compiled_branches(
                card, trigger="fanfare", owner=0)
            self.assertEqual(env.boards[0], [], name)
            self.assertEqual(
                [e["card"]["name"]
                 for e in env.amulet_entities[0]], [name], name)


if __name__ == "__main__":
    unittest.main()
