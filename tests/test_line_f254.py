# -*- coding: utf-8 -*-
"""線F254：爆能「改為」傷害單段化（enhance_below 互斥基礎段）。

舊 delta 編碼（基礎1+爆能額外2）與單段3傷的差異：
- 屏障：delta 第一段被擋、第二段命中；單段整段被擋。
- 傷害上限：delta 每段未達門檻不觸發上限；單段以全量判定。
- 致死：delta 第一段致死後謝幕曲召喚者會吃第二段；單段
  同時結算，後進場者不受傷。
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
    env = SVHeadlessEnv([], [], seed=254)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]
    env.active = 0; env.turn = 7
    env.cur_pp = [pp, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]
    return env


def _follower(name="靶子", atk=2, hp=5, branches=None):
    return Follower(
        {"name": name, "type": "follower", "cost": 3,
         "atk": atk, "hp": hp, "keywords": [],
         "effects_v2": {"branches": branches or [],
                        "keywords": [], "target_mode": "none"}},
        summon_sick=False)


def _depths_card():
    """天劍的深淵型：0費指定敵從者1傷，爆能1改為3傷。"""
    return {"name": "天劍的深淵", "type": "spell", "cost": 0,
            "atk": 0, "hp": 0, "keywords": [],
            "effects_v2": {"target_mode": "opp_follower",
                           "keywords": [], "branches": [
                {"trigger": "fanfare",
                 "condition_type": "enhance_below",
                 "condition_threshold": 1,
                 "actions": [{"action_type": "dmg_follower",
                              "target": "chosen_opp_follower",
                              "value": 1}]},
                {"trigger": "fanfare",
                 "condition_type": "enhance",
                 "condition_threshold": 1,
                 "actions": [{"action_type": "dmg_follower",
                              "target": "chosen_opp_follower",
                              "value": 3}]}]}}


def _override(name):
    path = os.path.join(ROOT, "sv_ai_v2", "effect_overrides.json")
    with open(path, encoding="utf-8") as fh:
        entries = json.load(fh)["overrides"]
    hit = [e for e in entries if name in e["names"]]
    assert len(hit) == 1, name
    return hit[0]


class TestEnhanceBelowSingleSegment(unittest.TestCase):
    def test_barrier_eats_whole_enhanced_hit(self):
        env = _env(pp=1)  # 基礎費0已付，剩1可爆能
        target = _follower(hp=5); target.barrier = True
        env.boards[1] = [target]
        env.execute_compiled_branches(
            _depths_card(), trigger="fanfare", owner=0,
            chosen_opp=1)
        # 單段3傷整段被屏障擋下（delta 會是擋1再中2）
        self.assertEqual(target.hp, 5)
        self.assertFalse(target.barrier)
        self.assertEqual(env.cur_pp[0], 0)  # 爆能總付1

    def test_unenhanced_base_only(self):
        env = _env(pp=0)
        target = _follower(hp=5)
        env.boards[1] = [target]
        env.execute_compiled_branches(
            _depths_card(), trigger="fanfare", owner=0,
            chosen_opp=1)
        self.assertEqual(target.hp, 4)  # 基礎1傷，未爆能不補段

    def test_damage_cap_judged_on_full_amount(self):
        env = _env(pp=1)
        target = _follower(hp=10)
        target.damage_cap = (3, 1)  # 3點以上改為1點
        env.boards[1] = [target]
        env.execute_compiled_branches(
            _depths_card(), trigger="fanfare", owner=0,
            chosen_opp=1)
        # 單段3觸發上限→1傷（delta 1+2 兩段皆未達門檻→3傷）
        self.assertEqual(target.hp, 9)

    def test_golden_age_enhanced_single_aoe(self):
        # 黃金時代：爆能6改為召喚2旗+全體4傷單段
        entry = _override("黃金時代")
        card = {"name": "黃金時代", "type": "spell", "cost": 3,
                "atk": 0, "hp": 0, "keywords": [],
                "effects_v2": copy.deepcopy(entry["effects"])}
        env = _env(pp=3)  # 基礎費3已付，剩3，爆能總付6
        barrier = _follower("屏障者", hp=5); barrier.barrier = True
        capped = _follower("上限者", hp=10)
        capped.damage_cap = (4, 3)  # 巨化熊型：4以上→3
        dying = _follower("將死者", hp=2, branches=[{
            "trigger": "last_words", "condition_type": "none",
            "actions": [{"action_type": "summon_follower",
                         "token_name": "遺孤", "value": 1,
                         "hp_value": 1, "secondary_value": 1,
                         "side": "my"}]}])
        env.boards[1] = [barrier, capped, dying]
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0)
        self.assertEqual(barrier.hp, 5)   # 4傷整段被屏障擋
        self.assertEqual(capped.hp, 7)    # 4傷觸發上限→3
        names = [f.name for f in env.boards[1]]
        self.assertNotIn("將死者", names)
        orphan = [f for f in env.boards[1] if f.name == "遺孤"]
        self.assertEqual(len(orphan), 1)
        self.assertEqual(orphan[0].hp, 1)  # 謝幕召喚不吃第二段
        flags = [e for e in env.amulet_entities[0]
                 if (e.get("card") or {}).get("name")
                 == "戰慄的海賊旗"]
        self.assertEqual(len(flags), 2)   # 改為召喚2張
        self.assertEqual(env.cur_pp[0], 0)

    def test_golden_age_unenhanced_base(self):
        entry = _override("黃金時代")
        card = {"name": "黃金時代", "type": "spell", "cost": 3,
                "atk": 0, "hp": 0, "keywords": [],
                "effects_v2": copy.deepcopy(entry["effects"])}
        env = _env(pp=2)  # 打出前5，付不起爆能6
        target = _follower(hp=5)
        env.boards[1] = [target]
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0)
        self.assertEqual(target.hp, 3)  # 基礎全體2傷
        flags = [e for e in env.amulet_entities[0]
                 if (e.get("card") or {}).get("name")
                 == "戰慄的海賊旗"]
        self.assertEqual(len(flags), 1)
        self.assertEqual(env.cur_pp[0], 2)  # 未扣爆能差額

    def test_threatening_embers_enhanced_banishes_all(self):
        entry = _override("威脅的餘燼")
        card = {"name": "威脅的餘燼", "type": "spell", "cost": 2,
                "atk": 0, "hp": 0, "keywords": [],
                "effects_v2": copy.deepcopy(entry["effects"])}
        env = _env(pp=3)  # 基礎費2已付，爆能總付5
        env.boards[1] = [_follower("甲", hp=3),
                         _follower("乙", hp=2),
                         _follower("丙", hp=5)]
        env.execute_compiled_branches(
            card, trigger="fanfare", owner=0, chosen_opp=1)
        self.assertEqual([f.name for f in env.boards[1]], ["丙"])


if __name__ == "__main__":
    unittest.main()
