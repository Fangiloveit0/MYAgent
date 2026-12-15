# -*- coding: utf-8 -*-
"""線AA254：指定/隨機/全體目標、must_be_targeted、潛行互動。

規則依據（查證）：
- 光紋：無法被敵方的能力指定；威懾：不會被敵方的從者攻擊
  （Cygames 官方關鍵字公開，gnn.gamer.com.tw/detail.php?sn=282203）。
- 潛行：不能被敵方從者攻擊/能力指定，隨機/全體等非指定
  能力仍可影響（shadowverse.gg/keywords、fandom Ambush）。
- 洛伊德 must_be_targeted：敵方的能力只能指定這張卡片
  （repo effect_overrides 90074120 official_cht 註記）。
修缺漏：必指者不合 filter 時 mask 無合法敵槽位，執行原改選
他人；chosen_any 啟發式原忽略必指改選大怪；chosen_*_card
多指定補名額原未受必指限制。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa


def _env():
    e = SVHeadlessEnv([], [], seed=254)
    e.hands = [[], []]; e.decks = [[], []]; e.boards = [[], []]
    e.active = 0; e.turn = 5; e.cur_pp = [10, 10]; e.max_pp = [10, 10]
    return e


def _f(name, cost=2, atk=2, hp=5, kw=(), **attrs):
    f = Follower({"name": name, "type": "follower", "cost": cost,
                  "atk": atk, "hp": hp, "keywords": list(kw),
                  "effects_v2": {"branches": [],
                                 "keywords": list(kw)}},
                 summon_sick=False)
    for k, v in attrs.items():
        setattr(f, k, v)
    return f


def _resolve(e, act, t_idx=-1, co=-1, cm=-1):
    return e._resolve_targets(act, 0, t_idx, co, cm, None, None, "")


class TestMustBeTargetedFilter(unittest.TestCase):
    def test_must_ineligible_filter_no_reselect(self):
        e = _env()
        must = _f("must", cost=5, must_be_targeted=True)
        other = _f("other", cost=2)
        e.boards[1] = [must, other]
        act = {"action_type": "destroy_follower",
               "target": "chosen_opp_follower", "filter_cost_max": 3}
        self.assertEqual(_resolve(e, act, 3, 1), [])
        self.assertEqual(_resolve(e, act), [])
        act2 = dict(act, target="chosen_any_follower")
        self.assertEqual(_resolve(e, act2, 3, 1), [])
        act3 = dict(act, target="chosen_other_any_follower")
        self.assertEqual(_resolve(e, act3, -1, 1), [])
        act4 = dict(act, target="chosen_opp_card")
        self.assertEqual(_resolve(e, act4, 3, 1), [])
        self.assertEqual(_resolve(e, act4), [])

    def test_any_heuristic_respects_must(self):
        e = _env()
        must = _f("must", atk=1, hp=1, must_be_targeted=True)
        big = _f("big", atk=9, hp=9)
        e.boards[1] = [must, big]
        got = _resolve(e, {"action_type": "destroy_follower",
                           "target": "chosen_any_follower"})
        self.assertEqual(got, [(1, must)])

    def test_card_fill_count_respects_must(self):
        e = _env()
        must = _f("must", must_be_targeted=True)
        other = _f("other", atk=9, hp=9)
        e.boards[1] = [must, other]
        got = _resolve(e, {"action_type": "destroy_follower",
                           "target": "chosen_opp_card",
                           "target_count": 2}, 2, 0)
        self.assertEqual(got, [(1, must)])


class TestRandomAllStealth(unittest.TestCase):
    def test_random_all_include_ambush_light_must(self):
        e = _env()
        amb = _f("amb", kw=["ambush"])
        light = _f("light", kw=["light_rune"])
        must = _f("must", must_be_targeted=True)
        e.boards[1] = [amb, light, must]
        for t in ("random_opp_follower", "all_opp_followers"):
            got = _resolve(e, {"action_type": "dmg_follower",
                               "target": t, "target_count": 3})
            self.assertEqual({x.name for _, x in got},
                             {"amb", "light", "must"}, t)
        # 指定只能選必指（潛行/光紋封鎖、必指限制）
        got = _resolve(e, {"action_type": "dmg_follower",
                           "target": "chosen_opp_follower"})
        self.assertEqual(got, [(1, must)])

    def test_own_ambush_light_targetable_untargetable_not(self):
        e = _env()
        amb = _f("amb", kw=["ambush"])
        light = _f("light", kw=["light_rune"])
        unt = _f("unt", untargetable=True)
        e.boards[0] = [amb, light, unt]
        act = {"action_type": "buff_follower",
               "target": "chosen_my_follower"}
        self.assertEqual(_resolve(e, act, 8, -1, 0), [(0, amb)])
        self.assertEqual(_resolve(e, act, 9, -1, 1), [(0, light)])
        self.assertEqual(_resolve(e, act, 10, -1, 2), [])


if __name__ == "__main__":
    unittest.main()
