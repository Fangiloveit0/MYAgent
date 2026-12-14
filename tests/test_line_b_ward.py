# -*- coding: utf-8 -*-
"""線B：守護/威懾/潛行攻擊限制稽核。

遮罩：守護必打、守護+潛行/威懾不擋臉、威懾/潛行不可被
攻擊、威懾可被能力指定、潛行不可、移除守護後開放。
修：偽關鍵字寫在 keywords 清單被忽略（cannot_attack 為
validator 允許寫法）；暫時 ignore_ward/light_rune 不到期。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name, kw=None, **extra):
    kw = kw or []
    c = {"name": name, "type": "follower", "cost": 2, "atk": 2,
         "hp": 3, "keywords": kw,
         "effects_v2": {"branches": [], "keywords": kw,
                        "target_mode": "none"}}
    c.update(extra)
    return c


def _mask(opp_kw_list, atk_kw=None):
    env = SVHeadlessEnv([], [], seed=1)
    env.hands = [[], []]; env.decks = [[], []]
    env.active = 0; env.turn = 7
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.boards = [
        [Follower(_card("攻", atk_kw), summon_sick=False)],
        [Follower(_card(f"敵{i}", kw), summon_sick=False)
         for i, kw in enumerate(opp_kw_list)]]
    m = env.get_legal_mask()
    return [int(m[127 + j]) for j in range(1 + len(opp_kw_list))]


class TestWardMask(unittest.TestCase):
    def test_ward_must_attack(self):
        self.assertEqual(_mask([["ward"], []]), [0, 1, 0])

    def test_ward_ambush_intimidate_not_block_face(self):
        self.assertEqual(_mask([["ward", "ambush"]]), [1, 0])
        self.assertEqual(_mask([["ward", "intimidate"]]), [1, 0])

    def test_intimidate_ambush_not_attackable(self):
        self.assertEqual(_mask([["intimidate"], []]), [1, 0, 1])
        self.assertEqual(_mask([["ambush"], []]), [1, 0, 1])

    def test_ignore_ward_keyword_list(self):
        self.assertEqual(
            _mask([["ward"], []], atk_kw=["ignore_ward"]),
            [1, 1, 1])

    def test_remove_ward_opens(self):
        env = SVHeadlessEnv([], [], seed=1)
        env.hands = [[], []]; env.decks = [[], []]
        env.active = 0; env.turn = 7
        env.cur_pp = [10, 10]; env.max_pp = [10, 10]
        w = Follower(_card("守", ["ward"]), summon_sick=False)
        env.boards = [[Follower(_card("攻"), summon_sick=False)],
                      [w, Follower(_card("普"), summon_sick=False)]]
        w.remove_keyword("ward")
        m = env.get_legal_mask()
        self.assertEqual([int(m[127 + j]) for j in range(3)],
                         [1, 1, 1])

    def test_pseudo_keywords_in_list(self):
        for kw in ("cannot_attack", "cannot_be_attacked",
                   "untargetable", "must_be_targeted",
                   "immune_damage",
                   "cannot_be_destroyed_by_effects"):
            f = Follower(_card("x", [kw]), summon_sick=False)
            self.assertTrue(getattr(f, kw), kw)

    def test_temp_ignore_ward_light_rune_expire(self):
        f = Follower(_card("x"), summon_sick=False)
        f.apply_keyword("ignore_ward",
                        duration="until_end_of_turn")
        f.apply_keyword("light_rune",
                        duration="until_end_of_turn")
        self.assertTrue(f.ignore_ward and f.light_rune)
        f.remove_temp_effects(own_turn_end=True)
        self.assertFalse(f.ignore_ward)
        self.assertFalse(f.light_rune)
        # 常駐者不被暫時到期清除
        g = Follower(_card("y", ["ignore_ward", "light_rune"]),
                     summon_sick=False)
        g.apply_keyword("ignore_ward",
                        duration="until_end_of_turn")
        g.remove_temp_effects(own_turn_end=True)
        self.assertTrue(g.ignore_ward)


if __name__ == "__main__":
    unittest.main()
