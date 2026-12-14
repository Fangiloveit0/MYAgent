# -*- coding: utf-8 -*-
"""線A226：進場當回合進化的攻擊權邊界。

進化授予「當回合可攻擊敵從者」屬進化系統規則、非疾馳/
突進關鍵字：進場當回合進化後被沉默、或被移除疾馳/突進，
仍可攻擊敵從者（不可打臉）；已耗盡攻擊預算者不復活；
複製/奪取的已進化者未在本回合進化，沉默不授予攻擊權。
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


def _card(name, kw=()):
    kw = list(kw)
    return {"name": name, "type": "follower", "cost": 2, "atk": 2,
            "hp": 5, "keywords": kw,
            "effects_v2": {"branches": [], "keywords": kw,
                           "target_mode": "none"}}


def _env(kw=()):
    e = SVHeadlessEnv([], [], seed=5)
    e.hands = [[], []]; e.decks = [[], []]
    e.active = 0; e.turn = 7
    e.cur_pp = [10, 10]; e.max_pp = [10, 10]
    e.ep = [2, 2]; e.sep = [2, 2]
    f = Follower(_card("a", kw), summon_sick=True)
    e.boards = [[f], [Follower(_card("x"), summon_sick=False)]]
    return e, f


def _mask(e):
    m = e.get_legal_mask()
    return (int(m[127]), int(m[128]))  # 打臉, 打敵從者0


class TestEvoAttackRights(unittest.TestCase):
    def test_evolve_then_silence_still_attacks_follower(self):
        e, f = _env()
        e.step(117)  # 進化
        self.assertEqual(_mask(e), (0, 1))
        f.silence()
        self.assertEqual(_mask(e), (0, 1))

    def test_super_evolve_then_silence_still_attacks_follower(self):
        e, f = _env()
        e.step(122)  # 超進化
        f.silence()
        self.assertEqual(_mask(e), (0, 1))

    def test_storm_evolve_remove_storm_downgrades_to_follower(self):
        e, f = _env(["storm"])
        e.step(117)
        self.assertEqual(_mask(e), (1, 1))
        f.remove_keyword("storm")
        self.assertEqual(_mask(e), (0, 1))

    def test_rush_evolve_remove_rush_still_attacks_follower(self):
        e, f = _env(["rush"])
        e.step(117)
        f.remove_keyword("rush")
        self.assertEqual(_mask(e), (0, 1))

    def test_cannot_attack_evolve_silence_can_attack_follower(self):
        e, f = _env(["cannot_attack"])
        e.step(117)
        self.assertEqual(_mask(e), (0, 0))
        f.silence()  # 沉默解除不能攻擊，進化攻擊權仍在
        self.assertEqual(_mask(e), (0, 1))

    def test_no_evolve_silence_or_remove_storm_no_attack(self):
        e, f = _env(["storm"])
        f.remove_keyword("storm")
        self.assertEqual(_mask(e), (0, 0))
        e, f = _env()
        f.silence()
        self.assertEqual(_mask(e), (0, 0))

    def test_evolved_attacked_then_silence_no_resurrect(self):
        e, f = _env(["double_attack"])
        e.step(117)
        e.step(128)  # 攻擊敵從者一次（雙重剩1次）
        self.assertEqual(_mask(e), (0, 1))
        f.silence()  # 失去雙重攻擊，預算已耗盡
        self.assertEqual(_mask(e), (0, 0))

    def test_stolen_evolved_silence_no_attack(self):
        # 奪取的已進化者本回合未進化：召喚失調，沉默不授予
        e, f = _env()
        e.step(117)
        f.can_attack = f.can_face = False  # 奪取路徑狀態
        f.attacks_used = 0
        f.entered_this_turn = True
        # 模擬奪取清除進化攻擊權旗標由實作路徑負責，
        # 此處直接驗證 silence 不因 evolved 本身授予：
        g = Follower(_card("g"), summon_sick=True)
        g.evolved = True
        e.boards[0] = [g]
        g.silence()
        self.assertEqual(_mask(e), (0, 0))


class TestInnateAttackCount(unittest.TestCase):
    """_innate_attack_count 缺失：移除/到期雙重·三重攻擊崩潰。"""

    def test_remove_granted_double(self):
        f = Follower(_card("a"), summon_sick=False)
        f.apply_keyword("double_attack")
        self.assertEqual(f.attack_count, 2)
        f.remove_keyword("double_attack")
        self.assertEqual(f.attack_count, 1)

    def test_remove_double_keeps_printed_attack_count(self):
        c = _card("a"); c["attack_count"] = 2
        f = Follower(c, summon_sick=False)
        f.apply_keyword("double_attack")
        f.remove_keyword("double_attack")
        self.assertEqual(f.attack_count, 2)

    def test_temp_double_expiry(self):
        f = Follower(_card("a"), summon_sick=False)
        f.apply_keyword("double_attack",
                        duration="until_end_of_turn")
        f.remove_temp_effects(own_turn_end=True)
        self.assertFalse(f.double_attack)
        self.assertEqual(f.attack_count, 1)

    def test_remove_triple_keeps_double(self):
        f = Follower(_card("a", ["double_attack"]),
                     summon_sick=False)
        f.apply_keyword("triple_attack")
        self.assertEqual(f.attack_count, 3)
        f.remove_keyword("triple_attack")
        self.assertEqual(f.attack_count, 2)


if __name__ == "__main__":
    unittest.main()
