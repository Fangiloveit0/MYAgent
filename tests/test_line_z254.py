# -*- coding: utf-8 -*-
"""線Z254：墓地計數/破壞/消失/放逐/回收稽核。

定版（Nai Step194-196，勿回退）：墓地數只計被破壞的
友方從者；護符破壞進已被破壞區不計墓地；捨棄/融合
素材/法術使用不計墓地；燒牌進燒牌區；消失/放逐不進
墓地、不入已破壞池、不觸發謝幕曲。

本線修：捨棄/融合素材身分留在 graveyard_cards 供參照，
但入池時未增墓地計數，回收（add_to_hand source=
graveyard）時舊版仍扣墓地數——扣的是別張戰死從者的
計數，身分與計數脫節；計數為 0 時甚至整段回收失敗。
修：未計數身分標記 _graveyard_uncounted，回收不扣數、
計數 0 亦可回收；戰死身分回收照扣。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name, ctype="follower", branches=None):
    return {"name": name, "type": ctype, "cost": 2, "atk": 2,
            "hp": 2, "keywords": [],
            "effects_v2": {"branches": branches or [],
                           "keywords": [], "target_mode": "none"}}


def _env():
    env = SVHeadlessEnv([], [], seed=254)
    env.hands = [[], []]; env.boards = [[], []]; env.decks = [[], []]
    env.active = 0; env.turn = 7
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]; env.hp = [20, 20]
    return env


def _act(env, actions, owner=0, **kw):
    card = {"name": "執行卡", "type": "spell", "cost": 1,
            "effects_v2": {"branches": [{
                "trigger": "fanfare", "condition_type": "none",
                "actions": actions}]}}
    env.execute_compiled_branches(card, trigger="fanfare",
                                  owner=owner, **kw)


def _recycle(env, **extra):
    act = {"action_type": "add_to_hand", "source": "graveyard",
           "value": 1, "filter_type": "follower"}
    act.update(extra)
    _act(env, [act])


def _kill(env, name="戰死者", side=0):
    f = Follower(_card(name)); f.hp = 0
    env.boards[side] = [f]
    env._cleanup_dead_followers(side)


class TestRecycleProvenance(unittest.TestCase):
    def test_recycle_discarded_identity_no_decrement(self):
        env = _env(); _kill(env)
        env.hands[0] = [_card("捨棄者")]
        env._discard_card_at(0, 0)
        self.assertEqual(env.graveyard[0], 1)
        _recycle(env, token_name="捨棄者")
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["捨棄者"])
        # 捨棄入池未增計數，回收不扣戰死者的計數
        self.assertEqual(env.graveyard[0], 1)
        self.assertEqual(
            [c["name"] for c in env.graveyard_cards[0]], ["戰死者"])
        # 回收卡不帶未計數標記
        self.assertNotIn("_graveyard_uncounted", env.hands[0][0])

    def test_recycle_discarded_identity_zero_count(self):
        env = _env()
        env.hands[0] = [_card("捨棄者")]
        env._discard_card_at(0, 0)
        self.assertEqual(env.graveyard[0], 0)
        _recycle(env, token_name="捨棄者")
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["捨棄者"])
        self.assertEqual(env.graveyard[0], 0)

    def test_recycle_destroyed_identity_decrements(self):
        env = _env(); _kill(env)
        _recycle(env, token_name="戰死者")
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["戰死者"])
        self.assertEqual(env.graveyard[0], 0)
        self.assertEqual(env.graveyard_cards[0], [])

    def test_recycle_fusion_material_no_decrement(self):
        env = _env(); _kill(env)
        env.hands[0] = [_card("融合素材"), _card("融合本體")]
        _act(env, [{"action_type": "fuse", "value": 1,
                    "filter_type": "follower"}])
        self.assertIn("融合素材",
                      [c["name"] for c in env.graveyard_cards[0]])
        self.assertEqual(env.graveyard[0], 1)
        _recycle(env, token_name="融合素材")
        self.assertIn("融合素材",
                      [c["name"] for c in env.hands[0]])
        self.assertEqual(env.graveyard[0], 1)


class TestDestroyVsVanish(unittest.TestCase):
    def test_banish_follower_no_graveyard_no_destroyed(self):
        env = _env()
        env.boards[1] = [Follower(_card("敵從者"))]
        _act(env, [{"action_type": "banish_follower",
                    "target": "chosen_opp_follower", "value": 1}],
             chosen_opp=0)
        self.assertEqual(env.boards[1], [])
        self.assertEqual(env.graveyard, [0, 0])
        self.assertEqual(env.destroyed_cards, [[], []])
        self.assertEqual(env.graveyard_cards, [[], []])

    def test_destroy_amulet_destroyed_pool_not_graveyard(self):
        env = _env()
        ent = {"card": _card("護符", "amulet"), "countdown": None}
        env.amulet_entities[0] = [ent]; env.amulet_count[0] = 1
        env._destroy_amulet_entity(0, ent)
        self.assertEqual(env.graveyard[0], 0)
        self.assertEqual([c["name"] for c in env.destroyed_cards[0]],
                         ["護符"])
        self.assertEqual(env.graveyard_cards[0], [])

    def test_necromancy_consume_keeps_identity(self):
        env = _env(); _kill(env)
        card = {"name": "死靈卡", "type": "spell", "cost": 1,
                "effects_v2": {"branches": [{
                    "trigger": "fanfare",
                    "condition_type": "necromancy",
                    "condition_threshold": 1,
                    "actions": [{"action_type": "draw",
                                 "value": 1}]}]}}
        env.decks[0] = [_card("抽到")]
        env.execute_compiled_branches(card, trigger="fanfare",
                                      owner=0)
        self.assertEqual(env.graveyard[0], 0)
        self.assertEqual([c["name"] for c in env.hands[0]], ["抽到"])
        # Step144：消耗計數不刪身分
        self.assertEqual(
            [c["name"] for c in env.graveyard_cards[0]], ["戰死者"])


if __name__ == "__main__":
    unittest.main()
