# -*- coding: utf-8 -*-
"""Step194：墓地只算友方已被破壞的從者卡數量。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name, ctype="follower"):
    return {"name": name, "type": ctype, "cost": 2, "atk": 2,
            "hp": 2, "keywords": [],
            "effects_v2": {"branches": [], "keywords": [],
                           "target_mode": "none"}}


def _env():
    env = SVHeadlessEnv([], [], seed=194)
    env.hands = [[], []]; env.decks = [[], []]
    env.boards = [[], []]; env.active = 0; env.turn = 7
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    return env


class TestGraveyardCount(unittest.TestCase):
    def test_only_destroyed_followers_count(self):
        env = _env()
        f = Follower(_card("死從者"), summon_sick=False)
        f.hp = 0; env.boards[0] = [f]
        env._cleanup_dead_followers(0)
        self.assertEqual(env.graveyard[0], 1)
        # 捨棄從者不計
        env.hands[0] = [_card("捨棄從者")]
        env._discard_card_at(0, 0)
        self.assertEqual(env.graveyard[0], 1)
        # 護符破壞不計
        ent = {"card": _card("護符", "amulet"), "countdown": None}
        env.amulet_entities[0] = [ent]; env.amulet_count[0] = 1
        env._destroy_amulet_entity(0, ent)
        self.assertEqual(env.graveyard[0], 1)
        # 護符進已被破壞區，不進墓地身分
        self.assertEqual(
            [c["name"] for c in env.destroyed_cards[0]], ["死從者", "護符"])
        self.assertNotIn(
            "護符", [c["name"] for c in env.graveyard_cards[0]])
        # 紋章到期不計
        emb = _card("紋章", "spell")
        env.emblems[0] = [emb]
        env._expire_emblem(0, emb)
        self.assertEqual(env.graveyard[0], 1)


if __name__ == "__main__":
    unittest.main()
