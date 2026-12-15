# -*- coding: utf-8 -*-
"""線JW255：信仰開局實體/結晶激奏替代形態/optional target。

官方來源（2026-12-15 實抓 CardList API cht）：
- 信仰 specific type4：「信仰值由0開始」+累積條件，牌組含
  來源卡開局即在領袖區（GameWith Faith 頁同載）。
- 結晶 type2/激奏 type3：specific cost=替代費用，指定內10張。
- 渴命的破壞者 10653110：「指定…如果完成指定，則會將其
  破壞。使這張卡片進化。」指定可選。
三者皆不動 ACTION 246。
"""
import copy, json, os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(cid, name, cost, atk=2, hp=2, ctype="follower"):
    return {"card_id": cid, "name": name, "type": ctype,
            "cost": cost, "atk": atk, "hp": hp, "keywords": [],
            "effects_v2": {"branches": [], "keywords": [],
                           "target_mode": "none"}}


def _env(pp=5):
    env = SVHeadlessEnv([], [], seed=255)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]; env.active = 0; env.turn = 8
    env.cur_pp = [pp, 7]; env.max_pp = [8, 7]
    env.hp = [20, 20]
    return env


def _override_card(cid, name, cost, atk, hp):
    path = os.path.join(ROOT, "sv_ai_v2", "effect_overrides.json")
    entries = json.load(open(path, encoding="utf-8"))["overrides"]
    hit = [e for e in entries if cid in e.get("card_ids", [])]
    assert len(hit) == 1, cid
    c = _card(cid, name, cost, atk, hp)
    c["effects_v2"] = copy.deepcopy(hit[0]["effects"])
    return c


class TestFaithEntity(unittest.TestCase):
    def test_faith_installed_at_start_from_deck(self):
        deck = [_card(10664120, "古老天書‧莉安托絲", 9, 9, 9)] + \
            [_card(10000000 + i, f"填充{i}", 1) for i in range(39)]
        env = SVHeadlessEnv(deck, [], seed=1)
        faith = [e for e in env.emblems[0] if e.get("is_faith")]
        self.assertEqual(len(faith), 1)
        self.assertEqual(env.faith_count[0], 0)
        # 護符被破壞 -> 信仰+1（來源卡不在場亦累積）
        amu = _card(999, "測試護符", 1, 0, 0, "amulet")
        ent = env._enter_amulet_entity(0, amu)
        env._destroy_amulet_entity(0, ent)
        self.assertEqual(env.faith_count[0], 1)

    def test_no_faith_without_source_card(self):
        env = SVHeadlessEnv([_card(1, "x", 1)] * 40, [], seed=1)
        self.assertEqual(
            [e for e in env.emblems[0] if e.get("is_faith")], [])


class TestAltForms(unittest.TestCase):
    def test_crystallize_when_pp_short(self):
        env = _env(pp=1)
        env.hands[0] = [_card(10662110, "崇敬的塗抹者", 4, 5, 3)]
        self.assertEqual(env.get_legal_mask()[0], 1.0)
        self.assertTrue(env.step(0))
        self.assertEqual(env.cur_pp[0], 0)
        self.assertEqual(len(env.boards[0]), 0)
        self.assertEqual(len(env.amulet_entities[0]), 1)
        self.assertEqual(
            env.amulet_entities[0][0]["countdown"], 3)

    def test_crystallize_last_words_summons_one_body(self):
        env = _env(pp=1)
        env.hands[0] = [_card(10662110, "崇敬的塗抹者", 4, 5, 3)]
        self.assertTrue(env.step(0))
        env._destroy_amulet_entity(0, env.amulet_entities[0][0])
        self.assertEqual(len(env.boards[0]), 1)
        self.assertEqual(
            (env.boards[0][0].atk, env.boards[0][0].hp), (5, 3))

    def test_accelerate_when_pp_short(self):
        env = _env(pp=3)
        env.hands[0] = [_card(10844120, "金銀絢爛‧璐米歐兒＆雅爾貞特",
                              8, 6, 6)]
        self.assertEqual(env.get_legal_mask()[0], 1.0)
        before = env.max_pp[0]
        self.assertTrue(env.step(0))
        self.assertEqual(env.max_pp[0], before + 1)
        self.assertEqual(len(env.boards[0]), 0)

    def test_normal_form_when_pp_enough(self):
        env = _env(pp=4)
        env.hands[0] = [_card(10662110, "崇敬的塗抹者", 4, 5, 3)]
        self.assertTrue(env.step(0))
        self.assertEqual(len(env.boards[0]), 1)
        self.assertEqual(len(env.amulet_entities[0]), 0)


class TestOptionalTarget(unittest.TestCase):
    def _setup(self):
        env = _env(pp=5)
        ally = Follower(_card(2, "友軍", 2), summon_sick=False)
        env.boards[0] = [ally]
        env.hands[0] = [_override_card(10653110, "渴命的破壞者",
                                       5, 4, 4)]
        return env, ally

    def test_no_target_play_evolves_and_summons(self):
        env, ally = self._setup()
        mask = env.get_legal_mask()
        self.assertEqual(mask[0], 1.0)   # 不指定
        self.assertEqual(mask[8], 1.0)   # 指定友軍
        self.assertTrue(env.step(0))
        self.assertIn(ally, env.boards[0])
        names = [f.name for f in env.boards[0]]
        self.assertIn("渴命的破壞者", names)
        self.assertIn("蝙蝠", names)

    def test_targeted_play_destroys_chosen(self):
        env, ally = self._setup()
        self.assertTrue(env.step(8))
        self.assertNotIn(ally, env.boards[0])

    def test_empty_board_still_evolves(self):
        env = _env(pp=5)
        env.hands[0] = [_override_card(10653110, "渴命的破壞者",
                                       5, 4, 4)]
        self.assertTrue(env.step(0))
        names = [f.name for f in env.boards[0]]
        self.assertIn("蝙蝠", names)


if __name__ == "__main__":
    unittest.main()
