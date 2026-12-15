# -*- coding: utf-8 -*-
"""Step103B：2 張紋章卡（真實紋章效果）＋最後 1 張 needs_llm 卡。

測試在本環境不執行，留待本機驗證（與 test_step91／test_step99_b／
test_step102_b 相同做法）。

覆蓋：
- 10841130 掌海精靈紋章：海洋從者進場 +1/+1、非海洋從者不受影響、
  紋章為永續（無倒數）。
- 10864110 躍進的姊妹紋章：超進化從者打從者時得 double_attack 到
  回合結束、打主戰者時不發動、未超進化攻擊者不發動、與
  triple_attack（attack_count=3，阿爾梅斯）取高不疊加、臨時授予
  回合結束到期還原。
- 10622310 威武行軍：使用時獲紋章倒數 2、爆能強化打牌時召喚
  勇烈的士兵（2/2 突進）、enhance_3 使紋章倒數 +2、未爆能時不召喚
  且倒數不變。

Step103B 改動（見 module_2_simulator.py／compile_effects_llm.py）：
- 新增分支過濾欄位 event_filter_super_evolved、
  event_target_is_follower（validator _OVERRIDE_BRANCH_FIELDS 與
  ConditionalBranch 同步）；step() 攻擊流程於分派 ally_attack 前
  設定 _last_attack_vs_follower（__slots__／__init__／clone／
  _ensure_state 同例登記）。
- _fire_entered_triggers 擴充為護符／紋章同收進場觸發（此前只分派
  場上從者，紋章內 ally_follower_entered 分支永不發動；亦使
  10911210 森林陷阱護符分支生效，見其 reading_notes）。
- token_stats.py 補「勇烈的士兵」2/2【突進】2 費（official_cht/ja
  10621110）。
"""
import json
import os
import sys
import types
import unittest

for _name in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
              "pytesseract", "keyboard", "win32gui", "win32ui",
              "win32con"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
_pydantic = types.ModuleType("pydantic")
_pydantic.BaseModel = object
_pydantic.Field = lambda *args, **kwargs: None
sys.modules.setdefault("pydantic", _pydantic)
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

from compile_effects_llm import validate_override_effects  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from token_stats import lookup_token  # noqa: E402

_OVERRIDES_PATH = os.path.join(
    os.path.dirname(__file__), "..", "sv_ai_v2", "effect_overrides.json")


def _load_entries():
    with open(_OVERRIDES_PATH, encoding="utf-8") as f:
        return json.load(f)["overrides"]


def _entry(card_id):
    for e in _load_entries():
        if card_id in e["card_ids"]:
            return e
    raise AssertionError(f"覆寫檔無此卡：{card_id}")


def _card(name="卡", atk=2, hp=2, branches=None, **extra):
    card = {"id": name, "name": name, "type": "follower", "cost": 1,
            "atk": atk, "hp": hp, "keywords": [], "tribes": [0],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}
    card.update(extra)
    return card


def _env():
    env = SVHeadlessEnv([], [], seed=103)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}") for i in range(20)],
                 [_card(f"敵牌庫{i}") for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [10, 10]
    return env


def _gain_crest(env, card_id, trigger, holder_name, **holder_extra):
    """以覆寫檔原筆執行進化／超進化分支，令持有者獲得紋章。

    回傳 (持有者 Follower, 紋章 dict)。"""
    entry = _entry(card_id)
    card = _card(holder_name, atk=1, hp=2,
                 branches=entry["effects"]["branches"], **holder_extra)
    card["effects_v2"] = dict(entry["effects"])
    holder = Follower(card)
    env.boards[0].append(holder)
    env.execute_compiled_branches(
        card, trigger=trigger, owner=0, self_follower=holder)
    assert len(env.emblems[0]) == 1, env.emblems[0]
    return holder, env.emblems[0][0]


class TestPalmSeaSpriteCrest(unittest.TestCase):
    """10841130 掌海精靈：進化獲紋章，海洋從者進場 +1/+1。"""

    def test_ocean_follower_entered_gets_plus_one_plus_one(self):
        env = _env()
        _gain_crest(env, 10841130, "evolve", "掌海精靈")
        ocean = Follower(_card("滄海虎鯨", atk=2, hp=2, tribes=[17]))
        env.boards[0].append(ocean)
        env._fire_entered_triggers(0, ocean)
        self.assertEqual(ocean.atk, 3)
        self.assertEqual(ocean.hp, 3)
        self.assertEqual(ocean.max_hp, 3)

    def test_non_ocean_follower_entered_unaffected(self):
        env = _env()
        _gain_crest(env, 10841130, "evolve", "掌海精靈")
        plain = Follower(_card("普通從者", atk=2, hp=2, tribes=[0]))
        env.boards[0].append(plain)
        env._fire_entered_triggers(0, plain)
        self.assertEqual((plain.atk, plain.hp), (2, 2))

    def test_crest_is_permanent_no_countdown(self):
        env = _env()
        _, emblem = _gain_crest(env, 10841130, "evolve", "掌海精靈")
        self.assertEqual(emblem["name"], "紋章：掌海精靈")
        self.assertNotIn("countdown", emblem)

    def test_entry_no_longer_approximate(self):
        entry = _entry(10841130)
        self.assertNotIn("[近似]", entry["reading_notes"])
        self.assertEqual(len(entry["effects"]["branches"]), 2)


class TestLeapSistersCrest(unittest.TestCase):
    """10864110 躍進的姊妹：超進化獲紋章，超進化從者打從者得雙重攻擊。"""

    def _attacker(self, env, super_evolved=True, attack_count=1):
        card = _card("攻擊者", atk=4, hp=4,
                     super_evolved=super_evolved)
        if attack_count != 1:
            card["attack_count"] = attack_count
        f = Follower(card)
        self.assertEqual(f.super_evolved, super_evolved)
        self.assertEqual(f.attack_count, attack_count)
        env.boards[0].append(f)
        return f

    def _fire_ally_attack(self, env, emblem, attacker, vs_follower):
        env._last_attack_vs_follower = vs_follower
        env.execute_compiled_branches(
            emblem, trigger="ally_attack", owner=0,
            context_follower=attacker)

    def test_super_evolved_attacker_vs_follower_gains_double_attack(self):
        env = _env()
        _, emblem = _gain_crest(
            env, 10864110, "super_evolve",
            "躍進的姊妹‧貝爾迪儷亞＆卡詩黛兒")
        attacker = self._attacker(env, super_evolved=True)
        self._fire_ally_attack(env, emblem, attacker, vs_follower=True)
        self.assertTrue(attacker.double_attack)
        self.assertEqual(attacker.attack_count, 2)
        self.assertIn("double_attack", attacker.temp_keywords)

    def test_attack_vs_leader_does_not_grant(self):
        env = _env()
        _, emblem = _gain_crest(
            env, 10864110, "super_evolve",
            "躍進的姊妹‧貝爾迪儷亞＆卡詩黛兒")
        attacker = self._attacker(env, super_evolved=True)
        self._fire_ally_attack(env, emblem, attacker, vs_follower=False)
        self.assertFalse(attacker.double_attack)
        self.assertEqual(attacker.attack_count, 1)

    def test_non_super_evolved_attacker_does_not_grant(self):
        env = _env()
        _, emblem = _gain_crest(
            env, 10864110, "super_evolve",
            "躍進的姊妹‧貝爾迪儷亞＆卡詩黛兒")
        attacker = self._attacker(env, super_evolved=False)
        self._fire_ally_attack(env, emblem, attacker, vs_follower=True)
        self.assertFalse(attacker.double_attack)
        self.assertEqual(attacker.attack_count, 1)

    def test_triple_attack_takes_max_not_stack(self):
        # 阿爾梅斯：自身超進化已給 3 次攻擊；紋章給 2 次，取高者
        # 共 3 次（官方 Q&A），不疊加為 4、亦不降為 2。
        env = _env()
        _, emblem = _gain_crest(
            env, 10864110, "super_evolve",
            "躍進的姊妹‧貝爾迪儷亞＆卡詩黛兒")
        armes = self._attacker(env, super_evolved=True, attack_count=3)
        self._fire_ally_attack(env, emblem, armes, vs_follower=True)
        self.assertTrue(armes.double_attack)
        self.assertEqual(armes.attack_count, 3)

    def test_temp_double_attack_expires_at_end_of_turn(self):
        env = _env()
        _, emblem = _gain_crest(
            env, 10864110, "super_evolve",
            "躍進的姊妹‧貝爾迪儷亞＆卡詩黛兒")
        attacker = self._attacker(env, super_evolved=True)
        self._fire_ally_attack(env, emblem, attacker, vs_follower=True)
        self.assertEqual(attacker.attack_count, 2)
        attacker.remove_temp_effects()
        self.assertFalse(attacker.double_attack)
        self.assertEqual(attacker.attack_count, 1)

    def test_triple_attack_survives_temp_expiry(self):
        # 3 次攻擊者：臨時 double_attack 到期後仍為 3 次。
        env = _env()
        _, emblem = _gain_crest(
            env, 10864110, "super_evolve",
            "躍進的姊妹‧貝爾迪儷亞＆卡詩黛兒")
        armes = self._attacker(env, super_evolved=True, attack_count=3)
        self._fire_ally_attack(env, emblem, armes, vs_follower=True)
        armes.remove_temp_effects()
        self.assertEqual(armes.attack_count, 3)

    def test_entry_no_longer_approximate(self):
        entry = _entry(10864110)
        self.assertNotIn("[近似]", entry["reading_notes"])
        self.assertEqual(len(entry["effects"]["branches"]), 2)


class TestMightyMarch(unittest.TestCase):
    """10622310 威武行軍：獲紋章倒數 2；爆能打牌召喚勇烈的士兵；
    enhance_3 使紋章倒數 +2。"""

    def _spell_card(self):
        entry = _entry(10622310)
        card = _card("威武行軍", atk=0, hp=0,
                     branches=entry["effects"]["branches"])
        card.update({"type": "spell", "cost": 1,
                     "effects_v2": dict(entry["effects"])})
        return card

    def test_play_without_enhance_gains_emblem_countdown_2(self):
        env = _env()
        env.cur_pp = [1, 10]  # 爆能差額 2 付不起：enhance 分支不發動
        env.execute_compiled_branches(
            self._spell_card(), trigger="fanfare", owner=0)
        self.assertEqual(len(env.emblems[0]), 1)
        self.assertEqual(env.emblems[0][0]["name"], "紋章：威武行軍")
        self.assertEqual(env.emblems[0][0].get("countdown"), 2)
        self.assertEqual(env.boards[0], [])  # 未召喚士兵
        self.assertEqual(env.cur_pp[0], 1)  # 未扣爆能差額

    def test_play_with_enhance_summons_soldier_and_adds_2_countdown(self):
        env = _env()
        env.cur_pp = [10, 10]
        env.execute_compiled_branches(
            self._spell_card(), trigger="fanfare", owner=0)
        self.assertEqual(env.emblems[0][0].get("countdown"), 4)
        self.assertEqual(len(env.boards[0]), 1)
        soldier = env.boards[0][0]
        self.assertEqual(soldier.name, "勇烈的士兵")
        self.assertEqual((soldier.atk, soldier.hp), (2, 2))
        # 突進：召喚當回合即可攻擊（Follower 無 rush 屬性，
        # 以 can_attack 與卡片 keywords 判定）。
        self.assertTrue(soldier.can_attack)
        self.assertIn("rush", soldier.card_data["keywords"])
        self.assertEqual(env.cur_pp[0], 8)  # 爆能差額 3-1=2 已扣

    def test_crest_summons_soldier_on_other_enhance_played(self):
        env = _env()
        # 未爆能取得紋章（cur_pp=1 付不起爆能差額 2，enhance 分支
        # 不發動），再以他卡的 enhance_played 事件觸發紋章分支。
        env.cur_pp = [1, 10]
        holder, emblem = _gain_crest(env, 10622310, "fanfare", "威武行軍",
                                     type="spell", cost=1)
        # 持有者只是執行分支的載體，移出場外以免干擾 board 斷言。
        env.boards[0].remove(holder)
        self.assertEqual(emblem.get("countdown"), 2)
        self.assertEqual(env.boards[0], [])
        env._fire_board_triggers(
            0, "enhance_played",
            context_card=_card("爆能卡", cost=5))
        self.assertEqual(len(env.boards[0]), 1)
        self.assertEqual(env.boards[0][0].name, "勇烈的士兵")

    def test_token_stats_brave_soldier(self):
        hit = lookup_token("勇烈的士兵")
        self.assertIsNotNone(hit)
        self.assertEqual((hit["atk"], hit["hp"], hit["cost"]),
                         (2, 2, 2))
        self.assertEqual(hit["keywords"], ["rush"])

    def test_entry_shape_and_order(self):
        entries = _load_entries()
        self.assertEqual(len(entries), 474)  # Step124 +3，線A254 +6，線JO/JP/JQ255 指定修復、線JS1 基本卡稽核 +8、線JS3 +5
        ids = [e["card_ids"][0] for e in entries if e.get("card_ids")]  # 線A254 名稱比對條目無 card_id
        self.assertEqual(ids, sorted(ids))
        pos = ids.index(10622310)
        self.assertEqual((ids[pos - 1], ids[pos + 1]),
                         (10622120, 10624110))
        entry = _entry(10622310)
        self.assertEqual(entry["names"], ["威武行軍", "威風の行軍"])
        self.assertEqual(entry["mode"], "replace")
        self.assertNotIn("[近似]", entry["reading_notes"])


class TestValidatorStep103B(unittest.TestCase):
    """三筆新／改版 effects 皆通過 validator（含新分支欄位）。"""

    def test_all_three_entries_validate(self):
        for cid in (10841130, 10864110, 10622310):
            entry = _entry(cid)
            self.assertTrue(validate_override_effects(
                entry["effects"], label=f"（{cid}）"))

    def test_new_branch_fields_rejected_when_misspelled(self):
        entry = _entry(10864110)
        # 拼錯欄位名應被 validator 擋下（未知欄位）
        bad2 = json.loads(json.dumps(entry["effects"]))
        bad2["branches"][1]["actions"][0]["emblem_branches"][0][
            "event_target_is_followerr"] = True
        with self.assertRaises(ValueError):
            validate_override_effects(bad2, label="（拼錯欄位）")


if __name__ == "__main__":
    unittest.main()
