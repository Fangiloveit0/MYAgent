"""線AM254：場格/滿場召喚稽核。

場5格從者+護符共用、紋章不佔格；滿場召喚溢出消失、
牌堆/手牌拉怪不移動（Step173）；證據/土之印合併騰格
在打出/召喚/已破壞池複本皆可，拉怪路徑原漏（滿場直接
break，證據護符留在牌堆/手牌不合併）本線修正。
"""
import os, sys, types, unittest
for n in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
          "pytesseract", "keyboard", "win32gui", "win32ui",
          "win32con"):
    sys.modules.setdefault(n, types.ModuleType(n))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa: E402


def card(name, cost=1, typ="follower", branches=None, tribes=None):
    c = {"id": name, "name": name, "type": typ, "cost": cost,
         "atk": 2, "hp": 2, "keywords": [],
         "effects_v2": {"target_mode": "none", "keywords": [],
                        "branches": branches or []}}
    if tribes:
        c["tribes"] = tribes
    return c


def env():
    e = SVHeadlessEnv([], [], seed=1)
    e.hands = [[], []]; e.decks = [[], []]; e.boards = [[], []]
    e.active = 0; e.turn = 5
    e.max_pp = [10, 10]; e.cur_pp = [10, 10]
    return e


def fanfare(acts):
    return [{"trigger": "fanfare", "condition_type": "none",
             "actions": acts}]


def full_with_evidence(e):
    e._enter_amulet_entity(
        0, card("神域的物證", 1, "amulet", tribes=[21]))
    e.boards[0] = [Follower(card(f"f{i}")) for i in range(4)]
    assert e._board_full(0)


class TestBoardSlots(unittest.TestCase):
    def test_amulet_shares_slots_emblem_free(self):
        e = env()
        e.boards[0] = [Follower(card(f"f{i}")) for i in range(4)]
        e._enter_amulet_entity(0, card("護符", 1, "amulet"))
        self.assertTrue(e._board_full(0))
        e.hands[0] = [card("從者")]
        self.assertEqual(e.get_legal_mask()[0], 0)
        # 紋章不佔格
        e2 = env()
        e2.boards[0] = [Follower(card(f"f{i}")) for i in range(5)]
        e2._add_emblem(0, card("紋章X", 1, "spell"))
        self.assertEqual(e2._board_slots_used(0), 5)

    def test_summon_overflow_vanishes(self):
        e = env()
        e.boards[0] = [Follower(card(f"f{i}")) for i in range(4)]
        src = card("src", branches=fanfare([{
            "action_type": "summon_follower", "value": 1,
            "secondary_value": 3, "token_name": "妖精"}]))
        e.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual(len(e.boards[0]), 5)
        self.assertEqual(e.boards[0][-1].name, "妖精")

    def test_deck_pull_evidence_merges_full_board(self):
        e = env(); full_with_evidence(e)
        e.decks[0] = [card("神域的物證", 1, "amulet", tribes=[21])]
        src = card("src", branches=fanfare([{
            "action_type": "summon_from_deck", "value": 1,
            "filter_type": "amulet"}]))
        e.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual(len(e.decks[0]), 0)
        self.assertEqual(e.evidence_count[0], 2)
        self.assertEqual(len(e.amulet_entities[0]), 1)

    def test_hand_pull_evidence_merges_full_board(self):
        e = env(); full_with_evidence(e)
        e.hands[0] = [card("神域的物證", 1, "amulet", tribes=[21])]
        src = card("src", branches=fanfare([{
            "action_type": "summon_from_deck", "value": 1,
            "filter_type": "amulet", "source": "hand"}]))
        e.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual(len(e.hands[0]), 0)
        self.assertEqual(e.evidence_count[0], 2)

    def test_deck_pull_nonmerge_stays_full_board(self):
        e = env(); full_with_evidence(e)
        e.decks[0] = [card("一般護符", 1, "amulet")]
        src = card("src", branches=fanfare([{
            "action_type": "summon_from_deck", "value": 1,
            "filter_type": "amulet"}]))
        e.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual(len(e.decks[0]), 1)  # 不移動非消失
        self.assertEqual(e.evidence_count[0], 1)

    def test_deck_pull_mixed_pool_only_mergeable(self):
        e = env(); full_with_evidence(e)
        e.decks[0] = [card("一般護符", 1, "amulet"),
                      card("神域的物證", 1, "amulet", tribes=[21])]
        src = card("src", branches=fanfare([{
            "action_type": "summon_from_deck", "value": 1,
            "filter_type": "amulet"}]))
        e.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual([c["name"] for c in e.decks[0]], ["一般護符"])
        self.assertEqual(e.evidence_count[0], 2)

    def test_summon_map_amulet_no_pending_act(self):
        e = env()
        src = card("src", branches=fanfare([{
            "action_type": "summon_follower", "value": 1,
            "secondary_value": 1, "filter_type": "amulet",
            "token_name": "戰慄的海賊旗"}]))
        e.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual(len(e.amulet_entities[0]), 1)
        self.assertEqual(e.pending_act[0], [])

    def test_evidence_summon_full_no_old_vanishes(self):
        e = env()
        e.boards[0] = [Follower(card(f"f{i}")) for i in range(5)]
        src = card("src", branches=fanfare([{
            "action_type": "summon_follower", "value": 1,
            "secondary_value": 1, "filter_type": "amulet",
            "token_name": "神域的物證"}]))
        e.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual(e.evidence_count[0], 0)
        self.assertEqual(e.amulet_entities[0], [])
        self.assertEqual(e.pending_act[0], [])


if __name__ == "__main__":
    unittest.main()
