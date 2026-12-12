"""Step31 測試：Gemini 審查 Step29-30 採納修正的回歸。

涵蓋：#3 choose_planned_action 排除 untrusted（攻擊不被
未辨識手牌蓋成結束回合、全 untrusted 才 158 並標辨識
不足、untrusted 票數不稀釋結束佔比）、#2+A belief 跨局
歸零（opp_unidentified_count/_token_exposed，含 __new__
舊物件防禦）、token 職業證據累計上限 3 且不進 exposed、
#4 auto_match 高重疊不切/領先足夠才切（門檻文件化鎖定）、
護符 margin/dist 邊界（dist 18/margin 4 放寬、其餘不放寬）、
#5 resolve_user_path docstring 與行為不變。
#1/#7 見 test_step30.py。執行：
python3 tests/test_step31_gemini.py（在 step31/ 目錄下）
stub 模式同 test_step26d。
"""
import contextlib
import os
import sys
import threading
import types
import unittest
from collections import Counter

import numpy as np

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))


def _install_stubs():
    cv2 = types.ModuleType("cv2")
    cv2.COLOR_BGR2RGB = 4
    cv2.COLOR_BGR2HSV = 40
    cv2.cvtColor = lambda img, code: img
    sys.modules.setdefault("cv2", cv2)

    httpx = types.ModuleType("httpx")
    httpx.Client = object
    httpx.get = lambda *a, **k: None
    sys.modules.setdefault("httpx", httpx)

    imagehash = types.ModuleType("imagehash")
    imagehash.phash = lambda img, hash_size=8: None
    imagehash.hex_to_hash = lambda h: None
    sys.modules.setdefault("imagehash", imagehash)

    rapid = types.ModuleType("rapidocr_onnxruntime")

    class RapidOCR:
        def __call__(self, img):
            return None, None

    rapid.RapidOCR = RapidOCR
    sys.modules.setdefault("rapidocr_onnxruntime", rapid)

    qt_widgets = types.ModuleType("PyQt6.QtWidgets")

    class QApplication:
        @staticmethod
        def clipboard():
            return None

    qt_widgets.QApplication = QApplication
    qt_widgets.QWidget = object
    pyqt6 = types.ModuleType("PyQt6")
    pyqt6.QtWidgets = qt_widgets
    sys.modules.setdefault("PyQt6", pyqt6)
    sys.modules.setdefault("PyQt6.QtWidgets", qt_widgets)

    keyboard = types.ModuleType("keyboard")
    keyboard.is_pressed = lambda key: False
    sys.modules.setdefault("keyboard", keyboard)

    torch = types.ModuleType("torch")
    nn = types.ModuleType("torch.nn")

    class Module:
        def __call__(self, *a, **k):
            raise NotImplementedError

        def to(self, device):
            return self

        def eval(self):
            return self

        def parameters(self):
            return []

        def load_state_dict(self, state):
            self._state = state

        def state_dict(self):
            return {}

    class _Layer:
        def __init__(self, *a, **k):
            pass

        def __call__(self, x):
            return x

    nn.Module = Module
    nn.Sequential = _Layer
    nn.Linear = _Layer
    nn.LayerNorm = _Layer
    nn.GELU = _Layer
    nn.Tanh = _Layer
    functional = types.ModuleType("torch.nn.functional")
    functional.gelu = lambda x: x
    functional.softmax = lambda x, dim=-1: x
    functional.log_softmax = lambda x, dim=-1: x
    functional.mse_loss = lambda a, b: 0.0
    nn.functional = functional
    torch.nn = nn
    torch.Tensor = np.ndarray
    torch.device = lambda name: name
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.no_grad = contextlib.nullcontext
    torch.from_numpy = lambda arr: arr
    torch.tensor = lambda arr, device=None: np.asarray(arr)
    torch.optim = types.SimpleNamespace(
        AdamW=lambda *a, **k: types.SimpleNamespace(
            zero_grad=lambda: None, step=lambda: None))
    torch.load = lambda *a, **k: {}
    torch.save = lambda *a, **k: None
    sys.modules.setdefault("torch", torch)
    sys.modules.setdefault("torch.nn", nn)
    sys.modules.setdefault("torch.nn.functional", functional)


_install_stubs()

from launcher import resolve_user_path  # noqa: E402
from module_1_database import CardDatabase  # noqa: E402
from module_3_belief_tracker import (  # noqa: E402
    OpponentBeliefTracker, PlayerDeckManager)
from module_4_brain import choose_planned_action  # noqa: E402


def votes_mask(votes_by_action, legal):
    votes = np.zeros(160)
    for action, value in votes_by_action.items():
        votes[action] = value
    mask = np.zeros(160, dtype=bool)
    for action in legal:
        mask[action] = True
    return votes, mask


class TestUntrustedExcluded(unittest.TestCase):
    """#3：untrusted 排除於最佳選擇，而非選中後強制 158。"""

    def test_attack_not_overridden_by_untrusted_hand(self):
        # 未辨識手牌假卡（動作 0）票數最高、攻擊 130 次高：
        # 回攻擊而非結束回合（修正前回 0 再被呼叫端改 158）
        votes, mask = votes_mask(
            {0: 100.0, 130: 10.0, 158: 1.0}, [0, 130, 158])
        chosen, info = choose_planned_action(
            votes, mask, untrusted_actions={0})
        self.assertEqual(chosen, 130)
        self.assertFalse(info["allowed_end_turn"])
        self.assertEqual(info["untrusted_actions"], [0])
        self.assertEqual(info["meaningful_actions"], [130])

    def test_known_hand_card_not_overridden(self):
        # 已知手牌可打（動作 13）同樣不被假卡蓋掉
        votes, mask = votes_mask(
            {0: 100.0, 13: 10.0, 158: 1.0}, [0, 13, 158])
        chosen, _ = choose_planned_action(
            votes, mask, untrusted_actions={0, 1, 2})
        self.assertEqual(chosen, 13)

    def test_all_meaningful_untrusted_ends_with_reason(self):
        votes, mask = votes_mask(
            {0: 100.0, 158: 1.0}, [0, 158])
        chosen, info = choose_planned_action(
            votes, mask, untrusted_actions={0})
        self.assertEqual(chosen, 158)
        self.assertTrue(info["allowed_end_turn"])
        self.assertIn("手牌辨識不足", info["reason"])

    def test_only_untrusted_legal_ends_with_reason(self):
        # 合法動作全為 untrusted（mask 連 158 都沒有）：
        # fallback 158 並標明辨識不足，不回傳假卡動作
        votes, mask = votes_mask({0: 100.0, 1: 50.0}, [0, 1])
        chosen, info = choose_planned_action(
            votes, mask, untrusted_actions={0, 1})
        self.assertEqual(chosen, 158)
        self.assertIn("手牌辨識不足", info["reason"])

    def test_untrusted_votes_do_not_dilute_end_share(self):
        # 結束回合 Q 證明成立時，untrusted 巨量票數不得
        # 稀釋 end_share 使證明失效（分母只計可信動作）
        votes, mask = votes_mask(
            {0: 1000.0, 130: 4.0, 158: 6.0}, [0, 130, 158])
        chosen, info = choose_planned_action(
            votes, mask, action_q={158: 0.6, 130: 0.1},
            action_visits={158: 6, 130: 4},
            untrusted_actions={0})
        self.assertEqual(chosen, 158)
        self.assertTrue(info["allowed_end_turn"])
        self.assertEqual(info["end_turn_vote_share"], 0.6)

    def test_no_untrusted_behavior_unchanged(self):
        votes, mask = votes_mask(
            {130: 10.0, 158: 1.0}, [130, 158])
        chosen, info = choose_planned_action(votes, mask)
        self.assertEqual(chosen, 130)
        self.assertEqual(info["untrusted_actions"], [])


def make_db(cards):
    db = CardDatabase.__new__(CardDatabase)
    db.cards = dict(cards)
    return db


TOKEN_CARD = {"id": "tok1", "name": "衍生", "class_id": 6,
              "type": "follower", "cost": 1, "atk": 2, "hp": 2,
              "is_token": True, "deck_enabled_num": 0}


class TestBeliefResetAndTokenEvidence(unittest.TestCase):
    """#2+A：跨局歸零；token 證據累計且不進 exposed。"""

    def test_init_fields_zero(self):
        belief = OpponentBeliefTracker(make_db({}))
        self.assertEqual(belief.opp_unidentified_count, 0)
        self.assertEqual(belief._token_exposed, Counter())

    def test_token_evidence_capped_and_not_exposed(self):
        belief = OpponentBeliefTracker(
            make_db({"tok1": dict(TOKEN_CARD)}))
        for _ in range(5):
            belief.record_opponent_card("tok1")
        # 上限 3 次計入職業證據（主教 6），不進 exposed 似然
        self.assertEqual(belief.class_evidence, Counter({"6": 3}))
        self.assertEqual(belief._token_exposed, Counter({"tok1": 3}))
        self.assertEqual(belief.exposed_cards, Counter())
        self.assertEqual(belief.active_class_id, "6")

    def test_reset_clears_unidentified_and_token(self):
        belief = OpponentBeliefTracker(
            make_db({"tok1": dict(TOKEN_CARD)}))
        for _ in range(3):
            belief.record_opponent_card("tok1")
        belief.opp_unidentified_count = 3
        belief.reset_for_new_match()
        self.assertEqual(belief.opp_unidentified_count, 0)
        self.assertEqual(belief._token_exposed, Counter())
        self.assertEqual(belief.class_evidence, Counter())
        # 第二局同一 token 重新貢獻職業證據（修正前失效）
        belief.record_opponent_card("tok1")
        self.assertEqual(belief.class_evidence, Counter({"6": 1}))

    def test_reset_tolerates_new_object_without_fields(self):
        # __new__ 舊測試物件缺新欄位：reset 補齊不 raise
        belief = OpponentBeliefTracker.__new__(
            OpponentBeliefTracker)
        belief.db = make_db({})
        belief.all_archetypes = {}
        belief.exposed_cards = Counter()
        belief.known_hand_tokens = []
        belief._lock = threading.RLock()
        belief.reset_for_new_match()
        self.assertEqual(belief.opp_unidentified_count, 0)
        self.assertEqual(belief._token_exposed, Counter())


class TestAutoMatchThresholdDocumented(unittest.TestCase):
    """#4：門檻不變（僅文件化），鎖定高重疊不切/領先才切。"""

    def _manager(self):
        cards = {str(i): {"id": str(i), "name": f"c{i}"}
                 for i in range(1, 30)}
        mgr = PlayerDeckManager.__new__(PlayerDeckManager)
        mgr.db = make_db(cards)
        mgr.saved_decks = {
            "A": [str(i) for i in range(1, 21)],
            "B": [str(i) for i in range(1, 20)] + ["21"],
        }
        mgr.active_deck_name = "B"
        mgr.active_deck_ids = list(mgr.saved_decks["B"])
        mgr._lock = threading.RLock()
        return mgr

    def test_high_overlap_does_not_switch(self):
        # 手牌命中 A 4 張、B 3 張：領先 1 <2 不切（已知限制，
        # 高重疊牌組請手動切換，見 module_3 註解/STATUS）
        mgr = self._manager()
        mgr.auto_match_by_hand(["1", "2", "3", "20"])
        self.assertEqual(mgr.active_deck_name, "B")

    def test_clear_lead_switches(self):
        mgr = self._manager()
        mgr.saved_decks["A"] = [str(i) for i in range(1, 21)]
        mgr.saved_decks["B"] = [str(i) for i in range(21, 30)]
        mgr.active_deck_ids = list(mgr.saved_decks["B"])
        mgr.auto_match_by_hand(["1", "2", "3", "4"])
        self.assertEqual(mgr.active_deck_name, "A")


class TestAmuletBoardBoundary(unittest.TestCase):
    """護符 margin/dist 邊界：鎖現行放寬行為（待實機定版）。"""

    def _identify(self, best_type, best_dist, second_dist):
        db = CardDatabase.__new__(CardDatabase)
        ranked = [
            {"id": "best", "name": "best", "dist": best_dist,
             "fractions": None,
             "card": {"id": "best", "type": best_type,
                      "atk": 0, "hp": 0}},
            {"id": "second", "name": "second",
             "dist": second_dist, "fractions": None,
             "card": {"id": "second", "type": "follower",
                      "atk": 2, "hp": 2}},
        ]
        db.rank_crop_candidates = (
            lambda crop, top_n=0, fractions_list=None: ranked)
        return db.identify_board_crop_detailed(
            np.zeros((4, 4, 3), dtype=np.uint8))

    def test_amulet_dist18_margin4_accepted(self):
        found = self._identify("amulet", 18, 22)
        self.assertIsNotNone(found)
        self.assertEqual(found["card"]["id"], "best")
        self.assertEqual(found["dist"], 18)
        self.assertEqual(found["margin"], 4.0)

    def test_amulet_dist19_rejected(self):
        self.assertIsNone(self._identify("amulet", 19, 30))

    def test_amulet_margin_below4_not_relaxed(self):
        # margin 3 <4：dist 16 超過 max_dist 14 不放寬
        self.assertIsNone(self._identify("amulet", 16, 19))

    def test_follower_dist16_not_relaxed(self):
        # 從者無攻防證據：dist>10 且 stat_bonus>=0 拒絕
        self.assertIsNone(self._identify("follower", 16, 24))

    def test_amulet_within_normal_dist_accepted(self):
        found = self._identify("amulet", 10, 20)
        self.assertIsNotNone(found)


class TestResolveUserPathDoc(unittest.TestCase):
    """#5：docstring 明載僅供輸入檔案，行為不變。"""

    def test_docstring_warns_output_path(self):
        self.assertIn("輸出路徑勿用", resolve_user_path.__doc__)

    def test_behavior_unchanged(self):
        self.assertEqual(
            resolve_user_path("deck.txt", "/orig",
                              exists=lambda p: True),
            os.path.join("/orig", "deck.txt"))
        self.assertEqual(
            resolve_user_path("examples/deck.txt", "/orig",
                              exists=lambda p: False),
            "examples/deck.txt")
        self.assertEqual(
            resolve_user_path("/abs/deck.txt", "/orig"),
            "/abs/deck.txt")


if __name__ == "__main__":
    unittest.main(verbosity=2)
