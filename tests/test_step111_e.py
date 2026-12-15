"""Step111 E 組測試：勝負判定（W2/W3/W4/W6/W8）＋ [近似] 複核抽查。

狀態：已撰寫、未執行（依 Step111 任務要求，tests 寫好不跑）。
預期依據皆為官方規則（見 REPORT_E.md §1／§7），其中 E1-01～E1-06
在 P-W1／P-W2 修復前應為失敗、修復後轉綠——刻意設計的回歸測試，
絕對不可為變綠而刪斷言、放寬斷言。

執行（修復後、由協調員執行）：python3 tests/test_step111_e.py（在 step111/ 目錄下）
"""
import json
import os
import sys
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "sv_ai_v2")
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.join(ROOT, "tests"))


def _install_stubs():
    for name in ("cv2", "httpx", "imagehash", "keyboard"):
        mod = types.ModuleType(name)
        if name == "keyboard":
            mod.is_pressed = lambda key: False
        sys.modules.setdefault(name, mod)
    qt_widgets = types.ModuleType("PyQt6.QtWidgets")
    qt_widgets.QApplication = object
    qt_widgets.QWidget = object
    qt_core = types.ModuleType("PyQt6.QtCore")
    qt_core.Qt = types.SimpleNamespace(
        WindowType=types.SimpleNamespace(
            FramelessWindowHint=1, WindowStaysOnTopHint=2,
            WindowTransparentForInput=4, Tool=8),
        WidgetAttribute=types.SimpleNamespace(WA_TranslucentBackground=1),
        BrushStyle=types.SimpleNamespace(NoBrush=0),
        PenStyle=types.SimpleNamespace(DashLine=1, NoPen=0))
    qt_core.QRect = lambda *a: a
    qt_gui = types.ModuleType("PyQt6.QtGui")
    qt_gui.QPainter = object
    qt_gui.QPen = lambda *a: None
    qt_gui.QColor = lambda *a: None
    qt_gui.QFont = types.SimpleNamespace(
        Weight=types.SimpleNamespace(Bold=75, Normal=50))
    pyqt6 = types.ModuleType("PyQt6")
    pyqt6.QtCore, pyqt6.QtGui, pyqt6.QtWidgets = (
        qt_core, qt_gui, qt_widgets)
    for name, mod in (("PyQt6", pyqt6), ("PyQt6.QtCore", qt_core),
                      ("PyQt6.QtGui", qt_gui),
                      ("PyQt6.QtWidgets", qt_widgets)):
        sys.modules.setdefault(name, mod)
    rapid = types.ModuleType("rapidocr_onnxruntime")
    rapid.RapidOCR = object
    sys.modules.setdefault("rapidocr_onnxruntime", rapid)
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

    nn.Module = Module
    torch.nn = nn
    sys.modules.setdefault("torch", torch)
    sys.modules.setdefault("torch.nn", nn)


_install_stubs()

from module_2_simulator import SVHeadlessEnv, Follower  # noqa: E402


def _plain_card(i, cost=1):
    return {"id": 90000000 + i, "name": "測試卡%d" % i, "type": "follower",
            "cost": cost, "atk": 1, "hp": 1, "keywords": [],
            "effects": {},
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": []}}


def _plain_deck():
    return [_plain_card(i, cost=(i % 9) + 1) for i in range(40)]


def _spell_in_hand(env, branches, cost=0):
    """把 env 先攻方手牌第 0 張換成自製法術（cost 0、target_mode none）。"""
    card = {"id": 99900001, "name": "E組自製法術", "type": "spell",
            "cost": cost, "atk": 0, "hp": 0, "keywords": [],
            "effects": {},
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches}}
    env.hands[0][0] = card
    return card


def _env():
    env = SVHeadlessEnv(_plain_deck(), _plain_deck(), seed=7)
    env.cur_pp = [10, 10]
    env.max_pp = [10, 10]
    return env


def _super_evo_attacker(atk=5):
    f = Follower({"id": 99900002, "name": "E組超進化攻擊者",
                  "type": "follower", "cost": 5, "atk": atk, "hp": 5,
                  "keywords": [], "effects": {},
                  "effects_v2": {"target_mode": "none", "keywords": [],
                                 "branches": []}},
                 summon_sick=False)
    f.super_evolved = True
    f.can_attack = True
    f.can_face = True
    return f


def _defender_with_last_words(name, branches, hp=1):
    return Follower({"id": 99900003, "name": name,
                     "type": "follower", "cost": 2, "atk": 1, "hp": hp,
                     "keywords": [], "effects": {},
                     "effects_v2": {"target_mode": "none", "keywords": [],
                                    "branches": branches}},
                    summon_sick=False)


class WinLossTest(unittest.TestCase):
    def test_both_leaders_simultaneous_active_loses(self):
        """E1-01：雙方 hp=2，行動方全體主戰者 2 傷 → 非行動方勝。
        官方依據：阿拉加維 Q&A（official_cht 10154130）。"""
        env = _env()
        env.hp = [2, 2]
        _spell_in_hand(env, [{"trigger": "fanfare",
                              "condition_type": "none",
                              "actions": [{"action_type": "dmg_face",
                                           "target": "both_leaders",
                                           "value": 2}]}])
        self.assertTrue(env.step(0))
        self.assertTrue(env.done)
        self.assertEqual(env.winner, 1)

    def test_simultaneous_death_is_not_draw(self):
        """E1-02：改寫 test_step55 舊測試——同時歸零不是和局。"""
        env = _env()
        env.hp = [2, 2]
        _spell_in_hand(env, [{"trigger": "fanfare",
                              "condition_type": "none",
                              "actions": [{"action_type": "dmg_face",
                                           "target": "both_leaders",
                                           "value": 2}]}])
        env.step(0)
        self.assertTrue(env.done)
        self.assertNotEqual(env.winner, -1)
        self.assertEqual(env.winner, 1)

    def test_sequential_lethal_first_wins(self):
        """E1-03：雙方 hp=2，先打敵方 3、再自傷 2 → 行動方勝。
        官方依據：蛇神的嗔怒 Q&A（official_cht 10153310）。"""
        env = _env()
        env.hp = [2, 2]
        _spell_in_hand(env, [{"trigger": "fanfare",
                              "condition_type": "none",
                              "actions": [
                                  {"action_type": "dmg_face",
                                   "target": "opp_leader", "value": 3},
                                  {"action_type": "dmg_face",
                                   "target": "my_leader", "value": 2}]}])
        self.assertTrue(env.step(0))
        self.assertTrue(env.done)
        self.assertEqual(env.winner, 0)

    def test_super_evo_strike_kill_before_last_words_damage(self):
        """E1-04：雙方 hp=1，超進化從者破壞米米（謝幕曲敵主戰者 2 傷）
        → 行動方勝。官方依據：守衛犬右腕 Q&A（official_cht 90054110）。
        攻擊動作編碼：127 + i*6 + (j+1)，攻擊者 board 0、目標敵方 board 0
        為 127 + 0*6 + 1 = 128。"""
        env = _env()
        env.hp = [1, 1]
        env.boards[0] = [_super_evo_attacker(atk=5)]
        env.boards[1] = [_defender_with_last_words(
            "守衛犬的右腕‧米米",
            [{"trigger": "last_words", "condition_type": "none",
              "actions": [{"action_type": "dmg_face",
                           "target": "opp_leader", "value": 2}]}])]
        self.assertTrue(env.step(128))
        self.assertTrue(env.done)
        self.assertEqual(env.winner, 0)

    def test_super_evo_strike_kill_before_last_words_heal(self):
        """E1-05：敵方 hp=1，超進化從者破壞可可（謝幕曲回復其主戰者 2）
        → 行動方仍勝，回復不救回。官方依據：守衛犬左腕 Q&A
        （official_cht 90054120）。"""
        env = _env()
        env.hp = [20, 1]
        env.boards[0] = [_super_evo_attacker(atk=5)]
        env.boards[1] = [_defender_with_last_words(
            "守衛犬的左腕‧可可",
            [{"trigger": "last_words", "condition_type": "none",
              "actions": [{"action_type": "heal",
                           "target": "my_leader", "value": 2}]}])]
        self.assertTrue(env.step(128))
        self.assertTrue(env.done)
        self.assertEqual(env.winner, 0)

    def test_mid_turn_draw_from_empty_deck_loses(self):
        """E1-06：回合中效果抽牌時牌庫已空 → 立即敗北。
        官方依據：shadowverse.gg 用語集 'If you must draw a card
        when your deck is empty, you lose the match.'"""
        env = _env()
        env.decks[0] = []
        _spell_in_hand(env, [{"trigger": "fanfare",
                              "condition_type": "none",
                              "actions": [{"action_type": "draw",
                                           "value": 2}]}])
        self.assertTrue(env.step(0))
        self.assertTrue(env.done)
        self.assertEqual(env.winner, 1)

    def test_turn_start_draw_from_empty_deck_loses(self):
        """E1-07：回合開始抽牌時牌庫已空 → 敗北（現行行為已正確，鎖定回歸）。
        結束先攻回合後，後攻方牌庫為空故敗北，勝方為先攻 0。"""
        env = _env()
        env.decks[0] = []
        env.decks[1] = []
        self.assertTrue(env.step(158))
        self.assertTrue(env.done)
        self.assertEqual(env.winner, 0)

    def test_hand_full_draw_burns_deck(self):
        """E1-08：手牌 9 張時抽牌 → 牌庫仍消耗 1 張、手牌仍 9 張。
        官方依據：official Q&A 11014120（超出手牌上限的牌消失）。"""
        env = _env()
        env.hands[0] = [_plain_card(100 + i) for i in range(9)]
        env.decks[0] = [_plain_card(200), _plain_card(201)]
        grave_before = env.graveyard[0]
        env._draw_cards(0, 1)
        self.assertEqual(len(env.decks[0]), 1)
        self.assertEqual(len(env.hands[0]), 9)
        self.assertEqual(env.graveyard[0], grave_before + 1)

    def test_single_death_still_decisive(self):
        """E1-09：單方歸零仍 decisive（沿用 test_step55 場景）。"""
        env = _env()
        env.hp = [20, 0]
        env.step(158)
        self.assertEqual(env.winner, 0)

    def test_turn_cap_draw_is_training_only(self):
        """E1-10：turn=26 結束回合維持現行和局，但此為訓練用人工上限，
        非官方規則（REPORT_E.md W12；行為不變，語意更正）。"""
        env = _env()
        env.turn = 26
        env.step(158)
        self.assertTrue(env.done)
        self.assertEqual(env.winner, -1)

    def test_victory_card_not_in_pool(self):
        """E1-11：10304110 絕大的顯現‧馬塞班恩不在 395 池內，
        故勝利卡規則目前無觸發源；該卡入池時此測試須改寫為勝利判定測試。"""
        path = os.path.join(ROOT, "sv_ai_v2", "effect_overrides.json")
        data = json.load(open(path, encoding="utf-8"))
        ids = {cid for e in data["overrides"] for cid in e["card_ids"]}
        self.assertNotIn(10304110, ids)


class ApproxRecheckTest(unittest.TestCase):
    def test_hand_amulet_count_metric(self):
        """E2-01：10761120——手牌護符 3 張、戰場護符 0、土之印 2 時，
        手牌護符計數應為 3（P-A1 修復後）。"""
        env = _env()
        env.hands[0] = [
            dict(_plain_card(300 + i), type="amulet") for i in range(3)
        ] + [_plain_card(310 + i) for i in range(2)]
        env.earth_sigils = [2, 0]
        env.amulet_count = [0, 0]
        self.assertEqual(env._metric("my_hand_amulet_count", 0), 3)

    def test_deck_no_duplicates_metric(self):
        """E2-02：10971110——牌庫無重複時為 1、有重複時為 0（P-A5 修復後）。"""
        env = _env()
        env.decks[0] = [_plain_card(i) for i in range(5)]
        self.assertEqual(env._metric("deck_no_duplicates", 0), 1)
        env.decks[0] = [_plain_card(1), _plain_card(1),
                        _plain_card(2)]
        self.assertEqual(env._metric("deck_no_duplicates", 0), 0)

    def test_event_other_amulet_fires(self):
        """E2-03：10503210——使用與戰場其他卡同費的牌時，護符倒數 -1
        （P-A2 修復後；含敵方同費卡在場時亦應發動為全場版 metric，
        本測試先鎖定己方同費情形）。"""
        env = _env()
        amulet_card = {
            "id": 99900004, "name": "大遊戲世界", "type": "amulet",
            "cost": 3, "atk": 0, "hp": 0, "keywords": [], "effects": {},
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": [
                               {"trigger": "card_played",
                                "condition_type": "threshold",
                                # Step115C：舊名
                                # my_other_board_same_cost_as_context
                                # 從未在 sim 實作（_metric 無此分支，
                                # 未知 metric 恆回 0，分支永不觸發）；
                                # Step111D 已改用實作的
                                # field_other_same_cost_as_context
                                #（雙邊戰場計數，見 10503210 覆寫）。
                                "condition_metric":
                                    "field_other_same_cost_as_context",
                                "condition_op": ">=",
                                "condition_threshold": 1,
                                "event_other": True,
                                "actions": [{"action_type":
                                             "adjust_countdown",
                                             "target": "self",
                                             "value": -1}]}]}}
        env.amulet_entities[0] = [{"card": amulet_card, "countdown": 5}]
        env.amulet_count = [1, 0]
        env.boards[0] = [Follower(
            dict(_plain_card(400), cost=2, atk=2, hp=2),
            summon_sick=False)]
        _spell_in_hand(env, [{"trigger": "fanfare",
                              "condition_type": "none",
                              "actions": []}], cost=2)
        env.step(0)
        self.assertEqual(env.amulet_entities[0][0]["countdown"], 4)

    def test_summoned_token_keeps_last_words(self):
        """E2-04：10974120——_token_template 查表「擊針看守」應帶有
        last_words 分支（P-A3 修復後）。"""
        env = _env()
        tpl = env._token_template(
            {"token_name": "擊針看守", "value": 3, "hp_value": 3},
            3, None, "擊針看守")
        triggers = [b.get("trigger") for b in
                    (tpl.get("effects_v2") or {}).get("branches", [])]
        self.assertIn("last_words", triggers)

    def test_pirate_flag_countdown(self):
        """E2-05：10921110——召喚的戰慄的海賊旗倒數應為 7（P-A4 修復後）。"""
        env = _env()
        _spell_in_hand(env, [{"trigger": "fanfare",
                              "condition_type": "none",
                              "actions": [{"action_type": "summon_follower",
                                           "value": 0, "hp_value": 0,
                                           "secondary_value": 1,
                                           "side": "my",
                                           "token_name": "戰慄的海賊旗",
                                           "filter_type": "amulet"}]}])
        env.step(0)
        self.assertEqual(len(env.amulet_entities[0]), 1)
        self.assertEqual(env.amulet_entities[0][0]["countdown"], 7)

    def test_named_board_condition(self):
        """E2-06：90014320——戰場上有絕命的顯現‧艾茲迪亞時指名在場計數為 1
        （P-A6 修復後）。"""
        env = _env()
        env.boards[0] = [Follower(
            dict(_plain_card(500), name="絕命的顯現‧艾茲迪亞"),
            summon_sick=False)]
        self.assertEqual(
            env._metric("named_on_board_絕命的顯現‧艾茲迪亞_count", 0), 1)

    def test_approx_markers_count(self):
        """E2-07：[近似] 字串統計。修復後期望值 38（Step141 解除3筆、Step149 解除8筆、Step150 解除4筆、Step151 解除10筆）：
        本步解除 5 筆（10503210、10761120、10971110、90014320、
        90023110）；其餘標記在各自修復落地驗證前保留。
        協調員變更範圍時同步更新此值。"""
        path = os.path.join(ROOT, "sv_ai_v2", "effect_overrides.json")
        data = json.load(open(path, encoding="utf-8"))
        n = sum(1 for e in data["overrides"]
                if "[近似]" in (e.get("reading_notes") or ""))
        self.assertEqual(n, 17)  # 線JT255 指定捨棄3筆+渴命可選指定1筆明標[近似] +4  # Step200 束刃/無果紋章補完清2筆  # Step163 再清1筆；原 Step159 再清3筆；原 Step157 再清3筆；原 Step156 再清7筆；原 Step155 再清3筆；原 Step154 解除2筆


if __name__ == "__main__":
    unittest.main()
