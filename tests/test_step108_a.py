"""Step108A 測試：沙盒模擬加速（語意等價）。

覆蓋 Step108A 五項改動（皆在 sv_ai_v2/module_2_simulator.py）：
1. clone() 紋章 dict 複製一次到位（刪死掉的淺複製再覆寫）。
2. execute_compiled_branches 的 evolved_only 全表掃描改延遲快取
   （每呼叫只掃一次，未進化從者永不掃描）。
3. get_legal_mask 指定目標過濾抽共用 _follower_target_ok
   （舊版兩處內聯鏈）＋滿場／現有 PP 迴圈不變量提出。
4. _fanfare_target_filters 的 target_mode 對照表改模組常數。
5. Follower.clone() 空 granted_branches 免 deepcopy。
等價性策略：舊版邏輯以測試內獨立轉錄的參照實作對照
（_follower_target_ok 以舊版內聯鏈逐字轉錄比對），其餘以
行為斷言（clone 獨立性、mask 精確槽位、evolved_only 抑制
結果）釘住；整體對局序列等價見 test_step108_a2.py。
契約不變：ACTION_SIZE=160、GLOBAL_DIM=18、hand (9,16)、board (5,16)。
執行：python3 tests/test_step108_a.py（本環境無 torch/cv2，
以 stub import，同既有測試模式）；完整訓練 episodes/sec
需實機 torch 環境量測。
"""
import contextlib
import os
import sys
import types
import unittest

import numpy as np

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "sv_ai_v2")
sys.path.insert(0, os.path.abspath(SRC))


def _install_stubs():
    for name in ("cv2", "httpx", "imagehash",
                 "rapidocr_onnxruntime", "keyboard"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["cv2"].cvtColor = lambda img, code: img
    # Step 107 A 組：不可寫成 Client = object——全 discover 執行時
    # 此行會直接覆寫 test_step1.py 已安裝的共用 stub，後面
    # test_step32_gemini 的 crawl_via_playwright 呼叫
    # httpx.Client(timeout=15.0) 會 TypeError: object() takes
    # no arguments。改用接受 kwargs、可作 context manager 的替身。
    class _Client:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, *a, **k):
            return None

    sys.modules["httpx"].Client = _Client
    qt_widgets = types.ModuleType("PyQt6.QtWidgets")
    qt_widgets.QApplication = object
    qt_widgets.QWidget = object
    qt_core = types.ModuleType("PyQt6.QtCore")
    qt_core.Qt = types.SimpleNamespace()
    qt_gui = types.ModuleType("PyQt6.QtGui")
    pyqt6 = types.ModuleType("PyQt6")
    pyqt6.QtCore, pyqt6.QtGui, pyqt6.QtWidgets = (
        qt_core, qt_gui, qt_widgets)
    for name, mod in (("PyQt6", pyqt6), ("PyQt6.QtCore", qt_core),
                      ("PyQt6.QtGui", qt_gui),
                      ("PyQt6.QtWidgets", qt_widgets)):
        sys.modules.setdefault(name, mod)
    if "torch" in sys.modules:
        return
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
            zero_grad=lambda: None, step=lambda: None,
            param_groups=[{"lr": 0.001}]))
    torch.load = lambda *a, **k: {}
    torch.save = lambda *a, **k: None
    sys.modules["torch"] = torch
    sys.modules["torch.nn"] = nn
    sys.modules["torch.nn.functional"] = functional


_install_stubs()

import module_2_simulator as sim_mod  # noqa: E402
from config import ACTION_SIZE, GLOBAL_DIM, ITEM_DIM  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def card(cid="c1", cost=3, atk=3, hp=4, ctype="follower",
         keywords=None, target="none", effects=None, v2=None,
         class_id=5, name=None, tribes=None):
    c = {"id": cid, "name": name or cid, "class_id": class_id,
         "cost": cost, "atk": atk, "hp": hp, "type": ctype,
         "target": target, "keywords": list(keywords or []),
         "effects": dict(effects or {}), "phash": ""}
    if tribes is not None:
        c["tribes"] = list(tribes)
    if v2 is not None:
        c["effects_v2"] = v2
    return c


def _br(trigger, atype, value, **extra):
    br = {"trigger": trigger, "condition_type": "none",
          "condition_threshold": 0,
          "actions": [{"action_type": atype, "value": value,
                       "secondary_value": 0, "keyword": "",
                       "target": extra.pop("target", "")}]}
    br.update(extra)
    return br


def make_env(hand0=None, board0=None, board1=None, turn=6):
    env = SVHeadlessEnv.__new__(SVHeadlessEnv)
    env.turn, env.active = turn, 0
    env.hp = [16, 14]
    env.max_pp, env.cur_pp = [6, 6], [6, 0]
    env.ep, env.sep = [2, 2], [2, 2]
    env.extra_pp_used = [False, False]
    env.combo_count = [1, 0]
    env.earth_sigils = [2, 0]
    env.graveyard = [5, 7]
    env.has_super_evolved = [False, True]
    env.hands = [list(hand0 or []), [card("o1"), card("o2")]]
    env.decks = [[card(f"d{i}") for i in range(10)],
                 [card(f"e{i}") for i in range(9)]]
    env.boards = [list(board0 or []), list(board1 or [])]
    env.done, env.winner = False, -1
    env.last_illegal_action, env.illegal_count = None, 0
    env._ensure_state()
    env.evidence_count = [3, 2]
    env.rally_count = [4, 1]
    env.rally_this_turn = [2, 0]
    env.fusion_count = [1, 0]
    return env


class _FakeDB:
    """encode 形狀測試用：只供 card_to_feature_vector。"""

    def card_to_feature_vector(self, c):
        return np.zeros(ITEM_DIM, dtype=np.float32)


class TestContract(unittest.TestCase):
    def test_contract_unchanged(self):
        self.assertEqual(ACTION_SIZE, 160)
        self.assertEqual(GLOBAL_DIM, 18)
        env = make_env(hand0=[card("h1")],
                       board0=[Follower(card("b1"),
                                        summon_sick=False)])
        g, hm, mb, ob, _ids = env.encode_structured_state(_FakeDB())
        self.assertEqual(g.shape, (32,))
        self.assertEqual(hm.shape, (9, 24))
        self.assertEqual(mb.shape, (5, 24))
        self.assertEqual(ob.shape, (5, 24))


class TestCloneEmblems(unittest.TestCase):
    """改動 1：clone() 紋章一次到位（刪死掉的淺複製）。"""

    def _env_with_emblems(self):
        env = make_env()
        env.emblems = [
            [{"card_id": "e1", "countdown": 2},
             {"card_id": "e2", "countdown": 1}],
            [{"card_id": "e3", "countdown": 3}]]
        return env

    def test_emblem_dict_countdown_independent(self):
        env = self._env_with_emblems()
        clone = env.clone()
        self.assertEqual(clone.emblems, env.emblems)
        clone.emblems[0][0]["countdown"] = 99
        self.assertEqual(env.emblems[0][0]["countdown"], 2)
        self.assertEqual(clone.emblems[0][0]["countdown"], 99)

    def test_emblem_list_independence(self):
        env = self._env_with_emblems()
        clone = env.clone()
        clone.emblems[0].append({"card_id": "e9", "countdown": 5})
        self.assertEqual(len(env.emblems[0]), 2)
        self.assertEqual(len(clone.emblems[0]), 3)

    def test_emblem_nondict_entry_passthrough(self):
        env = make_env()
        env.emblems = [["plain-string"], []]
        clone = env.clone()
        self.assertEqual(clone.emblems, [["plain-string"], []])

    def test_clone_without_emblems_attr(self):
        # 手刻 env 缺 emblems 欄位：getattr 預設補 [[], []]。
        env = make_env()
        del env.emblems
        clone = env.clone()
        self.assertEqual(clone.emblems, [[], []])


class TestEvolvedOnlyScan(unittest.TestCase):
    """改動 2：evolved_only 全表掃描改延遲快取（每呼叫至多一次）。"""

    def _follower_card(self, branches):
        return card("a", v2={"branches": branches})

    def test_evolved_suppresses_plain_last_words(self):
        # 同 test_step75：已進化只抽 2（進化分支），未進化只抽 1。
        c = self._follower_card([
            _br("last_words", "draw", 1),
            _br("last_words", "draw", 2, evolved_only=True)])
        for evolved, want in ((False, 1), (True, 2)):
            env = make_env()
            f = Follower(c, summon_sick=False)
            f.evolved = evolved
            env.boards[0] = [f]
            f.hp = 0
            env._cleanup_dead_followers(0)
            self.assertEqual(len(env.hands[0]), want)

    def test_evolved_suppresses_all_plain_branches(self):
        # 多個同 trigger 一般分支皆被取代，只剩進化分支發動。
        c = self._follower_card([
            _br("last_words", "draw", 1),
            _br("last_words", "draw", 1),
            _br("last_words", "draw", 5, evolved_only=True)])
        env = make_env()
        f = Follower(c, summon_sick=False)
        f.evolved = True
        env.boards[0] = [f]
        f.hp = 0
        env._cleanup_dead_followers(0)
        self.assertEqual(len(env.hands[0]), 5)

    def test_fanfare_suppression_on_evolved(self):
        c = self._follower_card([
            _br("fanfare", "draw", 1),
            _br("fanfare", "draw", 2, evolved_only=True)])
        env = make_env()
        f = Follower(c, summon_sick=False)
        f.evolved = True
        env.boards[0] = [f]
        env.execute_compiled_branches(
            c, trigger="fanfare", owner=0, self_follower=f)
        self.assertEqual(len(env.hands[0]), 2)

    def test_evolve_trigger_exempt(self):
        # trigger 為 evolve/super_evolve 時不抑制一般分支。
        c = self._follower_card([
            _br("evolve", "draw", 1),
            _br("evolve", "draw", 2, evolved_only=True)])
        env = make_env()
        f = Follower(c, summon_sick=False)
        f.evolved = True
        env.boards[0] = [f]
        env.execute_compiled_branches(
            c, trigger="evolve", owner=0, self_follower=f)
        self.assertEqual(len(env.hands[0]), 3)


def _old_follower_target_ok(env, constraints, f):
    """舊版 get_legal_mask 內聯鏈（逐字轉錄，僅供等價對照）。"""
    if constraints is None:
        return True
    return any(
        env._cost_filter_ok(a, env._follower_cost(f))
        and env._stat_filter_ok(a, f)
        and env._class_filter_ok(a, f)
        and (not a.get("filter_name") or a["filter_name"] in f.name)
        and (not a.get("filter_trait")
             or env._trait_ok(f.card_data, a["filter_trait"]))
        and (env._filter_int(a.get("filter_evolved")) < 0
             or bool(getattr(f, "evolved", False))
             == bool(env._filter_int(a.get("filter_evolved"))))
        and (not a.get("filter_keyword")
             or a["filter_keyword"] != "ward"
             or getattr(f, "ward", False))
        for a in constraints)


class TestFollowerTargetOk(unittest.TestCase):
    """改動 3：指定目標過濾抽共用 _follower_target_ok。"""

    def _followers(self):
        out = []
        for cost, atk, hp, cls in ((1, 1, 1, 2), (3, 4, 2, 5),
                                   (5, 2, 6, 4), (8, 7, 7, 2)):
            out.append(Follower(card(
                f"f{cost}", cost=cost, atk=atk, hp=hp, class_id=cls,
                name="龍族戰士" if cls == 4 else "測試從者",
                tribes=[11] if cls == 4 else [5]),
                summon_sick=False))
        out[1].evolved = True
        out.append(Follower(card(
            "fw", cost=2, atk=2, hp=3, keywords=["ward"],
            name="妖精守衛", tribes=[5]), summon_sick=False))
        return out

    def _constraints(self):
        return [
            None,
            [{}],
            [{"filter_cost": 3}],
            [{"filter_cost_min": 2, "filter_cost_max": 5}],
            [{"filter_atk_min": 4}],
            [{"filter_hp_max": 3}],
            [{"filter_class_id": 2}],
            [{"filter_name": "龍族"}],
            [{"filter_trait": "妖精"}],
            [{"filter_keyword": "ward"}],
            [{"filter_evolved": 1}],
            [{"filter_evolved": 0}],
            [{"filter_evolved": "x"}],
            [{"filter_cost_min": 2, "filter_atk_min": 3,
              "filter_evolved": 1}],
            [{"filter_cost": 3}, {"filter_cost": 8}],
        ]

    def test_matches_old_chain_matrix(self):
        env = make_env()
        for f in self._followers():
            for constraints in self._constraints():
                want = _old_follower_target_ok(env, constraints, f)
                got = env._follower_target_ok(constraints, f)
                self.assertEqual(
                    got, want,
                    f"follower={f.name} cost={f.card_data['cost']} "
                    f"evolved={f.evolved} ward={f.ward} "
                    f"constraints={constraints}")

    def test_mask_targeted_spell_exact_slots(self):
        # 法術指定敵方從者，filter_cost_max=4：只有費用 <=4
        # 的目標有槽位；法術本身無無目標打出。
        spell = card("sp", cost=2, ctype="spell",
                     target="opp_follower", v2={"branches": [
                         {"trigger": "fanfare",
                          "condition_type": "none",
                          "condition_threshold": 0,
                          "actions": [{
                              "action_type": "dmg_follower",
                              "value": 3, "secondary_value": 0,
                              "keyword": "",
                              "target": "chosen_opp_follower",
                              "filter_cost_max": 4}]}]})
        opp = [Follower(card("t1", cost=1, atk=1, hp=1),
                        summon_sick=False),
               Follower(card("t2", cost=4, atk=2, hp=2),
                        summon_sick=False),
               Follower(card("t3", cost=8, atk=8, hp=8),
                        summon_sick=False)]
        env = make_env(hand0=[spell], board1=opp)
        mask = env.get_legal_mask()
        self.assertEqual(mask[0 * 13 + 0], 0.0)
        self.assertEqual(mask[0 * 13 + 2], 1.0)
        self.assertEqual(mask[0 * 13 + 3], 1.0)
        self.assertEqual(mask[0 * 13 + 4], 0.0)

    def test_mask_opp_card_path_same_slots(self):
        # 第二呼叫點（any_card/opp_card 合併實體索引）結果一致。
        spell = card("sp", cost=2, ctype="spell",
                     target="opp_card", v2={"branches": [
                         {"trigger": "fanfare",
                          "condition_type": "none",
                          "condition_threshold": 0,
                          "actions": [{
                              "action_type": "dmg_follower",
                              "value": 3, "secondary_value": 0,
                              "keyword": "",
                              "target": "chosen_opp_card",
                              "filter_cost_max": 4}]}]})
        opp = [Follower(card("t1", cost=1, atk=1, hp=1),
                        summon_sick=False),
               Follower(card("t2", cost=4, atk=2, hp=2),
                        summon_sick=False),
               Follower(card("t3", cost=8, atk=8, hp=8),
                        summon_sick=False)]
        env = make_env(hand0=[spell], board1=opp)
        mask = env.get_legal_mask()
        self.assertEqual(mask[0 * 13 + 0], 0.0)
        self.assertEqual(mask[0 * 13 + 2], 1.0)
        self.assertEqual(mask[0 * 13 + 3], 1.0)
        self.assertEqual(mask[0 * 13 + 4], 0.0)


class TestFanfareWantConstant(unittest.TestCase):
    """改動 4：target_mode 對照表改模組常數。"""

    def test_constant_mapping(self):
        want = sim_mod._FANFARE_TARGET_WANT
        self.assertEqual(want["opp_follower"],
                         frozenset({"chosen_opp_follower"}))
        self.assertEqual(want["my_follower"],
                         frozenset({"chosen_my_follower"}))
        self.assertEqual(want["opp_card"],
                         frozenset({"chosen_opp_card",
                                    "chosen_any_card"}))
        self.assertEqual(want["my_card"],
                         frozenset({"chosen_my_card",
                                    "chosen_any_card"}))
        self.assertEqual(want["any_card"],
                         frozenset({"chosen_any_card",
                                    "chosen_opp_card",
                                    "chosen_my_card"}))

    def test_unknown_mode_returns_none_false(self):
        env = make_env()
        c = card("x", v2={"branches": []})
        self.assertEqual(
            env._fanfare_target_filters(c, "bogus"), (None, False))
        self.assertEqual(
            env._fanfare_target_filters(c, "none"), (None, False))


class TestFollowerCloneGrantedBranches(unittest.TestCase):
    """改動 5：空 granted_branches 免 deepcopy。"""

    def test_empty_granted_branches_fresh_list(self):
        f = Follower(card("a"), summon_sick=False)
        self.assertEqual(f.granted_branches, [])
        clone = f.clone()
        self.assertEqual(clone.granted_branches, [])
        self.assertIsNot(clone.granted_branches, f.granted_branches)
        clone.granted_branches.append({"trigger": "last_words"})
        self.assertEqual(f.granted_branches, [])

    def test_nonempty_granted_branches_deep_copied(self):
        f = Follower(card("a"), summon_sick=False)
        f.granted_branches = [{
            "trigger": "last_words",
            "actions": [{"action_type": "draw", "value": 1}]}]
        clone = f.clone()
        self.assertEqual(clone.granted_branches, f.granted_branches)
        clone.granted_branches[0]["actions"][0]["value"] = 99
        self.assertEqual(
            f.granted_branches[0]["actions"][0]["value"], 1)

    def test_handcrafted_follower_clone_fallback(self):
        # 缺欄位手刻 Follower 走 except 分支，授予分支為全新空清單。
        f = Follower.__new__(Follower)
        f.card_id, f.name = "h", "手刻"
        f.atk, f.hp, f.max_hp = 2, 2, 2
        f.can_attack, f.can_face = True, True
        f.ward, f.bane, f.drain = False, False, False
        f.immune_turn, f.sevo_face = False, 0
        f.card_data = card("h")
        clone = f.clone()
        self.assertEqual(clone.granted_branches, [])
        clone.granted_branches.append({"trigger": "last_words"})
        self.assertEqual(clone.granted_branches,
                         [{"trigger": "last_words"}])
        self.assertFalse(getattr(f, "granted_branches", []))


class TestLegalMaskLoopInvariants(unittest.TestCase):
    """改動 3 附帶：滿場／現有 PP 迴圈不變量提出。"""

    def test_board_full_blocks_follower_play(self):
        hand = [card("h", cost=3)]
        full = [Follower(card(f"b{i}"), summon_sick=False)
                for i in range(5)]
        env = make_env(hand0=hand, board0=full)
        self.assertEqual(env.get_legal_mask()[0], 0.0)
        env2 = make_env(hand0=hand, board0=full[:4])
        self.assertEqual(env2.get_legal_mask()[0], 1.0)

    def test_unaffordable_card_blocked(self):
        hand = [card("h", cost=8)]
        env = make_env(hand0=hand)  # cur_pp[0] = 6
        self.assertEqual(env.get_legal_mask()[0], 0.0)
        env.cur_pp[0] = 8
        self.assertEqual(env.get_legal_mask()[0], 1.0)

    def test_emblem_card_ignores_board_full(self):
        # 紋章護符不受滿場限制（_is_emblem_card 豁免仍在）。
        emblem = card("em", cost=2, ctype="amulet",
                      v2={"is_emblem": True})
        full = [Follower(card(f"b{i}"), summon_sick=False)
                for i in range(5)]
        env = make_env(hand0=[emblem], board0=full)
        self.assertEqual(env.get_legal_mask()[0], 1.0)
        plain = card("am", cost=2, ctype="amulet")
        env2 = make_env(hand0=[plain], board0=full)
        self.assertEqual(env2.get_legal_mask()[0], 0.0)


if __name__ == "__main__":
    unittest.main()
