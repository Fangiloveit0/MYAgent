# -*- coding: utf-8 -*-
"""Step72A：牌效編譯器全面盤點——靜默誤解析修復與新句式。

涵蓋觸發/條件/目標/動作全類別；新 action silence/swap_hands/
gain_rally/cost_increase_hand 僅驗編譯產出（sim 執行為子任務B）。
"""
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

from compile_effects_llm import compile_with_local_heuristic as C  # noqa: E402

L, R = "\u3010", "\u3011"


def acts(comp):
    return [a for b in comp["branches"] for a in b["actions"]]


def find(comp, atype):
    return [a for a in acts(comp) if a["action_type"] == atype]


class TestSilenceSwap(unittest.TestCase):
    def test_silence_targets(self):
        cases = {
            "入場曲 使1個敵方從者失去所有能力。": "chosen_opp_follower",
            "入場曲 使1個自己的從者失去所有能力。": "chosen_my_follower",
            "入場曲 使敵方全體從者失去所有能力。": "all_opp_followers",
            "入場曲 使所有從者失去所有能力。": "all_followers",
            "入場曲 使自身失去所有能力。": "self",
            "入場曲 沉默1個敵方從者。": "chosen_opp_follower",
            "入場曲 沉默1個從者。": "chosen_any_follower",
            "入場曲 隨機使1個敵方從者失去所有能力。": "random_opp_follower",
        }
        for text, tgt in cases.items():
            comp = C(text)
            self.assertFalse(comp["needs_llm"], text)
            self.assertEqual(find(comp, "silence")[0]["target"], tgt, text)

    def test_silence_random_count_and_target_mode(self):
        comp = C("入場曲 沉默隨機2個敵方從者。")
        self.assertEqual(find(comp, "silence")[0]["target_count"], 2)
        self.assertEqual(C("入場曲 使1個敵方從者失去所有能力。")
                         ["target_mode"], "opp_follower")

    def test_swap_hands(self):
        for text in ("入場曲 交換雙方玩家的手牌。", "入場曲 與敵方交換手牌。",
                     "抽1張牌，交換手牌。"):
            comp = C(text)
            self.assertFalse(comp["needs_llm"], text)
            self.assertEqual(find(comp, "swap_hands")[0]["target"],
                             "both_players", text)

    def test_swap_control_still_flagged(self):
        self.assertTrue(C("入場曲 交換雙方場上1個從者的操控權。")
                        ["needs_llm"])


class TestConditionPollution(unittest.TestCase):
    def test_enhance_second_sentence(self):
        comp = C("入場曲 抽1張牌。爆能強化_7：給予敵方主戰者3點傷害。")
        self.assertFalse(comp["needs_llm"])
        self.assertEqual([b["condition_type"] for b in comp["branches"]],
                         ["none", "enhance"])
        self.assertEqual(comp["branches"][1]["condition_threshold"], 7)

    def test_combo_skybound_second_sentence(self):
        for text, cond in (("入場曲 抽1張牌。連擊_2：抽2張牌。", "combo"),
                           ("入場曲 抽1張牌。奧義：抽2張牌。", "skybound"),
                           ("證據_1：抽1張牌。證據_3：再抽2張牌。", "evidence")):
            comp = C(text)
            self.assertEqual(comp["branches"][0]["condition_type"]
                             if "證據" not in text else "evidence",
                             "none" if "證據" not in text else "evidence")
            self.assertEqual(comp["branches"][1]["condition_type"], cond)

    def test_second_sentence_ru_condition(self):
        comp = C("入場曲 抽2張牌。若手牌為7張以上，捨棄1張手牌。")
        self.assertEqual(comp["branches"][0]["condition_type"], "none")
        self.assertEqual(comp["branches"][1]["condition_type"], "threshold")
        self.assertEqual(comp["branches"][1]["condition_metric"], "my_hand")

    def test_else_branch_inverted(self):
        comp = C("入場曲 若自己的生命值為10以下，抽2張牌；"
                 "否則，給予敵方主戰者2點傷害。")
        self.assertFalse(comp["needs_llm"])
        self.assertEqual([(b["condition_op"]) for b in comp["branches"]],
                         ["<=", ">"])

    def test_opp_empty_board_not_my_board(self):
        comp = C("入場曲 若敵方場上沒有從者，給予敵方主戰者3點傷害。")
        self.assertEqual(comp["branches"][0]["condition_metric"], "opp_board")

    def test_threshold_variants(self):
        cases = {
            "入場曲 敵方從者為3個以上時，抽1張牌。": ("opp_board", 3),
            "入場曲 自己的從者為2個以上時，抽1張牌。": ("my_board", 2),
            "入場曲 若手牌有5張以上，抽1張牌。": ("my_hand", 5),
            "入場曲 若土之印為3個以上，抽2張牌。": ("earth_sigils", 3),
            "入場曲 若自己的生命值為20，抽2張牌。": ("my_hp", 20),
        }
        for text, (metric, val) in cases.items():
            comp = C(text)
            self.assertFalse(comp["needs_llm"], text)
            self.assertEqual(comp["branches"][0]["condition_metric"],
                             metric, text)
            self.assertEqual(comp["branches"][0]["condition_threshold"],
                             val, text)


class TestTriggers(unittest.TestCase):
    def test_self_strike_prefix(self):
        for text in ("此從者攻擊時 給予敵方主戰者2點傷害。",
                     "當此從者攻擊時，抽1張牌。"):
            comp = C(text)
            self.assertFalse(comp["needs_llm"], text)
            self.assertEqual(comp["branches"][0]["trigger"], "strike")

    def test_unknown_triggers_suppressed(self):
        for text in ("當自己的護符被破壞時，抽1張牌。",
                     "當手牌張數變為0時，抽3張牌。",
                     "當PP最大值增加時，抽1張牌。",
                     "敵方使用法術時，抽1張牌。",
                     "自己的從者攻擊時，抽1張牌。",
                     "每個回合結束時 抽1張牌。",
                     "從者進場時，抽1張牌。"):
            comp = C(text)
            self.assertTrue(comp["needs_llm"], text)
            self.assertEqual(comp["branches"][0]["trigger"],
                             "unsupported", text)

    def test_alt_cost_suppressed_not_polluting(self):
        comp = C("謝幕曲 抽1張牌。激奏_2：抽2張牌。")
        self.assertEqual(comp["branches"][0]["condition_type"], "none")
        self.assertEqual(comp["branches"][1]["condition_type"],
                         "unsupported")
        self.assertTrue(comp["needs_llm"])


class TestTargets(unittest.TestCase):
    def test_any_follower(self):
        cases = {
            "入場曲 給予1個從者3點傷害。": "dmg_follower",
            "入場曲 破壞1個從者。": "destroy_follower",
            "入場曲 給予1個從者+2/+2。": "buff_follower",
            f"入場曲 給予1個從者{L}突進{R}。": "gain_keyword",
            "入場曲 將1個從者返回持有者手牌。": "bounce_follower",
            "入場曲 使1個從者變身為1/1的青蛙。": "transform_follower",
        }
        for text, atype in cases.items():
            comp = C(text)
            self.assertFalse(comp["needs_llm"], text)
            self.assertEqual(find(comp, atype)[0]["target"],
                             "chosen_any_follower", text)

    def test_random_prefix_not_chosen(self):
        comp = C("入場曲 隨機破壞1個敵方從者。")
        self.assertEqual(acts(comp)[0]["target"], "random_opp_follower")
        comp = C("入場曲 隨機將1個敵方從者返回持有者手牌。")
        self.assertEqual(acts(comp)[0]["target"], "random_opp_follower")
        comp = C("入場曲 隨機給予敵方從者2點傷害。")
        self.assertEqual(acts(comp)[0]["target"], "random_opp_follower")

    def test_other_all_excludes_self(self):
        self.assertEqual(acts(C("入場曲 破壞其他所有從者。"))[0]["target"],
                         "all_other_followers")
        self.assertEqual(
            acts(C("入場曲 給予其他所有從者-1/-1。"))[0]["target"],
            "all_other_followers")
        comp = C("入場曲 給予自己的其他從者全體-1/-1。")
        self.assertFalse(comp["needs_llm"])
        self.assertEqual(acts(comp)[0]["target"],
                         "all_other_my_followers")
        self.assertEqual(acts(comp)[0]["value"], -1)

    def test_all_keyword_both_sides(self):
        comp = C(f"入場曲 使所有從者獲得{L}守護{R}。")
        self.assertEqual(acts(comp)[0]["target"], "all_followers")
        self.assertEqual(comp["keywords"], [])

    def test_filter_before_side_and_stat_filter(self):
        comp = C("入場曲 破壞費用為3以下的敵方全體從者。")
        self.assertEqual(acts(comp)[0]["filter_cost_max"], 3)
        comp = C("入場曲 給予攻擊力3以下的敵方全體從者2點傷害。")
        self.assertEqual(acts(comp)[0]["filter_atk_max"], 3)


class TestActions(unittest.TestCase):
    def test_discard_sides_and_filters(self):
        comp = C("入場曲 使敵方捨棄1張手牌。")
        self.assertEqual(acts(comp)[0]["target"], "opp_leader")
        comp = C("入場曲 雙方玩家各捨棄1張手牌。")
        self.assertEqual(acts(comp)[0]["target"], "both_players")
        comp = C("入場曲 捨棄1張費用為3以上的手牌，抽2張牌。")
        self.assertEqual(find(comp, "discard_hand")[0]["filter_cost_min"], 3)
        comp = C("入場曲 捨棄1張手牌中的法術卡片。")
        self.assertEqual(acts(comp)[0]["filter_type"], "spell")

    def test_discard_summon_no_phantom_pull(self):
        comp = C("入場曲 捨棄2張手牌，召喚1個3/3的騎士。")
        self.assertEqual(find(comp, "summon_from_deck"), [])
        self.assertEqual(len(find(comp, "summon_follower")), 1)

    def test_bounce_self_and_amulet(self):
        self.assertEqual(
            acts(C("謝幕曲 將這張卡片返回手牌。"))[0]["target"], "self")
        comp = C("策動_1：破壞此護符，抽1張牌。")
        self.assertEqual(find(comp, "destroy_amulet")[0]["target"], "self")
        comp = C("入場曲 破壞1個護符。")
        self.assertEqual(acts(comp)[0]["target"], "chosen_any_follower")

    def test_copy_variants(self):
        comp = C("入場曲 複製1個敵方從者並召喚到自己的戰場上。")
        self.assertEqual(acts(comp)[0]["target"], "chosen_opp_follower")
        comp = C("入場曲 將1個敵方從者的複製加入自己的手牌。")
        self.assertEqual(find(comp, "copy_to_hand")[0]["target"],
                         "chosen_opp_follower")
        comp = C("入場曲 召喚1個與此從者相同能力的複製。")
        self.assertEqual(find(comp, "copy_follower")[0]["target"], "self")
        self.assertEqual(find(comp, "summon_follower"), [])
        comp = C("入場曲 將此卡的複製2張加入手牌。")
        self.assertEqual(acts(comp)[0]["value"], 2)

    def test_tutor_class_and_generate(self):
        comp = C("入場曲 檢索1張皇家從者加入手牌。")
        self.assertEqual(acts(comp)[0]["filter_class_id"], 2)
        comp = C("入場曲 生成1張隨機法術卡片加入自己的手牌。")
        self.assertFalse(comp["needs_llm"])
        self.assertEqual(acts(comp)[0]["filter_type"], "spell")

    def test_cost_variants(self):
        comp = C("入場曲 手牌中1張卡片的費用-2。")
        self.assertEqual(acts(comp)[0]["secondary_value"], 1)
        comp = C("入場曲 使敵方手牌中所有卡片的費用+1。")
        self.assertEqual(acts(comp)[0]["action_type"], "cost_increase_hand")
        self.assertEqual(acts(comp)[0]["target"], "opp_leader")
        comp = C("入場曲 使敵方下個回合的PP-1。")
        self.assertEqual(acts(comp)[0]["action_type"], "reduce_opp_pp")

    def test_earth_sigil_summon_no_placeholder(self):
        comp = C("入場曲 召喚1個土之印。")
        self.assertFalse(comp["needs_llm"])
        self.assertEqual([a["action_type"] for a in acts(comp)],
                         ["add_earth_sigil"])
        comp = C("將1個土之印加入自己的戰場上。")
        self.assertEqual(acts(comp)[0]["action_type"], "add_earth_sigil")

    def test_gain_rally_and_fuse_spell(self):
        self.assertEqual(acts(C("入場曲 連携數+1。"))[0]["action_type"],
                         "gain_rally")
        comp = C("融合：將手牌中1張法術與此卡融合，抽2張牌。")
        self.assertFalse(comp["needs_llm"])
        self.assertEqual(len(find(comp, "fuse")), 1)

    def test_granted_static_not_self_flag(self):
        comp = C("入場曲 使1個敵方從者不能攻擊。")
        self.assertFalse(comp["cannot_attack"])
        self.assertEqual(acts(comp)[0]["keyword"], "cannot_attack")
        self.assertEqual(acts(comp)[0]["target"], "chosen_opp_follower")
        comp = C(f"入場曲 給予1個自己的從者{L}光紋{R}。")
        self.assertFalse(comp["untargetable"])
        self.assertEqual(acts(comp)[0]["keyword"], "untargetable")

    def test_grant_self_keyword_not_static(self):
        comp = C(f"入場曲 給予自身{L}疾馳{R}。")
        self.assertEqual(comp["keywords"], [])
        self.assertEqual(acts(comp)[0]["target"], "self")


class TestVariableSources(unittest.TestCase):
    def test_opp_sources_not_my(self):
        comp = C("入場曲 給予敵方主戰者等同於敵方場上從者數量的傷害。")
        self.assertEqual(acts(comp)[0]["value_source"], "opp_board_count")
        comp = C("入場曲 抽X張牌。X為敵方手牌張數。")
        self.assertEqual(acts(comp)[0]["value_source"], "opp_hand_count")

    def test_new_sources(self):
        cases = {
            "入場曲 給予敵方主戰者X點傷害。X為本回合已使用的卡片張數。":
                "combo_count",
            "入場曲 抽X張牌。X為自己場上護符的數量。": "my_amulet_count",
            "入場曲 給予敵方全體從者X點傷害。X為自己的PP最大值。":
                "max_pp",
        }
        for text, src in cases.items():
            comp = C(text)
            self.assertFalse(comp["needs_llm"], text)
            self.assertEqual(acts(comp)[0]["value_source"], src, text)

    def test_destroyed_count_flagged(self):
        comp = C("入場曲 回復自己的主戰者等同於本回合被破壞的"
                 "自己的從者數量的生命。")
        self.assertTrue(comp["needs_llm"])

    def test_variable_counts(self):
        comp = C("入場曲 召喚X個1/1的妖精。X為自己的手牌張數。")
        self.assertEqual(acts(comp)[0]["secondary_source"], "my_hand_count")
        comp = C("入場曲 破壞X個敵方從者。X為土之印數量。")
        self.assertEqual(acts(comp)[0]["value_source"], "earth_sigils")
        comp = C("入場曲 自身獲得+X/+0。X為敵方場上從者數量。")
        self.assertEqual(acts(comp)[0]["value_source"], "opp_board_count")


class TestChoose(unittest.TestCase):
    def test_bullet_options(self):
        comp = C("入場曲 選擇1項。•抽1張牌。•給予敵方主戰者2點傷害。")
        self.assertFalse(comp["needs_llm"])
        self.assertEqual(len(comp["branches"]), 2)
        self.assertTrue(all(b["choose_group"] == 1
                            for b in comp["branches"]))

    def test_mode_semicolon_and_condition(self):
        comp = C("入場曲 若場上有護符，選擇1個模式：抽2張牌；"
                 "或破壞1個敵方從者。")
        self.assertFalse(comp["needs_llm"])
        self.assertTrue(all(b["condition_type"] == "threshold"
                            for b in comp["branches"]))

    def test_choose_two_flagged(self):
        comp = C("選擇2個模式：抽1張牌；回復自己的主戰者3點生命；"
                 "或給予敵方主戰者2點傷害。")
        # 線AO254：choose_pick=2 建模，不再 needs_llm
        self.assertFalse(comp["needs_llm"])
        self.assertEqual(len(comp["branches"]), 3)
        self.assertTrue(all(b.get("choose_pick") == 2
                            for b in comp["branches"]))

    def test_keyword_choice(self):
        comp = C(f"入場曲 選擇1個自己的從者，使其獲得{L}突進{R}"
                 f"或{L}守護{R}。")
        self.assertFalse(comp["needs_llm"])
        self.assertEqual([a["keyword"] for a in acts(comp)],
                         ["rush", "ward"])
        self.assertTrue(all(a["target"] == "chosen_my_follower"
                            for a in acts(comp)))

    def test_chosen_target_choice(self):
        comp = C("入場曲 選擇1個敵方從者，給予其3點傷害，"
                 "或將其返回持有者手牌。")
        self.assertFalse(comp["needs_llm"])
        self.assertEqual([a["action_type"] for a in acts(comp)],
                         ["dmg_follower", "bounce_follower"])


class TestGuards(unittest.TestCase):
    def test_unmodeled_not_masked_by_known_action(self):
        for text in ("入場曲 抽1張牌，並使敵方主戰者不能使用卡片。",
                     "入場曲 抽1張牌。給予自己主戰者1個紋章。",
                     "入場曲 捨棄所有法術手牌，每捨棄1張抽1張牌。",
                     "入場曲 將1個自己的從者返回手牌，其費用變為0。",
                     "入場曲 下1張自己使用的法術卡片費用變為0。"):
            self.assertTrue(C(text)["needs_llm"], text)

    def test_remove_all_my_keyword(self):
        comp = C(f"入場曲 移除自己的全體從者的{L}守護{R}。")
        self.assertFalse(comp["needs_llm"])
        self.assertEqual(acts(comp)[0]["target"], "all_my_followers")


if __name__ == "__main__":
    unittest.main()
