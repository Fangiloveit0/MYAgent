# -*- coding: utf-8 -*-
"""線JO255：指定格式 needs_llm 修復A（基本卡10000+10007/10008/10010 共30張）。

官方 cht 原文 fixture（CardList API 2026-12-15），compile+override
後 needs_llm 全 False，且關鍵動作逐項斷言防假綠。
python tests/test_line_jo255.py
"""
import os, sys, types, unittest
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
from compile_effects_llm import compile_card_rule_based
from effect_overrides import apply_override, find_override, load_overrides

CARDS = [[10012310, '群蟲惡兆', '指定1張自己戰場上的卡片。使其返回手牌中。隨機給予1張敵方戰場上的從者卡2點傷害。', ''], [10031320, '召喚真理', '召喚1張『泥塵巨像』到自己的戰場上。', ''], [10041310, '龍人的潰擊', '指定1張敵方戰場上的從者卡。給予其2點傷害。如果【覺醒】已發動，則會由原本的2點傷害轉變為4點傷害。', ''], [10001120, '叮噹天使‧莉亞', '【守護】\n【謝幕曲】由自己的牌堆中抽取1張卡片。\n【進化時】由自己的牌堆中抽取1張卡片。', '【守護】\n【謝幕曲】由自己的牌堆中抽取1張卡片。\n【進化時】由自己的牌堆中抽取1張卡片。'], [10011210, '絢綻之庭', '【入場曲】增加1張『妖精』到自己的手牌中。\n【倒數_2】\n當自己的妖精‧從者卡進入戰場時，隨機給予1張敵方戰場上的從者卡1點傷害。', ''], [10022110, '王室車夫', '【謝幕曲】召喚1張『騎士』到自己的戰場上。', '【謝幕曲】召喚1張『騎士』到自己的戰場上。'], [10072110, '電鞭揮擊者', '【入場曲】增加1張『過往之核』到自己的手牌中。', '【入場曲】增加1張『過往之核』到自己的手牌中。'], [10002110, '煌響使者‧亨莉雅妲', '【進化時】回復自己的主戰者2點生命值。\n【超進化時】由原本的回復2點轉變為回復4點。', '【進化時】回復自己的主戰者2點生命值。\n【超進化時】由原本的回復2點轉變為回復4點。'], [10071110, '砲擊貓獸人', '【入場曲】增加1張『未來之核』到自己的手牌中。\n【突進】', '【入場曲】增加1張『未來之核』到自己的手牌中。\n【突進】'], [10021120, '戰鬥商販', '【突進】\n【謝幕曲】由自己的牌堆中抽取1張卡片。', '【突進】\n【謝幕曲】由自己的牌堆中抽取1張卡片。'], [10022210, '傳家皇冠', '【倒數_4】\n當自己的從者卡進入戰場時，使其+1/+1。', ''], [10032110, '雙貌魔女‧蕾米拉米', '【入場曲】【土之秘術_1】召喚1張『守護者巨像』到自己的戰場上。\n【超進化時】指定1張自己戰場上的巨像‧從者卡。使其進化。使其+3/+3。', '【入場曲】【土之秘術_1】召喚1張『守護者巨像』到自己的戰場上。\n【超進化時】指定1張自己戰場上的巨像‧從者卡。使其進化。使其+3/+3。'], [10042110, '猛擊的龍族勇士', '【進化時】指定1張敵方戰場上的從者卡。給予其4點傷害。\n【超進化時】由原本的指定1張轉變為全部。', '【進化時】指定1張敵方戰場上的從者卡。給予其4點傷害。\n【超進化時】由原本的指定1張轉變為全部。'], [10052120, '多情的死靈法師', '【進化時】召喚2張『怨靈』到自己的戰場上。\n【超進化時】使其獲得【吸血】。', '【進化時】召喚2張『怨靈』到自己的戰場上。\n【超進化時】使其獲得【吸血】。'], [10061130, '飛翼戰士', '【入場曲】指定1張自己戰場上的其他從者卡。使其+1/+1。\n【進化時】發動與【入場曲】相同的能力。', '【入場曲】指定1張自己戰場上的其他從者卡。使其+1/+1。\n【進化時】發動與【入場曲】相同的能力。'], [10062110, '鐵拳神父', '【進化時】指定1張敵方戰場上生命值為3以下的從者卡。使其消失。\n【超進化時】由原本的指定1張轉變為全部。', '【進化時】指定1張敵方戰場上生命值為3以下的從者卡。使其消失。\n【超進化時】由原本的指定1張轉變為全部。'], [10071310, '異次元的槍擊', '指定1張敵方戰場上的從者卡。將其破壞。增加1張『未來之核』與1張『過往之核』到自己的手牌中。', ''], [10042120, '咆哮馭龍使', '【爆能強化_7】召喚1張『巨翼飛龍』到自己的戰場上。', '【爆能強化_7】召喚1張『巨翼飛龍』到自己的戰場上。'], [10072120, '魔鋼騎兵', '【守護】\n【進化時】召喚1張『魔鋼騎兵』到自己的戰場上。\n【超進化時】由原本的1張轉變為2張。', '【守護】\n【進化時】召喚1張『魔鋼騎兵』到自己的戰場上。\n【超進化時】由原本的1張轉變為2張。'], [10051110, '魔狼首領', '【疾馳】\n【必殺】', '【疾馳】\n【必殺】'], [10071130, '獸性鐵人', '【必殺】\n【守護】', '【必殺】\n【守護】'], [10012120, '音速弓手‧塞爾文', '【疾馳】\n【超進化時】指定1張敵方戰場上的從者卡。使其返回手牌中。', '【疾馳】\n【超進化時】指定1張敵方戰場上的從者卡。使其返回手牌中。'], [10041130, '凶鯊戰士', '【入場曲】給予敵方的主戰者6點傷害。', '【入場曲】給予敵方的主戰者6點傷害。'], [10062120, '聖輝獅鷲獸', '【守護】\n當自己進行護符卡的【策動】時，使這張卡片獲得【疾馳】。', '【守護】\n當自己進行護符卡的【策動】時，使這張卡片獲得【疾馳】。'], [10721310, '雙向的調律', '指定1張敵方戰場上的從者卡。給予其3點傷害。【協作_10】到敵方的回合結束為止，使其獲得「無法攻擊從者或主戰者」。', ''], [10772310, '閃影瞬行', '使自己戰場上全部的從者卡+1/+0。如果為已超進化解禁的回合，則會使自己手牌中全部的從者卡+1/+0。', ''], [10843310, '狐火陽炎', '指定1張敵方戰場上的從者卡或敵方的主戰者。給予其1點傷害。增加1張『狐火陽炎』到自己的牌堆中。如果【覺醒】已發動，則會由自己的牌堆中抽取1張卡片。', ''], [10813310, '水鏡的信賴', '隨機將2種「自己牌堆中消費為2以下的從者卡」召喚到自己的戰場上。使自己戰場上全部的從者卡+1/+1。', ''], [11031110, '費心的雜役', '【入場曲】召喚1張『神域的物證』到自己的戰場上。\n【守護】\n當自己進行護符卡的【策動】時，使這張卡片+1/+1。', '【入場曲】召喚1張『神域的物證』到自己的戰場上。\n【守護】\n當自己進行護符卡的【策動】時，使這張卡片+1/+1。'], [11043310, '俯視的眼神', '指定2個【模式】並發動該能力。\n（1）召喚1張『好奇的探鼠』到自己的戰場上。\n（2）使自己戰場上由左數來的2張從者卡+1/+0。\n（3）增加3張『神域的物證』到自己的手牌中。\n（4）隨機給予1張敵方戰場上的從者卡4點傷害。', '']]

class Jo255T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries = load_overrides()
        cls.compiled = {}
        for cid, name, skill, evo in CARDS:
            card = {"card_id": cid, "name": name,
                    "skill_text": skill, "evo_skill_text": evo}
            comp = compile_card_rule_based(card)
            ov = find_override(card, cls.entries)
            if ov:
                comp = apply_override(comp, ov)
            cls.compiled[cid] = comp

    def acts(self, cid):
        return [a for b in self.compiled[cid]["branches"]
                for a in b.get("actions", [])]

    def test_all_30_needs_false(self):
        bad = [cid for cid, c in self.compiled.items()
               if c.get("needs_llm")]
        self.assertEqual(bad, [])

    def test_overrides_present(self):
        ids = {x for e in self.entries for x in e.get("card_ids") or []}
        for cid in (10041310, 10011210, 10002110, 10042110, 10061130,
                    10062110, 10072120, 10721310, 10772310, 10843310,
                    10032110):
            self.assertIn(cid, ids)

    def test_multi_named_add_to_hand(self):
        names = [a.get("token_name") for a in self.acts(10071310)
                 if a["action_type"] == "add_to_hand"]
        self.assertEqual(names, ["未來之核", "過往之核"])

    def test_choose_two_modes(self):
        comp = self.compiled[11043310]
        self.assertEqual(len(comp["branches"]), 4)
        self.assertTrue(all(b.get("choose_pick") == 2
                            for b in comp["branches"]))
        targets = [a.get("target") for a in self.acts(11043310)]
        self.assertIn("leftmost_my_followers", targets)

    def test_or_leader_and_deck_summon(self):
        self.assertIn("chosen_opp_follower_or_leader",
                      [a.get("target") for a in self.acts(10843310)])
        summons = [a for a in self.acts(10813310)
                   if a["action_type"] == "summon_from_deck"]
        self.assertEqual(len(summons), 1)
        self.assertEqual(summons[0]["value"], 2)
        self.assertTrue(summons[0].get("distinct_name"))

    def test_super_transforms(self):
        # 猛擊/鐵拳：進化單體（抑制）+超進化全體
        for cid in (10042110, 10062110):
            branches = self.compiled[cid]["branches"]
            self.assertEqual([b["trigger"] for b in branches],
                             ["evolve", "super_evolve"])
            self.assertEqual(branches[1]["actions"][0]["target"],
                             "all_opp_followers")
        # 煌響/魔鋼：super 補量合計轉變值
        self.assertEqual(
            [b["actions"][0]["value"]
             for b in self.compiled[10002110]["branches"]], [2, 2])

if __name__ == "__main__":
    unittest.main(verbosity=2)
