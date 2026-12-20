import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np
import shared_model as sm
from parallel_arms import knob_by_key

def mask(*acts):
    m = np.zeros(246); m[158] = 1
    for a in acts: m[a] = 1
    return m

class F:
    def __init__(self, atk=3, hp=4, branches=None):
        self.atk = atk; self.hp = hp
        self.barrier = False; self.bane = False
        self.immune_damage = False; self.damage_cap = None
        self.super_traits_active = False
        self.card_data = {"effects_v2": {
            "branches": branches or []}}

class Env:
    def __init__(self, hand, board, opp_board=None, pp=6):
        self.hands = [hand, []]
        self.boards = [board, opp_board or []]
        self.amulet_entities = [[], []]
        self.emblems = [[], []]
        self.cur_pp = [pp, 0]; self.max_pp = [pp, 0]
        self.hp = [20, 20]; self.max_hp_leader = [20, 20]
        self.leader_barrier = [False, False]
        self.decks = [[{}] * 20, [{}] * 20]
        self.turn = 8

_seq = [0]
def card(type_, cost=1, branches=None, **kw):
    _seq[0] += 1
    c = {"name": kw.pop("name", f"卡{_seq[0]}"),
         "type": type_,
         "cost": cost,
         "effects_v2": {"branches": branches or []}}
    c.update(kw)
    return c

def br(trigger, *acts, **kw):
    d = {"trigger": trigger, "condition_type": "none",
         "actions": list(acts)}
    d.update(kw)
    return d

def act(at, value=0, target="", sec=0):
    return {"action_type": at, "value": value,
            "target": target, "secondary_value": sec}

def buff_spell(atk=2, extra=None):
    acts = [act("buff_ally", atk, "chosen_my_follower", 1)]
    return card("spell", branches=[br("fanfare", *(acts + (extra or [])))])

def plain_spell():
    return card("spell", branches=[
        br("fanfare", act("dmg_face", 1, "opp_leader"))])

def amulet_spell_trigger():
    return card("amulet", branches=[
        br("spell_played", act("dmg_face", 1, "opp_leader"))])

class Seq:
    """模擬決策序：append traj 後 step（結算/登記），
    出牌結算由測試手動移除手牌。"""
    def __init__(self, env, enabled=True):
        self.env = env; self.pending = {}; self.traj = []
        self.enabled = enabled; self.counts = None
    def do(self, action, legal, actor=0):
        self.traj.append(
            ("state", np.zeros(246, np.float32), actor, action))
        self.counts = sm.order_relabel_step(
            self.traj, self.pending, self.env, actor, action,
            legal, len(self.traj) - 1, enabled=self.enabled)
        return self.counts

class BuffT(unittest.TestCase):
    def test_face_attack_then_buff_relabeled(self):
        e = Env([buff_spell()], [F()])
        s = Seq(e)
        s.do(127, mask(127, 8))          # 打臉，增益當時可打
        c = s.do(8, mask(8))             # 後給增益 slot0->我方0
        self.assertEqual(
            (c["buff_events"], c["buff_relabeled"],
             c["buff_gain"]), (1, 1, 2))
        pi = s.traj[0][1]
        self.assertEqual(int(np.argmax(pi)), 8)
        self.assertAlmostEqual(float(pi.sum()), 1.0, places=5)
        self.assertEqual(s.traj[0][3], 127)  # AWR act 不變

    def test_disabled_counts_event_only(self):
        e = Env([buff_spell()], [F()])
        s = Seq(e, enabled=False)
        s.do(127, mask(127, 8))
        c = s.do(8, mask(8))
        self.assertEqual((c["buff_events"],
                          c["buff_relabeled"]), (1, 0))
        self.assertEqual(float(s.traj[0][1].sum()), 0.0)

    def test_buff_illegal_at_attack_no_relabel(self):
        # 反事實非法：打臉當下增益牌不可打（PP/目標）
        e = Env([buff_spell()], [F()])
        s = Seq(e)
        s.do(127, mask(127))
        c = s.do(8, mask(8))
        self.assertEqual(c["buff_events"], 0)

    def test_impure_or_hp_only_buff_no_relabel(self):
        # 收益不確定/非純身材：增益+抽牌、只增血
        for bc in (buff_spell(extra=[act("draw", 1)]),
                   buff_spell(atk=0)):
            e = Env([bc], [F()])
            s = Seq(e)
            s.do(127, mask(127, 8))
            self.assertEqual(s.do(8, mask(8))["buff_events"], 0)

    def test_already_lethal_no_gain_no_relabel(self):
        e = Env([buff_spell()], [F(atk=5)])
        e.hp[1] = 5
        s = Seq(e)
        s.do(127, mask(127, 8))
        self.assertEqual(s.do(8, mask(8))["buff_events"], 0)

    def test_draw_between_invalidates(self):
        draw = card("spell", branches=[
            br("fanfare", act("draw", 1))])
        e = Env([buff_spell(), draw], [F()])
        s = Seq(e)
        s.do(127, mask(127, 8))
        s.do(13, mask(13))               # 其間抽牌揭露
        e.hands[0] = [e.hands[0][0], plain_spell()]
        c = s.do(8, mask(8))
        self.assertEqual(c["buff_events"], 0)

    def test_new_hand_card_contaminates(self):
        e = Env([buff_spell()], [F()])
        s = Seq(e)
        s.do(127, mask(127, 8))
        e.hands[0].append(plain_spell())  # 抽入新卡
        self.assertEqual(s.do(8, mask(8))["buff_events"], 0)

    def test_trade_kill_cross_relabeled(self):
        # 貿易窄版：3攻打5血，+2增益恰跨斬殺
        e = Env([buff_spell()], [F(atk=3, hp=6)],
                opp_board=[F(atk=2, hp=5)])
        s = Seq(e)
        s.do(128, mask(128, 8))          # 攻擊敵方0
        c = s.do(8, mask(8))
        self.assertEqual((c["buff_events"], c["buff_gain"]),
                         (1, 2))

    def test_trade_non_cross_or_last_words_no_relabel(self):
        # 非跨斬（守方7血）與守方謝幕曲（反事實擊殺
        # 觸發未知）皆不重標
        for opp in (F(atk=2, hp=7),
                    F(atk=2, hp=5, branches=[
                        br("last_words", act("draw", 1))])):
            e = Env([buff_spell()], [F(atk=3, hp=6)],
                    opp_board=[opp])
            s = Seq(e)
            s.do(128, mask(128, 8))
            self.assertEqual(s.do(8, mask(8))["buff_events"], 0)

    def test_buff_all_settles_two_attackers(self):
        ball = card("follower", branches=[
            br("fanfare", act("buff_all_ally", 1, "", 1))])
        e = Env([ball], [F(), F()])
        s = Seq(e)
        s.do(127, mask(127, 133, 0))
        s.do(133, mask(133, 0))
        c = s.do(0, mask(0))
        self.assertEqual((c["buff_events"],
                          c["buff_relabeled"]), (2, 2))
        self.assertEqual(int(np.argmax(s.traj[0][1])), 0)
        self.assertEqual(int(np.argmax(s.traj[1][1])), 0)

class SetupT(unittest.TestCase):
    def test_spell_then_amulet_relabeled(self):
        e = Env([plain_spell(), amulet_spell_trigger()], [F()])
        s = Seq(e)
        s.do(0, mask(0, 13))             # 先法術，護符可先放
        e.hands[0] = e.hands[0][1:]
        c = s.do(0, mask(0))             # 後放護符
        self.assertEqual(
            (c["setup_events"], c["setup_relabeled"],
             c["setup_amulet"]), (1, 1, 1))
        self.assertEqual(int(np.argmax(s.traj[0][1])), 13)
        self.assertEqual(s.traj[0][3], 0)

    def test_earliest_trigger_only(self):
        e = Env([plain_spell(), plain_spell(),
                 amulet_spell_trigger()], [F()])
        s = Seq(e)
        s.do(0, mask(0, 26))
        e.hands[0] = e.hands[0][1:]
        s.do(0, mask(0, 13))
        e.hands[0] = e.hands[0][1:]
        c = s.do(0, mask(0))
        self.assertEqual(c["setup_events"], 1)
        self.assertEqual(int(np.argmax(s.traj[0][1])), 26)
        self.assertEqual(float(s.traj[1][1].sum()), 0.0)

    def test_pp_sum_insufficient_no_relabel(self):
        # 反事實不合法：兩牌各2費、PP只有3，交換後
        # 觸發牌打不出（實際靠觸發減費才打得出者同理）
        trig = plain_spell(); trig["cost"] = 2
        amu = amulet_spell_trigger(); amu["cost"] = 2
        e = Env([trig, amu], [F()], pp=3)
        s = Seq(e)
        s.do(0, mask(0, 13))
        e.hands[0] = e.hands[0][1:]
        self.assertEqual(s.do(0, mask(0))["setup_events"], 0)

    def test_board_slots_sum_no_relabel(self):
        trig = card("follower")
        e = Env([trig, amulet_spell_trigger()],
                [F(), F(), F(), F()])
        # 護符分支改 card_played 才會被從者觸發
        e.hands[0][1] = card("amulet", branches=[
            br("card_played", act("dmg_face", 1, "opp_leader"))])
        s = Seq(e)
        s.do(0, mask(0, 13))
        e.hands[0] = e.hands[0][1:]
        self.assertEqual(s.do(0, mask(0))["setup_events"], 0)

    def test_conditional_or_uncertain_gain_no_relabel(self):
        # 條件分支、滿血回復（當下無收益）皆不重標
        cond = card("amulet", branches=[
            br("spell_played", act("dmg_face", 2, "opp_leader"),
               condition_type="threshold")])
        heal = card("amulet", branches=[
            br("spell_played", act("heal", 2, "my_leader"))])
        for amu in (cond, heal):
            e = Env([plain_spell(), amu], [F()])
            s = Seq(e)
            s.do(0, mask(0, 13))
            e.hands[0] = e.hands[0][1:]
            self.assertEqual(
                s.do(0, mask(0))["setup_events"], 0)

    def test_draw_trigger_no_relabel(self):
        # 觸發法術本身抽牌：放護符決策已見新資訊
        draw = card("spell", branches=[
            br("fanfare", act("draw", 1))])
        e = Env([draw, amulet_spell_trigger()], [F()])
        s = Seq(e)
        s.do(0, mask(0, 13))
        e.hands[0] = [e.hands[0][1], plain_spell()]
        self.assertEqual(s.do(0, mask(0))["setup_events"], 0)

    def test_emblem_after_follower_relabeled(self):
        emblem = card("spell", name="紋章", is_emblem=True,
                      branches=[br(
                          "card_played",
                          act("buff_all_ally", 1, "", 1))])
        e = Env([card("follower"), emblem], [F()])
        s = Seq(e)
        s.do(0, mask(0, 13))
        e.hands[0] = e.hands[0][1:]
        c = s.do(0, mask(0))
        self.assertEqual((c["setup_events"],
                          c["setup_emblem"]), (1, 1))

    def test_spellboost_setup_after_spell_relabeled(self):
        setup = card("follower", branches=[
            br("spell_played", act("spellboost_hand", 1))])
        mech = card("spell", branches=[
            br("fanfare", act("dmg_face", 3, "opp_leader"),
               condition_type="spellboost")])
        e = Env([plain_spell(), setup, mech], [])
        s = Seq(e)
        s.do(0, mask(0, 13))
        # sim 增幅複製手牌 dict：身分以卡名對照不失效
        e.hands[0] = [dict(c) for c in e.hands[0][1:]]
        c = s.do(0, mask(0))
        self.assertEqual((c["setup_events"],
                          c["setup_spellboost"]), (1, 1))
        self.assertEqual(int(np.argmax(s.traj[0][1])), 13)

    def test_spellboost_no_target_no_relabel(self):
        # 手牌無增幅機制卡：先放增幅 setup 無確定收益
        setup = card("follower", branches=[
            br("spell_played", act("spellboost_hand", 1))])
        e = Env([plain_spell(), setup], [])
        s = Seq(e)
        s.do(0, mask(0, 13))
        e.hands[0] = e.hands[0][1:]
        self.assertEqual(s.do(0, mask(0))["setup_events"], 0)

    def test_countdown_amulet_relabeled(self):
        amu = card("amulet", countdown=2, branches=[
            br("spell_played",
               act("adjust_countdown", -1, "self")),
            br("last_words", act("dmg_face", 2, "opp_leader"))])
        e = Env([plain_spell(), amu], [F()])
        s = Seq(e)
        s.do(0, mask(0, 13))
        e.hands[0] = e.hands[0][1:]
        c = s.do(0, mask(0))
        self.assertEqual((c["setup_events"],
                          c["setup_amulet"]), (1, 1))

    def test_next_turn_no_relabel(self):
        e = Env([plain_spell(), amulet_spell_trigger()], [F()])
        s = Seq(e)
        s.do(0, mask(0, 13))
        e.hands[0] = e.hands[0][1:]
        e.turn += 1
        self.assertEqual(s.do(0, mask(0))["setup_events"], 0)

class KnobT(unittest.TestCase):
    def test_default_count_only_and_knob(self):
        self.assertEqual(sm.ORDER_RELABEL, 1.0)
        self.assertEqual(
            knob_by_key("order_relabel_off")["env"],
            {"SV_ORDER_RELABEL": "0"})
        # 進化重標兩臂預設開語意不變
        self.assertEqual(sm.EVO_ORDER_RELABEL, 1.0)

    def test_monitor_format(self):
        text = sm.format_search_distill_monitor({
            "order_relabel": 1.0, "order_buff_events": 3,
            "order_buff_relabeled": 3, "order_buff_gain": 7,
            "order_setup_events": 5,
            "order_setup_relabeled": 4,
            "order_setup_amulet_events": 2,
            "order_setup_emblem_events": 1,
            "order_setup_spellboost_events": 2})
        self.assertIn(
            "order_relabel=1.0(buff事件3,重標3,增攻7;"
            "setup事件5,重標4,護符2,紋章1,增幅2)", text)

if __name__ == "__main__":
    unittest.main()
