# -*- coding: utf-8 -*-
"""線D12 回手/消失/移除：消失觸發統一。"""
import os,sys,types,unittest
for _n in ("cv2","httpx","imagehash","keyboard"):
    sys.modules.setdefault(_n,types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object
_p.Field=lambda *a,**k:None;sys.modules.setdefault("pydantic",_p)
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv,Follower  # noqa

def _card(name,branches=None,typ="follower"):
    return {"name":name,"type":typ,"cost":3,"atk":2,"hp":2,
            "keywords":[],"effects_v2":{"branches":branches or []}}
def _env():
    e=SVHeadlessEnv([],[],seed=12);e.hands=[[],[]];e.boards=[[],[]]
    e.decks=[[],[]];e.active=0;e.cur_pp=[10,10];e.max_pp=[10,10]
    e.hp=[20,20];e.turn=8;return e
def _act(e,atype,target="chosen_opp_follower"):
    c=_card("法術",[{"trigger":"fanfare","condition_type":"none",
        "actions":[{"action_type":atype,"target":target,"value":1}]}],"spell")
    e.execute_compiled_branches(c,trigger="fanfare",owner=0,chosen_opp=0)
def _watcher(trig):
    return Follower(_card("監視",[{"trigger":trig,
        "condition_type":"none","actions":[
            {"action_type":"draw","value":1}]}]))
def _selfbanish():
    return Follower(_card("被消失",[{"trigger":"banished",
        "condition_type":"none","actions":[
            {"action_type":"heal","value":2}]}]))

class TestD12(unittest.TestCase):
    def test_bounce_full_hand_self_banished(self):
        e=_env();e.boards[1].append(_selfbanish());e.hp[1]=10
        e.hands[1]=[_card("手%d"%i) for i in range(9)]
        _act(e,"bounce_follower")
        self.assertEqual(e.hp[1],12);self.assertEqual(e.boards[1],[])
    def test_bounce_amulet_full_hand_triggers(self):
        e=_env();e.boards[0].append(_watcher("opp_card_vanished"))
        e.decks[0]=[_card("牌庫")]
        am=_card("護符",[{"trigger":"banished","condition_type":"none",
            "actions":[{"action_type":"heal","value":2}]}],"amulet")
        e.amulet_entities[1].append({"card":am,"countdown":None})
        e.hands[1]=[_card("手%d"%i) for i in range(9)];e.hp[1]=10
        _act(e,"bounce_follower",target="chosen_opp_card")
        self.assertEqual(e.amulet_entities[1],[])
        self.assertEqual(e.hp[1],12)
        self.assertEqual([c["name"] for c in e.hands[0]],["牌庫"])
    def test_mark_vanish_both_watchers(self):
        e=_env();f=_selfbanish();f.vanish_at_own_turn_end=True
        e.boards[0].append(f);e.boards[1].append(
            _watcher("opp_card_vanished"))
        e.decks[1]=[_card("牌庫")];e.hp[0]=10
        e._vanish_follower(0,f)
        self.assertEqual(e.hp[0],12)
        self.assertEqual([c["name"] for c in e.hands[1]],["牌庫"])

if __name__=="__main__":
    unittest.main()
