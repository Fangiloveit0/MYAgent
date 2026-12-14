# -*- coding: utf-8 -*-
"""線A17 compile條件句式。"""
import os,sys,types,unittest
for _n in ("cv2","httpx"): sys.modules.setdefault(_n,types.ModuleType(_n))
_p=types.ModuleType("pydantic");_p.BaseModel=object;_p.Field=lambda *a,**k:None
sys.modules.setdefault("pydantic",_p)
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","sv_ai_v2"))
from compile_effects_llm import _segment_condition  # noqa
class TestA17(unittest.TestCase):
    def test_cases(self):
        cases={
         "若未覺醒，則抽1張":("threshold",6,"max_pp","<="),
         "覺醒：抽1張":("overflow",7,"",">="),
         "若敵方牌組剩餘10張以下，則抽1張":("threshold",10,"opp_deck","<="),
         "若自己場上沒有護符，則抽1張":("threshold",0,"my_amulet_count","=="),
         "若敵方場上沒有守護從者，則抽1張":("threshold",0,"opp_ward","=="),
         "若手牌至少有5張，則抽1張":("threshold",5,"my_hand",">="),
         "若自己的生命值未滿10，則抽1張":("threshold",9,"my_hp","<="),
         "若自己從者恰好為3個，則抽1張":("threshold",3,"my_board","=="),
         "若此從者未超進化，則抽1張":("threshold",0,"self_super_evolved","=="),
        }
        for text,exp in cases.items():
            self.assertEqual(_segment_condition(text),exp,text)
if __name__=="__main__": unittest.main()
