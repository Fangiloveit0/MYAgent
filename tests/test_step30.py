import sys, os, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__),'..','sv_ai_v2'))
from tracker_panel import build_from_managers
class DB: cards={str(i):{"id":str(i),"name":f"c{i}","cost":1,"class_id":2,"type":"follower"} for i in range(1,50)}
class Mgr:
    db=DB(); has_imported_deck=True; active_deck_ids=[str(i%10+1) for i in range(40)]; active_deck_name='x'
    def get_remaining_self_deck(self,hand,seen):
        from collections import Counter
        used=Counter(hand+seen); out=[]
        for cid in self.active_deck_ids:
            if used[cid]>0: used[cid]-=1
            else: out.append(DB.cards[cid])
        return out
class Belief:
    db=DB(); exposed_cards={}; active_class_id='unknown'; opp_unidentified_count=2
    def get_posteriors(self): return []
class T(unittest.TestCase):
    def test_unknown_deduction(self):
        panel=build_from_managers(Mgr(),Belief(),hand_ids=['unknown_hand']*5+['1'],seen_ids=['2'])
        self.assertEqual(panel['self']['total_remaining'],33)
        self.assertTrue(panel['self']['estimated'])
        self.assertEqual(panel['self']['opp_unidentified'],2)
    def test_counter_short(self):
        src=open(os.path.join(os.path.dirname(__file__),'..','sv_ai_v2','module_5_perception.py')).read()
        self.assertIn('證{_v',src)
if __name__=='__main__': unittest.main()
