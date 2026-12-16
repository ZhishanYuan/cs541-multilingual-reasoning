import sys,unittest,random,statistics as st, tempfile,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from build_data import build,verify,ITEMS
from analyze import gloss_flag,target_engaged,reasoning,cn_reasoning_candidate,holm,conditional_diff,unconditional_diff,both_engaged_diff

class TestPackage(unittest.TestCase):
 def test_number_and_factorial(self):
    rr,review=build();self.assertEqual(len(rr),420);self.assertEqual(len(review),35);self.assertTrue(verify(rr))
 def test_same_context_question_only(self):
    rr,_=build();a=next(r for r in rr if r['item_id']=='qs_001' and r['language']=='zh' and r['order']=='anchor_first' and r['asked']=='anchor');b=next(r for r in rr if r['item_id']=='qs_001' and r['language']=='zh' and r['order']=='anchor_first' and r['asked']=='other')
    self.assertEqual(a['prompt'].split('Question:')[0],b['prompt'].split('Question:')[0]);self.assertNotEqual(a['answer'],b['answer'])
 def test_gloss_positive_en(self):self.assertTrue(gloss_flag('The word "买了" means "bought".','买了','bought'))
 def test_gloss_positive_fr(self):self.assertTrue(gloss_flag('"acheté" (bought), so plus five.','acheté','bought'))
 def test_gloss_negative_nonlexical_means(self):self.assertFalse(gloss_flag('Owen 买了 5 pencils. This means he has 54.','买了','bought'))
 def test_gloss_negative_quoted(self):self.assertFalse(gloss_flag('Owen 买了 5 pencils, which we add.','买了','bought'))
 def test_gloss_negative_wrong_lemma(self):self.assertFalse(gloss_flag('买了 means sold.','买了','bought'))
 def test_gloss_no_target(self):self.assertFalse(gloss_flag('"卖了" means sold','买了','bought'))
 def test_thought_excludes_final(self):self.assertNotIn('FINAL',reasoning('<think>Owen 买了 5, so add.</think>\nFINAL: 50'))
 def test_cn_prose_true(self):self.assertTrue(cn_reasoning_candidate('首先计算原来物品的总数量，然后减去使用掉的数量。','买了'))
 def test_cn_prose_false(self):self.assertFalse(cn_reasoning_candidate('The word 买了 means bought; add five.','买了'))
 def test_restatement_requires_person_and_number(self):
    rr,_=build();r=rr[0]
    self.assertTrue(target_engaged(f'{r["anchor"]} had {r["anchor_start"]} {r["noun"]}.',r))
    self.assertFalse(target_engaged(f'The word {r["foreign_word"]} means bought.',r))
 def test_holm(self):
    vals=holm([.01,.02,.4]);self.assertTrue(vals[0]<=vals[1]<=vals[2]);self.assertAlmostEqual(vals[0],.03)
 def test_zero_selection_control(self):
    # Population expectation under a null glossing policy despite >2x more restatement of relevant fact.
    rng=random.Random(19);rr=[]
    for i in range(10000):
      for asked in ('anchor','other'):
       eng=int(rng.random() < (.9 if asked=='anchor' else .4))
       gloss=int(bool(eng and rng.random()<.50))
       rr.append(dict(item_id=f'i{i}',seed=1,model='mock',language='zh',order='anchor_first',asked=asked,
        target_relevant=int(asked=='anchor'),gloss=gloss,target_fact_restatement=eng))
    self.assertGreater(unconditional_diff(rr),.20)
    self.assertLess(abs(conditional_diff(rr)),.04)
    self.assertLess(abs(both_engaged_diff(rr)),.055)
 def test_selection_detected(self):
    rng=random.Random(92);rr=[]
    for i in range(10000):
      for asked in ('anchor','other'):
       eng=int(rng.random()<(.9 if asked=='anchor' else .4))
       gloss=int(bool(eng and rng.random() < (.72 if asked=='anchor' else .45)))
       rr.append(dict(item_id=f'i{i}',seed=1,model='mock',language='zh',order='anchor_first',asked=asked,
       target_relevant=int(asked=='anchor'),gloss=gloss,target_fact_restatement=eng))
    self.assertGreater(conditional_diff(rr),.20)
    self.assertGreater(both_engaged_diff(rr),.20)

if __name__=='__main__':unittest.main()
