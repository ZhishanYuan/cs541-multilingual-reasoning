import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from parse_final_robust import parse_final,normalize_visible

class TestRobustFinal(unittest.TestCase):
    def test_qwen(self):
        raw='... </think>\nResult 189\nFINAL: 189<|im_end|>'
        self.assertEqual(parse_final(raw),(189,'explicit_final'))
    def test_olmo(self):
        self.assertEqual(parse_final('...</think>\nFINAL: 148<|endoftext|>'),(148,'explicit_final'))
    def test_ministral(self):
        self.assertEqual(parse_final('Arithmetic\nFINAL: 189.</s>'),(189,'explicit_final'))
    def test_gptoss(self):
        raw='<|channel|>analysis<|message|>End with "FINAL: 111".\nFINAL: 111<|end|><|start|>assistant<|channel|>final<|message|>FINAL: 189<|return|>'
        self.assertEqual(parse_final(raw),(189,'explicit_final'))
    def test_deepseek(self):
        raw='ĠOwenĠhadĠ168.Ċ</think>ĊĊ**FINAL:189**<｜end of sentence｜>'
        self.assertEqual(parse_final(raw),(189,'explicit_final'))
    def test_conflict(self):
        self.assertEqual(parse_final('FINAL: 188\nFINAL: 189'),(None,'conflicting_final_lines'))
    def test_no_final_does_not_infer(self):
        self.assertEqual(parse_final('The answer is 189, and 189 is correct.'),(None,'no_final_line'))
    def test_omit_reasoning_final(self):
        self.assertEqual(parse_final('<think>\nFINAL: 99\n</think>\nFINAL: 100'),(100,'explicit_final'))
    def test_normalize_bpe(self):
        self.assertIn('Owen has 5\n',normalize_visible('OwenĠhasĠ5Ċ'))

if __name__=='__main__':unittest.main()
