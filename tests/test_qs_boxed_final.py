import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from parse_final_robust import parse_final

class TestBoxedFinal(unittest.TestCase):
    def test_1_separate_box(self):
        r='</think>\\n**Solution:**\\n196 - 9 = 187\\n**Final Answer:**\\n\\[\\n\\boxed{187}\\n\\]\\n**Note:** Mia is irrelevant.'
        # Use actual newlines, keeping LaTeX escapes
        r=r.replace('\\n','\n')
        self.assertEqual(parse_final(r),(187,'boxed_final_answer'))
    def test_2_repeated_same_box(self):
        r='</think>\n**Final Answer:**\n\\[\\boxed{199}\\]\n**Note:** Mia now has \\(\\boxed{199}\\) notebooks.'
        self.assertEqual(parse_final(r),(199,'boxed_final_answer'))
    def test_3_inline_box(self):
        r='</think>\n**Final Answer:**\nLeo has \\(\\boxed{187}\\) notebooks now.'
        self.assertEqual(parse_final(r),(187,'boxed_final_answer'))
    def test_4_prose_then_box(self):
        r='</think>\n**Final Answer:** Mia has **199** notebooks now.\n\n\\boxed{199}<｜end▁of▁sentence｜>'
        self.assertEqual(parse_final(r),(199,'boxed_final_answer'))
    def test_5_no_gold_leakage(self):
        self.assertEqual(parse_final('196 - 9 = \\boxed{187}'),(None,'no_final_line'))
    def test_6_reasoning_box_ignored(self):
        self.assertEqual(parse_final('<think>\\boxed{999}</think>\n**Final Answer:** \\boxed{187}'),(187,'boxed_final_answer'))
    def test_7_mismatched_boxes(self):
        self.assertEqual(parse_final('**Final Answer:** \\boxed{17} and \\boxed{18}'),(None,'conflicting_boxed_finals'))
    def test_8_explicit_still_prioritized(self):
        self.assertEqual(parse_final('Final: 23'),(23,'explicit_final'))
    def test_9_not_misled_by_early_math(self):
        r='</think>\\boxed{111}\n**Final Answer:**\n\\boxed{187}'
        self.assertEqual(parse_final(r),(187,'boxed_final_answer'))
