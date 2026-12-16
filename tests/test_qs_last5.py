import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from parse_final_robust import parse_final

class FiveDeepSeekFormattingCases(unittest.TestCase):
    def test_final_markdown_label(self):
        self.assertEqual(parse_final('ĠtextĊ</think>ĊĊ**Final:**Ġ147<｜end of sentence｜>')[0],147)
    def test_prefixed_answer_label(self):
        self.assertEqual(parse_final('ĠtextĊ</think>ĊĊ**ANSWER:**ĠFINAL:358<｜end of sentence｜>')[0],358)
    def test_prefixed_answer_label2(self):
        self.assertEqual(parse_final('ĠtextĊ</think>ĊĊ**ANSWER:**ĠFINAL:603<｜end of sentence｜>')[0],603)
    def test_bold_final_label_adjacent_num(self):
        self.assertEqual(parse_final('ĠtextĊ</think>ĊĊ**FINAL:**199<｜end of sentence｜>')[0],199)
    def test_normal_final_label_adjacent_num(self):
        self.assertEqual(parse_final('ĠtextĊ</think>ĊĊ**FINAL:**199<｜end of sentence｜>')[0],199)
    def test_dont_parse_math(self):
        self.assertEqual(parse_final('Calculate 12 + 7 = 19'),(None,'no_final_line'))
    def test_conflicting_markers(self):
        self.assertEqual(parse_final('**FINAL:** 19\n**FINAL:** 20'),(None,'conflicting_final_lines'))

if __name__=='__main__':unittest.main()
