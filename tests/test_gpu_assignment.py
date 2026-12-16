import ast,re,sys,unittest
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
class TestGPUMapping(unittest.TestCase):
    def test_runner_has_five_models(self):
        s=(BASE/'scripts/run_model.py').read_text()
        m=re.search(r'^MODEL_PATHS=(\{[^\n]+\})',s,re.M)
        self.assertIsNotNone(m)
        paths=ast.literal_eval(m.group(1))
        self.assertEqual(set(paths),{'qwen3','deepseek','gptoss','olmo','ministral'})
    def test_queue_assignment_and_lock(self):
        s=(BASE/'scripts/run_gpu_queue.sh').read_text()
        self.assertIn('0) MODELS=(qwen3 deepseek)',s)
        self.assertIn('1) MODELS=(gptoss olmo ministral)',s)
        self.assertIn('flock -n 9',s)
        self.assertIn('flock -n 8',s)
