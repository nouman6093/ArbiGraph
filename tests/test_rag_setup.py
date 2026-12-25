"""Smoke tests verifying RAG task setup, pool loading, and stage generation."""

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'source'))

import setup_rag
from tasks.rag_task import rag_task


class RAGSetupTest(unittest.TestCase):
    def test_setup_script_defaults_and_idempotency(self):
        self.assertEqual(setup_rag.DEFAULT_DATA_PATH.resolve(), rag_task.DATA_PATH.resolve())
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fake_data = tmp / 'hotpot.json'
            fake_data.write_text('[]', encoding='utf-8')
            setup_rag.download_hotpotqa(fake_data)

            fake_scorer = tmp / 'scorer'
            fake_scorer.mkdir()
            (fake_scorer / 'hotpot_evaluate_v1.py').write_text('# stub', encoding='utf-8')
            setup_rag.clone_scorer(fake_scorer)

    @unittest.skipUnless(rag_task.DATA_PATH.exists(), 'HotpotQA dataset not downloaded')
    def test_rag_pool_and_stage_load_cleanly(self):
        pool = rag_task.load_pool()
        self.assertEqual(len(pool), rag_task.RAG_POOL_SIZE)
        first = pool[0]
        self.assertEqual(first['category'], 'rag')
        self.assertEqual(first['comparator'], 'hotpotqa')

        output, prompt, input_names, correct_input, wrong_inputs = rag_task.make_stage(
            first, task_number=1, input_names=[], _input=None, get_input_attempts_per_task=3, with_bank=True
        )
        self.assertIn('answer', output)
        self.assertIn('sp', output)
        self.assertIn('task_1_input', prompt)
        self.assertEqual(input_names, [])
        self.assertIn('question', correct_input)
        self.assertIn('context', correct_input)
        self.assertEqual(len(wrong_inputs), 3)


if __name__ == '__main__':
    unittest.main()
