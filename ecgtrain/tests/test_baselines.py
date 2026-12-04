import json
from pathlib import Path
import tempfile
import unittest

from ecgtrain.eval_baselines import FLASH,fit_training_pool,question_key

class HistoricalBaselineTests(unittest.TestCase):
    def test_key_depends_on_normalized_question_even_for_nonspatial_tasks(self):
        self.assertEqual(question_key('rate','  What IS\nthe Rate? '),('rate','what is the rate?'))
        self.assertNotEqual(question_key('rate','Rate in II?'),question_key('rate','Rate in V2?'))

    def test_prior_rejects_held_out_rows_before_parsing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cohort.jsonl'
            path.write_text(json.dumps({'source': {'split': 'test'}}) + '\n')
            with self.assertRaisesRegex(ValueError,'Nontraining'):
                fit_training_pool(path)

    def test_flash_generation_settings_match_the_original_benchmark(self):
        self.assertEqual(FLASH['temperature'],'provider_default')
        self.assertEqual((FLASH['thinking_level'],FLASH['max_output_tokens']),('low',2048))
