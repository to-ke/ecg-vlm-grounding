import json
import unittest
from ecgtrain.prepare_perception_arm import selected_lines

def example(task,split='train'):
    return (json.dumps({'source': {'split': split},'task': task},separators=(',',':')) + '\n').encode()

class PerceptionControlTests(unittest.TestCase):
    def test_filter_order_and_production_serialization(self):
        source = [example('box_wave'),example('count'),example('rate')]
        equal = list(selected_lines(source,'equal-budget',2))
        matched = list(selected_lines(source,'exposure-matched',2))
        self.assertEqual([line for _,line in equal],source[1:])
        self.assertEqual([line for _,line in matched],[(json.dumps(json.loads(source[1])) + '\n').encode()])

    def test_split_contamination_and_short_cohort(self):
        for arm in ('equal-budget','exposure-matched'):
            with self.assertRaisesRegex(ValueError,'held-out'):
                list(selected_lines([example('count','test')],arm,1))
            with self.assertRaisesRegex(ValueError,'ended'):
                list(selected_lines([example('box_wave')],arm,2))
