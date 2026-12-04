import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ecgtrain import _eval_shared as ev
from ecgtrain import eval_checkpoint as cp

def adapter(root,name,weight):
    p = root/name
    p.mkdir()
    (p / 'adapter_model.safetensors').write_bytes(weight)
    ev.save_json(p / 'adapter_config.json',{'base_model_name_or_path': ev.MODEL,'peft_type': 'LORA'})
    return p

class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_default_validation_test_forbids_candidate_list(self):
        parser = ev.arguments('perception')
        opts = ['--cohorts','.','--out','out']
        self.assertEqual(parser.parse_args(opts).split,'val')
        for args in [['--run','/absent'],['--adapter','a'],['--adapter','a','--adapter','b']]:
            with self.subTest(args=args),self.assertRaisesRegex(ValueError,'--selected'):
                ev.candidates(parser.parse_args([*opts,'--split','test',*args]),'perception')
        self.assertEqual(ev.candidates(parser.parse_args([*opts,'--pretrained','--split','test']),'perception'),[None])

    def test_shortlist_validation_loss_ties_final_dedup(self):
        ev.save_rows(self.root / 'val_log.jsonl',[{'step': 4,'loss': 2},{'step': 2,'loss': 1},
                                                   {'step': 1,'loss': 1}])
        ev.save_json(self.root / 'summary.json',{'steps': 2})
        self.assertEqual([p.name for p in ev.shortlist(self.root)],['step_000001','step_000002'])

    def test_adapter_identity_and_selected_hashes(self):
        path = adapter(self.root,'step_000001',b'weight')
        identity = ev.adapter_identity(path)
        receipt = self.root / 'selection.json'
        ev.save_json(receipt,{'family': 'perception','split': 'val','n': 180,
                     'candidates': [{'adapter': identity,'n': 180,'selection_score': .8,'format_validity': .9}],
                     'cohort_sha256': ev.HASHES['perception']['val'],'selected': identity})
        args = SimpleNamespace(split='test',selected=receipt,adapter=None,run=None)
        self.assertEqual(ev.candidates(args,'perception'),[identity])
        for file,data in [('adapter_model.safetensors',b'changed'),
                           ('adapter_config.json',b'{"peft_type":"LORA","base_model_name_or_path":"Qwen/Qwen3.5-4B"}')]:
            original = (path/file).read_bytes()
            (path/file).write_bytes(data)
            with self.assertRaisesRegex(ValueError,'identity changed'):
                ev.candidates(args,'perception')
            (path/file).write_bytes(original)
        with self.assertRaisesRegex(ValueError,'Invalid validation'):
            ev.candidates(args,'diagnosis')
        data = ev.read_json(receipt)
        data['selected'] = {**identity,'path': '/different/adapter'}
        receipt.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'validation ranking'):
            ev.candidates(args,'perception')

    def test_selection_ties_use_validity_then_step_and_reject_short_candidates(self):
        def result(step,validity):
            return {'adapter': {'step': step,'path': str(step)},'n': 180,
                    'selection_score': .7,'format_validity': validity}
        results = [result(1,.8),result(3,.9),result(2,.9)]
        self.assertEqual(ev.validation_winner(results)['step'],2)
        results[1]['n'] = 179
        with self.assertRaises(ValueError):
            ev.validation_winner(results)

    def test_incompatible_revision_or_base(self):
        path = adapter(self.root,'bad',b'weight')
        config = path / 'adapter_config.json'
        for field,bad in [('base_model_name_or_path','wrong'),('revision','main'),('peft_type','OTHER')]:
            with self.subTest(field=field):
                cfg = {'base_model_name_or_path': ev.MODEL,'peft_type': 'LORA',field: bad}
                config.write_text(json.dumps(cfg))
                with self.assertRaisesRegex(ValueError,'Incompatible'):
                    ev.adapter_identity(path)
        config.write_text(json.dumps({'base_model_name_or_path': ev.MODEL,'peft_type': 'LORA'}))
        ev.save_json(path / 'state.json',{'config': {'model': ev.MODEL,'revision': 'bad'}})
        with self.assertRaisesRegex(ValueError,'revision'):
            ev.adapter_identity(path)

    def test_identical_candidates(self):
        a = adapter(self.root,'a',b'one')
        b = adapter(self.root,'b',b'one')
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            ev.candidates(SimpleNamespace(adapter=[a,b],selected=None,split='val',run=None),'perception')

    def test_selection_utilities(self):
        scores = {'valid': True,'format_valid': True}
        for task,extra,expected in [
            ('interval',{'within_tolerance': True},1),('count',{'exact': False},0),
            ('rate',{'abs_error': 10},.5),('point_fiducial',{'center_error_px': 5},.5),
            ('localize_box',{'iou': .8},.8)]:
            self.assertAlmostEqual(cp.utility(task,scores | extra,300,400),expected)
        for task in ev.TASKS:
            self.assertEqual(cp.utility(task,{'valid': True,'format_valid': False},1,1),0)

    def test_cohort_checks_audit_byte_pin_count_fold_tasks_and_ids(self):
        src = {'dataset': 'ptbxl','patient_id': 'p','record_id': 'r','split': 'val','strat_fold': 9}
        base = {'task': 'diagnosis','contract_version': 2,'source': src}
        rows = [base | {'sample_id': str(i)} for i in range(180)]
        path = self.root / 'val.jsonl'
        info = {'n': 180,'tasks': {'diagnosis': 180}}
        audit = {'cohorts': {'val': info}}
        def read(current):
            path.write_text("".join(json.dumps(r)+'\n' for r in current))
            info['sha256'] = ev.file_sha(path)
            with patch.dict(ev.HASHES['diagnosis'],val=info['sha256']):
                return ev.cohort(self.root,'diagnosis','val',audit)
        self.assertEqual(read(rows),rows)
        with self.assertRaisesRegex(ValueError,'checksum'):
            ev.cohort(self.root,'diagnosis','val',audit)
        for bad in [rows[:-1],[*rows,rows[-1]],[*rows[:-1],rows[0]],
                    [*rows[:-1],rows[-1] | {'task':'rate'}],
                    [*rows[:-1],rows[-1] | {'source':src | {'split':'test'}}],
                    [*rows[:-1],rows[-1] | {'source':src | {'strat_fold':10}}]]:
            with self.assertRaises(ValueError):
                read(bad)

    def test_immutable_writes_and_lock(self):
        path = self.root / 'scores.json'
        ev.save_json(path,{'n': 1})
        ev.save_json(path,{'n': 1})
        with self.assertRaises(ValueError):
            ev.save_json(path,{'n': 2})
        self.assertEqual(ev.read_json(path),{'n': 1})
        with ev.locked(self.root),self.assertRaises(BlockingIOError),ev.locked(self.root):
            self.fail('Second writer entered')
