"""CPU integration with production prompt/parser/score code and a stand-in contract/model."""
from collections import defaultdict
from contextlib import contextmanager,redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType,SimpleNamespace as NS
import unittest
from unittest.mock import Mock,patch

from ecgtrain import _eval_shared as ev,eval_checkpoint as cp,eval_diagnosis as dx

class Sample:
    @classmethod
    def model_validate(cls,row):
        s = cls()
        s.row = row
        s.sample_id = row['sample_id']
        s.source = NS(**row['source'])
        for key in ('split','dataset'):
            setattr(s.source,key,NS(value=row['source'][key]))
        s.task = NS(value=row['task'])
        s.question = NS(**row['question'])
        s.image = NS(**row['image'])
        s.answer = NS(**row['answer'])
        s.targets = [NS(**t) for t in row.get('targets',[])]
        s.render = None
        return s

    def model_dump_json(self):
        return json.dumps(self.row,sort_keys=True)

@contextmanager
def fixture_modules():
    # Leave the actual production ecgtrain functions in place. Only the external
    # dataset contract and model library imports are substituted in these tests.
    contract = ModuleType('ecgdata.contract')
    contract.Sample = Sample
    contract.MEASURES = defaultdict(lambda: NS(cutoffs=[]))
    data = ModuleType('ecgdata')
    data.__path__ = []
    data.contract = contract
    data.validate = ModuleType('ecgdata.validate')
    hf = ModuleType('transformers')
    hf.AutoProcessor = Mock()
    hf.AutoModelForImageTextToText = Mock()
    peft = ModuleType('peft')
    peft.PeftModel,peft.LoraConfig,peft.get_peft_model = Mock(),Mock(),Mock()
    # Clean module cache and package attributes on exit (train_diagnosis patches
    # mvp globals at import, just as it does in its production CLI process).
    import ecgtrain
    names = ['mvp','inference','baselines','prepare_cohorts','train_lora',
             'train_fastpatch','eval_fastpatch','train_diagnosis']
    original = {k: getattr(ecgtrain,k,None) for k in names}
    subs = {'ecgdata': data,'ecgdata.contract': contract,'ecgdata.validate': data.validate,
            'peft': peft,'transformers': hf}
    saved_modules = {k: sys.modules.get(k) for k in [*subs,*(f"ecgtrain.{n}" for n in names)]}
    sys.modules.update(subs)
    for k in names:
        sys.modules.pop(f"ecgtrain.{k}",None)
        if hasattr(ecgtrain,k):
            delattr(ecgtrain,k)
    try:
        yield
    finally:
        for key,module in saved_modules.items():
            if module is None:
                sys.modules.pop(key,None)
            else:
                sys.modules[key] = module
        for k in names:
            if original[k] is not None:
                setattr(ecgtrain,k,original[k])
            elif hasattr(ecgtrain,k):
                delattr(ecgtrain,k)

def sample(i,family,split):
    task = 'diagnosis' if family == 'diagnosis' else ev.TASKS[i % 9]
    value = {'diagnosis': ['NORM','SR'],'comparison': ['yes','no'][i % 2],'layout': 'II'}.get(task,4)
    source = {'dataset': 'ptbxl','strat_fold': {'val': 9,'test': 10,'train': 1}[split],
              'split': split,'patient_id': f"{split}-p{i}",'record_id': f"{split}-r{i}"}
    return {'contract_version': 2,'sample_id': f"{split}-{i:03d}",'source': source,'task': task,
            'image': {'path': 'image','sha256': ev.digest(b'image'),'width_px': 400,'height_px': 300},
            'question': {'text': 'Read this ECG.'},'answer': {'value': value,'measure': None,
            'unit': None,'text': ', '.join(value) if isinstance(value,list) else str(value)},
            'targets': [{'kind': 'point','xy_px': [100,75],'panel': None}] if task == 'point_fiducial'
            else [{'kind': 'box','box_px': [0,0,200,150],'panel': None}]}

class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.cohorts = self.root / 'cohorts'
        self.cohorts.mkdir()
        self.out = self.root / 'results'
        (self.cohorts / 'image').write_bytes(b'image')
        self.args = ['--cohorts',str(self.cohorts),'--out',str(self.out)]
        self.enterContext(fixture_modules())
        self.enterContext(redirect_stdout(io.StringIO()))

    def fixture(self,family,split,n):
        rows = [sample(i,family,split) for i in range(n)]
        path = self.cohorts / f"{split}.jsonl"
        ev.save_rows(path,rows)
        sha = ev.file_sha(path)
        self.enterContext(patch.dict(ev.HASHES[family],{split: sha}))
        from collections import Counter
        audit_path = self.cohorts / 'audit.json'
        audit = ev.read_json(audit_path) if audit_path.exists() else {'cohorts': {},'label_vocabulary': list(dx.VOCAB)}
        audit['cohorts'][split] = {'n': n,'sha256': sha,'tasks': dict(Counter(r['task'] for r in rows))}
        audit_path.write_text(json.dumps(audit))

    def test_perception_full_validation_two_candidates_then_only_selected_test(self):
        self.fixture('perception','val',180)
        adapters = []
        for name in ('a','b'):
            p = self.root/name
            p.mkdir()
            ev.save_json(p / 'adapter_config.json',{'peft_type': 'LORA','base_model_name_or_path': ev.MODEL})
            (p / 'adapter_model.safetensors').write_bytes(name.encode())
            adapters.extend(['--adapter',str(p)])
        def factory(identity):
            def predict(e,prompt):
                outputs = {'interval': '4 ms','amplitude': '4 mV','rate': '4 bpm',
                           'count': '4','layout': 'II','comparison': 'yes',
                           'point_fiducial': '[{"point_2d":[250,250]}]',
                           'localize_box': '[{"bbox_2d":[0,0,500,500]}]',
                           'box_wave': '[{"bbox_2d":[0,0,500,500]}]'}
                response = outputs[e.sample.task.value] if Path(identity['path']).name == 'a' else 'invalid'
                return {'raw_response': response,'hit_token_limit': False}
            return predict
        mocked = self.enterContext(patch.object(ev,'qwen_predictor',side_effect=factory))
        cp.main(self.args+adapters)
        val = self.out / 'perception/val'
        receipt = val / 'selection.json'
        result = ev.read_json(receipt)
        self.assertEqual(result['selected']['path'],str(self.root / 'a'))
        self.assertEqual(result['n'],180)
        self.assertEqual(len(result['candidates']),2)
        metrics = ev.read_json(val/result['candidates'][0]['directory'] / 'metrics.json')
        self.assertAlmostEqual(metrics['selection_score'],8.5/9)
        self.assertEqual(metrics['task_counts'],dict.fromkeys(ev.TASKS,20))
        self.assertEqual(result['candidates'][1]['selection_score'],0)
        self.assertFalse((self.out / 'perception/test').exists())
        cp.main(self.args+adapters)
        self.assertEqual(mocked.call_count,2)
        # Remove validation manifest so an accidental validation pilot would fail.
        (self.cohorts / 'val.jsonl').unlink()
        self.fixture('perception','test',900)
        cp.main(self.args+['--selected',str(receipt),'--split','test'])
        self.assertEqual(mocked.call_count,3)
        self.assertEqual(mocked.call_args.args[0],result['selected'])
        test = self.out / 'perception/test'
        self.assertFalse((test / 'selection.json').exists())
        self.assertEqual(len(next(test.glob('*/scored.jsonl')).read_text().splitlines()),900)

    def test_diagnosis_resume_production_prompt_and_missing_test(self):
        self.fixture('diagnosis','val',180)
        calls = []
        def predict(example,prompt):
            self.assertEqual(prompt,'Read this ECG.\n\nReturn only a comma-separated list of PTB-XL SCP statement codes. Do not include explanations.')
            self.assertNotIn('NORM',prompt)
            if len(calls) == 7:
                calls.append('interrupted')
                raise RuntimeError('injected failure')
            calls.append(example.sample.sample_id)
            return {'raw_response': 'NORM, SR' if example.sample.sample_id.endswith('0') else 'SR, BAD'}
        with patch.object(ev,'qwen_predictor',return_value=predict):
            with self.assertRaisesRegex(RuntimeError,'injected failure'):
                dx.main(self.args)
            dest = self.out / 'diagnosis/val/zero_shot'
            self.assertEqual(len(list((dest / 'raw_parts').glob('*.json'))),7)
            self.assertFalse((dest / 'metrics.json').exists())
            (dest / 'raw_parts/.pending-torn').write_bytes(b'{')
            dx.main(self.args)
        self.assertEqual(len(set(calls)),181)
        self.assertEqual(len(calls),181)
        m = ev.read_json(dest / 'metrics.json')
        self.assertEqual(m['n'],180)
        self.assertEqual(m['unknown_code_responses'],162)
        raw = json.loads((dest / 'raw.jsonl').read_text().splitlines()[0])
        self.assertEqual(raw['record_id'],'val-r0')
        self.assertEqual(raw['patient_id'],'val-p0')
        self.assertEqual(raw['raw_response'],'NORM, SR')
        scored = json.loads((dest / 'scored.jsonl').read_text().splitlines()[1])
        self.assertEqual(scored['reference_labels'],['NORM','SR'])
        self.assertEqual(scored['scores']['fn'],2)
        with patch.object(ev,'qwen_predictor',side_effect=AssertionError('loaded a model on resume')):
            dx.main(self.args)
            part = dest / 'raw_parts/0000.json'
            row = ev.read_json(part)
            row['prediction']['raw_response'] = 'SR'
            part.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError,'prediction mismatch'):
                dx.main(self.args)

    def test_pretrained_test_isolated_without_val_or_train(self):
        self.fixture('diagnosis','test',900)
        with patch.object(ev,'qwen_predictor',return_value=lambda e,p: {'raw_response': 'NORM'}):
            dx.main(self.args+['--pretrained','--split','test'])
        self.assertFalse((self.out / 'diagnosis/val').exists())
        m = ev.read_json(self.out / 'diagnosis/test/zero_shot/metrics.json')
        self.assertEqual(m['n'],900)
        self.assertAlmostEqual(m['micro_f1'],2/3)

    def test_prior_full_train_and_val_without_model_or_images(self):
        self.fixture('diagnosis','train',16000)
        self.fixture('diagnosis','val',180)
        (self.cohorts / 'image').unlink()
        with patch.object(ev,'qwen_predictor',side_effect=AssertionError('unexpected model load')):
            dx.main(self.args+['--prior','modal-set'])
        dest = self.out / 'diagnosis/val/modal-set'
        self.assertEqual(ev.read_json(dest / 'metrics.json')['micro_f1'],1)
        self.assertEqual(ev.read_json(dest / 'config.json')['prior']['train_n'],16000)

    def test_wrong_image_rejected_before_model(self):
        self.fixture('diagnosis','val',180)
        (self.cohorts / 'image').write_bytes(b'changed')
        with patch.object(ev,'qwen_predictor',side_effect=AssertionError('unexpected load')),self.assertRaisesRegex(ValueError,'Image checksum'):
            dx.main(self.args)

    def test_changed_prompt_config_or_extra_row_rejected_on_resume(self):
        ex = ev.examples_for([sample(0,'diagnosis','val')],self.cohorts)
        spec = {'condition': 'fixture','model_id': 'fake','split': 'val'}
        predict = lambda: (lambda e,p: {'raw_response': 'SR'})
        ev.collect(self.out,ex,spec,lambda e: 'first',predict)
        with self.assertRaisesRegex(ValueError,'prediction mismatch'):
            ev.collect(self.out,ex,spec,lambda e: 'second',predict)
        with self.assertRaisesRegex(ValueError,'Existing output'):
            ev.collect(self.out,ex,spec | {'model_id': 'different'},lambda e: 'first',predict)
        (self.out / 'raw_parts/9999.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'Foreign'):
            ev.collect(self.out,ex,spec,lambda e: 'first',predict)

    def test_model_wiring_uses_pinned_offline_base_adapter_and_shared_patch(self):
        import torch
        from ecgtrain import eval_fastpatch,inference
        from peft import PeftModel
        from transformers import AutoProcessor,AutoModelForImageTextToText
        path = self.root / 'adapter'
        path.mkdir()
        ev.save_json(path / 'adapter_config.json',{'base_model_name_or_path': ev.MODEL,'peft_type': 'LORA'})
        (path / 'adapter_model.safetensors').write_bytes(b'synthetic weights for identity')
        identity = ev.adapter_identity(path)
        # Exercise call wiring with mocks only. No CUDA tensor or weights loaded.
        with patch.object(torch.cuda,'is_available',return_value=True),\
             patch.object(torch.cuda,'is_bf16_supported',return_value=True),\
             patch.object(torch.cuda,'empty_cache'),patch.object(eval_fastpatch,'optimize_vision') as optimize,\
             patch.object(inference,'qwen_predict_image') as generate:
            predict = ev.qwen_predictor(identity)
            model = PeftModel.from_pretrained.return_value
            processor = AutoProcessor.from_pretrained.return_value
            AutoProcessor.from_pretrained.assert_called_once_with(ev.MODEL,revision=ev.REVISION,local_files_only=True)
            AutoModelForImageTextToText.from_pretrained.assert_called_once_with(
                ev.MODEL,dtype=torch.bfloat16,device_map={"": 0},revision=ev.REVISION,local_files_only=True)
            PeftModel.from_pretrained.assert_called_once_with(
                AutoModelForImageTextToText.from_pretrained.return_value,str(path),is_trainable=False)
            model.requires_grad_.assert_called_once_with(False)
            optimize.assert_called_once_with(model)
            predict(NS(image_path='image.png'),'read ECG')
            generate.assert_called_once_with(processor,model,'image.png','read ECG',max_new_tokens=128)

    def test_actual_cpu_patch_and_generation_api(self):
        import torch
        from PIL import Image
        from ecgtrain.eval_fastpatch import optimize_vision
        from ecgtrain.inference import qwen_predict_image
        class Patch(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Conv3d(3,4,(2,2,2),stride=(2,2,2))
            def forward(self,x):
                return self.proj(x.reshape(-1,3,2,2,2)).reshape(-1,4)
        model = torch.nn.Module()
        model.core = torch.nn.Module()
        model.core.visual = torch.nn.Module()
        embed = model.core.visual.patch_embed = Patch()
        model.requires_grad_(False)
        x = torch.arange(72,dtype=torch.float32).reshape(3,24)/72
        ref = embed(x)
        optimize_vision(model)
        torch.testing.assert_close(embed(x),ref)
        class Inputs(dict):
            def to(self,device):
                return self
        processor = Mock()
        processor.apply_chat_template.return_value = Inputs(input_ids=torch.tensor([[1,2]]))
        processor.batch_decode.return_value = [' SR ']
        model.device = 'cpu'
        model.generate = Mock(return_value=torch.tensor([[1,2,3]]))
        pred = qwen_predict_image(processor,model,Image.new('L',(2,2)),'prompt')
        messages = processor.apply_chat_template.call_args.args[0]
        self.assertEqual([m['role'] for m in messages],['user'])
        self.assertEqual(messages[0]['content'][1]['text'],'prompt')
        self.assertEqual(messages[0]['content'][0]['image'].mode,'RGB')
        self.assertFalse(processor.apply_chat_template.call_args.kwargs['enable_thinking'])
        self.assertFalse(model.generate.call_args.kwargs['do_sample'])
        self.assertEqual(model.generate.call_args.kwargs['max_new_tokens'],128)
        self.assertEqual(processor.batch_decode.call_args.args[0].tolist(),[[3]])
        self.assertEqual(pred['raw_response'],'SR')
