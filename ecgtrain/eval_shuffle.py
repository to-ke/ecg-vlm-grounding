import argparse
import collections
import hashlib
import json
from pathlib import Path

import torch

from ecgtrain import mvp
from ecgtrain.inference import qwen_predict_image
from ecgtrain.baselines import summarize
from ecgtrain.train_lora import MODEL,REV,load_prefix
from ecgtrain.eval_fastpatch import optimize_vision

COHORT_SHA = '35075f971828d834d34709615a531a81b318b185f83e4a1936ceb73ba83293ef'

ADAPTER_HASHES = {
    'grounding': '5c5ef41dec6b06389f96149864c2e8dd9e433e742eb199788d8a9c6c3d09c491',
    'perception': 'fc8c445c07edf35c01102687833c97255af1f7c52bdf1b2b0773dfd298fbe4d0',
    'exposure': 'c528b4925eca49afc9134fb6b928a3819bc697ec0f2257e97cdb1299d6d8cc19',
}

KEEP = {'amplitude','interval','rate','count','comparison','layout'}

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def read_jsonl(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]

def preflight(cohort,reference,adapter,expected):
    assert sha(cohort) == COHORT_SHA
    test = load_prefix(cohort,900,'test')
    assert len(test) == 900
    lookup = {e.sample.sample_id: e for e in test}
    assert len(lookup) == 900
    original = read_jsonl(reference)
    assert len(original) == 600
    pairs = []
    seen = set()
    donors = set()
    checked = {}

    for row in original:
        sid = row['sample_id']
        did = row['donor_sample_id']
        assert sid not in seen
        assert did not in donors
        seen.add(sid)
        donors.add(did)
        e = lookup[sid]
        donor = lookup[did]
        assert row['run_spec']['model_id'] == MODEL
        assert row['run_spec']['revision'] == REV
        assert row['run_spec']['cohort_sha'] == COHORT_SHA
        assert row['run_spec']['max_new_tokens'] == 128
        assert row['run_spec']['seed'] == 42
        assert row['run_spec']['condition'] == 'shuffled_image'
        assert e.sample.task.value in KEEP
        assert e.sample.task == donor.sample.task
        assert e.sample.source.patient_id != donor.sample.source.patient_id
        assert e.sample.image.sha256 != donor.sample.image.sha256
        assert row['donor_patient_id'] == donor.sample.source.patient_id
        assert row['prompt'] == mvp.prompt_for(e)
        for example in (e,donor):
            path = example.image_path

            if path not in checked:
                checked[path] = sha(path)
            assert checked[path] == example.sample.image.sha256
        pairs.append((e,donor))

    counts = collections.Counter(e.sample.task.value for e,_ in pairs)
    assert counts == {task: 100 for task in KEEP}
    assert seen == {e.sample.sample_id for e in test if e.sample.task.value in KEEP}
    assert sha(adapter / 'adapter_model.safetensors') == expected
    assert (adapter / 'adapter_config.json').is_file()
    print('verified 600 donor pairs and adapter',flush=True)
    return pairs

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm',choices=ADAPTER_HASHES,required=True)
    parser.add_argument('--cohorts',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--adapter',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--check-only',action='store_true')
    args = parser.parse_args()

    adapter = args.adapter
    adapter_sha = ADAPTER_HASHES[args.arm]
    reference = args.reference
    pairs = preflight(args.cohorts / 'test.jsonl',reference,adapter,adapter_sha)
    if args.check_only:
        return

    out = args.out
    out.mkdir(parents=True,exist_ok=True)

    path = out / 'shuffled.jsonl'

    spec = {
        'model_id': MODEL,'revision': REV,
        'adapter': args.arm,'adapter_sha': adapter_sha,
        'adapter_config_sha': sha(adapter / 'adapter_config.json'),
        'condition': 'shuffled_image','seed': 42,'max_new_tokens': 128,
        'cohort_sha': COHORT_SHA,
        'donor_reference_sha': sha(reference),
        'vision_implementation': 'linear_patch_v1',
        'resolution': 'processor_default_full',
        'dtype': 'bfloat16'
    }

    previous = {}
    if path.exists():
        for row in read_jsonl(path):
            assert row['run_spec'] == spec
            assert row['sample_id'] not in previous
            previous[row['sample_id']] = row
    assert set(previous).issubset({e.sample.sample_id for e,_ in pairs})
    from transformers import AutoProcessor,AutoModelForImageTextToText
    from peft import PeftModel
    processor = AutoProcessor.from_pretrained(MODEL,revision=REV,local_files_only=True)

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL,revision=REV,dtype=torch.bfloat16,device_map={'':0},local_files_only=True)

    model = PeftModel.from_pretrained(model,str(adapter))
    model.requires_grad_(False)
    model.eval()
    optimize_vision(model)

    scored = []
    print('arm',args.arm,'resume',len(previous),'/600',flush=True)

    for i,(e,donor) in enumerate(pairs,1):
        s = e.sample
        sid = s.sample_id
        prompt = mvp.prompt_for(e)

        if sid in previous:
            row = previous[sid]
            assert row['donor_sample_id'] == donor.sample.sample_id
            assert row['prompt'] == prompt
        else:
            pred = qwen_predict_image(processor,model,donor.image_path,prompt,max_new_tokens=128)

            row = {
                **pred,'sample_id': sid,
                'donor_sample_id': donor.sample.sample_id,
                'donor_patient_id': donor.sample.source.patient_id,
                'donor_image_sha256': donor.sample.image.sha256,
                'original_image_sha256': s.image.sha256,
                'sample_hash': hashlib.sha256(s.model_dump_json().encode()).hexdigest(),
                'prompt': prompt,'run_spec': spec
            }

            with path.open('a') as f:
                f.write(json.dumps(row) + '\n')

        parsed = mvp.parse_response(s.task.value,row['raw_response'])
        scored.append({
            **row,'model_id': MODEL,
            'adapter_id': args.arm,'condition': 'shuffled_image',
            'dataset': s.source.dataset.value,'split': 'test','task': s.task.value,
            'patient_id': s.source.patient_id,'record_id': s.source.record_id,
            'measure': s.answer.measure.value if s.answer.measure else None,
            'unit': s.answer.unit.value if s.answer.unit else None,
            'scores': mvp.score(e,parsed)
        })

        if i == 1 or i % 20 == 0:
            print(args.arm,'shuffled',i,'/600',flush=True)
    assert len(scored) == 600
    assert len(read_jsonl(path)) == 600
    (out / 'shuffled.scored.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in scored))

    summarize(scored).to_csv(out / 'shuffled_summary.csv',index=False)

    print('scored',args.arm,len(scored),flush=True)

if __name__ == '__main__':
    main()
