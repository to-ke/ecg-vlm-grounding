import argparse
import json
import random
import collections
from pathlib import Path

import torch

from ecgtrain import mvp
from ecgtrain.eval_fastpatch import optimize_vision
from ecgtrain.inference import qwen_predict_image
from ecgtrain.baselines import summarize
from ecgtrain.train_lora import MODEL,REV,load_prefix
from ecgtrain.prepare_cohorts import sha

def main():
    parser = argparse.ArgumentParser(description='Original seed-42 pretrained image shuffle')
    parser.add_argument('--cohorts',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    COHORTS = args.cohorts
    RESULTS = args.out
    RESULTS.mkdir(parents=True,exist_ok=True)
    audit = json.loads((COHORTS / 'audit.json').read_text())
    assert sha(COHORTS / 'test.jsonl') == audit['cohorts']['test']['sha256']
    test = load_prefix(COHORTS / 'test.jsonl',900,'test')
    assert len(test) == 900
    from transformers import AutoProcessor,AutoModelForImageTextToText
    processor = AutoProcessor.from_pretrained(MODEL,revision=REV,local_files_only=True)

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL,revision=REV,dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
    model.requires_grad_(False)
    model.eval()
    optimize_vision(model)

    KEEP = {'amplitude','interval','rate','count','comparison','layout'}

    groups = collections.defaultdict(list)
    for e in test:
        if e.sample.task.value in KEEP:
            groups[e.sample.task.value].append(e)

    rng = random.Random(42)
    pairs = []

    for task in sorted(groups):
        examples = sorted(groups[task],key=lambda e: e.sample.sample_id)
        rng.shuffle(examples)

        for shift in range(1,len(examples)):
            donors = examples[shift:]+examples[:shift]

            valid = all(a.sample.source.patient_id != b.sample.source.patient_id
                        and a.sample.image.sha256 != b.sample.image.sha256 for a,b in zip(examples,donors))

            if valid:
                pairs.extend(zip(examples,donors))
                break
        else:
            raise RuntimeError(f"No valid shuffle: {task}")
    assert len(pairs) == 600
    path = RESULTS / 'qwen_shuffled_test_v1.jsonl'

    spec = {
        'model_id': MODEL,'revision': REV,
        'condition': 'shuffled_image','seed': 42,'max_new_tokens': 128,
        'cohort_sha': sha(COHORTS / 'test.jsonl')
    }

    previous = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            assert r['run_spec'] == spec
            assert r['sample_id'] not in previous
            previous[r['sample_id']] = r

    print('resume',len(previous),'/600',flush=True)

    scored = []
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
                'prompt': prompt,'run_spec': spec
            }

            with path.open('a') as f:
                f.write(json.dumps(row) + '\n')

        parsed = mvp.parse_response(s.task.value,row['raw_response'])
        scored.append({
            **row,'model_id': MODEL,
            'condition': 'shuffled_image',
            'dataset': s.source.dataset.value,'split': 'test','task': s.task.value,
            'patient_id': s.source.patient_id,'record_id': s.source.record_id,
            'measure': s.answer.measure.value if s.answer.measure else None,
            'unit': s.answer.unit.value if s.answer.unit else None,
            'scores': mvp.score(e,parsed)
        })

        if i % 10 == 0:
            print(f'shuffled {i}/600',flush=True)

    scored_path = RESULTS / 'qwen_shuffled_test_v1.scored.jsonl'
    scored_path.write_text(''.join(json.dumps(r) + '\n' for r in scored))

    summarize(scored).to_csv(RESULTS / 'qwen_shuffled_test_v1_summary.csv',index=False)

    print('image control done',flush=True)

if __name__ == '__main__':
    main()
