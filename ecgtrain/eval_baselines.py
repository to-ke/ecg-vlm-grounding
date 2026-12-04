"""Question-only statistical prior and original Gemini Flash perception baseline."""
import argparse
from collections import Counter,defaultdict
import gzip
import hashlib
import json
import mimetypes
from pathlib import Path
import time

import numpy as np

from ecgtrain import mvp
from ecgtrain._eval_shared import HASHES,save_json,save_rows,locked
from ecgtrain.baselines import summarize
from ecgtrain.inference import sample_hash,score_qwen_log

TRAIN_POOL = 'adfe68b3c8641240c3c52e043bd050ad9b91ad65fa694122ea92d72988242e00'
FLASH = dict(model_id='gemini-3.8-flash',condition='zero_shot',thinking_level='low',
             max_output_tokens=2048,temperature='provider_default',media_resolution='provider_default',
             prompt_style='mvp_formatted',coord_order='xy_norm1000')

def question_key(task,text):
    return task,' '.join(text.lower().split())

def fit_training_pool(path):
    groups = defaultdict(list)
    tasks,invalid = Counter(),Counter()
    digest = hashlib.sha256()
    count = 0
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path,'rb') as stream:
        for line in stream:
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            if row['source']['split'] != 'train':
                raise ValueError('Nontraining example in prior fit')
            count += 1
            task = row['task']
            if task not in mvp.SUPPORTED:
                continue
            parsed = mvp.parse_response(task,row['answer']['text'])
            if parsed is None:
                invalid[task] += 1
                continue
            tasks[task] += 1
            groups[question_key(task,row['question']['text'])].append(parsed)
    if digest.hexdigest() != TRAIN_POOL or count != 543550:
        raise ValueError('Training pool differs from the original fit')
    priors = []
    for key,items in groups.items():
        kind = items[0]['kind']
        if any(p['kind'] != kind for p in items):
            raise ValueError(f"Mixed answers for {key}")
        values = [p['value'] for p in items]
        value = (Counter(values).most_common(1)[0][0] if kind == 'label' or key[0] == 'count'
                 else np.median(values,axis=0).tolist())
        priors.append(dict(key=list(key),prediction=dict(kind=kind,value=value)))
    return dict(model='question_only_statistical_prior',training_manifest_sha256=digest.hexdigest(),
                training_rows=count,valid_training_rows=sum(tasks.values()),invalid_training_rows=dict(invalid),
                task_counts=dict(tasks),priors=priors)

def prior_predictions(artifact,examples):
    table = {tuple(p['key']): p['prediction'] for p in artifact['priors']}
    for example in examples:
        s = example.sample
        pred = table.get(question_key(s.task.value,s.question.text))
        yield dict(sample_id=s.sample_id,model_id='statistical_prior',condition='question_only',
                   task=s.task.value,dataset=s.source.dataset.value,split=s.source.split.value,
                   patient_id=s.source.patient_id,record_id=s.source.record_id,
                   measure=s.answer.measure.value if s.answer.measure else None,
                   unit=s.answer.unit.value if s.answer.unit else None,parsed=pred,scores=mvp.score(example,pred))

def flash_predictions(examples,path):
    lookup = {e.sample.sample_id: e for e in examples}
    seen = set()
    if path.exists():
        with path.open() as previous:
            for line in previous:
                row = json.loads(line)
                sid = row['sample_id']
                if (sid in seen or sid not in lookup or row['run_spec'] != FLASH
                        or row['sample_hash'] != sample_hash(lookup[sid])
                        or row['prompt'] != mvp.prompt_for(lookup[sid])):
                    raise ValueError('Flash journal differs from requested cohort or generation settings')
                seen.add(sid)
    missing = [e for sid,e in lookup.items() if sid not in seen]
    if missing:
        from google import genai
        from google.genai import types
        client = genai.Client()
        config = types.GenerateContentConfig(max_output_tokens=2048,
                                            thinking_config=types.ThinkingConfig(thinking_level='low'))
        with path.open('a') as stream:
            for e in missing:
                image = e.image_path.read_bytes()
                if hashlib.sha256(image).hexdigest() != e.sample.image.sha256:
                    raise ValueError('Changed source image')
                part = types.Part.from_bytes(data=image,mime_type=mimetypes.guess_type(str(e.image_path))[0] or 'image/png')
                prompt = mvp.prompt_for(e)
                start = time.monotonic()
                resp = client.models.generate_content(model=FLASH['model_id'],contents=[part,prompt],config=config)
                row = dict(sample_id=e.sample.sample_id,sample_hash=sample_hash(e),prompt=prompt,run_spec=FLASH,
                           raw_response=resp.text or "",latency_seconds=time.monotonic()-start,
                           returned_model_version=getattr(resp,'model_version',None),
                           finish_reasons=[str(c.finish_reason) for c in (resp.candidates or [])],
                           usage=resp.usage_metadata.model_dump(mode='json') if resp.usage_metadata else None)
                stream.write(json.dumps(row,allow_nan=False) + '\n')
                stream.flush()
    return score_qwen_log(path,examples)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',choices=('prior','flash'),required=True)
    parser.add_argument('--cohorts',type=Path,required=True)
    parser.add_argument('--train-pool',type=Path,help='Full perception training pool for the prior')
    parser.add_argument('--split',choices=('val','test'),default='val')
    parser.add_argument('--out',type=Path,required=True)
    a = parser.parse_args()
    if a.baseline == 'prior' and not a.train_pool:
        parser.error('--baseline prior requires --train-pool')
    path = a.cohorts / f"{a.split}.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES['perception'][a.split]:
        raise ValueError('Unexpected evaluation manifest')
    examples = mvp.load_examples(path,split=a.split)
    if a.baseline == 'flash' and a.split == 'val':
        first = {}
        for e in examples:
            first.setdefault(e.sample.task.value,e)
        examples = list(first.values())
    out = a.out/a.baseline/a.split
    out.mkdir(parents=True,exist_ok=True)
    with locked(out):
        if a.baseline == 'prior':
            artifact = fit_training_pool(a.train_pool)
            save_json(out / 'statistical_priors.json',artifact)
            rows = list(prior_predictions(artifact,examples))
        else:
            rows = flash_predictions(examples,out / 'raw.jsonl')
        save_rows(out / 'scored.jsonl',rows)
        summarize(rows).to_csv(out / 'summary.csv',index=False)

if __name__ == '__main__':
    main()
