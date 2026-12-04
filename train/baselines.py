"""Gemini backend, simple train-only priors, resumable prediction logging."""
from collections import defaultdict,Counter
from pathlib import Path
import hashlib
import json
import mimetypes
import time
import numpy as np
from .mvp import NUMERIC,POINT,BOX,prompt_for,parse_response,score,SUPPORTED

def _prior_key(e):
    s = e.sample
    # use the question text for spatial priors to avoid eval target leakage
    if s.task.value in POINT | BOX:
        return s.task.value,s.question.text.strip().lower()
    # key by task & measure, independent of the numeric answer
    return s.task.value,s.answer.measure.value if s.answer.measure else None,s.question.template_id

def fit_priors(train):
    groups = defaultdict(list)
    for e in train:
        s = e.sample
        if s.source.split.value != 'train':
            raise ValueError('Priors must be fitted on train only')
        if s.task.value in SUPPORTED:
            p = parse_response(s.task.value,s.answer.text)
            if s.task.value in NUMERIC:
                p = {'kind':'number','value':s.answer.value}
            elif s.task.value in {'layout','comparison'}:
                p = {'kind':'label','value':s.answer.value}
            if p is not None:
                groups[_prior_key(e)].append(p)
    priors = {}
    for k,ps in groups.items():
        kind = ps[0]['kind']
        values = [p['value'] for p in ps]
        if kind == 'label' or k[0] == 'count':
            v = Counter(values).most_common(1)[0][0]
        else:
            v = np.median(values,axis=0).tolist()
        priors[k] = {'kind':kind,'value':v}
    return priors

def predict_prior(priors,e):
    return priors.get(_prior_key(e))

def gemini_predict(client,model_id,e,demonstration=None,question_only=False,thinking_level='low'):
    from google.genai import types
    def image_part(ex):
        path = ex.image_path
        return types.Part.from_bytes(data=path.read_bytes(),mime_type=mimetypes.guess_type(str(path))[0] or 'image/png')
    if demonstration is not None:
        a,b = demonstration.sample,e.sample
        if a.source.split.value not in {'train','val'} or a.task != b.task:
            raise ValueError('Demonstration must be train/val and same task')
        if a.source.dataset == b.source.dataset and (a.source.patient_id == b.source.patient_id or a.source.record_id == b.source.record_id):
            raise ValueError('Demonstration overlaps evaluation patient/record')
    contents = []
    if demonstration is not None:
        contents.extend(['Solved example:',image_part(demonstration),prompt_for(demonstration),'Correct answer: '+demonstration.sample.answer.text,'Now answer the new question:'])
    if not question_only:
        contents.append(image_part(e))
    contents.append(prompt_for(e))
    kwargs = {'temperature':0,'max_output_tokens':2048}
    if thinking_level is not None:
        kwargs['thinking_config'] = types.ThinkingConfig(thinking_level=thinking_level)
    t = time.monotonic()
    response = client.models.generate_content(model=model_id,contents=contents,config=types.GenerateContentConfig(**kwargs))
    usage = response.usage_metadata
    return {'raw_response':response.text or '','latency_seconds':time.monotonic()-t,
        'usage':usage.model_dump(mode='json') if usage else None,
        'returned_model_version':getattr(response,'model_version',None)}

def run_gemini(client,model_id,examples,output_path,condition='zero_shot',demos=None,thinking_level='low'):
    """Append after each successful call. Restart with identical settings to resume."""
    if condition not in {'zero_shot','one_shot','question_only'}:
        raise ValueError(condition)
    path = Path(output_path)
    path.parent.mkdir(parents=True,exist_ok=True)
    seen = set()
    if path.exists():
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                seen.add(row['run_key'])
    for e in examples:
        s = e.sample
        demo = (demos or {}).get(s.task.value) if condition == 'one_shot' else None
        if condition == 'one_shot' and demo is None:
            raise ValueError(f'Missing demonstration for {s.task.value}')
        run_spec = {'model_id':model_id,'condition':condition,'sample_id':s.sample_id,
            'image_sha256':s.image.sha256,'sample_hash':hashlib.sha256(s.model_dump_json().encode()).hexdigest(),
            'prompt':prompt_for(e),'thinking_level':thinking_level,
            'temperature':0,'max_output_tokens':2048,'demo_id':demo.sample.sample_id if demo else None,
            'demo_hash':hashlib.sha256(demo.sample.model_dump_json().encode()).hexdigest() if demo else None}
        key = hashlib.sha256(json.dumps(run_spec,sort_keys=True).encode()).hexdigest()
        if key in seen:
            continue
        # retain successful rows if an API request fails
        result = gemini_predict(client,model_id,e,demo,condition == 'question_only',thinking_level)
        pred = parse_response(s.task.value,result['raw_response'])
        row = {**run_spec,**result,'run_key':key,'task':s.task.value,
            'measure':s.answer.measure.value if s.answer.measure else None,
            'unit':s.answer.unit.value if s.answer.unit else None,
            'dataset':s.source.dataset.value,'record_id':s.source.record_id,
            'patient_id':s.source.patient_id,'split':s.source.split.value,
            'parsed':pred,'scores':score(e,pred)}
        with path.open('a') as f:
            f.write(json.dumps(row,allow_nan=False)+'\n')
        seen.add(key)
        yield row

def prior_rows(priors,examples):
    for e in examples:
        s = e.sample
        p = predict_prior(priors,e)
        yield {'sample_id':s.sample_id,'model_id':'train_prior',
            'condition':'statistical','task':s.task.value,'measure':s.answer.measure.value if s.answer.measure else None,
            'unit':s.answer.unit.value if s.answer.unit else None,
            'dataset':s.source.dataset.value,'record_id':s.source.record_id,
            'patient_id':s.source.patient_id,'split':s.source.split.value,
            'parsed':p,'scores':score(e,p)}

def summarize(rows):
    """Report counts and metric-specific denominators by task and measure."""
    import pandas as pd
    buckets = defaultdict(list)
    for r in rows:
        key = (r['model_id'],r['condition'],r['dataset'],r['split'],r['task'],r.get('measure'),r.get('unit'))
        buckets[key].append(r['scores'])
    result = []
    for key,scores in buckets.items():
        base = dict(zip(['model_id','condition','dataset','split','task','measure','unit'],key))
        for metric in sorted(set().union(*(s.keys() for s in scores))):
            vals = [s[metric] for s in scores if s.get(metric) is not None]
            result.append({**base,'metric':metric,'mean':float(np.mean(vals)) if vals else None,'n_scored':len(vals),'n_total':len(scores)})
    return pd.DataFrame(result)
