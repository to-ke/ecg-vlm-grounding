"""Qwen inference and recoverable raw prediction logs."""
import hashlib
import json
import time
from pathlib import Path
from PIL import Image
from .mvp import SUPPORTED,prompt_for,parse_response,score

def qwen_predict_image(processor,model,image,prompt,max_new_tokens=128):
    import torch
    if not isinstance(image,Image.Image):
        with Image.open(image) as im:
            image = im.convert('RGB')
    else:
        image = image.convert('RGB')
    messages = [{'role': 'user','content': [
        {'type': 'image','image': image},
        {'type': 'text','text': prompt}
    ]}]
    inputs = processor.apply_chat_template(
        messages,add_generation_prompt=True,tokenize=True,
        return_dict=True,return_tensors='pt',enable_thinking=False
    ).to(model.device)
    n = inputs['input_ids'].shape[1]
    model.eval()
    start = time.monotonic()
    with torch.inference_mode():
        output = model.generate(**inputs,do_sample=False,max_new_tokens=max_new_tokens)
    elapsed = time.monotonic()-start
    suffix = output[:,n:]
    grid = inputs.get('image_grid_thw')
    return {
        'raw_response': processor.batch_decode(suffix,skip_special_tokens=True)[0].strip(),
        'latency_seconds': elapsed,
        'prompt_tokens': int(n),
        'generated_tokens': int(suffix.shape[1]),
        'hit_token_limit': bool(suffix.shape[1] >= max_new_tokens),
        'image_grid_thw': grid.tolist() if grid is not None else None
    }

def sample_hash(e):
    return hashlib.sha256(e.sample.model_dump_json().encode()).hexdigest()

def run_qwen(processor,model,examples,output_path,model_meta,max_new_tokens=128):
    examples = list(examples)
    if not examples:
        raise ValueError('No examples selected')
    if any(e.sample.task.value not in SUPPORTED for e in examples):
        raise ValueError('Unsupported task selected')
    path = Path(output_path)
    path.parent.mkdir(parents=True,exist_ok=True)
    spec = {**model_meta,'max_new_tokens': max_new_tokens,
            'thinking': False,'do_sample': False,
            'coord_order': 'xy_norm1000','prompt_style': 'mvp_formatted'}
    # normalize JSON before comparing resume metadata
    spec = json.loads(json.dumps(spec,sort_keys=True))
    previous = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row['run_spec'] != spec:
                raise ValueError('Run settings changed; use a new output file')
            if row['sample_id'] in previous:
                raise ValueError('Duplicate prediction in existing log')
            previous[row['sample_id']] = row
    for e in examples:
        s = e.sample
        h = sample_hash(e)
        p = prompt_for(e)
        if s.sample_id in previous:
            old = previous[s.sample_id]
            if old['sample_hash'] != h or old['prompt'] != p:
                raise ValueError('Sample or prompt changed; use a new output file')
            continue
        prediction = qwen_predict_image(processor,model,e.image_path,p,max_new_tokens)
        row = {**prediction,'sample_id': s.sample_id,'sample_hash': h,'prompt': p,'run_spec': spec}
        with path.open('a') as f:
            f.write(json.dumps(row,allow_nan=False) + '\n')
        previous[s.sample_id] = row
        yield row

def score_qwen_log(output_path,examples):
    lookup = {e.sample.sample_id: e for e in examples}
    rows = []
    seen = set()
    for line in Path(output_path).read_text().splitlines():
        row = json.loads(line)
        sid = row['sample_id']
        if sid in seen:
            raise ValueError('Duplicate sample in log')
        seen.add(sid)
        e = lookup[sid]
        if sample_hash(e) != row['sample_hash'] or prompt_for(e) != row['prompt']:
            raise ValueError('Reference or prompt changed')
        s = e.sample
        spec = row['run_spec']
        pred = parse_response(s.task.value,row['raw_response'])
        rows.append({**row,'run_id': Path(output_path).stem,
                     'model_id': spec['model_id'],'condition': spec['condition'],
                     'task': s.task.value,'dataset': s.source.dataset.value,
                     'split': s.source.split.value,'record_id': s.source.record_id,
                     'patient_id': s.source.patient_id,
                     'measure': s.answer.measure.value if s.answer.measure else None,
                     'unit': s.answer.unit.value if s.answer.unit else None,
                     'parsed': pred,'scores': score(e,pred)})
    return rows
