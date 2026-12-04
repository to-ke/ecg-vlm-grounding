"""Contract-v2 MVP: load, prompt, parse and score (no model dependencies)."""
from dataclasses import dataclass
from pathlib import Path
import json
import math
import re
import numpy as np
from pipeline.contract import Sample,MEASURES

SUPPORTED = {'layout','count','rate','interval','amplitude','comparison','point_fiducial','localize_box','box_wave'}
NUMERIC = {'count','rate','interval','amplitude'}
POINT = {'point_fiducial'}
BOX = {'localize_box','box_wave'}
UNITS = {'count':'','rate':'bpm','interval':'ms','amplitude':'mV'}

@dataclass(frozen=True)
class Example:
    sample: Sample
    image_path: Path

def load_examples(path,split=None):
    """Read a JSONL file or directory recursively; resolve paths per file."""
    path = Path(path)
    files = sorted(path.rglob('*.jsonl')) if path.is_dir() else [path]
    if not files:
        raise ValueError(f'No JSONL files in {path}')
    examples,seen = [],set()
    for file in files:
        for n,line in enumerate(file.read_text().splitlines(),1):
            if not line.strip():
                continue
            try:
                s = Sample.model_validate_json(line)
            except Exception as exc:
                raise ValueError(f'{file}:{n}: invalid sample') from exc
            if s.sample_id in seen:
                raise ValueError(f'Duplicate sample ID: {s.sample_id}')
            seen.add(s.sample_id)
            image_path = (file.parent/s.image.path).resolve()
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            if split is None or s.source.split.value == split:
                examples.append(Example(s,image_path))
    return examples

def audit_splits(examples):
    """Within-dataset patient/record audit; external overlaps need separate mapping."""
    assignments = {}
    for e in examples:
        s = e.sample.source
        for field in ('patient_id','record_id'):
            key = (s.dataset.value,field,getattr(s,field))
            assignments.setdefault(key,set()).add(s.split.value)
    return {k: sorted(v) for k,v in assignments.items() if len(v) > 1}

def prompt_for(e):
    """Only use question and public task type; never reference answers or targets."""
    task = e.sample.task.value
    if task not in SUPPORTED:
        raise ValueError(f'Unsupported MVP task: {task}')
    if task in POINT:
        fmt = 'Return exactly one JSON array object: [{"point_2d": [x, y]}]. Coordinates are normalized 0 to 1000, x rightward and y downward, relative to the entire supplied image.'
    elif task in BOX:
        fmt = 'Return exactly one JSON array object: [{"bbox_2d": [xmin, ymin, xmax, ymax]}]. Use x,y order (NOT y,x), normalized 0 to 1000 relative to the entire supplied image.'
    elif task == 'count':
        fmt = 'Return only a nonnegative integer.'
    elif task in NUMERIC:
        fmt = f'Return only the final number followed by {UNITS[task]}.'
    elif task == 'comparison':
        fmt = 'Return only yes or no.'
    else:
        fmt = 'Return only the ECG lead name.'
    return e.sample.question.text + '\n\n'+fmt

def qwen_messages(e,training=False):
    """Use consistent formatted questions for SFT and inference."""
    q = prompt_for(e)
    result = [{'role':'user','content':[{'type':'image','image':str(e.image_path)},{'type':'text','text':q}]}]
    if training:
        result.append({'role':'assistant','content':[{'type':'text','text':e.sample.answer.text}]})
    return result

def _clean(text):
    text = (text or '').strip()
    m = re.fullmatch(r'```(?:json|text)?\s*\n?(.*?)\s*```',text,re.S|re.I)
    return m.group(1).strip() if m else text

def parse_response(task,text):
    """Return a typed prediction dict or None. No reference-dependent choices."""
    text = _clean(text)
    if not text or task not in SUPPORTED:
        return None
    last = text.splitlines()[-1].strip()
    if task in NUMERIC:
        if task == 'count':
            m = re.fullmatch(r'\d+',last)
            return {'kind':'number','value':int(last)} if m else None
        m = re.search(r'(?<![\w.])([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*'+re.escape(UNITS[task])+r'\s*[.]?$',last,re.I)
        if not m:
            return None
        # reject ambiguous lines with extra numbers
        if re.search(r'\d',last[:m.start()]):
            return None
        v = float(m.group(1))
        return {'kind':'number','value':v} if math.isfinite(v) else None
    if task == 'comparison':
        value = last.lower().rstrip('.')
        return {'kind':'label','value':value} if value in {'yes','no'} else None
    if task == 'layout':
        m = re.fullmatch(r'(?:lead\s+)?(III|II|I|aVR|aVL|aVF|V[1-6])[.]?',last,re.I)
        return {'kind':'label','value':m.group(1).upper()} if m else None
    try:
        obj = json.loads(text)
        if isinstance(obj,list) and len(obj) == 1:
            obj = obj[0]
        if not isinstance(obj,dict):
            return None
        keys = [k for k in ('point_2d','bbox_2d') if k in obj]
        if len(keys) != 1:
            return None
        key = keys[0]
        coords = obj[key]
        kind = 'point' if key == 'point_2d' else 'box'
        if not isinstance(coords,list) or len(coords) != (2 if kind == 'point' else 4):
            return None
        if not all(type(x) in (int,float) and math.isfinite(x) and 0 <= x <= 1000 for x in coords):
            return None
        if kind == 'box' and not (coords[0] < coords[2] and coords[1] < coords[3]):
            return None
        return {'kind':kind,'value':coords}
    except (ValueError,TypeError,OverflowError):
        return None

def normalized_to_pixels(coords,width,height):
    return [v*(width if i%2 == 0 else height)/1000 for i,v in enumerate(coords)]

def box_iou(a,b):
    inter = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union > 0 else 0.0

def _center(coords):
    return coords if len(coords) == 2 else [(coords[0]+coords[2])/2,(coords[1]+coords[3])/2]

def _inverse_point(point,render):
    p = np.linalg.solve(np.asarray(render.homography,dtype=float),np.array([*point,1.]))
    if not np.isfinite(p).all() or abs(p[2]) < 1e-12:
        raise ValueError('Invalid inverse homography mapping')
    return p[:2]/p[2]

def score(e,pred):
    """Per-sample scores. Continuous errors are None for invalid predictions."""
    s = e.sample
    task = s.task.value
    if task not in SUPPORTED:
        raise ValueError(f'Unsupported MVP task: {task}')
    out = {'valid':pred is not None,'format_valid':pred is not None}
    if task in NUMERIC:
        v = pred['value'] if pred is not None else None
        err = abs(v-float(s.answer.value)) if v is not None else None
        out['abs_error'] = err
        if task == 'count':
            out.update(exact=err == 0,within_1=err is not None and err <= 1)
        if task in {'interval','amplitude'}:
            tol = 20 if task == 'interval' else .05
            out['within_tolerance'] = err is not None and (err <= tol or math.isclose(err,tol,abs_tol=1e-12))
            cutoffs = MEASURES[s.answer.measure].cutoffs
            for c in cutoffs:
                out[f'cutoff_{c:g}'] = v is not None and ((v >= c) == (float(s.answer.value) >= c))
            if cutoffs:
                out['all_cutoffs'] = all(out[f'cutoff_{c:g}'] for c in cutoffs)
        return out
    if task in {'comparison','layout'}:
        out['exact'] = pred is not None and str(pred['value']).upper() == str(s.answer.value).upper()
        return out
    target = s.targets[0]
    expected = 'point' if task in POINT else 'box'
    out['format_valid'] = pred is not None and pred['kind'] == expected
    out['center_error_px'] = None
    if task in BOX:
        out['iou'] = 0.0
    if task in POINT:
        out.update(timing_error_ms=None,voltage_error_mv=None)
    if pred is None:
        return out
    coords = normalized_to_pixels(pred['value'],s.image.width_px,s.image.height_px)
    truth = target.xy_px if target.kind == 'point' else target.box_px
    pc,tc = _center(coords),_center(truth)
    out['center_error_px'] = math.dist(pc,tc)
    if task in BOX and pred['kind'] == 'box':
        out['iou'] = box_iou(coords,truth)
    if task in POINT and s.render is not None and target.panel is not None:
        p = s.render.panels[target.panel]
        delta = np.abs(_inverse_point(pc,s.render)-_inverse_point(tc,s.render))
        out['timing_error_ms'] = float(delta[0]/p.px_per_s*1000)
        out['voltage_error_mv'] = float(delta[1]/p.px_per_mv)
    return out
