"""Contract-v2 joins and agreement checks. Analysis never opens ECG images."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from ecgdata.contract import Sample,TASKS,VALUE_CHECKS
from ecgtrain import mvp,eval_diagnosis as dx
from ecgtrain._eval_shared import HASHES

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

class Report:
    def __init__(self,config_path,settings):
        self.base = config_path.resolve().parent
        self.settings = settings
        self.tables = {'integrity': [],'coverage': []}
        self.files = {}
        self.file(str(config_path.resolve()))

    def file(self,path):
        p = (self.base/path).resolve()
        if p.is_file() and str(p) not in self.files:
            self.files[str(p)] = sha(p)
        return p

    def add(self,table,**row):
        self.tables.setdefault(table,[]).append(row)

    def issue(self,model,sid,reason,**detail):
        self.add('integrity',model=model,sample_id=sid,reason=reason,**detail)

def jsonl(path):
    with path.open() as f:
        for i,line in enumerate(f,1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path}:{i}: invalid JSON") from exc

def manifest(report,path,split,family=None):
    path = report.file(path)
    if split not in ('test','val'):
        raise ValueError('Choose a single evaluation split')
    if family and sha(path) != HASHES[family][split]:
        raise ValueError(f"{family} {split} manifest differs from the independently pinned cohort")
    samples = {}
    for row in jsonl(path):
        s = Sample.model_validate(row)
        if (not s.sample_id or s.sample_id in samples or s.source.split.value != split
                or not s.source.patient_id or not s.source.record_id):
            raise ValueError(f"Duplicate ID, mixed split, or missing cluster identity: {s.sample_id}")
        samples[s.sample_id] = s
    if not samples:
        raise ValueError(f"Empty manifest: {path}")
    return samples

def index(report,model,path):
    rows = {}
    identities = {}
    for row in jsonl(report.file(path)):
        for k in ('model_id','condition','revision','adapter_sha','run_sha256','run_id'):
            for source in (row,row.get('run_spec',{})):
                if k in source:
                    identities.setdefault(k,set()).add(str(source[k]))
        sid = row['sample_id']
        if not isinstance(sid,str) or not sid:
            raise ValueError(f"Invalid sample ID in {path}")
        if sid in rows:
            report.issue(model,sid,'duplicate_prediction',file=str(path))
            rows[sid] = None
        else:
            rows[sid] = row
    mixed = {k:sorted(v) for k,v in identities.items() if len(v) > 1}
    if mixed:
        report.issue(model,"",'mixed_run_identity',fields=mixed,file=str(path))
        return dict.fromkeys(rows)
    return rows

def matches(a,b):
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys() == b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):
        return len(a) == len(b) and all(matches(x,y) for x,y in zip(a,b))
    if type(a) in (int,float) and type(b) in (int,float):
        return math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-10)
    return a == b

def check_fields(row,s,manifest_sha):
    expect = {'sample_id': s.sample_id,'patient_id': s.source.patient_id,'record_id': s.source.record_id,
              'task': s.task.value,'split': s.source.split.value,'dataset': s.source.dataset.value,
              'measure': s.answer.measure.value if s.answer.measure else None,
              'unit': s.answer.unit.value if s.answer.unit else None,
              'reference': s.answer.value,'reference_text': s.answer.text,
              'image_sha256': s.image.sha256,'sample_hash': hashlib.sha256(s.model_dump_json().encode()).hexdigest()}
    if s.task.value == 'diagnosis':
        expect['reference_labels'] = dx.reference_labels(s.answer.value,s.answer.text)
    for k,val in expect.items():
        if k in row and not matches(row[k],val):
            raise ValueError(f"mismatch:{k}")
    spec = row.get('run_spec',{})
    for k,val in [('split',s.source.split.value),('cohort_sha',manifest_sha)]:
        if k in spec and spec[k] != val:
            raise ValueError(f"mismatch:run_spec.{k}")

def check_reference(s):
    task = TASKS[s.task]
    answer = s.answer
    if (answer.type != task.answer_type or answer.unit not in task.units
            or not VALUE_CHECKS[answer.type](answer.value)
            or task.requires_measure and answer.measure is None
            or type(answer.value) in (int,float) and not math.isfinite(answer.value)):
        raise ValueError('invalid_reference:answer')
    if s.task.value in mvp.BOX | mvp.POINT:
        kind = 'point' if s.task.value in mvp.POINT else 'box'
        if not s.targets or s.targets[0].kind != kind:
            raise ValueError('invalid_reference:target_kind')
        target = s.targets[0]
        coords = target.xy_px if kind == 'point' else target.box_px
        if not all(math.isfinite(x) for x in coords):
            raise ValueError('invalid_reference:coordinates')
        if kind == 'box' and (coords[0] >= coords[2] or coords[1] >= coords[3]):
            raise ValueError('invalid_reference:degenerate_box')

def validate_parsed(task,parsed):
    """Validate typed statistical-prior predictions (no generated text exists)."""
    if parsed is None:
        return
    kind,value = parsed['kind'],parsed['value']
    if task in mvp.NUMERIC:
        ok = kind == 'number' and type(value) in (int,float) and math.isfinite(value)
    elif task in ('comparison','layout'):
        ok = kind == 'label' and isinstance(value,str) and mvp.parse_response(task,value) is not None
    else:
        key = {'box': 'bbox_2d','point': 'point_2d'}.get(kind)
        ok = key and mvp.parse_response(task,json.dumps({key: value})) is not None
    if not ok:
        raise ValueError('invalid_typed_prediction')

def predictions(report,model,spec,samples,manifest_sha,diagnosis=False):
    paths = {'predictions': spec} if isinstance(spec,str) else spec
    if not paths or set(paths)-{'predictions','raw','scored'}:
        raise ValueError(f"Invalid prediction inputs for {model}")
    inputs = [index(report,model,path) for path in paths.values()]
    for sid in sorted(set.union(*(set(x) for x in inputs))-samples.keys()):
        report.issue(model,sid,'foreign_prediction')
    out = {}
    evidence = Counter()
    for sid,s in samples.items():
        if not diagnosis and s.task.value not in mvp.SUPPORTED:
            report.issue(model,sid,'unsupported_task')
            continue
        try:
            check_reference(s)
        except ValueError as exc:
            report.issue(model,sid,str(exc))
            continue
        if any(sid not in inp for inp in inputs):
            report.issue(model,sid,'missing_prediction',missing_files=[
                str(path) for path,inp in zip(paths.values(),inputs) if sid not in inp])
            continue
        if any(inp[sid] is None for inp in inputs):
            continue
        try:
            row = {}
            for inp in inputs:
                incoming = inp[sid]
                check_fields(incoming,s,manifest_sha)
                if any(not matches(row[k],incoming[k]) for k in row.keys() & incoming.keys()):
                    raise ValueError('raw_scored_disagreement')
                row.update(incoming)
            text = row.get('raw_response')
            if text is not None and not isinstance(text,str):
                raise ValueError('bad_raw_response')
            if diagnosis:
                if not isinstance(text,str):
                    raise ValueError('missing_raw_response')
                ref = dx.reference_labels(s.answer.value,s.answer.text)
                parsed,scores = dx.score_row(text,ref)
            else:
                if text is None and 'parsed' not in row:
                    raise ValueError('missing_prediction_payload')
                parsed = mvp.parse_response(s.task.value,text) if text is not None else row['parsed']
                if text is None:
                    validate_parsed(s.task.value,parsed)
                scores = mvp.score(mvp.Example(s,Path(s.image.path)),parsed)
            for key,value in [('scores',scores),('parsed',parsed)]:
                if key in row and not matches(row[key],value):
                    raise ValueError('mismatch:' + key)
            evidence['sample_hash' if 'sample_hash' in row else
                     'stored_scores' if 'scores' in row else 'id_join_only'] += 1
            out[sid] = {'parsed': parsed,'scores': scores,'raw_response': text}
        except (KeyError,IndexError,TypeError,ValueError,OverflowError) as exc:
            report.issue(model,sid,str(exc))
    report.add('coverage',model=model,manifest_n=len(samples),retained=len(out),
               excluded=len(samples)-len(out),verification=dict(evidence))
    return out
