"""Split isolation, model identity and crash-safe outputs for the locked evaluations."""
import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import gc
import hashlib
from importlib.metadata import PackageNotFoundError,version
import json
import math
import os
from pathlib import Path
import platform
import tempfile

MODEL = 'Qwen/Qwen3.5-4B'
REVISION = '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'
SIZES = {'train': 16000,'val': 180,'test': 900}
TASKS = ('layout','comparison','interval','amplitude','count','rate',
         'point_fiducial','box_wave','localize_box')
HASHES = {
    'perception': {
        'val': 'ff0ab05ba92596b81b90622b4947b3d682d12b08cb3a61589771a6e3f70c5c77',
        'test': '35075f971828d834d34709615a531a81b318b185f83e4a1936ceb73ba83293ef',
    },
    'diagnosis': {
        'train': '4357d74b5a8b8774ff338ec2d7dd7e10263e111aa3ae2a12da15e3f7f8cd3620',
        'val': 'f3ee14f9ea46e58374392009d6f0c5d9c2b80d2b34d6ed31d2a370bee4320d37',
        'test': '2ed23d708423e6e875060ad192f29ae598857da652a66df726b97a5c020e50a6',
    },
}

def digest(data):
    return hashlib.sha256(data).hexdigest()

def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def encoded(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False)

def read_json(path):
    return json.loads(path.read_bytes())

def publish(path,data):
    """Publish a complete immutable file, or verify an identical prior publication."""
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing output differs: {path}. Use a fresh output directory.")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.pending-',delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.link(tmp,path)
        finally:
            tmp.unlink(missing_ok=True)

def save_json(path,obj):
    publish(path,(encoded(obj) + '\n').encode())

def save_rows(path,rows):
    publish(path,"".join(encoded(r) + '\n' for r in rows).encode())

@contextmanager
def locked(directory):
    directory.mkdir(parents=True,exist_ok=True)
    with (directory / '.evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield

def cohort(directory,family,split,audit):
    """Open just this manifest. Parse the same bytes that passed the independent pin."""
    pin = HASHES[family][split]
    info = audit['cohorts'][split]
    data = (directory / f"{split}.jsonl").read_bytes()
    if info['sha256'] != pin or digest(data) != pin:
        raise ValueError(f"{family} {split} cohort checksum mismatch")
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    n = SIZES[split]
    if len(rows) != n or info['n'] != n or len({r['sample_id'] for r in rows}) != n:
        raise ValueError(f"{split}: incorrect count or duplicate sample ID")
    tasks = ('diagnosis',) if family == 'diagnosis' else TASKS
    expected = {t: n//len(tasks) for t in tasks}
    if Counter(r['task'] for r in rows) != expected or info['tasks'] != expected:
        raise ValueError(f"{split}: unexpected task allocation")
    folds = {'train': range(1,9),'val': (9,),'test': (10,)}
    for row in rows:
        src = row['source']
        if (row['contract_version'] != 2 or src['dataset'] != 'ptbxl'
                or src['split'] != split or src['strat_fold'] not in folds[split]
                or not src['record_id'] or not src['patient_id'] or not row['sample_id']):
            raise ValueError(f"Incorrect source for {row['sample_id']} in {split}")
    return rows

def examples_for(rows,directory,check_images=True):
    from ecgdata.contract import Sample
    from ecgtrain.mvp import Example

    examples = []
    checked = {}
    for row in rows:
        sample = Sample.model_validate(row)
        path = (directory/sample.image.path).resolve()
        if check_images:
            if path not in checked:
                checked[path] = file_sha(path)
            if checked[path] != sample.image.sha256:
                raise ValueError(f"Image checksum mismatch for {sample.sample_id}")
        examples.append(Example(sample,path))
    return examples

def adapter_identity(path):
    path = path.resolve(strict=True)
    config = read_json(path / 'adapter_config.json')
    if (config.get('base_model_name_or_path') != MODEL or config.get('peft_type') != 'LORA'
            or config.get('revision') not in (None,REVISION)):
        raise ValueError(f"Incompatible adapter: {path}")
    identity = {'path': str(path),'weights_sha256': file_sha(path / 'adapter_model.safetensors'),
                'config_sha256': file_sha(path / 'adapter_config.json')}
    state = path / 'state.json'
    if state.exists():
        meta = read_json(state)
        if (meta['config']['model'],meta['config']['revision']) != (MODEL,REVISION):
            raise ValueError(f"Checkpoint base revision mismatch: {path}")
        identity.update(step=meta['step'],examples_seen=meta['examples_seen'],state_sha256=file_sha(state))
    return identity

def shortlist(run):
    """Two best distinct periodic-loss steps and final step. Ties favor earlier steps."""
    losses = [json.loads(line) for line in (run / 'val_log.jsonl').read_text().splitlines()]
    if not losses or any(not math.isfinite(r['loss']) for r in losses):
        raise ValueError('Invalid validation loss history')
    steps = list(dict.fromkeys(r['step'] for r in sorted(losses,key=lambda r: (r['loss'],r['step']))))
    final = read_json(run / 'summary.json')['steps']
    return [run / f"step_{step:06d}" for step in dict.fromkeys([*steps[:2],final])]

def arguments(family):
    parser = argparse.ArgumentParser(description=f"Locked WaveGround {family} evaluation")
    parser.add_argument('--cohorts',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True,help='Dedicated evaluation output root')
    parser.add_argument('--split',choices=['val','test'],default='val')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--adapter',type=Path,action='append',help='Validation candidate (repeatable)')
    mode.add_argument('--run',type=Path,help='Shortlist from a finished training run')
    mode.add_argument('--selected',type=Path,help='Validation selection.json for held-out testing')
    mode.add_argument('--pretrained',action='store_true',help='Pinned base model (default)')
    if family == 'diagnosis':
        mode.add_argument('--prior',choices=['modal-set','marginal-top-k'])
    return parser

def validation_winner(results):
    if not results or any(r['n'] != SIZES['val'] or not r['adapter']
                          or not 0 <= r['selection_score'] <= 1
                          or not 0 <= r['format_validity'] <= 1 for r in results):
        raise ValueError('Incomplete or invalid validation candidate results')
    return min(results,key=lambda r: (-r['selection_score'],-r['format_validity'],
               r['adapter'].get('step',math.inf),r['adapter']['path']))['adapter']

def candidates(args,family):
    if args.selected:
        if args.split != 'test':
            raise ValueError('--selected is for explicit --split test only')
        receipt = read_json(args.selected)
        if (receipt['family'] != family or receipt['split'] != 'val'
                or receipt['cohort_sha256'] != HASHES[family]['val'] or receipt['n'] != SIZES['val']):
            raise ValueError('Invalid validation selection file')
        selected = receipt['selected']
        if selected != validation_winner(receipt['candidates']):
            raise ValueError('Selected adapter differs from validation ranking')
        verified = adapter_identity(Path(selected['path']))
        if verified != selected:
            raise ValueError('Selected adapter identity changed')
        return [verified]
    if args.split == 'test' and (args.adapter or args.run):
        raise ValueError('Testing an adapter requires --selected from full validation')
    paths = shortlist(args.run) if args.run else args.adapter
    identities = [adapter_identity(p) for p in paths] if paths else [None]
    keys = [(i['weights_sha256'],i['config_sha256']) for i in identities if i]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate candidate adapter contents')
    return identities

def qwen_predictor(identity):
    import torch
    from transformers import AutoModelForImageTextToText,AutoProcessor
    from peft import PeftModel
    from ecgtrain.train_lora import MODEL as production_model,REV
    from ecgtrain.eval_fastpatch import optimize_vision
    from ecgtrain.inference import qwen_predict_image

    if (MODEL,REVISION) != (production_model,REV) or not __debug__:
        raise RuntimeError('Production model pin or vision assertion settings differ')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Qwen inference requires a BF16-capable CUDA GPU')
    # release the previous vision patch before loading another 4B model
    gc.collect()
    torch.cuda.empty_cache()
    opts = {'revision': REVISION,'local_files_only': True}
    processor = AutoProcessor.from_pretrained(MODEL,**opts)
    model = AutoModelForImageTextToText.from_pretrained(MODEL,dtype=torch.bfloat16,device_map={"": 0},**opts)
    if identity:
        model = PeftModel.from_pretrained(model,identity['path'],is_trainable=False)
        if adapter_identity(Path(identity['path'])) != identity:
            raise ValueError('Adapter changed during model load')
    model.requires_grad_(False)
    model.eval()
    optimize_vision(model)

    def predict(example,prompt):
        return qwen_predict_image(processor,model,example.image_path,prompt,max_new_tokens=128)
    return predict

def code_identity(family,prior):
    names = ['_eval_shared','eval_checkpoint' if family == 'perception' else 'eval_diagnosis','mvp']
    if not prior:
        names.extend(['train_lora','train_fastpatch','inference','eval_fastpatch','vision_patch'])
    if family == 'diagnosis' and not prior:
        names.append('train_diagnosis')
    if family == 'perception':
        names.append('baselines')
    return {name: file_sha(Path(__file__).with_name(f"{name}.py")) for name in names}

def run_spec(family,split,identity,prior,extra):
    condition = prior or ('lora' if identity else 'zero_shot')
    versions = {'python': platform.python_version()}
    for name in ('torch','transformers','peft','pydantic','numpy','pandas','pillow'):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return {'family': family,'split': split,'cohort_sha256': HASHES[family][split],
            'n': SIZES[split],'condition': condition,'adapter': identity,
            'model_id': 'train_prior' if prior else MODEL,'revision': None if prior else REVISION,
            'generation': None if prior else {
                'max_new_tokens': 128,'do_sample': False,'thinking': False,
                'dtype': 'bfloat16','resolution': 'processor_default_full',
                'vision_implementation': 'linear_patch_v1'},
            'code_sha256': code_identity(family,prior),'software': versions,**extra}

def collect(directory,examples,spec,prompt_for,make_predictor):
    """Per-row atomic commits. Recheck every saved row before loading a model."""
    directory.mkdir(parents=True,exist_ok=True)
    save_json(directory / 'config.json',spec)
    journal = directory / 'raw_parts'
    journal.mkdir(exist_ok=True)
    expected = {f"{i:04d}.json" for i in range(len(examples))}
    if any(p.name not in expected for p in journal.glob('*.json')):
        raise ValueError('Foreign prediction in raw_parts')
    if (directory / 'raw.jsonl').exists() and any(not (journal/name).is_file() for name in expected):
        raise ValueError('Completed raw log has missing journal rows')
    run_hash = digest(encoded(spec).encode())
    records = []
    for i,e in enumerate(examples):
        s = e.sample
        context = {'sample_id': s.sample_id,'sample_hash': digest(s.model_dump_json().encode()),
                   'image_sha256': s.image.sha256,'prompt': prompt_for(e),'task': s.task.value,
                   'patient_id': s.source.patient_id,'record_id': s.source.record_id,
                   'dataset': s.source.dataset.value,'split': s.source.split.value,
                   'run_sha256': run_hash}
        path = journal / f"{i:04d}.json"
        pred = None
        if path.exists():
            entry = read_json(path)
            pred = entry['prediction']
            if (entry['context'] != context or digest(encoded(pred).encode()) != entry['prediction_sha256']
                    or not isinstance(pred.get('raw_response'),str)):
                raise ValueError(f"Saved prediction mismatch: {path}")
        records.append((path,context,pred))
    predictor = None
    rows = []
    for i,(e,(path,context,pred)) in enumerate(zip(examples,records),1):
        if pred is None:
            if predictor is None:
                predictor = make_predictor()
            pred = predictor(e,context['prompt'])
            if not isinstance(pred.get('raw_response'),str):
                raise ValueError('Backend returned no response string')
            save_json(path,{'context': context,'prediction': pred,
                             'prediction_sha256': digest(encoded(pred).encode())})
            if i == 1 or i % 20 == 0:
                print(f"{spec['condition']} {spec['split']} {i}/{len(records)}",flush=True)
        rows.append({**pred,**context,'model_id': spec['model_id'],'condition': spec['condition']})
    save_rows(directory / 'raw.jsonl',rows)
    return rows

def run(args,family,setup,score):
    identities = candidates(args,family)
    prior = getattr(args,'prior',None)
    audit = read_json(args.cohorts / 'audit.json')
    rows = cohort(args.cohorts,family,args.split,audit)
    examples = examples_for(rows,args.cohorts,check_images=not prior)
    prompt,extra,prior_factory = setup(args,audit,examples)
    root = args.out/family/args.split
    with locked(root):
        # lock candidates before generation so resume uses the same set
        save_json(root / 'plan.json',{'candidates': identities,'prior': prior})
        results = []
        for identity in identities:
            spec = run_spec(family,args.split,identity,prior,
                            {**extra,'cohort_directory': str(args.cohorts.resolve())})
            name = spec['condition']
            if identity:
                name = 'adapter-' + identity['weights_sha256'][:16] + '-' + identity['config_sha256'][:8]
            directory = root/name
            raw = collect(directory,examples,spec,prompt,prior_factory or (lambda: qwen_predictor(identity)))
            metrics = score(directory,raw,examples)
            save_json(directory / 'metrics.json',metrics)
            results.append({'adapter': identity,'directory': name,'n': len(raw),
                            'selection_score': metrics['selection_score'],
                            'format_validity': metrics['format_validity']})
        if args.split == 'val' and all(identities):
            save_json(root / 'selection.json',{'family': family,'split': 'val',
                      'cohort_sha256': HASHES[family]['val'],'n': len(examples),
                      'candidates': results,'selected': validation_winner(results)})
        print('done',family,args.split,root,flush=True)
