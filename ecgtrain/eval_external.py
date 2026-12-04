"""External zero-shot / adapter evaluation on frozen manifests."""
import argparse,collections,csv,hashlib,json,math
from pathlib import Path
import torch
from ecgtrain.vision_patch import optimize_vision as optimize
from ecgdata.contract import Sample
from ecgtrain import mvp
from ecgtrain.inference import run_qwen,score_qwen_log
from ecgtrain.baselines import summarize
WORK = Path(__file__).resolve().parents[1]
MODEL = 'Qwen/Qwen3.5-4B'
REV = '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'
FROZEN = {'counterfactual': (339,'b1905c6f177dc8ec7c01dcbdd3fa4ba666fc461a88fda4ebe40909c3f51cb3a7'),
    'ludb': (1985,'ab0e27c522ef8fdc9b7c60c55f7cd0266840e04c0e29e9ecbfc90c89cf9701b2'),
    'crops': (980,'26520a4c773fa1699a27ffb5717349daf1186178b14ab590af95b35eef197ace'),
    'real': (14700,'09324ee2d6966dff1df9ac21846c2dcd59174a482b181d7a9731ad46f062deeb')}

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def load_set(name,root):
    path = root/name / 'samples.jsonl'
    n,h = FROZEN[name]
    assert sha(path) == h,(name,'manifest hash')
    rows = []
    excluded = []
    ids = set()
    checked = {}
    total = 0
    for line in path.open():
        if not line.strip():
            continue
        s = Sample.model_validate_json(line)
        total += 1
        assert s.source.split.value == 'test' and s.sample_id not in ids
        ids.add(s.sample_id)
        if s.task.value not in mvp.SUPPORTED:
            excluded.append((s.sample_id,'unsupported_task',s.task.value))
            continue
        if mvp.parse_response(s.task.value,s.answer.text) is None:
            excluded.append((s.sample_id,'unparseable_reference',s.task.value))
            continue
        image = (path.parent/s.image.path).resolve()
        assert image.is_file(),image
        if image not in checked:
            checked[image] = sha(image)
        assert checked[image] == s.image.sha256,image
        rows.append(mvp.Example(s,image))
    assert total == n and rows
    print(name,'eligible',len(rows),'excluded',collections.Counter((x[1],x[2]) for x in excluded),flush=True)
    return rows,excluded

def run_set(processor,model,examples,out,spec):
    out.parent.mkdir(parents=True,exist_ok=True)
    existing = sum(1 for l in out.open() if l.strip()) if out.exists() else 0
    import time
    t = time.monotonic()
    for i,_ in enumerate(run_qwen(processor,model,examples,out,spec,max_new_tokens=128),1):
        if i == 1 or (existing+i) % 50 == 0:
            print(out.stem,existing+i,'/',len(examples),'sec/ex',round((time.monotonic()-t)/i,2),flush=True)
    rows = score_qwen_log(out,examples)
    assert len(rows) == len(examples)
    out.with_suffix('.scored.jsonl').write_text(''.join(json.dumps(r,allow_nan=False) + '\n' for r in rows))
    summarize(rows).to_csv(out.with_name(out.stem + '_summary.csv'),index=False)
    print('scored',out,len(rows),flush=True)
    return rows

def paired_clean(real,root,out,work=WORK):
    pairs = {r['real_sample_id']: r['synthetic_sample_id'] for r in csv.DictReader((root / 'real/pairs.csv').open())}
    assert len(pairs) == FROZEN['real'][0]
    candidates = [p for p in (work / 'data/pools').rglob('perception.jsonl') if p.parent.name == 'test']
    assert len(candidates) == 1,candidates
    manifest = candidates[0]
    assert sha(manifest) == '252fa2153ec34b50c08133a6c9f687c7b744ae0c7005a0af34b24122b32563c9'
    wanted = {pairs[e.sample.sample_id] for e in real}
    lookup = {}
    for line in manifest.open():
        r = json.loads(line)
        if r['sample_id'] in wanted:
            lookup[r['sample_id']] = Sample.model_validate(r)
    index = collections.defaultdict(list)
    for p in (work / 'data/extracted').rglob('*'):
        if p.is_file() and p.suffix.lower() in {'.png','.jpg','.jpeg'}:
            index[p.name].append(p)
    cache = {}
    clean = {}
    matched = []
    reasons = collections.Counter()
    for e in real:
        s = e.sample
        sid = pairs[s.sample_id]
        c = lookup.get(sid)
        if c is None:
            reasons['missing_clean_sample'] += 1
            continue
        if c.task != s.task or c.question.text != s.question.text or c.answer.value != s.answer.value or c.answer.unit != s.answer.unit or c.answer.measure != s.answer.measure:
            reasons['question_or_reference_differs'] += 1
            continue
        assert c.source.split.value == 'test' and c.source.patient_id == s.source.patient_id
        k = (Path(c.image.path).name,c.image.sha256)
        if k not in cache:
            found = [p for p in index[k[0]] if sha(p) == k[1]]
            assert found,k
            cache[k] = sorted(found)[0].resolve()
        clean[sid] = mvp.Example(c,cache[k])
        matched.append((s.sample_id,sid))
    with (out / 'real_matched_pairs.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['real_sample_id','synthetic_sample_id'])
        w.writerows(matched)
    print('clean',len(clean),'pairs',len(matched),'excluded',dict(reasons),flush=True)
    return [clean[k] for k in sorted(clean)]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sets',nargs='+',choices=FROZEN,required=True)
    p.add_argument('--root',type=Path,default=WORK / 'data/extended_staging/test_sets')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--adapter',type=Path)
    p.add_argument('--paired-clean',action='store_true')
    p.add_argument('--work',type=Path,default=WORK)
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    from transformers import AutoProcessor,AutoModelForImageTextToText
    from peft import PeftModel
    processor = AutoProcessor.from_pretrained(MODEL,revision=REV,local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(MODEL,revision=REV,dtype=torch.bfloat16,device_map={'': 0},local_files_only=True)
    spec = {'model_id': MODEL,'revision': REV,'condition': 'zero_shot','vision_implementation': 'linear_patch_v1','dtype': 'bfloat16'}
    if a.adapter:
        model = PeftModel.from_pretrained(model,str(a.adapter))
        spec.update(condition='lora',adapter_sha=sha(a.adapter / 'adapter_model.safetensors'))
    model.requires_grad_(False)
    model.eval()
    optimize(model)
    for name in a.sets:
        examples,excluded = load_set(name,a.root)
        (a.out / f'{name}_excluded.json').write_text(json.dumps(excluded,indent=2))
        run_set(processor,model,examples,a.out / f'{name}.jsonl',{**spec,'test_set': name,'manifest_sha': FROZEN[name][1]})
        if name == 'real' and a.paired_clean:
            clean = paired_clean(examples,a.root,a.out,a.work)
            if clean:
                run_set(processor,model,clean,a.out / 'real_clean.jsonl',{**spec,'test_set': 'real_clean'})
    print('external eval done',flush=True)

if __name__ == '__main__':
    main()
