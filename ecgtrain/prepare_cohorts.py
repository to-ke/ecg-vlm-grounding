"""Stream contract-v2 manifests; lock deterministic task-balanced cohorts.
Run after staging image shards. All selected images hash-checked; full main split audit.
"""
import argparse,collections,hashlib,heapq,json,os,random
from pathlib import Path
from PIL import Image
from ecgdata.contract import Sample
from ecgdata import validate
from ecgtrain import mvp

def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda: f.read(1 << 20),b''):
            h.update(b)
    return h.hexdigest()

def stream(path):
    with path.open('rb') as f:
        for n,line in enumerate(f,1):
            if line.strip():
                try:
                    yield json.loads(line)
                except Exception as e:
                    raise ValueError(f'{path}:{n}') from e

def priority(seed,sid):
    return int.from_bytes(hashlib.blake2b(f'{seed}:{sid}'.encode(),digest_size=8).digest(),'big')

def scan(paths,limits,seed):
    assignments = {}
    ids = set()
    pools = {}
    counts = {}
    hashes = {}
    excluded = {}
    for split,p in paths.items():
        heaps = collections.defaultdict(list)
        counter = collections.Counter()
        digest = sha(p)
        hashes[split] = digest
        excluded[split] = []
        for row in stream(p):
            src = row['source']
            sid = row['sample_id']
            task = row['task']
            image = row['image']
            if sid in ids:
                raise ValueError(f'Duplicate sample_id: {sid}')
            ids.add(sid)
            if row['contract_version'] != 2 or src['split'] != split or src['dataset'] != 'ptbxl':
                raise ValueError(f'Unexpected source: {sid}')
            fold = src['strat_fold']
            expected = 'train' if 1 <= fold <= 8 else 'val' if fold == 9 else 'test' if fold == 10 else None
            if expected != split:
                raise ValueError(f'Fold mismatch: {sid}')
            for field,value in [('patient',src['patient_id']),('record',src['record_id']),('image_sha',image['sha256'])]:
                if not value:
                    raise ValueError(f'Missing {field}: {sid}')
                key = (src['dataset'],field,value)
                old = assignments.setdefault(key,split)
                if old != split:
                    raise ValueError(f'Cross-split {key}: {old} vs {split}')
            counter[task] += 1
            if task not in mvp.SUPPORTED:
                continue
            if mvp.parse_response(task,row['answer']['text']) is None:
                excluded[split].append({'sample_id': sid,'task': task,'answer_text': row['answer']['text'],'reason': 'unparseable_ground_truth'})
                continue
            k = (limits[split]+len(mvp.SUPPORTED)-1) // len(mvp.SUPPORTED)
            item = (-priority(seed,sid),sid)
            heap = heaps[task]
            if len(heap) < k:
                heapq.heappush(heap,item)
            elif item > heap[0]:
                heapq.heapreplace(heap,item)
        counts[split] = dict(counter)
        if set(heaps) != mvp.SUPPORTED:
            raise ValueError(f'Missing supported tasks in {split}: {set(heaps)}')
        buckets = {t: [sid for _,sid in sorted(h,reverse=True)] for t,h in sorted(heaps.items())}
        ordered = [bucket[i] for i in range(max(map(len,buckets.values()))) for bucket in buckets.values() if i < len(bucket)][:limits[split]]
        if len(ordered) != limits[split]:
            raise ValueError(f'Insufficient samples: {split}')
        pools[split] = ordered
        print(split,dict(counter),'selected',len(ordered),flush=True)
        print(split,'excluded unparseable targets',len(excluded[split]),flush=True)
    return pools,counts,hashes,excluded

def resolve(row,manifest,index,cache):
    im = row['image']
    key = (im['path'],im['sha256'])
    if key in cache:
        return cache[key]
    expected = (manifest.parent/im['path']).resolve()
    candidates = [expected] if expected.is_file() else []
    candidates += index.get(Path(im['path']).name,[])
    for p in dict.fromkeys(candidates):
        if sha(p) != im['sha256']:
            continue
        with Image.open(p) as img:
            if img.size != (im['width_px'],im['height_px']):
                raise ValueError(f'Image dimensions mismatch: {p}')
        cache[key] = p
        return p
    raise FileNotFoundError(f"No matching image/hash for {row['sample_id']}: {im['path']}; candidates={candidates[:4]}")

def validate_row(s,base):
    for check in (validate.check_task,validate.check_split,validate.check_geometry,validate.check_answer_coords,validate.check_mapping):
        errors = list(check(s,base))
        if errors:
            raise ValueError(f'{s.sample_id}: {errors}')
    e = mvp.Example(s,base/s.image.path)
    pred = mvp.parse_response(s.task.value,s.answer.text)
    if pred is None:
        raise ValueError(f'Unparseable target: {s.sample_id}: {s.answer.text}')
    scores = mvp.score(e,pred)
    if not scores['format_valid']:
        raise ValueError(f'Wrong target type: {s.sample_id}')
    if s.task.value in mvp.NUMERIC and scores['abs_error'] > 1e-06:
        raise ValueError(f'Answer text/value mismatch: {s.sample_id}')
    if s.task.value in ('layout','comparison') and (not scores['exact']):
        raise ValueError(f'Answer text/value mismatch: {s.sample_id}')
    return e

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--train-n',type=int,default=100000)
    ap.add_argument('--val-n',type=int,default=180)
    ap.add_argument('--test-n',type=int,default=900)
    ap.add_argument('--seed',type=int,default=42)
    a = ap.parse_args()
    data = a.data.resolve()
    out = a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    paths = {s: data / 'pools'/s / 'perception.jsonl' for s in ('train','val','test')}
    limits = {'train': a.train_n,'val': a.val_n,'test': a.test_n}
    pools,counts,hashes,excluded = scan(paths,limits,a.seed)
    stats = json.loads((data / 'pools/stats.json').read_text())
    for split,p in paths.items():
        ref = stats[f'{split}/perception.jsonl']
        if hashes[split] != ref['sha256'] or sum(counts[split].values()) != ref['samples']:
            raise ValueError(f'Manifest checksum/count mismatch: {p}')
    index = collections.defaultdict(list)
    for p in (data / 'extracted').rglob('*'):
        if p.is_file():
            index[p.name].append(p.resolve())
    cache = {}
    report = {'seed': a.seed,'full_counts': counts,'manifest_hashes': hashes,'excluded_unparseable_targets': excluded,'cohorts': {}}
    for split,p in paths.items():
        order = pools[split]
        wanted = set(order)
        rows = {}
        patients = set()
        records = set()
        tasks = collections.Counter()
        for r in stream(p):
            sid = r['sample_id']
            if sid not in wanted:
                continue
            path = resolve(r,p,index,cache)
            r['image']['path'] = os.path.relpath(path,out)
            s = Sample.model_validate(r)
            validate_row(s,out)
            patients.add(s.source.patient_id)
            records.add(s.source.record_id)
            tasks[s.task.value] += 1
            rows[sid] = json.dumps(r,separators=(',',':'))
        if len(rows) != len(order):
            raise ValueError('Selected rows missing')
        dest = out / f'{split}.jsonl'
        with dest.open('w') as f:
            for sid in order:
                f.write(rows[sid] + '\n')
        report['cohorts'][split] = {'n': len(order),'patients': len(patients),'records': len(records),'tasks': dict(tasks),'sha256': sha(dest)}
        print(split,report['cohorts'][split],flush=True)
    (out / 'audit.json').write_text(json.dumps(report,indent=2))
    print('cohorts ready',flush=True)

if __name__ == '__main__':
    main()
