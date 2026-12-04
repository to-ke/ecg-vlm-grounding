"""Reproduce each nonspatial training control from the frozen mixed-task cohort."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

TASKS = frozenset(('amplitude','comparison','count','interval','layout','rate'))
BUDGET = 32832
SOURCE = {
    'train': '09e0bb6c972ee50ea3cf4973b7e1d90ddc0c1d261a5b2db2e2f2b22f3b522983',
    'val': 'ff0ab05ba92596b81b90622b4947b3d682d12b08cb3a61589771a6e3f70c5c77',
    'test': '35075f971828d834d34709615a531a81b318b185f83e4a1936ceb73ba83293ef',
}
ARMS = {
    'equal-budget': (32832,'cc5c437011453672897764c670e51784d861d45e41ca39305a8243e365882531'),
    'exposure-matched': (21888,'f316874ce785c323050a6a5645a605fca21de5dc43eef96dc65c59c70dabdb38'),
}

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def selected_lines(lines,arm,budget):
    """Equal budget filters before truncation. Matched exposure truncates first."""
    if arm not in ARMS:
        raise ValueError(f"Unknown perception control {arm}")
    scanned = kept = 0
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        if row['source']['split'] != 'train':
            raise ValueError('Unexpected held-out row in training cohort')
        scanned += 1
        if row['task'] in TASKS:
            kept += 1
            # Match the byte representation written by each production launcher.
            output = line if arm == 'equal-budget' else (json.dumps(row) + '\n').encode()
            yield row,output
        if (kept if arm == 'equal-budget' else scanned) == budget:
            return
    raise ValueError('Source ended before the requested training budget')

def prepare(source,output,arm,manifests_only=False):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    audit = json.loads((source / 'audit.json').read_bytes())
    for split,expected in SOURCE.items():
        if digest(source / f"{split}.jsonl") != expected or audit['cohorts'][split]['sha256'] != expected:
            raise ValueError(f"Changed frozen {split} manifest")
    counts = Counter()
    ids,patients,records = set(),set(),set()
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / 'cohort'
        stage.mkdir()
        train = stage / 'train.jsonl'
        with (source / 'train.jsonl').open('rb') as original,train.open('wb') as dest:
            for row,line in selected_lines(original,arm,BUDGET):
                if row['sample_id'] in ids:
                    raise ValueError('Duplicate selected training ID')
                # Check the final path because the staging directory is one level deeper.
                image = output/row['image']['path']
                if not manifests_only and not image.resolve().is_file():
                    raise FileNotFoundError(image.resolve())
                ids.add(row['sample_id'])
                patients.add(row['source']['patient_id'])
                records.add(row['source']['record_id'])
                counts[row['task']] += 1
                dest.write(line)
        n,expected = ARMS[arm]
        if (len(ids),digest(train)) != (n,expected) or set(counts) != TASKS:
            raise ValueError('Control differs from the archived production training manifest')
        for split in ('val','test'):
            shutil.copyfile(source / f"{split}.jsonl",stage / f"{split}.jsonl")
            if digest(stage / f"{split}.jsonl") != SOURCE[split]:
                raise ValueError(f"Changed {split} during staging")
        audit['cohorts']['train'] = dict(n=n,patients=len(patients),records=len(records),
                                          tasks=dict(counts),sha256=expected)
        audit['ablation'] = dict(condition=arm,source_train_sha256=SOURCE['train'],
                                 budget=BUDGET,training_images_checked=not manifests_only)
        (stage / 'audit.json').write_text(json.dumps(audit,indent=2))
        stage.rename(output)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--arm',choices=ARMS,required=True)
    parser.add_argument('--manifests-only',action='store_true',
                        help='Verify and restore only manifest bytes when image shards are offline')
    args = parser.parse_args()
    prepare(args.source,args.out,args.arm,args.manifests_only)

if __name__ == '__main__':
    main()
