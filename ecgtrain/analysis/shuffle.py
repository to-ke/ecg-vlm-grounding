"""Paired correct versus shuffled ECGs with the original frozen donor assignment."""
from collections import Counter
from pathlib import Path
import json

from ecgtrain import _eval_shared as ev,mvp
from .inputs import jsonl,manifest,predictions,sha
from .perception import compare,estimates

TASKS = {'amplitude','comparison','count','interval','layout','rate'}
DONOR_SHA = 'bd3489b1544f1eab3abac4dffde30aec1dad02bdc96e3c9095ac2b1e942638b4'

def require(ok,reason):
    if not ok:
        raise ValueError(reason)

def frozen_donors(path,samples):
    require(sha(path) == DONOR_SHA,'Original shuffled donor file hash mismatch')
    eligible = {i for i,s in samples.items() if s.task.value in TASKS}
    rows = list(jsonl(path))
    donors = {r['sample_id']: r for r in rows}
    require(len(rows) == len(donors) == 600 and set(donors) == eligible and
            {r['donor_sample_id'] for r in rows} == eligible,'Incomplete donor permutation')
    require(Counter(samples[i].task.value for i in eligible) == {t: 100 for t in TASKS},
            'Unexpected shuffle task counts')
    for i,row in donors.items():
        source,donor = samples[i],samples[row['donor_sample_id']]
        require(source.source.patient_id != donor.source.patient_id == row['donor_patient_id']
                and source.task == donor.task and source.image.sha256 != donor.image.sha256,
                f"Invalid donor assignment for {i}")
        prompt = mvp.prompt_for(mvp.Example(source,Path(source.image.path)))
        require(row['prompt'] == prompt,f"Unexpected prompt for {i}")
    return donors

def verify_assignment(row,original,source,donor):
    require(row['donor_sample_id'] == original['donor_sample_id'] and
            row['donor_patient_id'] == donor.source.patient_id and
            row['original_image_sha256'] == source.image.sha256 and
            row['donor_image_sha256'] == donor.image.sha256 and row['prompt'] == original['prompt'],
            f"Donor or prompt mismatch for {source.sample_id}")

def prior_agreement(report,model,samples,correct,shuffled,prior):
    for task in sorted(TASKS):
        ids = sorted(i for i,s in samples.items() if s.task.value == task)
        flags = []
        for i in ids:
            x,y,p = [r[i]['parsed']['value'] if r[i]['parsed'] else None for r in (correct,shuffled,prior)]
            flags.append(dict(correct_prior=x is not None and x == p,shuffled_prior=y is not None and y == p,
                              unchanged=x is not None and x == y))
        estimates(report,'shuffle_prior_agreement',dict(model=model,task=task),
                  [samples[i].source.patient_id for i in ids],flags)

def paired_shuffle(report,cfg):
    require(cfg['split'] == 'test','Shuffle controls require the frozen test split')
    path = report.file(cfg['manifest'])
    full = manifest(report,path,'test','perception')
    cohort_sha = sha(path)
    donors = frozen_donors(report.file(cfg['original_donors']),full)
    eligible = {sid: full[sid] for sid in donors}
    if cfg.get('prior_predictions'):
        prior = predictions(report,'prior',cfg['prior_predictions'],full,cohort_sha)
        require(prior.keys() == full.keys() and not report.tables['integrity'],'Incomplete primary prior')
    for arm,spec in cfg['models'].items():
        selection = json.loads(report.file(spec['selection']).read_bytes())
        selected = selection['selected']
        require(selection['family'] == 'perception' and selection['split'] == 'val'
                and selection['cohort_sha256'] == ev.HASHES['perception']['val']
                and selection['n'] == 180 and ev.validation_winner(selection['candidates']) == selected,
                f"{arm} validation selection mismatch")
        config = json.loads(report.file(spec['correct_config']).read_bytes())
        require(config['adapter'] == selected and config['split'] == 'test' and config['n'] == 900
                and config['model_id'] == ev.MODEL and config['revision'] == ev.REVISION
                and config['cohort_sha256'] == cohort_sha,f"{arm} correct-image config mismatch")
        run_hash = ev.digest(ev.encoded(config).encode())
        for row in jsonl(report.file(spec['correct']['raw'])):
            require(row['run_sha256'] == run_hash,f"{arm} wrong correct-image run")
            if row['sample_id'] in donors:
                require(row['prompt'] == donors[row['sample_id']]['prompt'],'Correct-image prompt mismatch')
        correct = predictions(report,arm + '_correct',spec['correct'],full,cohort_sha)
        shuffled = predictions(report,arm + '_shuffled',spec['shuffled'],eligible,cohort_sha)
        require(not report.tables['integrity'] and len(correct) == 900 and len(shuffled) == 600,
                f"{arm} raw/scored agreement or coverage failure: {report.tables['integrity'][:1]}")
        expected = {'adapter': arm,'adapter_sha': selected['weights_sha256'],
                    'adapter_config_sha': selected['config_sha256'],'donor_reference_sha': DONOR_SHA,
                    'model_id': ev.MODEL,'revision': ev.REVISION,'condition': 'shuffled_image',
                    'seed': 42,'cohort_sha': cohort_sha,**{k: config['generation'][k] for k in
                    ('max_new_tokens','vision_implementation','resolution','dtype')}}
        for row in jsonl(report.file(spec['shuffled']['raw'])):
            sid = row['sample_id']
            original = donors[sid]
            require(all(row['run_spec'].get(k) == v for k,v in expected.items()),f"{arm} run identity mismatch")
            source,donor = full[sid],full[original['donor_sample_id']]
            verify_assignment(row,original,source,donor)
            report.add('shuffle_pairs',model=arm,step=selected['step'],sample_id=sid,
                       task=source.task.value,patient_id=source.source.patient_id,
                       record_id=source.source.record_id,donor_sample_id=donor.sample_id,
                       donor_patient_id=donor.source.patient_id,reference=source.answer.value,
                       correct=correct[sid],shuffled=shuffled[sid])
        if cfg.get('prior_predictions'):
            prior_agreement(report,arm,eligible,correct,shuffled,prior)
        compare(report,eligible,{arm + '_shuffled': shuffled,arm + '_correct': correct})

def pretrained_shuffle(report,cfg):
    path = report.file(cfg['manifest'])
    samples = manifest(report,path,cfg['split'],'perception')
    spec = cfg['models']
    donors = frozen_donors(report.file(spec['shuffled']['raw']),samples)
    use = {i:samples[i] for i in donors}
    a = predictions(report,'original',spec['original'],samples,sha(path))
    b = predictions(report,'shuffled',spec['shuffled'],use,sha(path))
    require(not report.tables['integrity'] and a.keys() == samples.keys() and b.keys() == use.keys(),'Incomplete pretrained shuffle')
    if cfg.get('prior_predictions'):
        prior = predictions(report,'prior',cfg['prior_predictions'],samples,sha(path))
        require(prior.keys() == samples.keys() and not report.tables['integrity'],'Incomplete primary prior')
        prior_agreement(report,'qwen_original',use,a,b,prior)
    compare(report,use,{'shuffled':b,'original':a})
