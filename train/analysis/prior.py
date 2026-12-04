"""Exact replay of the fitted full-pool question prior on the locked primary test."""
import json
from pathlib import Path
from .inputs import jsonl,manifest,sha

def replay(report,cfg):
    path = report.file(cfg.get('fit',Path(__file__).resolve().parents[1]/'evidence/statistical_priors.json'))
    if sha(path) != 'c16de9eebdbc3e8611c8e6e60b1993e3283e5996f2599226d1a7ddbd6f62a0a9':
        raise ValueError('Fitted primary prior differs from the archived object')
    fit = json.loads(path.read_text())
    keys = {tuple(r['key']):r['prediction'] for r in fit['priors']}
    assert len(keys) == len(fit['priors']) == 929 and fit['valid_training_rows'] == 494879
    samples = manifest(report,report.file(cfg['manifest']),'test','perception')
    rows = list(jsonl(report.file(cfg['saved'])))
    assert len(rows) == len(samples) == 900 and {r['sample_id'] for r in rows} == samples.keys()
    for r in rows:
        s = samples[r['sample_id']]
        assert keys[s.task.value,s.question.text.strip().lower()] == r['parsed'],s.sample_id
    report.add('coverage',model='statistical_prior',matched=len(rows),keys=len(keys),training_rows=fit['valid_training_rows'])
