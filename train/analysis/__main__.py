"""Run one local analysis from a JSON input manifest."""
import argparse
import csv
import json
import os
from pathlib import Path
import tempfile
from importlib.metadata import version
import sys

from .bootstrap import Settings
from .inputs import Report
from .diagnosis import diagnose
from .counterfactual import counterfactual
from .external import real,localization
from .spatial import localization as spatial
from .robustness import robustness
from .prior import replay
from .perception import primary
from .shuffle import paired_shuffle,pretrained_shuffle

OUTPUTS = {
    'shuffle': ('shuffle_pairs','primary_comparison','paired_differences','overlap','confusion'),
    'primary': ('consolidated','primary_comparison','paired_differences','confusion','overlap'),
    'counterfactual': ('counterfactual_groups','counterfactual_summary','paired_differences'),
    'real': ('real_pairs','real_robustness'),
    'diagnosis': ('diagnosis_comparison','paired_differences','invalid_diagnoses','diagnosis_per_label','overlap'),
}
EMPTY_FIELDS = {
    'integrity': ['model','sample_id','reason'],
    'confusion': ['model','reference','predicted','count'],
    'overlap': ['expected','matched','unmatched'],
    'invalid_diagnoses': ['model','sample_id','reasons'],
    'diagnosis_per_label': ['model','label','tp','fp','fn','support'],
    'real_pairs': ['model','real_id','clean_id','underlying_record'],
    'counterfactual_groups': ['model','group_id','roles'],
    'consolidated': ['model','sample_id','reference','parsed','scores'],
}

STAGED = dict(spatial=spatial,robustness=robustness)
ANALYSES = dict(ludb=localization,crops=lambda r,c: localization(r,c,crops=True),prior=replay,
                pretrained_shuffle=pretrained_shuffle,shuffle=paired_shuffle,primary=primary,counterfactual=counterfactual,real=real,diagnosis=diagnose)

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False,sort_keys=True)+'\n')

def run(kind,config,out,settings,input_root=None,prior_predictions=None):
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    cfg = json.loads(config.read_text())
    if prior_predictions is not None:
        if kind not in ('shuffle','pretrained_shuffle'):
            raise ValueError('--prior-predictions applies to image shuffling')
        cfg['prior_predictions'] = str(prior_predictions.resolve())
    if kind != 'prior' and (not isinstance(cfg.get('models'),dict) or not cfg['models']):
        raise ValueError('Provide named, preselected model inputs')
    report = Report(config,settings)
    if input_root is not None:
        report.base = input_root.resolve()
    for table in OUTPUTS.get(kind,()):
        report.tables[table] = []
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/'result'
        stage.mkdir()
        if kind in STAGED:
            STAGED[kind](report,cfg,stage)
        else:
            ANALYSES[kind](report,cfg)
        for table,rows in report.tables.items():
            fields = list(dict.fromkeys(k for row in rows for k in row))
            if not fields:
                fields = EMPTY_FIELDS.get(table,['metric','estimate','ci_low','ci_high'])
            with (stage/(table+'.csv')).open('w',newline="") as f:
                writer = csv.DictWriter(f,fieldnames=fields)
                writer.writeheader()
                for row in rows:
                    writer.writerow({k:json.dumps(v,allow_nan=False) if isinstance(v,(list,dict)) else v
                                     for k,v in row.items()})
        dump(stage/'run.json',dict(analysis=kind,config=cfg,seed=settings.seed,replicates=settings.reps,
             confidence=.95,contrast='right minus left or explicit minuend minus subtrahend',files_sha256=report.files,
             python=sys.version,packages={k:version(k) for k in ('numpy','pydantic')}))
        os.rename(stage,out)
    print(f"{kind}: {out} ({len(report.tables['integrity'])} integrity entries)")
    return report

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('analysis',choices=[*ANALYSES,*STAGED])
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--input-root',type=Path,help='resolve config paths under this directory')
    p.add_argument('--prior-predictions',type=Path,help='also measure agreement with the archived question prior')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--replicates',type=int,default=5000)
    a = p.parse_args()
    run(a.analysis,a.config,a.out,Settings(a.seed,a.replicates),a.input_root,a.prior_predictions)

if __name__ == '__main__':
    main()
