"""Perception metrics on manifest-anchored single-model and pairwise samples."""
from collections import Counter,defaultdict
from itertools import combinations

from .bootstrap import means
from .inputs import manifest,predictions,sha

def values(s,prediction):
    scores = dict(prediction['scores'])
    if s.task.value == 'comparison':
        ref = s.answer.value
        if ref not in ('yes','no'):
            raise ValueError(f"Nonbinary reference {s.sample_id}")
        scores['accuracy'] = scores['exact']
        scores['sensitivity'] = scores['exact'] if ref == 'yes' else None
        scores['specificity'] = scores['exact'] if ref == 'no' else None
    return scores

def strata(samples,ids):
    groups = defaultdict(list)
    for sid in sorted(ids):
        s = samples[sid]
        task = s.task.value
        groups[(task,'task',"")].append(sid)
        if s.answer.measure:
            groups[(task,'measure',s.answer.measure.value)].append(sid)
        if task == 'comparison':
            groups[(task,'template',s.question.template_id)].append(sid)
    return groups

def estimates(report,table,labels,clusters,left,right=None):
    for stat in means(left,clusters,report.settings,right):
        report.add(table,**labels,**stat)

def primary(report,cfg):
    path = report.file(cfg['manifest'])
    samples = manifest(report,path,cfg['split'],'perception')
    models = {name: predictions(report,name,spec,samples,sha(path)) for name,spec in cfg['models'].items()}
    for name,rows in models.items():
        for sid,r in rows.items():
            s = samples[sid]
            report.add('consolidated',model=name,sample_id=sid,patient_id=s.source.patient_id,
                       record_id=s.source.record_id,task=s.task.value,template=s.question.template_id,
                       reference=s.answer.value,reference_text=s.answer.text,
                       targets=[t.model_dump(mode='json') for t in s.targets],**r)
    compare(report,samples,models)

def compare(report,samples,models):
    for (task,level,group),expected in strata(samples,samples).items():
        for names in [*((k,) for k in models),*combinations(models,2)]:
            ids = [sid for sid in expected if all(sid in models[k] for k in names)]
            labels = dict(task=task,stratum=level,value=group,expected=len(expected))
            if len(names) == 2:
                labels.update(left=names[0],right=names[1])
            else:
                labels.update(model=names[0])
            report.add('overlap',**labels,matched=len(ids),unmatched=len(expected)-len(ids))
            if not ids:
                continue
            left = [values(samples[i],models[names[0]][i]) for i in ids]
            clusters = [samples[i].source.patient_id for i in ids]
            if len(names) == 2:
                right = [values(samples[i],models[names[1]][i]) for i in ids]
                estimates(report,'paired_differences',labels,clusters,left,right)
            else:
                counts = dict(valid_n=sum(x['valid'] for x in left),
                              format_valid_n=sum(x['format_valid'] for x in left))
                estimates(report,'primary_comparison',labels | counts,clusters,left)
                if task == 'comparison':
                    cells = Counter()
                    for i in ids:
                        p = models[names[0]][i]['parsed']
                        a = p['value'].lower() if p else 'invalid'
                        cells[samples[i].answer.value,a] += 1
                    pos = sum(cells['yes',p] for p in ('yes','no','invalid'))
                    for truth in ('yes','no'):
                        for pred in ('yes','no','invalid'):
                            report.add('confusion',**labels,reference=truth,predicted=pred,
                                       count=cells[truth,pred],positive_n=pos,negative_n=len(ids)-pos,
                                       majority_accuracy=max(pos,len(ids)-pos)/len(ids))
