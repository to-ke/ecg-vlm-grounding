"""One 71-label comparison for generated sets and continuous CNN probabilities."""
from itertools import combinations
import json
import math
import numpy as np

from ecgtrain import eval_diagnosis as dx
from .bootstrap import ratio,sums,summarize
from .inputs import manifest,predictions,sha

def binary_labels(labels):
    return np.array([label in labels for label in dx.VOCAB],dtype=bool)

def strings(array):
    if array.ndim != 1 or array.dtype.kind not in 'US':
        raise ValueError('Expected a one-dimensional Unicode or byte-string array; export object arrays as UTF-8')
    return [s.decode('utf-8') if isinstance(s,bytes) else str(s) for s in array.tolist()]

def cnn(report,name,spec,samples):
    keys = spec['keys']
    if set(keys) != {'ids','labels','truth','probabilities'} or len(set(keys.values())) != 4:
        raise ValueError('Supply distinct verified NPZ keys for ids, labels, truth and probabilities')
    threshold = spec['threshold']
    if (type(threshold) not in (float,int) or not 0 <= threshold <= 1 or
            spec['threshold_source'] != 'validation' or not spec.get('threshold_provenance')
            or spec['operator'] not in ('>=','>')):
        raise ValueError('Supply the fixed validation threshold, comparator and its provenance')
    with np.load(report.file(spec['npz']),allow_pickle=False) as arrays:
        if not set(keys.values()) <= set(arrays.files):
            raise ValueError(f"Missing CNN arrays. Archive keys: {arrays.files}")
        ids,labels = strings(arrays[keys['ids']]),strings(arrays[keys['labels']])
        if len(set(ids)) != len(ids) or len(labels) != 71 or set(labels) != dx.LEGAL:
            raise ValueError('Duplicate sample IDs or mismatched CNN label vocabulary')
        order = [labels.index(t) for t in dx.VOCAB]
        truth,probs = arrays[keys['truth']],arrays[keys['probabilities']]
        if truth.shape != (len(ids),71) or probs.shape != truth.shape:
            raise ValueError('Expected one 71-label row per sample')
        if not np.isin(truth,[0,1]).all() or not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any():
            raise ValueError('Invalid binary reference or probability')
        truth,probs = truth[:,order],probs[:,order]
    out = {}
    for sid,y,p in zip(ids,truth,probs,strict=True):
        if sid not in samples:
            report.issue(name,sid,'foreign_prediction')
        elif not np.array_equal(y,binary_labels(samples[sid].answer.value)):
            report.issue(name,sid,'mismatch:CNN_reference')
        else:
            out[sid] = (p >= threshold if spec['operator'] == '>=' else p > threshold,None,p)
    for sid in sorted(samples.keys()-set(ids)):
        report.issue(name,sid,'missing_prediction')
    report.add('coverage',model=name,manifest_n=len(samples),retained=len(out),excluded=len(samples)-len(out))
    return out

def weighted_curves(weights,ranks):
    """Weights contain multiplicities per sample. Pool tied scores at one threshold."""
    area,ap,count = (np.zeros(len(weights)) for _ in range(3))
    for ids,starts,truth in ranks:
        w = weights[:,ids]
        pos = np.add.reduceat(w*truth,starts,axis=1)
        neg = np.add.reduceat(w*(1-truth),starts,axis=1)
        cp,cn = np.cumsum(pos,axis=1),np.cumsum(neg,axis=1)
        p,n = cp[:,-1],cn[:,-1]
        eligible = (p > 0)&(n > 0)
        # count lower-scored negatives & give ties half credit
        roc = ratio((pos*(n[:,None]-cn+neg*.5)).sum(axis=1),p*n,0)
        pr = ratio((pos*ratio(cp,cp+cn,0)).sum(axis=1),p,0)
        area += roc*eligible
        ap += pr*eligible
        count += eligible
    return {'macro_auroc':ratio(area,count),'macro_auprc':ratio(ap,count),'curve_classes':count}

def estimator(y,outputs,inv,n,include_curves=True):
    pred = np.asarray([r[0] for r in outputs],dtype=bool)
    tp,fp,fn = y&pred,~y&pred,y&~pred
    valid = [r[1] for r in outputs]
    validity = None if all(v is None for v in valid) else np.array(valid,dtype=float)
    match = (pred == y).all(axis=1)
    jaccard = tp.sum(axis=1)/(pred|y).sum(axis=1)
    other = np.stack([match,jaccard,np.ones(len(y))],axis=1)
    stats = sums(np.column_stack([tp,fp,fn,other]),inv,n)
    good = sums(validity[:,None],inv,n) if validity is not None else None
    ranks = []
    if include_curves and outputs[0][2] is not None:
        probs = np.stack([r[2] for r in outputs]).astype(float)
        for j in range(len(dx.VOCAB)):
            if y[:,j].all() or not y[:,j].any():
                continue
            order = np.argsort(-probs[:,j],kind='stable')
            starts = np.r_[0,1+np.flatnonzero(np.diff(probs[order,j]))]
            ranks.append((order,starts,y[order,j]))
    def evaluate(w):
        totals = w @ stats
        t,f,m = np.split(totals[:,:213],3,axis=1)
        exact,jac,count = totals[:,213:].T
        f1 = ratio(2*t,2*t+f+m,0)
        supported = t+m > 0
        a,b,c = (x.sum(axis=1) for x in (t,f,m))
        out = {'micro_f1':ratio(2*a,2*a+b+c,0),'micro_precision':ratio(a,a+b,0),
               'micro_recall':ratio(a,a+c,0),'macro_f1_all_71':f1.mean(axis=1),
               'macro_f1_supported':ratio((f1*supported).sum(axis=1),supported.sum(axis=1)),
               'exact_label_set_accuracy':ratio(exact,count),'sample_jaccard':ratio(jac,count)}
        if good is not None:
            out['format_validity'] = ratio((w@good)[:,0],count)
        if include_curves and outputs[0][2] is not None:
            out.update(weighted_curves(w[:,inv],ranks))
        return out
    return evaluate

def diagnose(report,cfg):
    path = report.file(cfg['manifest'])
    samples = manifest(report,path,cfg['split'],'diagnosis')
    for s in samples.values():
        dx.reference_labels(s.answer.value,s.answer.text)
    models = {}
    for name,spec in cfg['models'].items():
        if isinstance(spec,dict) and 'npz' in spec:
            models[name] = cnn(report,name,spec,samples)
        else:
            gen = predictions(report,name,spec,samples,sha(path),diagnosis=True)
            models[name] = {sid:(binary_labels(r['parsed']['scored_labels']),r['parsed']['format_valid'],None)
                            for sid,r in gen.items()}
            for sid,r in gen.items():
                if not r['parsed']['format_valid']:
                    report.add('invalid_diagnoses',model=name,sample_id=sid,**r['parsed'])
    summarize_models(report,samples,models)

    for name,spec in cfg['models'].items():
        if isinstance(spec,dict) and spec.get('reported_metrics') and 'npz' in spec:
            reported = json.loads(report.file(spec['reported_metrics']).read_text())
            if (reported['split'] != cfg['split'] or reported['validation_selected_threshold'] != spec['threshold']
                    or reported['n'] != len(samples)):
                raise ValueError('Reported benchmark population or threshold differs from requested run')
            observed = {r['metric']: r['estimate'] for r in report.tables['diagnosis_comparison'] if r['model'] == name}
            comparable = len(models[name]) == len(samples)
            for metric in ('micro_f1','macro_f1_all_71','macro_f1_supported','exact_label_set_accuracy',
                           'micro_precision','micro_recall','macro_auroc','macro_auprc','curve_classes'):
                value = observed.get(metric) if comparable else None
                gap = value-reported[metric] if value is not None else None
                report.add('reported_comparison',model=name,metric=metric,reported=reported[metric],
                           computed=value,computed_minus_reported=gap,
                           agrees_within_1e_7=math.isclose(gap,0,abs_tol=1e-7) if gap is not None else None,
                           coverage_complete=comparable)

def summarize_models(report,samples,models):
    for names in [*((m,) for m in models),*combinations(models,2)]:
        ids = sorted(set.intersection(*(set(models[m]) for m in names)))
        paired = len(names) == 2
        label = {'left':names[0],'right':names[1]} if paired else {'model':names[0]}
        report.add('overlap',**label,expected=len(samples),matched=len(ids),unmatched=len(samples)-len(ids))
        if not ids:
            continue
        y = np.stack([binary_labels(samples[i].answer.value) for i in ids])
        groups = [samples[i].source.patient_id for i in ids]
        rows = [[models[m][i] for i in ids] for m in names]
        if not paired:
            pred = np.stack([r[0] for r in rows[0]])
            for j,t in enumerate(dx.VOCAB):
                a,b = y[:,j],pred[:,j]
                report.add('diagnosis_per_label',**label,label=t,
                           **dx.label_metrics(int((a&b).sum()),int((~a&b).sum()),int((a&~b).sum())))
        def prepare(inv,n):
            curves = all(r[0][2] is not None for r in rows)
            funcs = [estimator(y,r,inv,n,curves) for r in rows]
            if not paired:
                return funcs[0]
            def delta(w):
                left,right = [f(w) for f in funcs]
                return {k:right[k]-left[k] for k in left if k in right}
            return delta
        for stat in summarize(groups,prepare,report.settings):
            report.add('paired_differences' if paired else 'diagnosis_comparison',**label,**stat)
