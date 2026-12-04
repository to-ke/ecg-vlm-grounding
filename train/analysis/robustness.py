"""Paired scan/photo gain retention with shared patient resamples."""
from collections import Counter,defaultdict
import pandas as pd
import numpy as np
from .inputs import jsonl as rows

def keyed(path):
    data = list(rows(path))
    out = {r['sample_id']:r for r in data}
    assert len(out) == len(data)
    return out

def robustness(report,cfg,root):
    clean = keyed(report.file(cfg['clean_manifest']))
    real = keyed(report.file(cfg['real_manifest']))
    pairs = pd.read_csv(report.file(cfg['membership']),dtype=str)
    pairs = pairs[pairs.task != 'diagnosis'].reset_index(drop=True)
    assert len(pairs) == 13600 and pairs.real_id.is_unique and pairs.clean_id.nunique() == 1360 and pairs.patient_id.nunique() == 108
    assert pairs.groupby('clean_id').variant.nunique().eq(10).all()
    variants = pairs.variant.drop_duplicates()
    assert len(variants) == 10 and (~variants.str.startswith('digital')).sum() == 8
    for p in pairs.itertuples():
        c,r = clean[p.clean_id],real[p.real_id]
        assert c['task'] == r['task'] == p.task and c['question']['text'] == r['question']['text'] and c['answer']['value'] == r['answer']['value'] and str(c['source']['patient_id']) == str(r['source']['patient_id']) == p.patient_id
        assert c['question']['template_id'] == r['question']['template_id'] and c['answer']['measure'] == r['answer']['measure'] and c['answer']['unit'] == r['answer']['unit']
        assert 'degradation:'+p.variant in r['tags']

    def key(s):
        return s['task'],s['question']['text'].strip().lower()
    tasks = ['count','rate','interval','amplitude','comparison']
    trainpath = report.file(cfg['train_manifest'])
    groups = defaultdict(list)
    trainpat = set()
    ntrain = 0
    for s in rows(trainpath):
        assert s['source']['split'] == 'train'
        ntrain += 1
        trainpat.add(str(s['source']['patient_id']))
        if s['task'] in tasks:
            groups[key(s)].append(s['answer']['value'])
    assert not trainpat.intersection(pairs.patient_id)
    prior = {k:Counter(v).most_common(1)[0][0] if k[0] in ('count','comparison') else float(np.median(v)) for k,v in groups.items()}

    def prior_score(s):
        t = s['task']
        v = prior.get(key(s))
        ref = s['answer']['value']
        valid = v is not None
        sc = {'valid':valid,'format_valid':valid}
        if t == 'comparison':
            sc['exact'] = valid and str(v).upper() == str(ref).upper()
        else:
            e = abs(v-float(ref)) if valid else None
            sc['abs_error'] = e
            if t == 'count':
                sc['exact'] = e == 0
            elif t in ('interval','amplitude'):
                sc['within_tolerance'] = e is not None and (e <= (20 if t == 'interval' else .05) or np.isclose(e,
                    20 if t == 'interval' else .05,rtol=1e-9,atol=1e-12))
        return sc
    # cross-check prior on available frozen primary rows
    prior_saved = keyed(report.file(cfg['prior_predictions']))
    prior_check = []
    for s in rows(report.file(cfg['primary_manifest'])):
        if s['sample_id'] in prior_saved and s['task'] in tasks:
            pred = prior_saved[s['sample_id']]['parsed']
            prior_check.append(prior.get(key(s)) == (pred['value'] if pred else None))
    report.add('coverage',model='robustness_prior',train=ntrain,checked=len(prior_check),matched=sum(prior_check))
    models = ['pretrained','grounding','perception','prior']
    for model,path in cfg['models'].items():
        for cond,idcol in [('clean','clean_id'),('real','real_id')]:
            d = keyed(report.file(path[cond]))
            assert set(pairs[idcol]) == set(d)
            assert all(d[i]['task'] == t and str(d[i]['patient_id']) == p for i,t,p in zip(pairs[idcol],pairs.task,pairs.patient_id))
            for metric in ['valid','format_valid','exact','within_tolerance','abs_error']:
                pairs[model+'_'+cond+'_'+metric] = [d[i]['scores'].get(metric,np.nan) for i in pairs[idcol]]
    ps = {i:prior_score(clean[i]) for i in pairs.clean_id.unique()}
    for cond in ['clean','real']:
        for metric in ['valid','format_valid','exact','within_tolerance','abs_error']:
            pairs['prior_'+cond+'_'+metric] = [ps[i].get(metric,np.nan) for i in pairs.clean_id]
    pairs['reference'] = [clean[i]['answer']['value'] for i in pairs.clean_id]
    # invalids fail utility; paired errors use rows valid across models & conditions
    for model in models:
        for cond in ['clean','real']:
            p = model+'_'+cond+'_'
            x = np.zeros(len(pairs))
            for t in tasks:
                mask = pairs.task.eq(t)
                if t == 'rate':
                    v = 1/(1+pd.to_numeric(pairs.loc[mask,p+'abs_error'],errors='coerce')/10)
                else:
                    v = pairs.loc[mask,p+('exact' if t in ('count','comparison') else 'within_tolerance')].astype(float)
                x[mask] = v.fillna(0)*pairs.loc[mask,p+'valid'].astype(float)*pairs.loc[mask,p+'format_valid'].astype(float)
            pairs[p+'utility'] = x
    patients = sorted(pairs.patient_id.unique())
    pidx = {p:i for i,p in enumerate(patients)}
    # reuse patient weights across tasks, variants & conditions
    rng = np.random.default_rng(report.settings.seed)
    W = rng.multinomial(len(patients),np.ones(len(patients))/len(patients),size=report.settings.reps).astype(float)

    def stat(d,cols):
        ids = d.patient_id.map(pidx).to_numpy()
        v = d[cols].to_numpy(float)
        ok = np.isfinite(v)
        sums = np.zeros((len(patients),len(cols)))
        ns = sums.copy()
        np.add.at(sums,ids,np.where(ok,v,0))
        np.add.at(ns,ids,ok)
        den = W@ns
        boot = np.divide(W@sums,den,out=np.full_like(den,np.nan),where=den > 0)
        est = np.divide(sums.sum(0),ns.sum(0),out=np.full(len(cols),np.nan),where=ns.sum(0) > 0)
        return np.vstack([est,boot])

    def ci(x):
        return [x[0],*np.nanquantile(x[1:],[.025,.975])]
    metrics = []
    gains = []
    contrasts = []
    cols = [m+'_'+c+'_utility' for m in models for c in ['clean','real']]
    ecols = [m+'_'+c+'_abs_error' for m in models for c in ['clean','real']]
    for scope in ['all_variants','physical_only']+sorted(pairs.variant.unique()):
        d = pairs if scope == 'all_variants' else pairs[~pairs.variant.str.startswith('digital')] if scope == 'physical_only' else pairs[pairs.variant == scope]
        cache = {}
        for task in tasks:
            sub = d[d.task == task]
            if task == 'comparison':
                # class-balanced accuracy, not ordinary pooled exact accuracy
                arr = np.mean([stat(sub[sub.reference == v],cols) for v in sub.reference.unique()],axis=0)
                name = 'balanced_accuracy'
            else:
                arr = stat(sub,cols)
                name = 'rate_utility' if task == 'rate' else 'exact_accuracy' if task == 'count' else 'within_tolerance'
            cache[task] = (arr,sub,name)
        # four equally weighted higher-is-better utilities (comparison excluded)
        noncomp = d[d.task != 'comparison']
        cache['macro_no_comparison'] = (np.mean([cache[t][0] for t in tasks if t != 'comparison'],axis=0),noncomp,'macro_utility')
        for task,(arr,sub,name) in cache.items():
            g0 = arr[:,2]-arr[:,0]
            g1 = arr[:,3]-arr[:,1]
            p0 = arr[:,4]-arr[:,0]
            p1 = arr[:,5]-arr[:,1]
            # inspect original resampled denominators without changing the ratio estimator
            for model,v in [('grounding',g0[1:]),('perception',p0[1:])]:
                report.add('retention_denominators',scope=scope,task=task,model=model,draws=len(v),
                           zero=int((v == 0).sum()),near_zero=int((abs(v) <= 1e-12).sum()),
                           nonfinite=int((~np.isfinite(v)).sum()),min_abs=float(np.nanmin(abs(v))))
            for name_,x in [('G_minus_P_retention_ratio',g1/g0-p1/p0),('G_minus_P_real_clean_change',(arr[:,3]-arr[:,2])-(arr[:,5]-arr[:,4]))]:
                est,lo,hi = ci(x)
                contrasts.append(dict(scope=scope,task=task,metric=name_,
                    estimate=est,ci_low=lo,ci_high=hi,n_pairs=len(sub),n_patients=sub.patient_id.nunique()))
            for mi,m in enumerate(models):
                c,r = arr[:,2*mi],arr[:,2*mi+1]
                for condition,x in [('clean',c),('real',r),('real_minus_clean',r-c)]:
                    est,lo,hi = ci(x)
                    metrics.append(dict(scope=scope,task=task,metric=name,model=m,condition=condition,
                        estimate=est,ci_low=lo,ci_high=hi,
                        n_pairs=len(sub),n_clean=sub.clean_id.nunique(),n_patients=sub.patient_id.nunique()))
                if m in ['grounding','perception']:
                    for baseline,bi in [('pretrained',0),('prior',3)]:
                        gc = c-arr[:,2*bi]
                        gr = r-arr[:,2*bi+1]
                        ce,cl,ch = ci(gc)
                        re,rl,rh = ci(gr)
                        de,dl,dh = ci(gr-gc)
                        # report the signed ratio only if the clean gain CI is above zero
                        rat = np.divide(gr,gc,out=np.full_like(gr,np.nan),where=gc != 0)
                        ok = cl > 0
                        ra,rlo,rhi = ci(rat) if ok else (np.nan,np.nan,np.nan)
                        gains.append(dict(scope=scope,task=task,metric=name,model=m,baseline=baseline,
                            clean_gain=ce,clean_lo=cl,clean_hi=ch,real_gain=re,real_lo=rl,real_hi=rh,
                            gain_change=de,change_lo=dl,change_hi=dh,retention_ratio=ra,ratio_lo=rlo,ratio_hi=rhi,
                            ratio_status='defined' if ok else 'unstable_or_nonpositive_clean_gain',
                            n_pairs=len(sub),n_clean=sub.clean_id.nunique(),n_patients=sub.patient_id.nunique()))
            if task in ['count','rate','interval','amplitude']:
                # marginal MAEs use valid rows; paired gains use common valid rows
                err = sub.copy()
                err[ecols] = err[ecols].apply(pd.to_numeric,errors='coerce')
                marg = stat(err,ecols)
                common = err.dropna(subset=ecols)
                joint = stat(common,ecols)
                for mi,m in enumerate(models):
                    for ci_,cond in enumerate(['clean','real']):
                        est,lo,hi = ci(marg[:,2*mi+ci_])
                        valid = err[err[ecols[2*mi+ci_]].notna()]
                        metrics.append(dict(scope=scope,task=task,metric='mae_valid',model=m,condition=cond,
                            estimate=est,ci_low=lo,ci_high=hi,
                            n_pairs=len(valid),n_clean=valid.clean_id.nunique(),n_patients=valid.patient_id.nunique()))
                    c,r = joint[:,2*mi],joint[:,2*mi+1]
                    for cond,x in [('clean',c),('real',r),('real_minus_clean',r-c)]:
                        est,lo,hi = ci(x)
                        metrics.append(dict(scope=scope,task=task,metric='mae_common_valid',model=m,condition=cond,
                            estimate=est,ci_low=lo,ci_high=hi,
                            n_pairs=len(common),n_clean=common.clean_id.nunique(),n_patients=common.patient_id.nunique()))
                    if m in ['grounding','perception']:
                        for baseline,bi in [('pretrained',0),('prior',3)]:
                            gc = joint[:,2*bi]-c
                            gr = joint[:,2*bi+1]-r
                            ce,cl,ch = ci(gc)
                            re,rl,rh = ci(gr)
                            de,dl,dh = ci(gr-gc)
                            ok = cl > 0
                            rat = np.divide(gr,gc,out=np.full_like(gr,np.nan),where=gc != 0)
                            ra,rlo,rhi = ci(rat) if ok else (np.nan,np.nan,np.nan)
                            gains.append(dict(scope=scope,task=task,metric='mae_common_valid',model=m,baseline=baseline,
                                clean_gain=ce,clean_lo=cl,clean_hi=ch,real_gain=re,real_lo=rl,real_hi=rh,
                                gain_change=de,change_lo=dl,change_hi=dh,retention_ratio=ra,ratio_lo=rlo,ratio_hi=rhi,
                                ratio_status='defined' if ok else 'unstable_or_nonpositive_clean_gain',
                                n_pairs=len(common),n_clean=common.clean_id.nunique(),n_patients=common.patient_id.nunique()))
        print('done',scope,flush=True)
    metrics = pd.DataFrame(metrics)
    gains = pd.DataFrame(gains)
    metrics.to_csv(root/'metrics.csv',index=False)
    gains.to_csv(root/'gains.csv',index=False)
    pd.DataFrame(contrasts).to_csv(root/'direct_contrasts.csv',index=False)
