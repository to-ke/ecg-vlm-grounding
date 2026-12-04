"""Beat-agreement spatial scores, checkpoint composites and jointly correct-panel contrasts."""
import hashlib,itertools
import numpy as np
import pandas as pd
from ecgtrain.eval_checkpoint import utility as score_utility
from .bootstrap import means,summarize,sums,ratio
from .inputs import manifest,predictions,sha,jsonl

PRIMARY = ['grounding','perception','exposure','statistical_prior','qwen_original','gemini']
FIXED = ['grounding_4104','perception_4104']
SPATIAL = {'localize_box':['iou'],'box_wave':['iou'],'point_fiducial':['timing_error_ms','voltage_error_mv']}
STEPS = dict(grounding=4100,perception=3900,exposure=2736,grounding_4104=4104,perception_4104=4104)
def eligibility(raw,contract,manifest,out):
    ids = raw[(raw.model == 'grounding')&raw.task.isin(SPATIAL)][['sample_id','patient_id','task']].copy()
    assert ids.groupby('task').size().eq(100).all() and len(ids) == 300
    if contract:
        ct = pd.read_csv(contract,dtype=str,keep_default_na=False)
        assert {'sample_id','status','cohort'} <= set(ct)
        ct = ct[ct.cohort.str.strip() == 'test_900'].copy()
        ct['sample_id'] = ct.sample_id.str.strip()
        assert not ct.sample_id.duplicated().any() and (ct.sample_id != '').all()
        assert set(ids.sample_id) == set(ct.sample_id),'test_900 contract must equal all 300 spatial IDs'
        assert set(ct.status.str.strip()) <= {'agree','differ','ambiguous','unresolved'},'Unknown contract status'
        ids = ids.merge(ct,how='left',on='sample_id',validate='one_to_one',suffixes=('','_contract'))
        for key in ['patient_id','task']:
            if key+'_contract' in ids:
                assert ids[key].eq(ids[key+'_contract']).all()
        if 'panel_type' in ids:
            panel = ids.sample_id.map(lambda sid:'strip' if manifest[sid]['targets'][0]['panel'] == 12 else 'short')
            assert panel.eq(ids.panel_type).all(),'Panel type disagrees with the locked manifest'
        ids['eligible'] = ids.status.str.strip() == 'agree'
        reason = next((k for k in ['exclusion_reason','reason','disagreement_reason'] if k in ids),None)
        ids['audit_reason'] = ids.status.str.strip().replace('','unspecified status')
        if reason:
            ids.loc[(~ids.eligible)&ids[reason].ne(''),'audit_reason'] = ids[reason]
    else:
        ids['eligible'] = pd.NA
        ids['audit_reason'] = 'Contract unavailable'
    ids.to_csv(out/'spatial_eligibility.csv',index=False)
    ids.groupby(['task','eligible','audit_reason'],dropna=False).size().rename('questions').reset_index().to_csv(out/'spatial_counts.csv',index=False)
    return ids

def spatial(raw,ids,out,settings):
    results,pairs,coverage = [],[],[]
    cohorts = [('full',set(ids.sample_id))]
    cohorts.append(('agree',set(ids.loc[ids.eligible,'sample_id'])))
    for cohort,allowed in cohorts:
        for task,keys in SPATIAL.items():
            want = sorted(set(ids.loc[ids.task == task,'sample_id'])&allowed)
            if not want:
                continue
            data = {}
            for model in PRIMARY+FIXED:
                g = raw[(raw.task == task)&(raw.model == model)].set_index('sample_id').loc[want].reset_index()
                assert list(g.sample_id) == want
                data[model] = g
                coverage.append(dict(cohort=cohort,task=task,model=model,
                    questions=len(want),patients=g.patient_id.nunique(),
                    ordered_sample_ids_sha256=hashlib.sha256(chr(10).join(g.sample_id).encode()).hexdigest()))
                for r in means(g[keys].to_dict('records'),g.patient_id.tolist(),settings):
                    results.append(dict(cohort=cohort,task=task,model=model,checkpoint=STEPS.get(model),**r))
            for left,right in [*itertools.combinations(PRIMARY,2),tuple(FIXED),('grounding_4104','grounding'),('perception_4104','perception')]:
                a,b = data[left],data[right]
                assert a.patient_id.equals(b.patient_id)
                for r in means(b[keys].to_dict('records'),b.patient_id.tolist(),settings,right=a[keys].to_dict('records')):
                    pairs.append(dict(cohort=cohort,task=task,minuend=left,subtrahend=right,**r))
    pd.DataFrame(coverage).to_csv(out/'spatial_model_coverage.csv',index=False)
    df = pd.DataFrame(results)
    comp = pd.DataFrame(pairs)
    for name,table,ids_cols in [('spatial_metrics',df,['task','model','metric']),('spatial_contrasts',comp,['task','minuend','subtrahend','metric'])]:
        table.to_csv(out/(name+'.csv'),index=False)

def composites(eligibility,manifest,utility,exact,settings):
    patients = {sid:r['source']['patient_id'] for sid,r in manifest.items()}
    arms = ['grounding','perception',*FIXED]
    kept = set(eligibility.loc[eligibility.eligible,'sample_id'])
    records = []
    for cohort in ['full','agree']:
        for scope in ['spatial_3','overall_9']:
            ids = sorted(sid for sid,r in manifest.items() if (r['task'] in SPATIAL or scope == 'overall_9') and (cohort == 'full' or r['task'] not in SPATIAL or sid in kept))
            task = np.array([manifest[sid]['task'] for sid in ids])
            label = task.astype(object)
            for i in np.flatnonzero(task == 'comparison'):
                label[i] = 'comparison_'+manifest[ids[i]]['answer']['value']
            task_names,cols = np.unique(label,return_inverse=True)
            weights = np.array([.5 if t.startswith('comparison') else 1. for t in task_names])
            weight_norm = weights/weights.sum()
            vals = np.array([[utility[arm][sid] for arm in arms] for sid in ids])
            # weight comparison classes equally
            for i in np.flatnonzero(task == 'comparison'):
                for j,arm in enumerate(arms):
                    vals[i,j] = exact[arm][ids[i]]
            def prepare(inv,n):
                den = np.zeros((n,len(task_names)))
                num = np.zeros((n,len(task_names),len(arms)))
                np.add.at(den,(inv,cols),1)
                np.add.at(num,(inv,cols),vals)
                def estimate(w):
                    sums = (w@num.reshape(n,-1)).reshape(len(w),len(task_names),len(arms))
                    arm_means = ((sums/(w@den)[:,:,None])*weight_norm[None,:,None]).sum(axis=1)
                    g,p,gf,pf = arm_means.T
                    return dict(zip(arms,arm_means.T))|dict(selected_gap=g-p,fixed_gap=gf-pf,fixed_minus_selected_gap=(gf-pf)-(g-p))
                return estimate
            # reuse the same patient draw across the full 1H evaluation cohort
            universe = sorted({patients[sid] for sid,r in manifest.items() if cohort == 'full' or r['task'] not in SPATIAL or sid in kept})
            lookup = {pid:i for i,pid in enumerate(universe)}
            inv = np.array([lookup[patients[sid]] for sid in ids])
            for r in summarize(universe,lambda _inv,n:prepare(inv,n),settings):
                r.update(resampled_patients=len(universe),n_units=len(ids),n_clusters=len(set(inv)))
                records.append(dict(cohort=cohort,scope=scope,**r))
    return pd.DataFrame(records)

def conditional(ids,data,settings):
    res = []
    for cohort,keep in [('full',set(ids.sample_id)),('agree',set(ids.loc[ids.eligible,'sample_id']))]:
        for t,keys in SPATIAL.items():
            task = data[(data.task == t)&data.sample_id.isin(keep)]
            g = task[task.model == 'grounding'].set_index('sample_id')
            for model in task.model.unique():
                if model == 'grounding':
                    continue
                p = task[task.model == model].set_index('sample_id').loc[g.index]
                joint = (g.correct_panel == 1)&(p.correct_panel == 1)
                if not joint.any():
                    continue
                for r in means(p.loc[joint,keys].to_dict('records'),
                    g.loc[joint,'patient_id'].tolist(),settings,
                    right=g.loc[joint,keys].to_dict('records')):
                    res.append(dict(cohort=cohort,task=t,comparator=model,**r))
    return pd.DataFrame(res)


def predicted_panel(s,pred):
    if pred is None:
        return -2
    rend = s['render']
    panels = rend['panels']
    # group shared baselines into three rows & a rhythm strip
    indices = sorted(range(len(panels)),key=lambda j:panels[j]['baseline_y_px'])
    bands = []
    for j in indices:
        if not bands or abs(panels[j]['baseline_y_px']-panels[bands[-1][0]]['baseline_y_px']) > 2:
            bands.append([])
        bands[-1].append(j)
    assert sorted(map(len,bands)) == [1,4,4,4]
    ys = np.array([np.mean([panels[j]['baseline_y_px'] for j in b]) for b in bands])
    edges = np.r_[ys[0]-(ys[1]-ys[0])/2,(ys[:-1]+ys[1:])/2,ys[-1]+(ys[-1]-ys[-2])/2]
    def locate(p):
        v = np.linalg.solve(rend['homography'],[*p,1.])
        x,y = v[:2]/v[2]
        k = np.searchsorted(edges,y,side='right')-1
        if k < 0 or k >= len(bands):
            return -1
        for j in bands[k]:
            a = panels[j]
            start = a['x0_px']
            end = start+(a['t_end_s']-a['t_start_s'])*a['px_per_s']
            if start <= x <= end:
                return j
        return -1
    w,h = s['image']['width_px'],s['image']['height_px']
    center = (np.asarray(pred['value']).reshape(-1,2)*[w,h]/1000).mean(axis=0)
    return locate(center)

def selected_composites(sm,scores,settings):
    out = []
    composites = {'spatial':['localize_box','box_wave','point_fiducial'],
        'nonspatial':['count','rate','interval','amplitude','comparison','layout'],
        'four_task':['count','rate','interval','amplitude']}
    wide = pd.DataFrame(scores).sort_index(axis=1)
    for composite,tasks in composites.items():
        ids = sorted(i for i,s in sm.items() if s.task.value in tasks)
        strata = np.array([sm[i].task.value if sm[i].task.value != 'comparison' else 'comparison_'+sm[i].answer.value for i in ids])
        labels = np.unique(strata)
        z = (strata[:,None] == labels).astype(float)
        w = np.array([.5 if k.startswith('comparison_') else 1. for k in labels])/len(tasks)
        for base,model in [(None,a) for a in wide.columns]+list(itertools.combinations(wide.columns,2)):
            v = wide.loc[ids,model].to_numpy()-(wide.loc[ids,base].to_numpy() if base else 0)
            def prep(inv,n):
                den = sums(z,inv,n)
                num = sums(z*v[:,None],inv,n)
                return lambda weights:{composite:ratio(weights@num,weights@den)@w}
            out.extend(dict(model=model,comparator=base,**r) for r in summarize([sm[i].source.patient_id for i in ids],prep,settings))
    return pd.DataFrame(out)

def localization(report,cfg,out):
    path = report.file(cfg['manifest'])
    samples = manifest(report,path,'test','perception')
    refs = {sid:s.model_dump(mode='json') for sid,s in samples.items()}
    rows,utility,exact = [],{},{}
    all_scores = {}
    for model in PRIMARY+FIXED:
        spec = cfg['models'][model]
        preds = predictions(report,model,spec,samples,sha(path))
        assert preds.keys() == samples.keys() and not report.tables['integrity'],model
        if model in ['grounding','perception',*FIXED]:
            utility[model] = {r['sample_id']:r['selection_utility'] for r in jsonl(report.file(spec['scored']))}
            exact[model] = {i:r['scores']['exact'] for i,r in preds.items() if refs[i]['task'] == 'comparison'}
        all_scores[model] = {}
        for sid,r in preds.items():
            s = samples[sid]
            val = score_utility(s.task.value,r['scores'],s.image.width_px,s.image.height_px)
            if model in utility:
                assert np.isclose(val,utility[model][sid],rtol=0,atol=1e-12)
            all_scores[model][sid] = val
            if s.task.value in SPATIAL and model in PRIMARY:
                panel = predicted_panel(refs[sid],r['parsed'])
            else:
                panel = None
            rows.append(dict(model=model,sample_id=sid,task=s.task.value,patient_id=s.source.patient_id,pred_panel=panel,**r['scores']))
    raw = pd.DataFrame(rows)
    ids = eligibility(raw,report.file(cfg['beat_agreement']),refs,out)
    spatial(raw,ids,out,report.settings)
    panels = pd.read_csv(report.file(cfg['panel_assignments']),dtype={'patient_id':str})
    assert not panels.duplicated(['sample_id','model']).any()
    assert all(refs[r.sample_id]['source']['patient_id'] == r.patient_id and refs[r.sample_id]['task'] == r.task
               for r in panels.itertuples())
    use = raw[raw.pred_panel.notna()].copy()
    use['correct_panel'] = [int(r.pred_panel == refs[r.sample_id]['targets'][0]['panel']) for r in use.itertuples()]
    keys = ['model','sample_id']
    joined = use.merge(panels,on=keys,validate='one_to_one',suffixes=('','_archived'))
    assert len(joined) == len(use) == len(panels)
    assert joined.correct_panel.equals(joined.correct_panel_archived)
    selected_composites(samples,{m:all_scores[m] for m in PRIMARY},report.settings).to_csv(out/'selected_composites.csv',index=False)
    conditional(ids,use,report.settings).to_csv(out/'joint_panel_contrasts.csv',index=False)
    composites(ids,refs,utility,exact,report.settings).to_csv(out/'checkpoint_composites.csv',index=False)
