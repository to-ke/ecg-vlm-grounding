"""Matched and full-cohort degraded-image sensitivity analyses."""
import csv
from collections import Counter,defaultdict
from ecgtrain import mvp
from .inputs import manifest,predictions,sha
from .perception import estimates,values

def real(report,cfg):
    rp,cp = report.file(cfg['real_manifest']),report.file(cfg['clean_manifest'])
    real_s,clean_s = manifest(report,rp,cfg['split']),manifest(report,cp,cfg['split'])
    cols = cfg['columns']
    if not {'real_id','clean_id'} <= cols.keys() or set(cols)-{'real_id','clean_id','record','degradation'}:
        raise ValueError('Specify verified pair-table columns real_id, clean_id and optional record/degradation')
    if not cfg.get('mapping_source'):
        raise ValueError('Describe the source of the matching table and underlying record identity')
    with report.file(cfg['pairs']).open(newline="") as f:
        reader = csv.DictReader(f)
        if not set(cols.values()) <= set(reader.fieldnames or ()):
            raise ValueError(f"Mapping columns absent; actual header: {reader.fieldnames}")
        pairs = [{k:r[v].strip() for k,v in cols.items()} for r in reader]
    if cfg.get('full_record_source') not in (None,'source.record_id'):
        raise ValueError('full_record_source can only confirm the contract source.record_id')
    counts = Counter(p['real_id'] for p in pairs)
    variants = {p['real_id']:p['degradation'] for p in pairs if p.get('degradation') and counts[p['real_id']] == 1}
    accepted = {}
    underlying_clean = {}
    clean_record = {}
    real_record = {}
    for p in pairs:
        rid,cid = p['real_id'],p['clean_id']
        r,c = real_s.get(rid),clean_s.get(cid)
        if counts[rid] != 1 or not r or not c:
            report.issue('pairs',rid,'duplicate_real_mapping' if counts[rid] != 1 else 'unknown_pair_id',clean_id=cid)
            continue
        if (r.task != c.task or r.answer.measure != c.answer.measure or r.answer.unit != c.answer.unit
                or r.question.template_id != c.question.template_id
                or r.question.text != c.question.text
                or r.task.value in mvp.NUMERIC | {'comparison','layout'} and r.answer.value != c.answer.value):
            report.issue('pairs',rid,'inconsistent_pair_semantics',clean_id=cid)
            continue
        # The pair file establishes image correspondence. A declared record column
        # can bridge dataset namespaces. Without one, only exact record IDs match.
        rec = p.get('record',r.source.record_id)
        if not rec or ('record' not in cols and rec != c.source.record_id):
            report.issue('pairs',rid,'unverified_record_link',clean_id=cid)
            continue
        if clean_record.setdefault(c.source.record_id,rec) != rec or real_record.setdefault(r.source.record_id,rec) != rec:
            raise ValueError('Conflicting underlying record assignments in pair table')
        if underlying_clean.setdefault(rec,c.source.record_id) != c.source.record_id:
            raise ValueError('One underlying record maps to multiple clean records')
        accepted[rid] = (cid,rec,p.get('degradation') or None)
    for rid in sorted(real_s.keys()-counts.keys()):
        report.issue('pairs',rid,'no_clean_mapping')
    report.add('coverage',model='real_inventory',full_real_n=len(real_s),clean_manifest_n=len(clean_s),
               mapping_rows=len(pairs),mapped_real_n=len(accepted),unmapped_real_n=len(real_s)-len(accepted),
               unique_matched_clean=len({x[0] for x in accepted.values()}))
    for name,paths in cfg['models'].items():
        rd = predictions(report,name+':real',paths['real'],real_s,sha(rp))
        cd = predictions(report,name+':clean',paths['clean'],clean_s,sha(cp))
        matched = [i for i in sorted(accepted) if i in rd and accepted[i][0] in cd]
        report.add('coverage',model=name,full_real_n=len(real_s),full_real_scored=len(rd),matched_n=len(matched),
                   mapped_without_both_predictions=len(accepted)-len(matched))
        for rid in sorted(accepted.keys()-set(matched)):
            report.issue(name,rid,'pair_missing_eligible_prediction',clean_id=accepted[rid][0])
        buckets = defaultdict(list)
        for rid in matched:
            cid,rec,degradation = accepted[rid]
            s = real_s[rid]
            task,measure = s.task.value,s.answer.measure.value if s.answer.measure else ""
            buckets[(task,measure,None)].append(rid)
            if degradation:
                buckets[(task,measure,degradation)].append(rid)
            report.add('real_pairs',model=name,real_id=rid,clean_id=cid,underlying_record=rec,
                       task=task,measure=measure,degradation=degradation,real_scores=rd[rid]['scores'],
                       clean_scores=cd[cid]['scores'])
        for (task,measure,degradation),ids in buckets.items():
            cls = [accepted[i][1] for i in ids]
            clean = [values(clean_s[accepted[i][0]],cd[accepted[i][0]]) for i in ids]
            degraded = [values(real_s[i],rd[i]) for i in ids]
            label = dict(model=name,task=task,measure=measure,degradation=degradation)
            for scope,inputs in [('matched_clean',[clean]),('matched_real',[degraded]),
                                  ('real_minus_clean',[clean,degraded])]:
                estimates(report,'real_robustness',label | {'scope':scope},cls,*inputs)
        full = defaultdict(list)
        for i in sorted(rd):
            s = real_s[i]
            group = (s.task.value,s.answer.measure.value if s.answer.measure else "")
            full[(*group,None)].append(i)
            if i in variants:
                full[(*group,variants[i])].append(i)
        for (task,measure,degradation),ids in full.items():
            if cfg.get('full_record_source') != 'source.record_id' and any(
                    real_s[i].source.record_id not in real_record for i in ids):
                report.issue(name,"",'full_real_underlying_record_unavailable',task=task,measure=measure)
                cls = None
            else:
                cls = [real_record.get(real_s[i].source.record_id,real_s[i].source.record_id) for i in ids]
            estimates(report,'real_robustness',dict(model=name,task=task,measure=measure,degradation=degradation,scope='full_real_observed'),
                      cls,[values(real_s[i],rd[i]) for i in ids])

def localization(report,cfg,crops=False):
    from itertools import combinations
    import numpy as np
    import json
    path = report.file(cfg['manifest'])
    samples = manifest(report,path,cfg['split'])
    exclusion_records = None
    for model in cfg['models']:
        records = json.loads(report.file(cfg['exclusions'][model]).read_text())
        omitted = {r[0] for r in records}
        assert len(records) == len(omitted) and omitted <= samples.keys()
        assert all(samples[i].task.value == task for i,reason,task in records)
        entries = {tuple(r) for r in records}
        assert exclusion_records is None or entries == exclusion_records
        exclusion_records = entries
    excluded = {r[0] for r in exclusion_records}
    use = {i:s for i,s in samples.items() if i not in excluded}
    models = {m:predictions(report,m,spec,use,sha(path)) for m,spec in cfg['models'].items()}
    assert all(rows.keys() == use.keys() for rows in models.values()) and not report.tables['integrity']
    report.add('coverage',suite='crops' if crops else 'ludb',total=len(samples),eligible=len(use),excluded=len(excluded))
    for task,metric in [('localize_box','iou'),('box_wave','iou'),('point_fiducial','timing_error_ms')]:
        ids = sorted(i for i,s in use.items() if s.task.value == task)
        if crops:
            native = [i for i in ids if i.endswith('__crop')]
            assert set(ids) == set(native)|{i+'_x2' for i in native}
            ids = native
            for i in ids:
                a,b = use[i],use[i+'_x2']
                assert a.source == b.source and a.question == b.question and a.task == b.task and a.answer == b.answer
                assert (b.image.width_px,b.image.height_px) == (2*a.image.width_px,2*a.image.height_px)
                assert a.image.sha256 != b.image.sha256
                np.testing.assert_allclose(np.diag([2,2,1])@np.array(a.render.homography),b.render.homography)
                for u,v in zip(a.targets,b.targets,strict=True):
                    assert u.signal_ref == v.signal_ref and (u.feature,u.beat,u.panel,u.lead) == (v.feature,v.beat,v.panel,v.lead)
                    np.testing.assert_allclose(2*np.array(u.xy_px if u.kind == 'point' else u.box_px),
                                               v.xy_px if v.kind == 'point' else v.box_px)
        clusters = [use[i].source.record_id for i in ids]
        values = {}
        for m,rows in models.items():
            vals = []
            for i in ids:
                x = rows[i]['scores'][metric]
                if crops:
                    y = rows[i+'_x2']['scores'][metric]
                    x = y-x if x is not None and y is not None else None
                vals.append({metric:x})
            values[m] = vals
            estimates(report,'crop_changes' if crops else 'ludb_metrics',dict(task=task,model=m),clusters,vals)
        for left,right in combinations(models,2):
            estimates(report,'crop_interactions' if crops else 'ludb_contrasts',dict(task=task,minuend=left,subtrahend=right),
                      clusters,values[right],values[left])
