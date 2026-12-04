"""PR/ST triplets with patient-clustered paired uncertainty."""
from .bootstrap import means
from collections import Counter,defaultdict
from itertools import combinations
import math

from .inputs import check_reference,manifest,predictions,sha
from .perception import estimates,values

def sign(x):
    return int(x > 0)-int(x < 0)

def group_result(members,predictions_by_id):
    roles = {}
    errors = []
    for s in members:
        try:
            check_reference(s)
        except ValueError as exc:
            errors.append(str(exc))
        role = s.group.role.value
        if role in roles:
            errors.append('duplicate_role')
        roles[role] = s
    if set(roles)-{'original','edited','control'}:
        errors.append('unexpected_role')
    semantics = {(s.task.value,s.answer.measure,s.answer.unit) for s in members}
    if len(semantics) != 1:
        errors.append('mixed_measure_or_unit')
    task,measure,unit = next(iter(semantics))
    tolerance = {'interval': 20.0,'amplitude': .05}.get(task)
    if tolerance is None or measure is None or unit is None or unit.value != {'interval':'ms','amplitude':'mV'}.get(task):
        errors.append('unsupported_measure_or_unit')
    complete = set(roles) == {'original','edited','control'} and not errors
    ref,pred,correct = {},{},{}
    for role in ('original','edited','control'):
        s = roles.get(role)
        p = predictions_by_id.get(s.sample_id) if s else None
        ref[role] = float(s.answer.value) if s and not errors else None
        pred[role] = p['parsed']['value'] if p and p['scores']['format_valid'] and not errors else None
        correct[role] = bool(p and not errors and p['scores']['within_tolerance'])
    supplied = all(s.sample_id in predictions_by_id for s in roles.values())
    valid = complete and all(v is not None for v in pred.values())
    def delta(mapping,role):
        if mapping[role] is not None and mapping['original'] is not None:
            return mapping[role]-mapping['original']
    observed,expected = delta(pred,'edited'),delta(ref,'edited')
    drift,control_ref = delta(pred,'control'),delta(ref,'control')
    direction = observed is not None and expected is not None and sign(observed) == sign(expected)
    stable = drift is not None and (abs(drift) <= tolerance or math.isclose(abs(drift),tolerance,abs_tol=1e-12))
    all_correct = complete and all(correct.values())
    metrics = {**{role+'_correct': bool(v) for role,v in correct.items()},
               'direction_correct': direction,'control_stable': stable,
               'all_three_correct': bool(all_correct),'joint_success': bool(all_correct and direction and stable),
               'invalid_or_incomplete': not valid,'incomplete': not complete or not supplied,
               'invalid_response_present': any(s.sample_id in predictions_by_id and
                   not predictions_by_id[s.sample_id]['scores']['format_valid'] for s in roles.values()),
               'predicted_delta': observed,'reference_delta': expected,
               'absolute_delta_error': abs(observed-expected) if None not in (observed,expected) else None,
               'magnitude_error': abs(abs(observed)-abs(expected)) if None not in (observed,expected) else None,
               'control_drift_abs': abs(drift) if drift is not None else None,'control_reference_delta': control_ref}
    return metrics,dict(task=task if len(semantics) == 1 else 'mixed',
                         measure=measure.value if measure and len(semantics) == 1 else None,
                         unit=unit.value if unit and len(semantics) == 1 else None,
                         roles={r:s.sample_id for r,s in roles.items()},
                         edits={r:s.group.edit for r,s in roles.items()},predictions=pred,references=ref,
                         structure_errors=errors,missing_roles=sorted({'original','edited','control'}-roles.keys()))

def counterfactual(report,cfg):
    path = report.file(cfg['manifest'])
    samples = manifest(report,path,cfg['split'])
    groups = defaultdict(list)
    for s in samples.values():
        if not s.group or s.group.kind.value != 'counterfactual' or not s.group.group_id:
            report.issue('manifest',s.sample_id,'missing_counterfactual_group')
        else:
            groups[s.group.group_id].append(s)
    report.add('coverage',model='group_inventory',expected_groups=cfg.get('expected_groups',113),
               observed_groups=len(groups),manifest_n=len(samples))
    if len(groups) != cfg.get('expected_groups',113):
        report.issue('manifest',"",'counterfactual_inventory_differs')
    patients = {}
    for gid,members in groups.items():
        first = members[0]
        if any(s.source.patient_id != first.source.patient_id for s in members):
            raise ValueError(f'Mixed patients in triplet {gid}')
        patients[gid] = first.source.patient_id
        if cfg.get('expected_groups',113) == 113:
            assert len(members) == 3 and all(s.question == first.question and s.source == first.source for s in members)
            role = {s.group.role.value:s for s in members}
            assert role['edited'].answer.value > role['original'].answer.value == role['control'].answer.value
            assert role['edited'].group.edit.rsplit('_',1)[-1] != role['control'].group.edit.rsplit('_',1)[-1]
    metrics = {}
    for name,spec in cfg['models'].items():
        preds = predictions(report,name,spec,samples,sha(path))
        metrics[name] = {}
        for gid,members in sorted(groups.items()):
            score,details = group_result(members,preds)
            o,t,c = (details['predictions'][role] for role in ('original','edited','control'))
            drift = c-o if c is not None and o is not None else None
            target = score['predicted_delta']
            score.update(control_drift=drift,control_drift_abs_nonzero=drift is not None and drift != 0,
                         predicted_delta_nonzero=target is not None and target != 0)
            expected = score['reference_delta']
            fraction = target/expected if expected and target is not None else None
            score.update(signed_fraction_of_edit=fraction,absolute_fraction_of_edit=abs(fraction) if fraction is not None else None,
                         inertia=(target == 0) if target is not None else None)
            metrics[name][gid] = score
            report.add('counterfactual_groups',model=name,group_id=gid,patient_id=patients[gid],**details,**score)
            if details['structure_errors'] or details['missing_roles']:
                report.issue(name,gid,'group_structure',**details)
    strata = defaultdict(list)
    for gid,members in groups.items():
        units = {(s.task.value,s.answer.measure.value if s.answer.measure else "",s.answer.unit.value if s.answer.unit else "") for s in members}
        strata[next(iter(units)) if len(units) == 1 else ('mixed',"","")].append(gid)
    for names in [*((m,) for m in metrics),*combinations(metrics,2)]:
        for (task,measure,unit),gids in [*strata.items(),(('all',"",""),list(groups))]:
            ids = sorted(gids)
            if not ids:
                continue
            parts = [[metrics[name][i] for i in ids] for name in names]
            if task == 'all':
                # keep ms and mV separate
                parts = [[{k:v for k,v in row.items() if type(v) is bool} for row in rows] for rows in parts]
            label = {'model':names[0]} if len(names) == 1 else {'left':names[0],'right':names[1]}
            estimates(report,'counterfactual_summary' if len(names) == 1 else 'paired_differences',
                      dict(**label,task=task,measure=measure,unit=unit),[patients[i] for i in ids],*parts)


    for (_,measure,_),gids in strata.items():
        ids = sorted(gids)
        effects = {}
        for model,rows in metrics.items():
            target = [rows[i]['predicted_delta'] for i in ids]
            control = [rows[i]['control_drift'] for i in ids]
            expected = [rows[i]['reference_delta'] for i in ids]
            for edit,delta in [('target',target),('control',control)]:
                labels = ['correct','wrong'] if edit == 'target' else ['increased','decreased']
                counts = dict.fromkeys([*labels,'unchanged','invalid'],0)
                for x,ref in zip(delta,expected):
                    if x is None or (edit == 'target' and ref is None):
                        k = 'invalid'
                    elif x == 0:
                        k = 'unchanged'
                    else:
                        k = labels[0 if (sign(x) == sign(ref) if edit == 'target' else x > 0) else 1]
                    counts[k] += 1
                for k,n in counts.items():
                    report.add('response_decomposition',model=model,measure=measure,edit=edit,response=k,
                               count=n,denominator_triplets=len(ids),patients=len({patients[i] for i in ids}),
                               percent=100*n/len(ids))
            for population in ['all locked triplets','jointly valid triplets']:
                use = [j for j,(t,c) in enumerate(zip(target,control)) if population == 'all locked triplets'
                       or (t is not None and c is not None)]
                if not use:
                    continue
                for endpoint in ['any change','increase']:
                    def positive(x):
                        return x is not None and (x != 0 if endpoint == 'any change' else x > 0)
                    t = [positive(target[j]) for j in use]
                    c = [positive(control[j]) for j in use]
                    diffs = [{'gap':100*(v-u)} for v,u in zip(t,c)]
                    pts = [patients[ids[j]] for j in use]
                    r, = means(diffs,pts,report.settings)
                    n = len(t)
                    both = sum(v and u for v,u in zip(t,c))
                    report.add('target_control',model=model,measure=measure,population=population,endpoint=endpoint,
                               n=n,patients=len(set(pts)),target_yes=sum(t),control_yes=sum(c),target_only=sum(t)-both,
                               control_only=sum(c)-both,both=both,neither=n-sum(t)-sum(c)+both,
                               target_percent=100*sum(t)/n,control_percent=100*sum(c)/n,
                               target_minus_control_pp=r['estimate'],ci95_low_pp=r['ci_low'],ci95_high_pp=r['ci_high'])
                    if population == 'all locked triplets':
                        effects[model,endpoint] = diffs
        if 'grounding' in metrics and 'perception' in metrics:
            for endpoint in ['any change','increase']:
                r, = means(effects['perception',endpoint],[patients[i] for i in ids],report.settings,effects['grounding',endpoint])
                report.add('specificity_contrasts',measure=measure,endpoint=endpoint,minuend='grounding',subtrahend='perception',**r)
