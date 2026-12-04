import csv
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from ecgdata.contract import Sample
from ecgtrain import mvp,eval_diagnosis as dx
from ecgtrain._eval_shared import HASHES
from ecgtrain.analysis.bootstrap import Settings,means
from ecgtrain.analysis.__main__ import run
from ecgtrain.analysis.diagnosis import estimator
from ecgtrain.analysis.counterfactual import group_result
from ecgtrain.analysis.inputs import Report,manifest,predictions,sha

SET = Settings(42,100)

def sample(sid,task='comparison',truth='yes',patient='p1',record=None,**overrides):
    kind,unit,measure = {
        'comparison':('yes_no',None,None),'interval':('ms','ms','pr'),
        'amplitude':('mV','mV','st'),'diagnosis':('label_set',None,None),
        'localize_box':('box',None,None),'point_fiducial':('point',None,None)
    }[task]
    text = ', '.join(truth) if task == 'diagnosis' else str(truth)
    row = dict(sample_id=sid,contract_version=2,source=dict(dataset='ptbxl',record_id=record or patient,
        patient_id=patient,split='test',strat_fold=10),
        image=dict(path=sid+'.png',width_px=1000,height_px=1000,sha256='a'*64),
        question=dict(text='Read the ECG',template_id='t',wording='template'),
        task=task,answer=dict(type=kind,value=truth,text=text,unit=unit,measure=measure),render=None)
    return row|overrides

def raw(sid,text,**extra):
    return dict(sample_id=sid,raw_response=text,**extra)

def metric(rows,key,**filters):
    hits = [r for r in rows if r['metric'] == key and all(r.get(k) == v for k,v in filters.items())]
    if len(hits) != 1:
        raise AssertionError(f"Expected one row for {key} {filters}, got {len(hits)}")
    return hits[0]

class BootstrapTests(unittest.TestCase):
    def test_patient_multiplicity_and_default_seed(self):
        self.assertEqual(Settings(),Settings(42,5000))
        rows = [{'x':v} for v in [0,0,0,1]]
        stats = means(rows,['A','A','A','B'],Settings())
        self.assertEqual(stats,means(rows,['A','A','A','B'],Settings()))
        self.assertEqual((stats[0]['estimate'],stats[0]['n_clusters']),(.25,2))
        self.assertEqual((stats[0]['ci_low'],stats[0]['ci_high']),(0,1))

    def test_jointly_defined_paired_and_shared_draws(self):
        a = [{'mae':1},{'mae':99},{'mae':None},{'mae':5}]
        b = [{'mae':3},{'mae':None},{'mae':100},{'mae':7}]
        r = means(a,['a','b','c','d'],SET,b)[0]
        self.assertEqual((r['n_scored'],r['estimate'],r['ci_low'],r['ci_high']),(2,2,2,2))
        self.assertLess(r['defined_replicates'],100)
        self.assertEqual(means(a,['a','b','c','d'],SET,a)[0]['ci_high'],0)

    def test_single_cluster_and_undefined_balanced_accuracy(self):
        r = means([{'specificity':1,'sensitivity':None}],['p'],SET)
        self.assertIsNone(metric(r,'balanced_accuracy')['estimate'])
        self.assertIsNone(metric(r,'specificity')['ci_low'])
        self.assertEqual(metric(r,'sensitivity')['defined_replicates'],0)

class Files(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.config = self.root/'config.json'
        self.config.write_text('{}')
        self.report = Report(self.config,SET)

    def lines(self,name,rows):
        path = self.root/name
        path.write_text("".join(json.dumps(r)+'\n' for r in rows))
        return name

    def execute(self,kind,cfg):
        self.config.write_text(json.dumps(cfg))
        with redirect_stdout(io.StringIO()):
            return run(kind,self.config,self.root/'out',SET).tables

    def test_primary_imbalance_templates_invalids_and_pairing(self):
        rows = [sample(str(i),truth='yes' if i == 9 else 'no',patient=str(i//2)) for i in range(10)]
        rows[9]['question']['template_id'] = 'minority'
        self.lines('ref',rows)
        self.lines('prior',[dict(sample_id=str(i),parsed={'kind':'label','value':'no'}) for i in range(10)])
        self.lines('qwen',[raw(str(i),'yes' if i == 9 else ('bad' if i == 0 else 'no')) for i in range(1,10)]+[raw('0','bad')])
        with patch.dict(HASHES['perception'],test=sha(self.root/'ref')):
            t = self.execute('primary',dict(split='test',manifest='ref',models={'prior':'prior','qwen':'qwen'}))
        rs = t['primary_comparison']
        f = dict(stratum='task',model='prior')
        self.assertEqual(metric(rs,'accuracy',**f)['estimate'],.9)
        self.assertEqual(metric(rs,'balanced_accuracy',**f)['estimate'],.5)
        self.assertEqual(metric(rs,'sensitivity',**f)['estimate'],0)
        self.assertIsNone(metric(rs,'balanced_accuracy',stratum='template',value='minority',model='prior')['estimate'])
        self.assertEqual(metric(rs,'format_valid',stratum='task',model='qwen')['format_valid_n'],9)
        cells = [r for r in t['confusion'] if r['model'] == 'qwen' and r['stratum'] == 'task']
        self.assertEqual(sum(r['count'] for r in cells),10)
        self.assertEqual(next(r['count'] for r in cells if (r['reference'],r['predicted']) == ('no','invalid')),1)
        paired = metric(t['paired_differences'],'balanced_accuracy',stratum='task')
        self.assertAlmostEqual(paired['estimate'],(.5+4/9)-.5)
        self.assertEqual(paired['n_clusters'],5)
        self.assertEqual(len(t['consolidated']),20)
        with (self.root/'out/paired_differences.csv').open() as f:
            saved = next(r for r in csv.DictReader(f) if r['metric'] == 'balanced_accuracy' and r['stratum'] == 'task')
        self.assertAlmostEqual(float(saved['estimate']),paired['estimate'])
        self.assertEqual((saved['ci_low'],saved['ci_high'],saved['ci_status']),('','','fewer_than_two_contributing_clusters'))
        with self.assertRaises(FileExistsError):
            run('primary',self.config,self.root/'out',SET)

    def test_reference_hash_score_conflicts_duplicates_and_missing(self):
        rows = [sample(str(i)) for i in range(9)]
        path = self.root/self.lines('ref',rows)
        s = manifest(self.report,path,'test')
        self.lines('pred',[raw('0','yes',sample_hash='wrong'),raw('1','yes',reference='no'),
                          raw('2','yes',scores={'exact':False}),raw('3','yes'),raw('3','no'),
                          raw('4','yes',patient_id='bad'),raw('5','yes',image_sha256='bad'),
                          raw('6','yes',run_spec={'cohort_sha':'bad'}),raw('7','yes'),raw('foreign','no')])
        valid = predictions(self.report,'q','pred',s,sha(path))
        self.assertEqual(set(valid),{'7'})
        reasons = {i['reason'] for i in self.report.tables['integrity']}
        self.assertEqual(reasons,{'mismatch:sample_hash','mismatch:reference','mismatch:scores',
            'duplicate_prediction','mismatch:patient_id','mismatch:image_sha256','mismatch:run_spec.cohort_sha',
            'missing_prediction','foreign_prediction'})

    def test_raw_scored_reconciliation_and_mixed_runs(self):
        rows = [sample('a'),sample('b')]
        s = {r['sample_id']:Sample.model_validate(r) for r in rows}
        self.lines('raw',[raw('a','yes'),raw('b','yes')])
        self.lines('scored',[raw('a','no')])
        self.assertFalse(predictions(self.report,'q',{'raw':'raw','scored':'scored'},s,'sha'))
        self.lines('mixed',[raw('a','yes',run_sha256='a'),raw('b','yes',run_sha256='b')])
        self.assertFalse(predictions(self.report,'q','mixed',s,'sha'))
        self.assertIn('mixed_run_identity',[r['reason'] for r in self.report.tables['integrity']])

    def test_locked_manifest_split_and_duplicate_guards(self):
        path = self.root/self.lines('ref',[sample('a')])
        with self.assertRaisesRegex(ValueError,'pinned'):
            manifest(self.report,path,'test','diagnosis')
        with self.assertRaisesRegex(ValueError,'mixed split'):
            manifest(self.report,path,'val')
        self.lines('ref',[sample('a'),sample('a')])
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            manifest(self.report,path,'test')

    def test_raw_scored_spatial_wrong_type_keeps_production_semantics(self):
        target = dict(kind='box',panel=None,lead='II',beat=1,feature='QRS',box_px=[0,0,100,100])
        s = Sample.model_validate(sample('a','localize_box',None,targets=[target]))
        self.lines('raw',[raw('a','[{"point_2d":[50,50]}]')])
        p = predictions(self.report,'q','raw',{'a':s},'x')['a']['scores']
        self.assertTrue(p['valid'])
        self.assertFalse(p['format_valid'])
        self.assertEqual((p['iou'],p['center_error_px']),(0,0))

    def test_counterfactual_roles_direction_magnitude_stability(self):
        rows = []
        log = []
        for gid in range(3):
            for role,ref,pred in [('original',100,'105 ms'),('edited',140,'150 ms'),('control',100,'108 ms')]:
                if gid == 2 and role == 'edited':
                    continue
                sid = f"{gid}-{role}"
                rows.append(sample(sid,'interval',ref,group=dict(group_id=str(gid),kind='counterfactual',role=role)))
                log.append(raw(sid,'BAD' if gid == 1 and role == 'edited' else pred))
        t = self.execute('counterfactual',dict(split='test',manifest=self.lines('ref',rows),
            expected_groups=3,models={'q':self.lines('raw',log)}))
        specificity = next(r for r in t['target_control'] if r['endpoint'] == 'increase' and r['population'] == 'all locked triplets')
        self.assertEqual((specificity['n'],specificity['patients'],specificity['target_yes']),(3,1,1))
        self.assertIsNone(specificity['ci95_low_pp'])
        groups = t['counterfactual_groups']
        self.assertEqual((groups[0]['predicted_delta'],groups[0]['reference_delta'],groups[0]['magnitude_error']),(45,40,5))
        self.assertTrue(groups[0]['joint_success'])
        self.assertTrue(groups[1]['invalid_response_present'])
        self.assertFalse(groups[1]['incomplete'])
        self.assertTrue(groups[2]['incomplete'])
        self.assertEqual(metric(t['counterfactual_summary'],'joint_success',task='all')['estimate'],1/3)
        self.assertEqual(metric(t['counterfactual_summary'],'absolute_delta_error',task='interval')['n_scored'],1)

    def test_cf_duplicate_role_and_wrong_direction(self):
        roles = [('original',100,100),('edited',115,85),('control',100,130)]
        s = []
        preds = {}
        for role,val,pred in roles:
            item = Sample.model_validate(sample(role,'interval',val,group=dict(group_id='g',kind='counterfactual',role=role)))
            s.append(item)
            parsed = {'kind':'number','value':pred}
            preds[role] = {'parsed':parsed,'scores':mvp.score(mvp.Example(item,Path('.')),parsed)}
        result,_ = group_result(s,preds)
        self.assertFalse(result['direction_correct'])
        self.assertFalse(result['control_stable'])
        self.assertEqual(result['magnitude_error'],0)
        self.assertEqual(result['absolute_delta_error'],30)
        result,details = group_result(s+[s[0]],preds)
        self.assertTrue(result['invalid_or_incomplete'])
        self.assertIn('duplicate_role',details['structure_errors'])

    def test_real_matching_full_subset_same_record_and_invalid(self):
        real = [sample('r'+str(i),'interval',100,patient='person'+str(i//2),record='rec'+str(i//2)) for i in range(5)]
        clean = [sample('c'+str(i),'interval',100,record='rec'+str(i)) for i in range(3)]
        (self.root/'pairs.csv').write_text('rid,cid,variant\nr0,c0,photo\nr1,c0,scan\nr2,c1,photo\nr3,c1,scan\n')
        cfg = dict(split='test',real_manifest=self.lines('real',real),clean_manifest=self.lines('clean',clean),
                 pairs='pairs.csv',columns=dict(real_id='rid',clean_id='cid',degradation='variant'),
                 mapping_source='synthetic test mapping',models={'q':dict(
                 real=self.lines('rp',[raw(r['sample_id'],'bad' if i == 3 else '110 ms') for i,r in enumerate(real)]),
                 clean=self.lines('cp',[raw(c['sample_id'],'102 ms') for c in clean]))})
        t = self.execute('real',cfg)
        r = metric(t['real_robustness'],'abs_error',scope='real_minus_clean',degradation=None)
        self.assertEqual((r['estimate'],r['n_units'],r['n_scored'],r['n_clusters']),(8,4,3,2))
        self.assertEqual(metric(t['real_robustness'],'format_valid',scope='real_minus_clean',degradation=None)['estimate'],-.25)
        self.assertEqual(metric(t['real_robustness'],'abs_error',scope='full_real_observed',degradation=None)['n_units'],5)
        self.assertEqual(metric(t['real_robustness'],'abs_error',scope='matched_real',degradation='scan')['n_scored'],1)
        self.assertEqual(len(t['real_pairs']),4)
        self.assertIn('no_clean_mapping',[r['reason'] for r in t['integrity']])

    def test_real_ambiguous_unknown_mismatch_and_missing_metadata(self):
        (self.root/'pairs').write_text('r,c\na,u\na,u\nb,v\nc,w\nz,u\n')
        rows = [sample(k,record=k) for k in 'abc']
        clean = [sample(k,record='a',truth='no' if k == 'w' else 'yes') for k in 'uvw']
        cfg = dict(split='test',real_manifest=self.lines('real',rows),clean_manifest=self.lines('clean',clean),
                 pairs='pairs',columns={'real_id':'r','clean_id':'c'},mapping_source='synthetic',
                 models={'q':dict(real=self.lines('pr',[]),clean=self.lines('pc',[]))})
        with self.assertRaisesRegex(ValueError,'header'):
            self.execute('real',cfg|{'columns':{'real_id':'rid','clean_id':'cid'}})
        t = self.execute('real',cfg)
        self.assertEqual(t['coverage'][0]['mapped_real_n'],0)
        self.assertTrue({'unverified_record_link','inconsistent_pair_semantics','duplicate_real_mapping',
                         'unknown_pair_id'} <= {r['reason'] for r in t['integrity']})

    def test_common_diagnosis_reorders_labels_and_uses_fixed_threshold(self):
        refs = [['NORM'],['SR'],['NORM','SR'],['AFIB']]
        rows = [sample(str(i),'diagnosis',ref,patient=str(i//2)) for i,ref in enumerate(refs)]
        self.lines('refs',rows)
        self.lines('gen',[raw(str(i),p) for i,p in enumerate(['NORM','SR, FAKE','NORM, SR','SR'])])
        labels = list(reversed(dx.VOCAB))
        y = np.array([[t in ref for t in labels] for ref in refs])
        probs = np.where(y,.4,.1)
        np.savez(self.root/'cnn.npz',keys=list('3210'),v=labels,y=y[::-1],p=probs[::-1])
        spec = dict(npz='cnn.npz',keys=dict(ids='keys',labels='v',truth='y',probabilities='p'),
                  threshold=.4,operator='>=',threshold_source='validation',threshold_provenance='synthetic fixture')
        summary = dict(n=4,split='test',validation_selected_threshold=.4,micro_f1=1.,
            macro_f1_all_71=3/71,macro_f1_supported=1.,exact_label_set_accuracy=1.,
            micro_precision=1.,micro_recall=1.,macro_auroc=1.,macro_auprc=1.,curve_classes=3)
        (self.root/'reported.json').write_text(json.dumps(summary))
        spec['reported_metrics'] = 'reported.json'
        cfg = dict(split='test',manifest='refs',models={'generated':'gen','cnn':spec})
        with patch.dict(HASHES['diagnosis'],test=sha(self.root/'refs')):
            t = self.execute('diagnosis',cfg)
        rs = t['diagnosis_comparison']
        self.assertEqual(metric(rs,'micro_f1',model='cnn')['estimate'],1)
        self.assertEqual(metric(rs,'macro_auprc',model='cnn')['estimate'],1)
        self.assertEqual(metric(rs,'curve_classes',model='cnn')['estimate'],3)
        self.assertAlmostEqual(metric(rs,'macro_f1_all_71',model='cnn')['estimate'],3/71)
        self.assertAlmostEqual(metric(rs,'micro_f1',model='generated')['estimate'],6/9)
        self.assertEqual(metric(rs,'format_validity',model='generated')['estimate'],.75)
        self.assertFalse(any(r['metric'] == 'macro_auroc' and r['model'] == 'generated' for r in rs))
        self.assertFalse(any(r['metric'] == 'format_validity' and r['model'] == 'cnn' for r in rs))
        self.assertEqual(len(t['diagnosis_per_label']),142)
        self.assertEqual(len(t['reported_comparison']),9)
        self.assertTrue(all(r['agrees_within_1e_7'] for r in t['reported_comparison']))
        self.assertAlmostEqual(metric(t['paired_differences'],'micro_f1')['estimate'],1-6/9)

    def test_cnn_rejects_tuning_on_test_and_reference_mismatch(self):
        from ecgtrain.analysis.diagnosis import cnn
        samples = {'a':Sample.model_validate(sample('a','diagnosis',['SR']))}
        y = np.zeros((1,71))
        np.savez(self.root/'p.npz',ids=['a'],labels=dx.VOCAB,y=y,p=y)
        spec = dict(npz='p.npz',keys=dict(ids='ids',labels='labels',truth='y',probabilities='p'),
                  threshold=.4,operator='>=',threshold_source='test',threshold_provenance='fixture')
        with self.assertRaisesRegex(ValueError,'validation threshold'):
            cnn(self.report,'cnn',spec,samples)
        spec['threshold_source'] = 'validation'
        self.assertFalse(cnn(self.report,'cnn',spec,samples))
        self.assertEqual(self.report.tables['integrity'][0]['reason'],'mismatch:CNN_reference')

    def test_tied_weighted_auc_and_ap_agree_with_explicit_resampling(self):
        from sklearn.metrics import average_precision_score,roc_auc_score
        y = np.zeros((5,71),bool)
        y[:,0] = [1,0,0,1,1]
        y[:,1] = True  # Single-state labels are excluded from BOTH macro curves.
        p = np.zeros((5,71))
        p[:,0] = [.8,.8,.2,.2,.5]
        inv = np.array([0,0,1,2,2])
        w = np.array([[1,3,2],[3,1,1],[0,1,0]])
        out = estimator(y,[(r >= .4,None,r) for r in p],inv,3)(w)
        for i in (0,1):
            sw = w[i,inv]
            self.assertAlmostEqual(out['macro_auroc'][i],roc_auc_score(y[:,0],p[:,0],sample_weight=sw))
            self.assertAlmostEqual(out['macro_auprc'][i],average_precision_score(y[:,0],p[:,0],sample_weight=sw))
        self.assertTrue(np.isnan(out['macro_auprc'][2]))
        self.assertEqual(out['curve_classes'][2],0)

    def test_real_box_and_point_performance_deltas(self):
        manifests = []
        for prefix in ['r','c']:
            targets = [dict(kind='box',panel=None,lead='II',beat=1,feature='QRS',box_px=[0,0,100,100]),
                     dict(kind='point',panel=None,lead='II',beat=1,feature='R',xy_px=[0,0])]
            manifests.append(self.lines(prefix,[sample(prefix+str(i),task,None,record='ecg1',targets=[targets[i]])
                for i,task in enumerate(['localize_box','point_fiducial'])]))
        (self.root/'pairs').write_text('r,c\nr0,c0\nr1,c1\n')
        t = self.execute('real',dict(split='test',real_manifest=manifests[0],clean_manifest=manifests[1],
            pairs='pairs',columns={'real_id':'r','clean_id':'c'},mapping_source='synthetic ID pairs',
            models={'q':dict(real=self.lines('rp',[raw('r0','[{"bbox_2d":[0,0,50,100]}]'),
                                                 raw('r1','[{"point_2d":[3,4]}]')]),
                             clean=self.lines('cp',[raw('c0','[{"bbox_2d":[0,0,100,100]}]'),
                                                   raw('c1','[{"point_2d":[0,0]}]')]))}))
        r = t['real_robustness']
        self.assertEqual(metric(r,'iou',scope='real_minus_clean',task='localize_box')['estimate'],-.5)
        self.assertEqual(metric(r,'center_error_px',scope='real_minus_clean',task='point_fiducial')['estimate'],5)
        self.assertIsNone(metric(r,'iou',scope='real_minus_clean',task='localize_box')['ci_low'])

    def test_real_unverified_full_cluster_never_generates_interval(self):
        (self.root/'pairs').write_text('r,c,rec\nr0,c0,u\n')
        t = self.execute('real',dict(split='test',real_manifest=self.lines('r',[
            sample('r0',record='photo'),sample('r1',record='scan')]),
            clean_manifest=self.lines('c',[sample('c0',record='clean')]),
            mapping_source='synthetic bridge',pairs='pairs',columns={'real_id':'r','clean_id':'c','record':'rec'},
            models={'q':{'real':self.lines('rp',[raw('r0','yes'),raw('r1','no')]),
                         'clean':self.lines('cp',[raw('c0','yes')])}}))
        r = metric(t['real_robustness'],'exact',scope='full_real_observed')
        self.assertEqual(r['estimate'],.5)
        self.assertIsNone(r['ci_high'])
        self.assertIsNone(r['n_clusters'])
        self.assertEqual(r['ci_status'],'unverified_record_ids')

    def test_real_contract_legacy_and_v1_scored_join(self):
        from ecgtrain import eval_diagnosis as v1
        s = Sample.model_validate(sample('q','interval',120))
        p = mvp.parse_response('interval','123 ms')
        scores = mvp.score(mvp.Example(s,Path('.')),p)
        h = sha256(s.model_dump_json().encode()).hexdigest()
        self.lines('raw',[raw('q','123 ms',run_spec={'split':'test','cohort_sha':'digest'},sample_hash=h)])
        self.lines('scored',[raw('q','123 ms',parsed=p,scores=scores,reference=120,reference_text='120',
                                 sample_hash=h,record_id=s.source.record_id)])
        rows = predictions(self.report,'qwen',{'raw':'raw','scored':'scored'},{'q':s},'digest')
        self.assertEqual(rows['q']['scores']['abs_error'],3)
        d = Sample.model_validate(sample('diagnosis','diagnosis',['SR']))
        parsed,scores = v1.score_row('SR, SR',['SR'])
        self.lines('v1',[raw('diagnosis','SR, SR',parsed=parsed,scores=scores,reference_labels=['SR'])])
        rows = predictions(self.report,'lora','v1',{'diagnosis':d},'hash',True)
        self.assertEqual(rows['diagnosis']['scores']['fn'],1)

    def test_bad_spatial_reference_has_specific_exclusion(self):
        s = Sample.model_validate(sample('box','localize_box',None,targets=[]))
        self.lines('raw',[raw('box','bad')])
        out = predictions(self.report,'q','raw',{'box':s},'sha')
        self.assertEqual(out,{})
        self.assertEqual(self.report.tables['integrity'][0]['reason'],'invalid_reference:target_kind')

    def test_patient_clustered_edit_specificity_with_invalid_pair(self):
        rows,log = [],[]
        for gid,patient,target,control in [('a','p1','150 ms','100 ms'),('b','p1','80 ms','110 ms'),('c','p2','bad','100 ms')]:
            for role,ref,pred in [('original',100,'100 ms'),('edited',160,target),('control',100,control)]:
                sid = gid+'-'+role
                rows.append(sample(sid,'interval',ref,patient=patient,group=dict(group_id=gid,kind='counterfactual',role=role)))
                log.append(raw(sid,pred))
        results = self.execute('counterfactual',dict(split='test',expected_groups=3,manifest=self.lines('refs',rows),
                                                     models={'q':self.lines('preds',log)}))
        by_population = {r['population']:r for r in results['target_control'] if r['endpoint'] == 'increase'}
        locked = by_population['all locked triplets']
        self.assertEqual((locked['target_only'],locked['control_only'],locked['neither']),(1,1,1))
        self.assertEqual((locked['n'],locked['patients'],locked['target_minus_control_pp']),(3,2,0))
        valid = by_population['jointly valid triplets']
        self.assertEqual((valid['n'],valid['patients'],valid['ci95_low_pp']),(2,1,None))
        counts = {r['response']:r['count'] for r in results['response_decomposition'] if r['edit'] == 'target'}
        self.assertEqual(counts,{'correct':1,'wrong':1,'unchanged':0,'invalid':1})

class FrozenCounterfactualTests(unittest.TestCase):
    def test_submitted_response_tables(self):
        import os
        import pandas as pd
        replay = os.environ.get('WAVEGROUND_REPLAY')
        if not replay:
            self.skipTest('set WAVEGROUND_REPLAY to the completed paper replay directory')
        evidence = Path(__file__).resolve().parents[1]/'evidence'
        for name,keys in [('response_decomposition',['model','measure','edit','response']),
                          ('target_control',['model','measure','population','endpoint'])]:
            with self.subTest(table=name):
                expected = pd.read_csv(evidence/('counterfactual_'+name+'.csv')).set_index(keys).sort_index()
                actual = pd.read_csv(Path(replay)/'counterfactual'/(name+'.csv')).set_index(keys).sort_index()
                self.assertTrue(actual.index.is_unique)
                pd.testing.assert_frame_equal(actual,expected,rtol=1e-12,atol=1e-12)
