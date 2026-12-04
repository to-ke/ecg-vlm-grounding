import math
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from ecgtrain import eval_diagnosis as dx

def row(text,ref):
    parsed,scores = dx.score_row(text,ref)
    return {'parsed': parsed,'scores': scores,'reference_labels': ref}

def train(labels,split='train'):
    return {'task': 'diagnosis','source': {'split': split},
            'answer': {'value': labels,'text': ', '.join(labels)}}

class DiagnosisTests(unittest.TestCase):
    def test_exact_vocabulary_and_punctuation(self):
        self.assertEqual(len(dx.LEGAL),71)
        parsed = dx.parse_response(' PRC(S), 1AVB, LAO/LAE, ISC_\t')
        self.assertTrue(parsed['format_valid'])
        self.assertEqual(parsed['scored_labels'],['1AVB','ISC_','LAO/LAE','PRC(S)'])

    def test_malformed_responses(self):
        for text in ["",' \t','SR,',',SR','SR,,NORM','SR; NORM','SR\nNORM',
                     'SR\n','["SR"]','The answer is SR','SR.','sr','```\nSR\n```']:
            with self.subTest(text=text):
                p = dx.parse_response(text)
                self.assertFalse(p['format_valid'])
                self.assertEqual(p['scored_labels'],[])

    def test_mixed_unknown_duplicate_and_prose(self):
        p = dx.parse_response('SR, FAKE, FAKE, SR, not a code')
        self.assertEqual(p['unknown_codes'],['FAKE','FAKE'])
        self.assertEqual(p['recognized_labels'],['SR'])
        self.assertEqual(p['duplicate_tokens'],['FAKE','SR'])
        self.assertEqual(p['scored_labels'],[])
        self.assertCountEqual(p['reasons'],['malformed','unknown_code','duplicate'])

    def test_duplicate_known_codes_invalidate(self):
        self.assertEqual(dx.parse_response('AFIB, AFIB')['reasons'],['duplicate'])

    def test_parse_does_not_depend_on_truth(self):
        text = 'SR, NORM'
        p1,s1 = dx.score_row(text,['NORM','SR'])
        p2,s2 = dx.score_row(text,['AFIB'])
        self.assertEqual(p1,p2)
        self.assertTrue(s1['exact'])
        self.assertFalse(s2['exact'])

    def test_hand_computed_metrics_include_invalids_and_absent_labels(self):
        rows = [row('SR, NORM',['SR','AFIB']),row('NORM',['NORM']),row('SR, XXX',['SR']),row("",['AFIB'])]
        m = dx.aggregate(rows)
        self.assertEqual(m['n'],4)
        self.assertEqual((m['micro_counts']['tp'],m['micro_counts']['fp'],m['micro_counts']['fn']),(2,1,3))
        self.assertAlmostEqual(m['micro_precision'],2/3)
        self.assertAlmostEqual(m['micro_recall'],2/5)
        self.assertAlmostEqual(m['micro_f1'],.5)
        self.assertAlmostEqual(m['macro_f1_all_71'],(2/3+2/3)/71)
        self.assertAlmostEqual(m['macro_f1_supported'],(2/3+2/3)/3)
        self.assertAlmostEqual(m['sample_jaccard'],(1/3+1)/4)
        self.assertAlmostEqual(m['exact_label_set_accuracy'],.25)
        self.assertEqual(m['per_label']['AFIB']['support'],2)
        self.assertEqual(m['per_label']['WPW'],dx.label_metrics(0,0,0))
        self.assertEqual(m['format_validity'],.5)
        self.assertEqual(m['unknown_code_rate'],.25)
        self.assertEqual(m['unknown_token_counts'],{'XXX': 1})

    def test_all_invalid_scores_defined(self):
        metrics = dx.aggregate([row('FAKE',['AFIB']),row('NORM, NORM',['NORM'])])
        for key in ['micro_f1','macro_f1_all_71','macro_f1_supported','micro_precision',
                    'micro_recall','sample_jaccard','exact_label_set_accuracy','format_validity']:
            self.assertEqual(metrics[key],0)
        self.assertEqual(metrics['micro_counts']['fn'],2)

    def test_bad_references_fail_loudly(self):
        for value,text in [([],""),('AFIB','AFIB'),(['SR','SR'],'SR'),
                            (['UNKNOWN'],'UNKNOWN'),(['SR'],'AFIB')]:
            with self.subTest(value=value),self.assertRaises(ValueError):
                dx.reference_labels(value,text)

    def test_priors_fit_on_train_only(self):
        rows = [train(['NORM','SR']),train(['NORM','SR']),train(['AFIB'])]
        for mode in ('modal-set','marginal-top-k'):
            result = dx.fit_prior(rows,mode)
            self.assertEqual(result['prediction'],['NORM','SR'])
            self.assertEqual(result['label_support']['WPW'],0)
            self.assertEqual(result['label_prevalence']['AFIB'],1/3)
            for split in ('val','test'):
                with self.assertRaises(ValueError):
                    dx.fit_prior(rows+[train(['PVC'],split)],mode)

    def test_train_tie_break_and_rounding(self):
        rows = [train(['SR','NORM']),train(['AFIB'])]
        self.assertEqual(dx.fit_prior(rows,'modal-set')['prediction'],['AFIB'])
        self.assertEqual(dx.fit_prior(rows,'marginal-top-k')['prediction'],['AFIB','NORM'])

    def test_vocabulary_tampering_and_overlap(self):
        args = SimpleNamespace(prior='modal-set',cohorts=None)
        with self.assertRaisesRegex(ValueError,'Vocabulary'):
            dx.setup(args,{'label_vocabulary': list(dx.VOCAB[:-1])+['NEW']},[])
        for field in ['patient_id','record_id']:
            t = train(['NORM'])
            t['source'].update(patient_id='p1',record_id='r1')
            source = SimpleNamespace(patient_id='other-p',record_id='other-r')
            setattr(source,field,t['source'][field])
            sample = SimpleNamespace(source=source,answer=SimpleNamespace(value=['SR'],text='SR'))
            with patch.object(dx.shared,'cohort',return_value=[t]),self.assertRaisesRegex(ValueError,field):
                dx.setup(args,{'label_vocabulary': list(dx.VOCAB)},[SimpleNamespace(sample=sample)])
