"""Strict multilabel scoring and train-only priors for frozen PTB-XL SCP labels."""
from collections import Counter
import math
import re
from statistics import mean

from . import _eval_shared as shared

# Exact full-training-pool vocabulary from GPU 2's locked_diagnosis_v1/audit.json.
VOCAB = tuple("""
1AVB 2AVB 3AVB ABQRS AFIB AFLT ALMI AMI ANEUR ASMI BIGU CLBBB CRBBB DIG EL
HVOLT ILBBB ILMI IMI INJAL INJAS INJIL INJIN INJLA INVT IPLMI IPMI IRBBB
ISCAL ISCAN ISCAS ISCIL ISCIN ISCLA ISC_ IVCD LAFB LAO/LAE LMI LNGQT LOWT
LPFB LPR LVH LVOLT NDT NORM NST_ NT_ PAC PACE PMI PRC(S) PSVT PVC QWAVE
RAO/RAE RVH SARRH SBRAD SEHYP SR STACH STD_ STE_ SVARR SVTAC TAB_ TRIGU VCLVH WPW
""".split())
LEGAL = frozenset(VOCAB)
CODE_TOKEN = re.compile(r'[A-Za-z0-9][A-Za-z0-9_/()]*',re.ASCII)

def parse_response(text):
    """Only exact, case-sensitive comma-delimited codes; never consult the reference."""
    pieces = [token.strip(' \t') for token in text.split(',')]
    reasons = []
    if not text.strip():
        reasons.append('empty')
    if any(not CODE_TOKEN.fullmatch(token) for token in pieces):
        reasons.append('malformed')
    unknown = [t for t in pieces if t not in LEGAL and CODE_TOKEN.fullmatch(t)]
    if unknown:
        reasons.append('unknown_code')
    duplicates = sorted(t for t,n in Counter(pieces).items() if t and n > 1)
    if duplicates:
        reasons.append('duplicate')
    known = sorted(LEGAL.intersection(pieces))
    return {'format_valid': not reasons,'reasons': reasons,'unknown_codes': unknown,
            'duplicate_tokens': duplicates,'recognized_labels': known,
            'scored_labels': [] if reasons else known}

def reference_labels(value,text):
    if (not isinstance(value,list) or not value or any(not isinstance(t,str) or t not in LEGAL for t in value)
            or len(set(value)) != len(value)):
        raise ValueError('Invalid structured reference label set')
    parsed = parse_response(text)
    if not parsed['format_valid'] or parsed['scored_labels'] != sorted(value):
        raise ValueError('Structured reference disagrees with training text')
    return sorted(value)

def fit_prior(rows,mode):
    if mode not in ('modal-set','marginal-top-k'):
        raise ValueError('Unknown prior mode')
    counts = Counter()
    sets = Counter()
    for r in rows:
        if r['source']['split'] != 'train' or r['task'] != 'diagnosis':
            raise ValueError('Diagnosis priors require training rows only')
        labels = reference_labels(r['answer']['value'],r['answer']['text'])
        counts.update(labels)
        sets[tuple(labels)] += 1
    n = sum(sets.values())
    if not n:
        raise ValueError('Empty training cohort')
    if mode == 'modal-set':
        prediction = min(sets,key=lambda s: (-sets[s],s))
    else:
        k = max(1,math.floor(sum(counts.values())/n+0.5))
        prediction = sorted(VOCAB,key=lambda t: (-counts[t],t))[:k]
    return {'mode': mode,'train_sha256': shared.HASHES['diagnosis']['train'],'train_n': n,
            'prediction': sorted(prediction),'label_support': {t: counts[t] for t in VOCAB},
            'label_prevalence': {t: counts[t]/n for t in VOCAB}}

def setup(args,audit,examples):
    if sorted(audit['label_vocabulary']) != sorted(VOCAB):
        raise ValueError('Vocabulary differs from the frozen 71-code training vocabulary')
    for e in examples:
        reference_labels(e.sample.answer.value,e.sample.answer.text)
    config = {'vocabulary': list(VOCAB),'scoring_policy': 'strict_whole_response_v1'}
    if not args.prior:
        # This production wrapper installs its prompt on import. The CLI has its
        # own process; call the actual function directly, avoiding inference.py's
        # import-time binding of the old nine-task prompt.
        from ecgtrain.train_diagnosis import diagnosis_prompt
        return diagnosis_prompt,{**config,'prompt_style': 'train_diagnosis.diagnosis_prompt'},None
    train = shared.cohort(args.cohorts,'diagnosis','train',audit)
    for field in ('patient_id','record_id'):
        train_ids = {r['source'][field] for r in train}
        if any(getattr(e.sample.source,field) in train_ids for e in examples):
            raise ValueError(f"Train prior overlaps evaluation {field}")
    prior = fit_prior(train,args.prior)
    prediction = ', '.join(prior['prediction'])

    def prior_factory():
        return lambda example,prompt: {'raw_response': prediction}
    return lambda example: None,{**config,'prior': prior},prior_factory

def label_metrics(tp,fp,fn):
    def ratio(a,b):
        return a/b if b else 0.0
    return {'tp': tp,'fp': fp,'fn': fn,'support': tp+fn,'predicted': tp+fp,
            'precision': ratio(tp,tp+fp),'recall': ratio(tp,tp+fn),
            'f1': ratio(2*tp,2*tp+fp+fn)}

def score_row(raw,reference):
    parsed = parse_response(raw)
    pred,ref = set(parsed['scored_labels']),set(reference)
    tp = len(pred & ref)
    return parsed,{'tp': tp,'fp': len(pred-ref),'fn': len(ref-pred),
                    'exact': parsed['format_valid'] and pred == ref,
                    'jaccard': tp/len(ref | pred)}

def aggregate(rows):
    if not rows:
        raise ValueError('No diagnosis predictions')
    support,predictions,true_positives,unknown,reasons = (Counter() for _ in range(5))
    for row in rows:
        parsed = row['parsed']
        ref = set(row['reference_labels'])
        pred = set(parsed['scored_labels'])
        support.update(ref)
        predictions.update(pred)
        true_positives.update(ref & pred)
        unknown.update(parsed['unknown_codes'])
        reasons.update(parsed['reasons'])
    per_label = {t: label_metrics(true_positives[t],predictions[t]-true_positives[t],
                                 support[t]-true_positives[t]) for t in VOCAB}
    tp = sum(true_positives.values())
    micro = label_metrics(tp,sum(predictions.values())-tp,sum(support.values())-tp)
    invalid = sum(not r['parsed']['format_valid'] for r in rows)
    unknown_rows = sum(bool(r['parsed']['unknown_codes']) for r in rows)
    return {'n': len(rows),'selection_score': micro['f1'],'micro_f1': micro['f1'],
            'micro_precision': micro['precision'],'micro_recall': micro['recall'],
            'micro_counts': micro,'macro_f1_all_71': mean(m['f1'] for m in per_label.values()),
            'macro_f1_supported': mean(m['f1'] for m in per_label.values() if m['support']),
            'represented_labels': len(support),'per_label': per_label,
            'exact_label_set_accuracy': mean(int(r['scores']['exact']) for r in rows),
            'sample_jaccard': mean(r['scores']['jaccard'] for r in rows),
            'format_validity': 1-invalid/len(rows),'invalid_count': invalid,
            'unknown_code_responses': unknown_rows,'unknown_code_rate': unknown_rows/len(rows),
            'unknown_token_counts': dict(unknown),'invalid_reason_counts': dict(reasons),
            'token_limit_hits': sum(bool(r.get('hit_token_limit')) for r in rows)}

def score(directory,raw,examples):
    rows = []
    for row,example in zip(raw,examples,strict=True):
        answer = example.sample.answer
        ref = reference_labels(answer.value,answer.text)
        parsed,scores = score_row(row['raw_response'],ref)
        rows.append({**row,'reference_labels': ref,'reference_text': answer.text,
                     'parsed': parsed,'scores': scores})
    shared.save_rows(directory / 'scored.jsonl',rows)
    return aggregate(rows)

def main(argv=None):
    args = shared.arguments('diagnosis').parse_args(argv)
    shared.run(args,'diagnosis',setup,score)

if __name__ == '__main__':
    main()
