"""Compare immutable Qwen LoRA checkpoints on full locked perception validation."""
import math
from collections import defaultdict
from statistics import mean

from . import _eval_shared as shared

def setup(args,audit,examples):
    from ecgtrain.mvp import prompt_for
    return prompt_for,{'prompt_style': 'mvp_formatted','selection_rule': 'perception_v1'},None

def utility(task,scores,width,height):
    """Unitless validation utility; wrong output type or invalid prediction scores zero."""
    if not scores['format_valid'] or not scores['valid']:
        return 0.0
    if task in ('count','comparison','layout'):
        return float(scores['exact'])
    if task in ('interval','amplitude'):
        return float(scores['within_tolerance'])
    if task in ('box_wave','localize_box'):
        return scores['iou']
    if task == 'rate':
        return 1/(1+scores['abs_error']/10)
    if task == 'point_fiducial':
        return 1 / (1 + scores['center_error_px'] / (0.01*math.hypot(width,height)))
    raise ValueError(f"Unsupported task: {task}")

def score(directory,raw,examples):
    from ecgtrain import mvp
    from ecgtrain.baselines import summarize

    scored = []
    by_task = defaultdict(list)
    comparison = defaultdict(list)
    for row,example in zip(raw,examples,strict=True):
        s = example.sample
        task = s.task.value
        parsed = mvp.parse_response(task,row['raw_response'])
        scores = mvp.score(example,parsed)
        value = utility(task,scores,s.image.width_px,s.image.height_px)
        by_task[task].append(value)
        if task == 'comparison':
            comparison[str(s.answer.value).lower()].append(value)
        scored.append({**row,'parsed': parsed,'reference': s.answer.value,
                       'reference_text': s.answer.text,'measure': s.answer.measure.value if s.answer.measure else None,
                       'unit': s.answer.unit.value if s.answer.unit else None,
                       'scores': scores,'selection_utility': value})
    task_scores = {task: mean(values) for task,values in by_task.items()}
    if set(by_task) != set(shared.TASKS):
        raise ValueError('Incomplete nine-task evaluation')
    # avg recall over present reference classes, including invalid preds
    task_scores['comparison'] = mean(mean(values) for values in comparison.values())
    shared.save_rows(directory / 'scored.jsonl',scored)
    shared.publish(directory / 'summary.csv',summarize(scored).to_csv(index=False).encode())
    return {'n': len(scored),'selection_score': mean(task_scores.values()),'task_scores': task_scores,
            'task_counts': {task: len(v) for task,v in by_task.items()},
            'comparison_class_support': {key: len(v) for key,v in comparison.items()},
            'format_validity': mean(float(r['scores']['format_valid']) for r in scored),
            'invalid_format_count': sum(not r['scores']['format_valid'] for r in scored),
            'token_limit_hits': sum(bool(r['hit_token_limit']) for r in scored)}

def main(argv=None):
    args = shared.arguments('perception').parse_args(argv)
    shared.run(args,'perception',setup,score)

if __name__ == '__main__':
    main()
