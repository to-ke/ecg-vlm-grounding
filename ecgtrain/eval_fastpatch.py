"""Legacy evaluation helper and public import path for the shared vision patch."""
import json

from ecgtrain.baselines import summarize
from ecgtrain.inference import run_qwen,score_qwen_log
from ecgtrain.vision_patch import optimize_vision

def evaluate(processor,model,examples,output,metadata):
    output.parent.mkdir(parents=True,exist_ok=True)
    for _ in run_qwen(processor,model,examples,output,metadata,max_new_tokens=128):
        pass
    rows = score_qwen_log(output,examples)
    if len(rows) != len(examples):
        raise ValueError('Incomplete evaluation')
    output.with_suffix('.scored.jsonl').write_text(
        "".join(json.dumps(r,allow_nan=False) + '\n' for r in rows)
    )
    summarize(rows).to_csv(output.with_name(output.stem + '_summary.csv'),index=False)
