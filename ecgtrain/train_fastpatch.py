"""Single-A100 BF16 LoRA, fixed cohorts, periodic immutable checkpoints.
Adapter restarts use a fresh optimizer.
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path
import torch
from ecgtrain.vision_patch import optimize_vision
from PIL import Image
from ecgtrain import mvp
from ecgdata.contract import Sample
from ecgtrain.inference import qwen_predict_image
from ecgtrain.prepare_cohorts import sha
MODEL = 'Qwen/Qwen3.5-4B'
REV = '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'

def load_prefix(path,n=None,split=None):
    out = []
    seen = set()
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            s = Sample.model_validate_json(line)
            if s.sample_id in seen or s.source.split.value != split or s.task.value not in mvp.SUPPORTED:
                raise ValueError(f'Invalid cohort row {s.sample_id}')
            seen.add(s.sample_id)
            p = (path.parent/s.image.path).resolve()
            if not p.is_file():
                raise FileNotFoundError(p)
            out.append(mvp.Example(s,p))
            if n is not None and len(out) >= n:
                break
    if not out or (n is not None and len(out) != n):
        raise ValueError(f'Invalid cohort size: {path} {len(out)} vs {n}')
    return out

def make_batch(e,processor):
    with Image.open(e.image_path) as im:
        image = im.convert('RGB')
    if os.environ.get('WG_HALF_RES') == '1':
        image.thumbnail((1100,850),Image.Resampling.LANCZOS)
    user_msg = {'role': 'user','content': [{'type': 'image','image': image},{'type': 'text','text': mvp.prompt_for(e)}]}
    template_args = dict(tokenize=True,return_dict=True,return_tensors='pt',enable_thinking=False)
    prompt = processor.apply_chat_template([user_msg],add_generation_prompt=True,**template_args)
    full = processor.apply_chat_template([user_msg,{'role': 'assistant','content': [{'type': 'text','text': e.sample.answer.text}]}],
        add_generation_prompt=False,**template_args)
    prompt_len = prompt['input_ids'].shape[1]
    ids = full['input_ids']
    if ids.shape[1] <= prompt_len or not torch.equal(ids[:,:prompt_len],prompt['input_ids']):
        raise ValueError(f'Exact prompt prefix mismatch: {e.sample.sample_id}')
    for k in ('pixel_values','image_grid_thw'):
        if k not in full or k not in prompt or not torch.equal(full[k],prompt[k]):
            raise ValueError(f'Image mismatch {k}: {e.sample.sample_id}')
    # mask prompt & padding so only the assistant answer contributes loss
    labels = ids.clone()
    labels[:,:prompt_len] = -100
    if 'attention_mask' in full:
        labels[full['attention_mask'] == 0] = -100
    supervised = labels[0][labels[0] != -100]
    giving_flatline = processor.tokenizer.eos_token_id
    if len(supervised) < 2 or (giving_flatline is not None and giving_flatline not in supervised[-3:].tolist()):
        raise ValueError(f'Assistant EOS missing: {e.sample.sample_id}')
    full['labels'] = labels
    meta = {'sample_id': e.sample.sample_id,'grid': full['image_grid_thw'].tolist(),
        'seq_len': int(ids.shape[1]),'supervised_tokens': int(len(supervised))}
    return full,meta

def targets_for(model,preset):
    names = []
    for n,m in model.named_modules():
        if (isinstance(m,torch.nn.Linear) and 'language_model' in n
                and not any(x in n.lower() for x in ('visual','vision','merger','projector','lm_head'))):
            if preset == 'lm_all_linear' or n.endswith(('.self_attn.q_proj','.self_attn.v_proj')):
                names.append(n)
    if not names or (preset == 'qv16' and len(names) != 16):
        raise ValueError(f'Target selection: {names}')
    return names

def append(path,row):
    with path.open('a') as f:
        f.write(json.dumps(row,allow_nan=False) + '\n')
        f.flush()

def save(model,processor,out,step,seen,opt,config,val=None):
    ck = out / f'step_{step:06d}'
    tmp = out / f'.step_{step:06d}.tmp'
    if ck.exists():
        return ck
    tmp.mkdir(exist_ok=False)
    model.save_pretrained(tmp)
    processor.save_pretrained(tmp)
    # save optimizer state for provenance; adapter restarts use a fresh optimizer
    torch.save(opt.state_dict(),tmp / 'optimizer.pt')
    (tmp / 'state.json').write_text(json.dumps({'step': step,'examples_seen': seen,'config': config,'val_loss': val},indent=2))
    tmp.rename(ck)
    print('checkpoint',ck,flush=True)
    return ck

@torch.inference_mode()
def val_loss(model,processor,examples):
    model.eval()
    vals = []
    for e in examples:
        b,_ = make_batch(e,processor)
        b = b.to(model.device)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss = model(**b,use_cache=False).loss
        v = float(loss.item())
        if not math.isfinite(v):
            raise FloatingPointError('Validation loss')
        vals.append(v)
    model.train()
    return sum(vals)/len(vals)

def run(a):
    from transformers import AutoProcessor,AutoModelForImageTextToText
    from peft import LoraConfig,get_peft_model,PeftModel

    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    if a.n < 1 or a.accum < 1 or a.save_every < 1 or a.val_every < 1:
        raise ValueError('Invalid run parameters')
    out = a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    train = load_prefix(a.cohorts / 'train.jsonl',a.n,'train')
    val = load_prefix(a.cohorts / 'val.jsonl',a.val_n,'val')
    report = json.loads((a.cohorts / 'audit.json').read_text())
    for split in ('train','val','test'):
        if sha(a.cohorts / f'{split}.jsonl') != report['cohorts'][split]['sha256']:
            raise ValueError(f'Cohort changed {split}')
    if mvp.audit_splits(train+val):
        raise ValueError('Overlap in selected train and val')
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    processor = AutoProcessor.from_pretrained(MODEL,revision=REV)
    model = AutoModelForImageTextToText.from_pretrained(MODEL,revision=REV,dtype=torch.bfloat16,device_map={'': 0})
    names = targets_for(model,a.preset)
    if a.init_adapter:
        if 'lora_plumbing_test' in str(a.init_adapter):
            raise ValueError('Toy adapter is forbidden')
        model = PeftModel.from_pretrained(model,str(a.init_adapter),is_trainable=True)
    else:
        model = get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,target_modules=names,bias='none'))
    trainable = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    if not trainable or any(
        'lora_' not in n or 'language_model' not in n
        or any(x in n.lower() for x in ('visual','vision','merger','projector'))
        for n,p in trainable
    ):
        raise ValueError('Unexpected trainable weights')
    if not a.no_gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        if hasattr(model,'enable_input_require_grads'):
            model.enable_input_require_grads()
    model.config.use_cache = False
    model.train()
    params = [p for _,p in trainable]
    opt = torch.optim.AdamW(params,lr=a.lr)
    config = {**{k: str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        'model': MODEL,'revision': REV,'target_modules': names,'trainable_params': sum(p.numel() for p in params),
        'adapter_dtypes': sorted({str(p.dtype) for p in params}),
        'processor': processor.image_processor.to_dict(),'torch': torch.__version__,
        'gpu': torch.cuda.get_device_name(0),'cohort_audit': report,
        'resume_semantics': 'fresh optimizer; adapter init only, no exact resume'}
    (out / 'config.json').write_text(json.dumps(config,indent=2,default=str))
    print('trainable params',config['trainable_params'],flush=True)
    optimize_vision(model,allow_other_projection=True)
    order = list(range(len(train)))
    # shuffle the train subset with its own seeded RNG
    briannnnn = random.Random(a.seed)
    briannnnn.shuffle(order)
    if a.mode == 'overfit':
        order = order*a.repeat
    total_steps = math.ceil(len(order)/a.accum)
    let_bro_cook = time.monotonic()
    seen = 0
    best = float('inf')
    legoat = None  # checkpoint with the lowest val loss
    step = 0
    torch.cuda.reset_peak_memory_stats()
    timings = []
    for offset in range(0,len(order),a.accum):
        if step > 0 and a.hours > 0 and (time.monotonic()-let_bro_cook >= a.hours*3600):
            break
        sick_beats = order[offset:offset+a.accum]
        opt.zero_grad(set_to_none=True)
        losses = []
        t0 = time.monotonic()
        grids = []
        for i in sick_beats:
            e = train[i]
            b,meta = make_batch(e,processor)
            grids.append(meta)
            b = b.to(model.device)
            torch.cuda.synchronize()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss = model(**b,use_cache=False).loss
            torch.cuda.synchronize()
            if not torch.isfinite(loss):
                raise FloatingPointError(e.sample.sample_id)
            (loss/len(sick_beats)).backward()
            torch.cuda.synchronize()
            losses.append(float(loss.item()))
            del b,loss
        if step == 0:
            # check that an adapter weight with a nonzero grad moves on step 1
            heart_go_br = [p for p in params if p.grad is not None and bool(torch.any(p.grad != 0))]
            if not heart_go_br or any(p.grad is not None for p in model.parameters() if not p.requires_grad):
                raise RuntimeError('Gradient check failed')
            caught_in_4k = heart_go_br[0]
            before = caught_in_4k.detach().clone()
        norm = float(torch.nn.utils.clip_grad_norm_(params,1.0).item())
        if not math.isfinite(norm):
            raise FloatingPointError('Nonfinite gradient')
        opt.step()
        torch.cuda.synchronize()
        if step == 0 and torch.equal(caught_in_4k.detach(),before):
            raise RuntimeError('No parameter update')
        step += 1
        seen += len(sick_beats)
        dt = time.monotonic()-t0
        timings.append((dt,len(sick_beats)))
        row = {'step': step,'examples_seen': seen,'loss': sum(losses)/len(losses),
            'grad_norm': norm,'seconds': dt,'sec_per_example': dt/len(sick_beats),
            'peak_alloc_gib': torch.cuda.max_memory_allocated()/2**30,
            'peak_reserved_gib': torch.cuda.max_memory_reserved()/2**30,
            'examples': grids}
        append(out / 'train_log.jsonl',row)
        if step == 1 or step % 25 == 0 or step == total_steps:
            print(f"{step}/{total_steps} n={seen} loss={row['loss']:.4f} sec/ex={row['sec_per_example']:.3f} peak={row['peak_alloc_gib']:.2f}GiB",flush=True)
        if a.mode == 'train':
            if step == 1 or step % a.save_every == 0 or step == total_steps:
                save(model,processor,out,step,seen,opt,json.loads((out / 'config.json').read_text()))
            if step % a.val_every == 0 or step == total_steps:
                last_val = val_loss(model,processor,val)
                append(out / 'val_log.jsonl',{'step': step,'loss': last_val})
                ck = save(model,processor,out,step,seen,opt,json.loads((out / 'config.json').read_text()),last_val)
                if last_val < best:
                    best = last_val
                    legoat = str(ck)
                    (out / 'best.json').write_text(json.dumps({'checkpoint': legoat,'val_loss': best,'step': step}))
    if a.mode == 'train':
        ck = save(model,processor,out,step,seen,opt,json.loads((out / 'config.json').read_text()))
        if step % a.val_every != 0 and step != total_steps:
            last_val = val_loss(model,processor,val)
            append(out / 'val_log.jsonl',{'step': step,'loss': last_val})
            if last_val < best:
                best = last_val
                legoat = str(ck)
                (out / 'best.json').write_text(json.dumps({'checkpoint': legoat,'val_loss': best,'step': step}))
    if a.mode == 'overfit':
        for e in train:
            raw = qwen_predict_image(processor,model,e.image_path,mvp.prompt_for(e))
            pred = mvp.parse_response(e.sample.task.value,raw['raw_response'])
            append(out / 'overfit_preds.jsonl',{'id': e.sample.sample_id,'answer': e.sample.answer.text,**raw,'scores': mvp.score(e,pred)})
    steady = timings[1:] or timings
    summary = {'steps': step,'examples_seen': seen,'sec_per_example': sum(t for t,n in steady)/sum(n for t,n in steady),
        'peak_alloc_gib': torch.cuda.max_memory_allocated()/2**30,
        'peak_reserved_gib': torch.cuda.max_memory_reserved()/2**30,
        'best_checkpoint': legoat,'elapsed_hours': (time.monotonic()-let_bro_cook)/3600}
    (out / 'summary.json').write_text(json.dumps(summary,indent=2))
    print('done',step,'steps,',seen,'examples',flush=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cohorts',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=['bench','overfit','train'],default='bench')
    p.add_argument('--n',type=int,default=32)
    p.add_argument('--val-n',type=int,default=36)
    p.add_argument('--accum',type=int,default=8)
    p.add_argument('--preset',choices=['qv16','lm_all_linear'],default='qv16')
    p.add_argument('--lr',type=float,default=0.0001)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--save-every',type=int,default=50)
    p.add_argument('--val-every',type=int,default=100)
    p.add_argument('--hours',type=float,default=0)
    p.add_argument('--repeat',type=int,default=20)
    p.add_argument('--no-gc',action='store_true')
    p.add_argument('--init-adapter',type=Path)
    run(p.parse_args())

if __name__ == '__main__':
    main()
