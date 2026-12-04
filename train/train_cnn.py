"""Image-only multilabel ResNet-50; same diagnosis split and fixed label universe."""
import argparse,json,random,hashlib,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from PIL import Image,ImageOps
from sklearn.metrics import f1_score,precision_score,recall_score,roc_auc_score,average_precision_score
WORK = Path(__file__).resolve().parents[1]

class ECG(Dataset):

    def __init__(self,path,labels):
        self.rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        self.root = path.parent
        self.labels = {k: i for i,k in enumerate(labels)}
        from torchvision import transforms
        self.tf = transforms.Compose([transforms.ToTensor(),transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
        for r in self.rows:
            assert r['task'] == 'diagnosis' and (self.root/r['image']['path']).is_file(),r['sample_id']

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        r = self.rows[i]
        with Image.open(self.root/r['image']['path']) as im:
            im = ImageOps.pad(im.convert('RGB'),(512,512),method=Image.Resampling.BILINEAR,color='white')
        y = torch.zeros(len(self.labels))
        for k in r['answer']['value']:
            y[self.labels[k]] = 1
        return self.tf(im),y,i

@torch.inference_mode()
def predict(model,loader):
    model.eval()
    probs = []
    truth = []
    indices = []
    for x,y,i in loader:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits = model(x.cuda(non_blocking=True))
        probs.append(logits.float().sigmoid().cpu().numpy())
        truth.append(y.numpy())
        indices.extend(i.tolist())
    return np.concatenate(truth),np.concatenate(probs),indices

def metrics(y,p,t):
    # apply the same threshold to all 71 codes
    sus_signal = p >= t
    supported = y.sum(0) > 0
    discriminable = supported & (y.sum(0) < len(y))
    return {
        'micro_f1': float(f1_score(y,sus_signal,average='micro',zero_division=0)),
        'macro_f1_all_71': float(f1_score(y,sus_signal,average='macro',zero_division=0)),
        'macro_f1_positive_classes': float(f1_score(y[:,supported],sus_signal[:,supported],average='macro',zero_division=0)),
        'exact': float(np.all(y == sus_signal,axis=1).mean()),
        'micro_precision': float(precision_score(y,sus_signal,average='micro',zero_division=0)),
        'micro_recall': float(recall_score(y,sus_signal,average='micro',zero_division=0)),
        'macro_auroc': float(roc_auc_score(y[:,discriminable],p[:,discriminable],average='macro')) if discriminable.any() else None,
        'macro_auroc_n_classes': int(discriminable.sum()),
        'macro_auprc': float(average_precision_score(y[:,supported],p[:,supported],average='macro')) if supported.any() else None,
        'macro_auprc_n_classes': int(supported.sum()),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs',type=int,default=12)
    ap.add_argument('--batch',type=int,default=16)
    ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--out',type=Path,default=WORK / 'data/runs/cnn_diagnosis_v1')
    ap.add_argument('--cohorts',type=Path,default=WORK / 'data/locked_diagnosis_v1')
    a = ap.parse_args()
    from torchvision import models
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    assert torch.cuda.is_available()
    root = a.cohorts
    audit = json.loads((root / 'audit.json').read_text())
    labels = audit['label_vocabulary']
    assert len(labels) == 71
    ds = {}
    for s in ('train','val','test'):
        f = root / f'{s}.jsonl'
        with f.open('rb') as h:
            assert hashlib.file_digest(h,'sha256').hexdigest() == audit['cohorts'][s]['sha256']
        ds[s] = ECG(f,labels)
        assert len(ds[s]) == audit['cohorts'][s]['n']
    for s1,s2 in [('train','val'),('train','test'),('val','test')]:
        for k in ('patient_id','record_id'):
            assert not {r['source'][k] for r in ds[s1].rows} & {r['source'][k] for r in ds[s2].rows}
    loaders = {s: DataLoader(d,batch_size=a.batch,shuffle=s == 'train',
        num_workers=a.workers,pin_memory=True,persistent_workers=a.workers > 0,
        generator=torch.Generator().manual_seed(42)) for s,d in ds.items()}
    a.out.mkdir(parents=True,exist_ok=False)
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features,len(labels))
    model = model.to(device='cuda',memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(),lr=0.0001,weight_decay=0.01)
    criterion = nn.BCEWithLogitsLoss()
    best = -1
    (a.out / 'config.json').write_text(json.dumps({'model': 'resnet50',
        'weights': 'IMAGENET1K_V2','resolution': 512,'batch': a.batch,
        'epochs': a.epochs,'seed': 42,'labels': labels,'audit': audit,
        'lr': 0.0001,'selection': 'val micro-F1, global threshold 0.1..0.9'},indent=2))
    for epoch in range(1,a.epochs+1):
        model.train()
        running = 0.0
        n = 0
        t0 = time.monotonic()
        for i,(x,y,_) in enumerate(loaders['train'],1):
            x = x.cuda(non_blocking=True,memory_format=torch.channels_last)
            y = y.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss = criterion(model(x),y)
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
            running += loss.item()*len(x)
            n += len(x)
            if i % 50 == 0 or i == 1:
                print('epoch',epoch,'batch',i,'/',len(loaders['train']),
                    'loss',round(running/n,5),'sec/ex',round((time.monotonic()-t0)/n,3),
                    flush=True)
        y,p,_ = predict(model,loaders['val'])
        threshold = max([j/20 for j in range(2,19)],key=lambda t: f1_score(y,p >= t,average='micro',zero_division=0))
        m = metrics(y,p,threshold)
        row = {'epoch': epoch,'loss': running/n,'threshold': threshold,**m}
        print('val micro-f1',m['micro_f1'],'threshold',threshold,flush=True)
        with (a.out / 'val_log.jsonl').open('a') as f:
            f.write(json.dumps(row) + '\n')
        if m['micro_f1'] > best:
            best = m['micro_f1']
            tmp = a.out / 'best.tmp'
            torch.save({'model': model.state_dict(),'threshold': threshold,'epoch': epoch},tmp)
            tmp.replace(a.out / 'best.pt')
    # restore the best val weights & threshold for test
    heart_will_go_on = torch.load(a.out / 'best.pt',weights_only=True)
    model.load_state_dict(heart_will_go_on['model'])
    y,p,idx = predict(model,loaders['test'])
    t = heart_will_go_on['threshold']
    result = metrics(y,p,t)
    result.update(epoch=heart_will_go_on['epoch'],threshold=t,n=len(y))
    (a.out / 'test_metrics.json').write_text(json.dumps(result,indent=2))
    np.savez_compressed(a.out / 'test_predictions.npz',truth=y,probabilities=p,
        sample_ids=np.array([ds['test'].rows[i]['sample_id'] for i in idx]),
        labels=np.array(labels))
    print('test micro-f1',result['micro_f1'],'threshold',t,flush=True)

if __name__ == '__main__':
    main()
