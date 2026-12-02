"""Condition the residual on the forecast anchor, then refit with recently matured labels."""
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.global_tft_followup import (CACHE, DATES, MATURE, OUT, RAW, WINDOWS, SUBMISSION_DATES,
    GlobalTFT, anchored_sample, atomic_save, nodes, objective, split, summarize_fold, write_submission)
from src.data.global_tft import prepare

OPT = json.loads(Path("configs/global_tft_refit.json").read_text())
SEEDS = OPT["seeds"]
DEST = OUT/"refit"


def conditioned_sample(data,t,cfg,leaf,labels):
    x,z,base,scale,y = anchored_sample(data,t,cfg,leaf,labels)
    level = data["cube"][data["months"][t],t-28:t,-1,:2].mean(0)
    initial = (base[-1]*scale[-1]).mean(0)
    correction = np.clip(level/initial.clip(1),.75,1.25)**cfg["recent"]
    base = (base * correction).astype(np.float32)
    if cfg["condition"]:
        info = np.clip(np.log(np.maximum(base,1e-3)), -5,5)
        z = np.concatenate([z,info],axis=-1)
    return x,z,base,scale,y


def predict(net,v,leaf,cfg):
    x,z,base,scale,_ = v
    change = cfg["strength"] * net(x,z).tanh()
    # Daily shape can vary, while the learned horizon-level log change is shrunk.
    change = change - .75*change.mean(2,keepdim=True)
    parts = base * change.exp() * scale
    sums = [parts[:,:leaf].sum(1),parts[:,-1]]
    if leaf==9:
        sums.append(parts[:,9:12].sum(1))
    return parts,torch.stack(sums).mean(0)


def fit(data,cfg,t,leaf,seed,path):
    path.mkdir(parents=True,exist_ok=True)
    file=path/"forecast.npy"
    if file.exists():
        return np.load(file)
    start=time.perf_counter()
    train,valid=split(t,cfg)
    latest=np.arange(train[0],t-30,2)
    if latest[-1]+30>=t:
        raise ValueError("Immature refit label")
    origins=sorted(set([*latest,*valid,t]))
    index={o:i for i,o in enumerate(origins)}
    v=[torch.as_tensor(np.stack(a),device="cuda") for a in zip(*[
        conditioned_sample(data,o,cfg,leaf,o<t) for o in origins])]
    torch.cuda.reset_peak_memory_stats()

    def init():
        torch.manual_seed(seed)
        net=GlobalTFT(v[0].size(-1),v[1].size(-1),v[0].size(1),cfg["hidden"],cfg["dropout"],2).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=.02)
        return net,opt

    def train_epoch(net,opt,subset,epoch):
        torch.manual_seed(seed+epoch)
        ids=torch.tensor([index[o] for o in subset],device="cuda")
        net.train()
        losses=[]
        for batch in ids[torch.randperm(len(ids),device="cuda")].split(cfg["batch"]):
            batch_values=[a[batch] for a in v]
            amount,total=predict(net,batch_values,leaf,cfg)
            loss=objective(amount,total,batch_values,leaf,cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach()*len(batch))
        return sum(losses).item()/len(ids),len(losses)

    net,opt=init()
    best,weights,selected=float("inf"),None,0
    rows=[]
    checkpoint=path/"resume.pt"
    if checkpoint.exists():
        ck=torch.load(checkpoint,weights_only=False)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        best,weights,selected,rows=(ck[k] for k in ("best","weights","selected","rows"))
    for epoch in range(len(rows),cfg["epochs"]):
        if epoch>=8 and epoch-selected>=cfg["patience"]:
            break
        loss,updates=train_epoch(net,opt,train,epoch)
        net.eval()
        with torch.no_grad():
            val=[a[[index[o] for o in valid]] for a in v]
            _,pred=predict(net,val,leaf,cfg)
            true=(val[-1]*val[-2])[:,:leaf].sum(1)
            score=((pred/true-1).abs()*pred.new_tensor([.45,.55])).sum(-1).mean().item()
        if score < best-1e-6:
            best,selected,weights=score,epoch+1,copy.deepcopy(net.state_dict())
        rows.append(dict(phase="select",epoch=epoch+1,train=loss,updates=updates,val=score))
        if (epoch+1)%8==0:
            atomic_save(dict(net=net.state_dict(),opt=opt.state_dict(),best=best,weights=weights,
                             selected=selected,rows=rows),checkpoint)
    if cfg["refit"]:
        net,opt=init()
        for epoch in range(selected):
            loss,updates=train_epoch(net,opt,latest,epoch)
            rows.append(dict(phase="refit",epoch=epoch+1,train=loss,updates=updates))
    else:
        net.load_state_dict(weights)
    net.eval()
    with torch.no_grad():
        _,pred=predict(net,[a[index[t]:index[t]+1] for a in v],leaf,cfg)
        result=pred[0].cpu().numpy()
    if t==len(data["truth"]):
        atomic_save(net.state_dict(),path/"deploy.pt")
    (path/"log.json").write_text(json.dumps(dict(seconds=time.perf_counter()-start,params=sum(p.numel() for p in net.parameters()),
        peak_mib=torch.cuda.max_memory_allocated()/2**20,selected=selected,train_origins=len(train),
        final_origins=len(latest) if cfg["refit"] else len(train),epochs=rows)))
    tmp=path/"forecast.tmp.npy"
    np.save(tmp,result)
    tmp.replace(file)
    checkpoint.unlink(missing_ok=True)
    return result


def run():
    if "4070 Laptop" not in torch.cuda.get_device_name():
        raise RuntimeError("RTX 4070 Laptop required")
    torch.set_float32_matmul_precision("high")
    manifest=json.loads((OUT/"selection.json").read_text())
    prep=CACHE/"followup"/manifest["fingerprint"]/"derived.npz"
    digest=hashlib.sha256(manifest["fingerprint"].encode())
    for p in [Path(__file__),Path("configs/global_tft_refit.json")]:
        digest.update(p.read_bytes())
    root=prep.parent/"refit"/digest.hexdigest()
    DEST.mkdir(parents=True,exist_ok=True)
    with np.load(prepare()) as a:
        data=dict(a)
    with np.load(prep) as a:
        stable=a["stable"]
        data["anchors"]=a["base"]
    panels={g:nodes(stable,g) for g in ["fine","coarse"]}
    configs={n:OPT["base"]|d|dict(anchor="periodic",amount_weight=True,total_weight=2.,mode="hierarchical",
                                  loss="huber") for n,d in OPT["candidates"].items()}
    saved,rows,logs,metrics={},[],[],[]
    def record(n,f,s,p):
        dates=SUBMISSION_DATES if f=="september" else WINDOWS[f][1]
        rows.append(pd.DataFrame(dict(model=n,fold=f,seed=s,date=dates,purchase=p[:,0],redeem=p[:,1])))
        if f!="september":
            metrics.append(dict(model=n,fold=f,family=WINDOWS[f][0],seed=s,
                                **summarize_fold(data["truth"][DATES.get_indexer(dates)],p)))
    def evaluate(n,folds,seeds):
        cfg=configs[n]
        cube,leaf=panels[cfg["grain"]]
        for f in folds:
            dates=SUBMISSION_DATES if f=="september" else WINDOWS[f][1]
            for s in seeds:
                if (n,f,s) in saved:
                    continue
                path=root/n/str(s)/f
                p=fit(data|{"cube":cube},cfg,DATES.get_loc(dates[0]),leaf,s,path)[:len(dates)]
                saved[n,f,s]=p
                record(n,f,s,p)
                info=json.loads((path/"log.json").read_text())
                epochs=info.pop("epochs")
                logs.extend(dict(model=n,fold=f,seed=s,**info,**e) for e in epochs)
        print(n,len(saved),flush=True)
    def scores():
        m=pd.DataFrame(metrics)
        m=m[m.fold.isin(MATURE)]
        return m.groupby(["model","seed","family"]).cliff.mean().groupby(["model","seed"]).mean()
    for n in configs:
        evaluate(n,MATURE,[42])
    finalists=scores().droplevel("seed").nlargest(2).index.tolist()
    for n in finalists:
        evaluate(n,MATURE,SEEDS)
        for f in MATURE:
            record(n,f,"average",np.mean([saved[n,f,s] for s in SEEDS],axis=0))
    sc=scores().unstack().loc[finalists]
    robust=sc["average"]-.25*sc[SEEDS].std(axis=1)
    winner=robust.idxmax()
    use_refit=robust[winner]>max(manifest["robust"].values())
    (DEST/"selection.json").write_text(json.dumps(dict(configs=configs,finalists=finalists,winner=winner,
        use_refit=bool(use_refit),robust=robust.to_dict(),fingerprint=root.name),indent=2))
    for n in finalists:
        evaluate(n,WINDOWS,SEEDS)
        for f in WINDOWS:
            if f not in MATURE:
                record(n,f,"average",np.mean([saved[n,f,s] for s in SEEDS],axis=0))
    evaluate(winner,["september"],SEEDS)
    final=np.mean([saved[winner,"september",s] for s in SEEDS],axis=0)
    record(winner,"september","average",final)
    for f,(_,dates) in WINDOWS.items():
        t=DATES.get_loc(dates[0])
        cfg=configs[winner]
        cube,leaf=panels[cfg["grain"]]
        _,_,b,s,_=conditioned_sample(data|{"cube":cube},t,cfg,leaf,False)
        record("matched_anchor",f,"fixed",(b[-1]*s[-1])[:len(dates)])
    pd.concat(rows).to_csv(DEST/"daily.csv",index=False)
    pd.DataFrame(metrics).to_csv(DEST/"fold_metrics.csv",index=False)
    pd.DataFrame(logs).to_csv(DEST/"epochs.csv",index=False)
    if not use_refit:
        first=pd.read_csv(OUT/"daily.csv")
        final=first.loc[first.model.eq(manifest["winner"]) & first.fold.eq("september") & first.seed.eq("average")][["purchase","redeem"]].to_numpy()
    write_submission(pd.DataFrame(final,columns=["purchase","redeem"]).assign(report_date=SUBMISSION_DATES),
        Path("results/submissions/global_tft/followup_final.csv"),RAW/"comp_predict_table.csv")


if __name__=="__main__":
    run()
