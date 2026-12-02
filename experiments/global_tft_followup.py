"""Sequential TFT search with a frozen five-seed deployment rule."""
import contextlib
import copy
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from experiments.global_tft import atomic_save
from experiments.stage4 import fold_windows, summarize_fold
from src.data.global_tft import CACHE, DATES, RAW, prepare
from src.data.global_tft_followup import anchors, nodes, stable_cube
from src.features.global_tft import sample
from src.models.global_tft import GlobalTFT
from src.submission import SUBMISSION_DATES, write_submission

OUT = Path("results/metrics/global_tft_followup")
CONFIG = Path("configs/global_tft_followup.json")
OPT = json.loads(CONFIG.read_text())
SEEDS = OPT["seeds"]
WINDOWS = fold_windows()
MATURE = [k for k,(_,d) in WINDOWS.items() if d[-1] <= pd.Timestamp("2014-07-31")]


def split(t, cfg):
    valid = [t-62,t-31]
    train = np.arange(max(56,t-cfg["history"]), valid[0]-30, OPT["stride"])
    if not len(train) or train[-1]+30 >= valid[0] or valid[-1]+30 >= t:
        raise ValueError("Invalid temporal split")
    return train,valid


def anchored_sample(data,t,cfg,leaf_count,with_labels):
    common = dict(groups="fine", hierarchy=False, side="both", business=False, residual=False,
                  lookback=cfg["lookback"],full=cfg["full"])
    x,z,_,scale,y = sample(data,t,common,labels=with_labels)
    history = data["cube"][data["months"][t],t-28:t,:,:2].mean(0)
    # Allocate the total anchor using historical exposure, including sparse leaves.
    level = np.maximum(history[:leaf_count],scale[:leaf_count,0]*.08)
    shares = level / level.sum(0)
    if leaf_count == 9:
        shares = np.vstack([shares,shares[:1],shares[1:5].sum(0),shares[5:].sum(0)])
    if leaf_count > 1:
        shares = np.vstack([shares,np.ones(2)])
    anchor = data["anchors"][t] if cfg["anchor"]=="periodic" else np.broadcast_to(history[-1],(31,2))
    base = shares[:,None] * anchor / scale
    return x,z,base.astype("float32"),scale,y


def forecast(model, values, leaf_count, cfg):
    x,z,base,scale,y = values
    raw = model(x,z)
    amount = base * (cfg["bound"] * raw.tanh()).exp() * scale
    bottom = amount[:,:leaf_count].sum(1)
    if cfg["mode"]=="bottom" or leaf_count==1:
        return amount,bottom
    levels = [bottom,amount[:,-1]]
    if leaf_count==9:
        levels.append(amount[:,9:12].sum(1))
    return amount,torch.stack(levels).mean(0)


def objective(amount,total,values,leaf,cfg):
    _,_,_,scale,y = values
    actual = y*scale
    weights = scale[:,:leaf] / scale[:,:leaf].sum(1,keepdim=True)
    normalized = amount[:,:leaf]/scale[:,:leaf]
    group = F.smooth_l1_loss(normalized,y[:,:leaf],reduction="none")
    local = (group*weights).sum(1).mean() if cfg["amount_weight"] else group.mean()
    truth = actual[:,:leaf].sum(1)
    norm = scale[:,-1].clamp_min(1)
    rel = (total-truth)/truth.clamp_min(norm*.05)
    if cfg["loss"]=="relative":
        daily = rel.abs()
    else:
        daily = F.smooth_l1_loss(total/norm,truth/norm,beta=.20,reduction="none")
    competition = total.new_tensor([.45,.55])
    loss = (daily*competition).sum(-1).mean()
    bias = ((total.mean(1)-truth.mean(1))/norm[:,0]).abs().mean()
    consistency = ((amount[:,:leaf].sum(1)-amount[:,-1])/norm).abs().mean()
    return local + cfg["total_weight"]*(loss+.25*bias) + (.1*consistency if cfg["mode"]=="hierarchical" else 0)


def fit(data,cfg,leaf,t,seed,path):
    path.mkdir(parents=True,exist_ok=True)
    done = path/"forecast.npy"
    if done.exists():
        return np.load(done)
    tic = time.perf_counter()
    train,valid = split(t,cfg)
    origins = [*train,*valid,t]
    packs = [anchored_sample(data,int(o),cfg,leaf,o<t) for o in origins]
    tensors = [torch.as_tensor(np.stack(v),device="cuda") for v in zip(*packs)]
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    net = GlobalTFT(tensors[0].size(-1),tensors[1].size(-1),tensors[0].size(1),
                    cfg["hidden"],cfg["dropout"],2).cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=cfg["decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=3,factor=.5)
    checkpoint = path/"resume.pt"
    best, stale, epochs, weights = float("inf"),0,[],None
    if checkpoint.exists():
        ck = torch.load(checkpoint,weights_only=False)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        best,stale,epochs,weights = (ck[k] for k in ("best","stale","epochs","weights"))
    for epoch in range(len(epochs),cfg["epochs"]):
        if epoch>=OPT["min_epochs"] and stale>=cfg["patience"]:
            break
        torch.manual_seed(seed+epoch)
        net.train()
        losses = []
        for idx in torch.randperm(len(train),device="cuda").split(cfg["batch"]):
            batch = [v[idx] for v in tensors]
            amount,total = forecast(net,batch,leaf,cfg)
            loss = objective(amount,total,batch,leaf,cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach()*len(idx))
        net.eval()
        with torch.no_grad():
            v = [a[-3:-1] for a in tensors]
            _,p = forecast(net,v,leaf,cfg)
            actual = (v[-1]*v[-2])[:,:leaf].sum(1)
            err = (p-actual)/actual.clamp_min(1)
            score = (err.abs()*p.new_tensor([.45,.55])).sum(-1).mean().item()
        sched.step(score)
        if score < best-1e-6:
            best,stale,weights = score,0,copy.deepcopy(net.state_dict())
        else:
            stale+=1
        epochs.append(dict(epoch=epoch+1,updates=len(losses),train=sum(losses).item()/len(train),
                           validation_wmape=score,lr=opt.param_groups[0]["lr"]))
        if (epoch+1)%5==0:
            atomic_save(dict(net=net.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),
                best=best,stale=stale,epochs=epochs,weights=weights),checkpoint)
    net.load_state_dict(weights)
    net.eval()
    with torch.no_grad():
        _,result = forecast(net,[v[-1:] for v in tensors],leaf,cfg)
        result = result[0].cpu().numpy()
    if t==len(data["truth"]):
        atomic_save(weights,path/"deploy.pt")
    stats = dict(seconds=time.perf_counter()-tic,train_origins=len(train),leaf_count=leaf,
        best_epoch=int(np.argmin([e["validation_wmape"] for e in epochs]))+1,
        peak_mib=torch.cuda.max_memory_allocated()/2**20,params=sum(p.numel() for p in net.parameters()),
        epochs=epochs)
    (path/"log.json").write_text(json.dumps(stats))
    tmp = path/"forecast.tmp.npy"
    np.save(tmp,result)
    tmp.replace(done)
    checkpoint.unlink(missing_ok=True)
    return result


def run():
    if "4070 Laptop" not in torch.cuda.get_device_name():
        raise RuntimeError("Local RTX 4070 Laptop required")
    torch.set_float32_matmul_precision("high")
    panel = prepare()
    h = hashlib.sha256(panel.name.encode())
    for p in [Path(__file__),CONFIG,Path("src/data/global_tft_followup.py"),
              Path("src/features/global_tft.py"),Path("src/models/global_tft.py"),Path("src/models/chronos2.py")]:
        h.update(p.read_bytes())
    root = CACHE/"followup"/h.hexdigest()
    root.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    with np.load(panel) as src:
        data = dict(src)
    derived = root/"derived.npz"
    if not derived.exists():
        np.savez_compressed(root/"derived.tmp.npz", stable=stable_cube(data["truth"]),base=anchors(data["truth"]))
        (root/"derived.tmp.npz").replace(derived)
    with np.load(derived) as src:
        cubes = {True:src["stable"],False:data["cube"]}
        data["anchors"] = src["base"]
    metrics,logs,daily,configs = [],[],[],{}
    saved,panels = {},{}
    def evaluate(name,folds,seeds):
        cfg = configs[name]
        key = cfg["stable"],cfg["grain"]
        if key not in panels:
            panels[key] = nodes(cubes[key[0]],key[1])
        cube,leaf = panels[key]
        for f in folds:
            dates = SUBMISSION_DATES if f=="september" else WINDOWS[f][1]
            t = DATES.get_loc(dates[0])
            for seed in seeds:
                if (name,f,seed) in saved:
                    continue
                path = root/name/str(seed)/f
                p = fit(data|{"cube":cube},cfg,leaf,t,seed,path)[:len(dates)]
                saved[name,f,seed] = p
                stats = json.loads((path/"log.json").read_text())
                epochs = stats.pop("epochs")
                logs.extend(dict(model=name,seed=seed,fold=f,**stats,**e) for e in epochs)
                record(name,f,seed,p)
        print(name,len(saved),flush=True)
    def record(name,f,seed,p):
        dates = SUBMISSION_DATES if f=="september" else WINDOWS[f][1]
        daily.append(pd.DataFrame(dict(model=name,fold=f,seed=seed,date=dates,purchase=p[:,0],redeem=p[:,1])))
        if f!="september":
            truth = data["truth"][DATES.get_indexer(dates)]
            metrics.append(dict(model=name,seed=seed,fold=f,family=WINDOWS[f][0],**summarize_fold(truth,p)))
    def scores(names):
        m = pd.DataFrame(metrics)
        m = m[m.model.isin(names)&m.fold.isin(MATURE)]
        return m.groupby(["model","seed","family"]).cliff.mean().groupby(["model","seed"]).mean()
    for name,delta in OPT["structure"].items():
        configs[name] = OPT["defaults"]|delta
        evaluate(name,MATURE,[42])
    parent = scores(configs).droplevel("seed").idxmax()
    for name,delta in OPT["tune"].items():
        configs[name] = configs[parent]|delta
        evaluate(name,MATURE,[42])
    finalists = scores(configs).droplevel("seed").nlargest(OPT["promoted"]).index.tolist()
    for name in finalists:
        evaluate(name,MATURE,SEEDS)
        for f in MATURE:
            record(name,f,"average",np.mean([saved[name,f,s] for s in SEEDS],axis=0))
    sc = scores(finalists).unstack()
    robust = sc["average"]-.25*sc[SEEDS].std(axis=1)
    winner = robust.idxmax()
    manifest = dict(parent=parent,finalists=finalists,winner=winner,configs=configs,seeds=SEEDS,
        robust=robust.to_dict(),fingerprint=root.name,device=torch.cuda.get_device_name(),torch=torch.__version__)
    (OUT/"selection.json").write_text(json.dumps(manifest,indent=2))
    print("FROZEN",winner,robust.to_dict(),flush=True)
    for name in finalists:
        evaluate(name,WINDOWS,SEEDS)
        for f in WINDOWS:
            if f not in MATURE:
                record(name,f,"average",np.mean([saved[name,f,s] for s in SEEDS],axis=0))
    evaluate(winner,["september"],SEEDS)
    final = np.mean([saved[winner,"september",s] for s in SEEDS],axis=0)
    record(winner,"september","average",final)
    for f,(_,dates) in WINDOWS.items():
        record("anchor_only",f,"fixed",data["anchors"][DATES.get_loc(dates[0]),:len(dates)])
    write_submission(pd.DataFrame(final,columns=["purchase","redeem"]).assign(report_date=SUBMISSION_DATES),
        Path("results/submissions/global_tft/followup.csv"),RAW/"comp_predict_table.csv")
    pd.concat(daily).to_csv(OUT/"daily.csv",index=False)
    pd.DataFrame(metrics).to_csv(OUT/"fold_metrics.csv",index=False)
    pd.DataFrame(logs).to_csv(OUT/"epochs.csv",index=False)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"gpu_samples.csv").open("w") as log:
        monitor = subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,utilization.gpu,memory.used,power.draw",
            "--format=csv,nounits","-l","2"],stdout=log,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        try:
            run()
        finally:
            monitor.terminate()
            monitor.wait()
