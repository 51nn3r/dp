"""Model-assisted REINFORCE with a Shapley control variate.
Two real programs per expression. Six other hybrid programs are imagined only.
For independent action heads and an independent reference program, the expected
policy gradient from R-real - R-model + phi-model equals that of R-real.
The claim is for the unregularized estimator before clipping/Adam, not arbitrary
closed-loop Dreamer policies. WM is a deterministic GRU, not canonical RSSM.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from shapley_arithmetic_ablation import Actor,make_data,execute,reward,sample,cube,credits,pg_loss,evaluate
from shapley_world_model_ablation import World,symlog
from shapley_gradient_diagnostic import banzhaf

def train(mode,seed,steps,batch,device,graded):
    torch.manual_seed(seed); rng=np.random.default_rng(seed); g=torch.Generator(device=device).manual_seed(seed+1000)
    actor=Actor().to(device); wm=World().to(device); opt=torch.optim.AdamW(actor.parameters(),lr=.001); wo=torch.optim.AdamW(wm.parameters(),lr=.001)
    test=make_data(1500,np.random.default_rng(4242),device); hold=make_data(4000,np.random.default_rng(85152),device); history=[]; st=time.monotonic(); met=[]
    for u in range(1,steps+1):
        t,x,y=make_data(batch,rng,device); logits=actor(t); a=sample(logits,2,g)
        pred,states=execute(x[:,None].expand(-1,2,-1),a,True); r=reward(pred,y[:,None],graded)
        with torch.no_grad():
            ac=cube(a); ml,_=wm(t,x,ac); q=ml.tanh() if graded else ml.sigmoid(); ep=q[:,[0,7]]; residual=r-ep
            if mode=='terminal': c=(r-r.flip(1))[...,None]
            else: c=(residual-residual.flip(1))[...,None]+(banzhaf(q) if mode=='banzhaf' else credits(q,mode))
            met.append([float(c.square().mean()),float((ep-r).square().mean())])
        loss=pg_loss(logits,a,c); ent=torch.stack([-(l.softmax(-1)*l.log_softmax(-1)).sum(-1).mean() for l in logits]).mean()
        opt.zero_grad();(loss-.015*ent).backward();nn.utils.clip_grad_norm_(actor.parameters(),1);opt.step()
        l,s=wm(t,x,a); wl=(F.mse_loss(l.tanh(),r) if graded else F.binary_cross_entropy_with_logits(l,r))+F.mse_loss(s,symlog(states[:,:,1:]))
        wo.zero_grad();wl.backward();nn.utils.clip_grad_norm_(wm.parameters(),1);wo.step()
        if u%250==0 or u==steps:
            row=dict(step=u,accuracy=evaluate(actor,test),credit_second_moment=np.mean(met,axis=0)[0],wm_brier=np.mean(met,axis=0)[1],real_queries=u*batch*2); met=[];history.append(row);print(mode,seed,u,round(row['accuracy']*100,2),round(row['credit_second_moment'],4),round(row['wm_brier'],4),round(time.monotonic()-st,1),flush=True)
    return dict(mode=mode,seed=seed,history=history,holdout=evaluate(actor,hold))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--steps',type=int,default=750);p.add_argument('--batch',type=int,default=96);p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);p.add_argument('--modes',nargs='+',choices=['terminal','loo','shapley','banzhaf'],default=['terminal','loo','shapley']);p.add_argument('--device',default='auto');p.add_argument('--graded',action='store_true');p.add_argument('--out',default='shapley_cv_results.json');a=p.parse_args();torch.set_num_threads(1);device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device);out=[]
    for seed in a.seeds:
        for m in a.modes:
            out.append(train(m,seed,a.steps,a.batch,device,a.graded));Path(a.out).write_text(json.dumps(dict(config=vars(a),runs=out),indent=2))
if __name__=='__main__':main()
