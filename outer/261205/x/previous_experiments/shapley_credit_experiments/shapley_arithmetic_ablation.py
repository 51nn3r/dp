"""Controlled credit-assignment diagnostic, NOT full Dreamer.
Three-step adjacent-pair reduction; terminal exact reward; no correct-program labels.
Independent open-loop policy heads. Equal 8 oracle terminal calls per task/update.
"""
import argparse, itertools, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
WIDTHS=(9,6,3)
BITS=torch.tensor(list(itertools.product([0,1],repeat=3)),dtype=torch.bool)
PROGRAMS=torch.tensor(list(itertools.product(*(range(k) for k in WIDTHS))))
def make_data(n,rng,device):
    def gen(k):
        if not k:
            d=int(rng.integers(10)); return [d+1], [d], d
        j=int(rng.integers(k)); x,a,v=gen(j); y,b,w=gen(k-1-j); op=int(rng.integers(3))
        return [14]+x+[11+op]+y+[15],a+b,(v+w,v-w,v*w)[op]
    t,x,y=zip(*(gen(3) for _ in range(n)))
    return tuple(torch.tensor(q,device=device) for q in (t,x,y))
def execute(x,actions,trace=False):
    v=x; states=[F.pad(v,(0,4-v.shape[-1]))] if trace else None
    for t in range(3):
        a=actions[...,t]; i=a//3; op=a%3
        u=v.gather(-1,i[...,None]).squeeze(-1); w=v.gather(-1,(i+1)[...,None]).squeeze(-1)
        z=torch.where(op==0,u+w,torch.where(op==1,u-w,u*w))
        idx=torch.arange(v.shape[-1]-1,device=v.device).expand(*v.shape[:-1],-1)
        v=torch.where(idx==i[...,None],z[...,None],v.gather(-1,idx+(idx>i[...,None]).long()))
        if trace: states.append(F.pad(v,(0,4-v.shape[-1])))
    return (v.squeeze(-1),torch.stack(states,dim=-2)) if trace else v.squeeze(-1)
def reward(pred,y,graded):
    err=(pred-y).abs(); return (2/(1+err.float())-1) if graded else (err==0).float()
class Actor(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(13*16,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,128),nn.GELU(),nn.Linear(128,sum(WIDTHS)))
    def forward(self,t): return self.net(F.one_hot(t,16).float().flatten(1)).split(WIDTHS,-1)
def cube(a):
    return torch.where(BITS.to(a.device)[None],a[:,1,None,:],a[:,0,None,:])
def credits(r,mode):
    full=r[:,7]; base=r[:,0]; out=[]
    for i in range(3):
        bit=1<<(2-i)
        if mode=='loo':
            c0=base-r[:,bit]; c1=full-r[:,7^bit]
        else:
            c1=sum((r[:,s|bit]-r[:,s])/(3*math.comb(2,s.bit_count())) for s in range(8) if not s&bit)
            c0=-c1
        out.append(torch.stack([c0,c1],-1))
    return torch.stack(out,-1)
def sample(logits,k,g):
    return torch.stack([torch.multinomial(l.detach().softmax(-1),k,replacement=True,generator=g) for l in logits],-1)
def pg_loss(logits,a,c):
    lp=torch.stack([l.log_softmax(-1).gather(1,a[...,i]) for i,l in enumerate(logits)],-1)
    return -(lp*c.detach()).mean()
@torch.no_grad()
def evaluate(actor,data):
    t,x,y=data; a=torch.stack([l.argmax(-1) for l in actor(t)],-1); return float((execute(x[:,None],a[:,None])[:,0]==y).float().mean())
def train(mode,seed,steps,batch,device,graded,every):
    torch.manual_seed(seed); rng=np.random.default_rng(seed); g=torch.Generator(device=device).manual_seed(seed+1000); actor=Actor().to(device); opt=torch.optim.AdamW(actor.parameters(),lr=0.001); test=make_data(1500,np.random.default_rng(4242),device); hold=make_data(4000,np.random.default_rng(85152),device)
    history=[]; start=time.monotonic()
    for u in range(1,steps+1):
        t,x,y=make_data(batch,rng,device); logits=actor(t)
        if mode=='terminal':
            a=sample(logits,8,g); r=reward(execute(x[:,None].expand(-1,8,-1),a),y[:,None],graded); c=(r-(r.sum(1,keepdim=True)-r)/7)[...,None]
        else:
            a=sample(logits,2,g); ac=cube(a); r=reward(execute(x[:,None].expand(-1,8,-1),ac),y[:,None],graded); c=credits(r,mode)
        loss=pg_loss(logits,a,c)
        ent=torch.stack([-(l.softmax(-1)*l.log_softmax(-1)).sum(-1).mean() for l in logits]).mean()
        opt.zero_grad(); (loss-.015*ent).backward(); nn.utils.clip_grad_norm_(actor.parameters(),1); opt.step()
        if u%every==0 or u==steps:
            acc=evaluate(actor,test); history.append(dict(step=u,accuracy=acc,queries=u*batch*8)); print(f'{mode:8s} seed={seed} step={u:4d} acc={acc:6.2%} {time.monotonic()-start:.1f}s',flush=True)
    return dict(mode=mode,seed=seed,history=history,holdout=evaluate(actor,hold))
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--steps',type=int,default=1000); p.add_argument('--batch',type=int,default=96); p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]); p.add_argument('--modes',nargs='+',choices=['terminal','loo','shapley'],default=['terminal','loo','shapley']); p.add_argument('--device',default='auto'); p.add_argument('--threads',type=int,default=1); p.add_argument('--graded',action='store_true'); p.add_argument('--every',type=int,default=100); p.add_argument('--out',default='shapley_arithmetic_results.json'); a=p.parse_args(); torch.set_num_threads(a.threads); device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    result=[]; q=torch.randn(31,8); assert torch.allclose(credits(q,'shapley')[:,1].sum(-1),q[:,7]-q[:,0],atol=1e-6)
    assert execute(torch.tensor([[[2,3,4,5]]]),torch.tensor([[[0,1,2]]])).item()==5
    for seed in a.seeds:
        for mode in a.modes:
            result.append(train(mode,seed,a.steps,a.batch,device,a.graded,a.every)); Path(a.out).write_text(json.dumps(dict(config=vars(a),runs=result),indent=2))
    for m in a.modes:
        v=[r['holdout'] for r in result if r['mode']==m]; print(m,np.mean(v),np.std(v,ddof=1) if len(v)>1 else 0,flush=True)
if __name__=='__main__':main()
