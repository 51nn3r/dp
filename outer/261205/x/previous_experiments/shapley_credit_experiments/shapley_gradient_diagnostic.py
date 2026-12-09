"""Measure gradient MSE versus exact enumerated gradient, for a fixed uniform
three-head policy. Two real endpoint samples; oracle or learned counterfactuals.
The oracle is a best-case diagnostic, not an implementable learned WM result.
"""
import json,argparse
from pathlib import Path
import torch,numpy as np
from torch import nn
import torch.nn.functional as F
from shapley_arithmetic_ablation import make_data,execute,credits,cube,PROGRAMS,WIDTHS
from shapley_world_model_ablation import World,batch

def banzhaf(r):
    vals=[]
    for i in range(3):
        bit=1<<(2-i); c=sum(r[:,s|bit]-r[:,s] for s in range(8) if not s&bit)/4
        vals.append(torch.stack([-c,c],-1))
    return torch.stack(vals,-1)

def evaluate(w,seed=7001):
    torch.set_num_threads(1);g=torch.Generator().manual_seed(seed);rng=np.random.default_rng(seed); all_results={};B=32;K=64;total=0
    for _ in range(24):
        t,x,y=make_data(B,rng,'cpu'); programs=PROGRAMS[None].expand(B,-1,-1); r=(execute(x[:,None].expand(-1,len(PROGRAMS),-1),programs)==y[:,None]).float(); true=torch.cat([(F.one_hot(programs[:,:,i],k).float().sub(1/k)*r[:,:,None]).mean(1) for i,k in enumerate(WIDTHS)],-1)
        a=torch.stack([torch.randint(k,(B*K,2),generator=g) for k in WIDTHS],-1); ac=cube(a); xx=x.repeat_interleave(K,0); yy=y.repeat_interleave(K); tt=t.repeat_interleave(K,0); rr=(execute(xx[:,None].expand(-1,8,-1),ac)==yy[:,None]).float(); end=rr[:,[0,7]]
        with torch.no_grad():q=w(tt,xx,ac)[0].sigmoid()
        for kind,model in [('terminal',None),('oracle_loo',rr),('oracle_shapley',rr),('oracle_banzhaf',rr),('learned_loo',q),('learned_shapley',q),('learned_banzhaf',q)]:
            if model is None:c=(end-end.flip(1))[...,None].expand(-1,-1,3)
            else:
                res=end-model[:,[0,7]];c=(res-res.flip(1))[...,None]+(banzhaf(model) if kind.endswith('banzhaf') else credits(model,kind.split('_')[-1]))
            grad=torch.cat([((F.one_hot(a[:,:,i],k).float()-1/k)*c[:,:,i,None]).mean(1) for i,k in enumerate(WIDTHS)],-1).reshape(B,K,-1); err=grad-true[:,None]; d=all_results.setdefault(kind,[0.,0.]);d[0]+=float(err.square().sum());d[1]+=float(err.mean(1).square().sum())
        total+=B*K*sum(WIDTHS)
    return {k:{'gradient_mse':v[0]/total,'mean_gradient_error_squared':v[1]/(total/K)} for k,v in all_results.items()}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--steps',type=int,default=500);p.add_argument('--out',default='shapley_gradient_diagnostic.json');a=p.parse_args();torch.set_num_threads(1);torch.manual_seed(0);w=World();o=torch.optim.AdamW(w.parameters(),lr=.001);rng=np.random.default_rng(0);g=torch.Generator().manual_seed(123)
    for i in range(a.steps):
        t,x,ac,r,s=batch(96,rng,g,'cpu');l,sp=w(t,x,ac);loss=F.binary_cross_entropy_with_logits(l,r)+F.mse_loss(sp,s);o.zero_grad();loss.backward();nn.utils.clip_grad_norm_(w.parameters(),1);o.step()
    results=evaluate(w); print(json.dumps(results,indent=2));Path(a.out).write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
