"""Learned latent WM diagnostic: can attribution supervision improve counterfactual fidelity?
Same real 8 program rollouts in all modes; no intermediate reward or correct-program labels.
Not full Dreamer; see shapley_arithmetic_ablation.py for environment.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from shapley_arithmetic_ablation import make_data, cube, execute, credits, WIDTHS

def symlog(x): return x.sign()*torch.log1p(x.abs().float())/8
class World(nn.Module):
    def __init__(self):
        super().__init__(); d=128
        self.enc=nn.Sequential(nn.Linear(13*16+4,d),nn.LayerNorm(d),nn.GELU(),nn.Linear(d,d))
        self.act=nn.Embedding(18,32); self.trans=nn.GRUCell(32,d)
        self.state=nn.Linear(d,4); self.reward=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,1))
    def forward(self,t,x,a):
        B,K,_=a.shape; z=self.enc(torch.cat([F.one_hot(t,16).float().flatten(1),symlog(x)],-1)); z=z[:,None,:].expand(-1,K,-1).reshape(B*K,-1); obs=[]
        for i,off in enumerate((0,9,15)):
            z=self.trans(self.act(a[:,:,i].reshape(-1)+off),z); obs.append(self.state(z).reshape(B,K,4))
        return self.reward(z).reshape(B,K),torch.stack(obs,2)
def batch(n,rng,g,device):
    t,x,y=make_data(n,rng,device); a=torch.stack([torch.randint(k,(n,2),generator=g,device=device) for k in WIDTHS],-1); a=cube(a)
    pred,states=execute(x[:,None].expand(-1,8,-1),a,True); r=(pred==y[:,None]).float();return t,x,a,r,symlog(states[:,:,1:])
@torch.no_grad()
def evaluate(w,data):
    t,x,a,r,states=data; l,s=w(t,x,a); p=l.sigmoid(); c=credits(r,'shapley')[:,1]; cp=credits(p,'shapley')[:,1]; nz=c.abs()>1e-7; sel=nz.any(-1); loo=credits(r,'loo'); lp=credits(p,'loo');
    return dict(reward_accuracy=float(((p>=.5)==r.bool()).float().mean()),reward_brier=float((p-r).square().mean()),reward_recall=float((p[r.bool()]>=.5).float().mean()),state_mse=float((s-states).square().mean()),shapley_mae=float((c-cp).abs().mean()),shapley_nonzero_mae=float((c[nz]-cp[nz]).abs().mean()),shapley_sign=float((cp[nz].sign()==c[nz].sign()).float().mean()),top=float((c[sel].abs().gather(1,cp[sel].abs().argmax(-1,keepdim=True)).squeeze(1)>=c[sel].abs().max(-1).values-1e-6).float().mean()),loo_mae=float((loo-lp).abs().mean()),nonzero_fraction=float(nz.float().mean()))
def train(mode,seed,steps,device):
    torch.manual_seed(seed); rng=np.random.default_rng(seed); g=torch.Generator(device=device).manual_seed(seed+123); w=World().to(device); opt=torch.optim.AdamW(w.parameters(),lr=.001); test=batch(1800,np.random.default_rng(12345),torch.Generator(device=device).manual_seed(98765),device); hist=[]; start=time.monotonic()
    for u in range(1,steps+1):
        t,x,a,r,states=batch(96,rng,g,device); l,s=w(t,x,a); loss=F.binary_cross_entropy_with_logits(l,r)+F.mse_loss(s,states)
        if mode!='base':loss+=4*F.mse_loss(credits(l.sigmoid(),mode),credits(r,mode))
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(w.parameters(),1);opt.step()
        if u%250==0 or u==steps:
            m=evaluate(w,test); hist.append(dict(step=u,**m)); print(f'{mode:8s} seed={seed} step={u} acc={m["reward_accuracy"]:.3f} recall={m["reward_recall"]:.3f} phi_mae={m["shapley_nonzero_mae"]:.3f} sign={m["shapley_sign"]:.3f} top={m["top"]:.3f} {time.monotonic()-start:.1f}s',flush=True)
    hold=batch(4000,np.random.default_rng(678912),torch.Generator(device=device).manual_seed(19283),device); return dict(mode=mode,seed=seed,history=hist,holdout=evaluate(w,hold))
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--steps',type=int,default=750);p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);p.add_argument('--modes',nargs='+',choices=['base','loo','shapley'],default=['base','loo','shapley']);p.add_argument('--device',default='auto');p.add_argument('--out',default='shapley_wm_results.json');a=p.parse_args();torch.set_num_threads(1);device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device); out=[]
    for seed in a.seeds:
        for m in a.modes:
            out.append(train(m,seed,a.steps,device));Path(a.out).write_text(json.dumps(dict(config=vars(a),runs=out),indent=2))
if __name__=='__main__':main()
