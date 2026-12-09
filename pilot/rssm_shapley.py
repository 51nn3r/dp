"""Gate port of the author's dreamer_shapley_cv.py + dreamer_shapley_pair.py (dp/outer/261205), one run per call.
Kept as in the author's files: Task modsum/xor, RSSM, Agent, model_credit, Calibrator, actor_loss, frozen_diagnostic,
pair_credit, paired_loss, exact_oracle, diag, training loops. Changes (all listed in runs_server/exp44/README.md):
- no file writes: stdout log and one @@RESULT json line; argv instead of editing CONFIG;
- replay keeps (goal, actions, reward) on the device and rebuilds the same observations (T.obs_seq);
- tasks kk (knights and knaves, own generator kk.py) and cifar (H CIFAR-10 images, action t = class of image t);
  RSSM reads obs size / outcome count from the task (T.O, T.space); cifar adds a small CNN in front of the
  author's encoder (ImageEncoder); evaluation uses held-out puzzles / test images (T.goals(..., test=True));
- extra logs at every evaluation: WM open-loop errors, the credit diagnostic of the pair game (exact Shapley for
  H<=10), sample trajectories with learned and true credits."""
import argparse
import json
import math
import random
import time
from dataclasses import dataclass, asdict, fields
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import kk


@dataclass
class Config:
    steps: int = 6000
    batch: int = 96
    imag_batch: int = 48
    width: int = 96
    groups: int = 8
    classes: int = 8
    replay_batches: int = 128
    wm_updates: int = 1
    openloop_weight: float = 0.  # report section 12: start from the standard pilot (0 / False)
    balance_reward: bool = False
    warmup: int = 100
    cv_start: int = 200
    cv_draws: int = 2
    cv_max: float = 1.5
    adaptive: bool = True
    cv_weight: float = 1.0
    real_weight: float = 0.5
    imag_weight: float = 0.5
    lr: float = 3e-4
    wm_lr: float = 1e-3
    entropy: float = 0.01
    eval_every: int = 250
    test: int = 2048
    holdout: int = 8192
    actions: int = 3
    constraints_cap: int = 4  # 0 = H//2-1
    diagnostic_at: tuple = (500, 1500, 3000)  # terminal baseline only
    wm_eval: int = 512
    diagnostic_batches: int = 64
    diagnostic_batch: int = 32
    pair_perms: int = 4
    credit_mix: float = .5
    kk_pool: int = 20000
    kk_test: int = 2048
    show: int = 3  # sample trajectories printed at every evaluation


# ---------------------------------------------------------------------------------------------------- tasks
class Task:
    def __init__(self, H, kind, device, actions=2, cap=0):
        self.H = H; self.K = min(H // 2 - 1, cap) if cap else H // 2 - 1; self.A = actions; self.kind = kind; self.dev = device
        assert self.K > 0 and actions >= 2
        if kind == 'xor': assert actions & (actions - 1) == 0
        self.left = torch.arange(self.K, device=device)
        self.right = self.left + H // 2
        self.O = self.K + H; self.space = self.A ** self.K

    def goals(self, b, g, test=False): return torch.randint(0, self.A, (b, self.K), device=self.dev, generator=g)

    def obs(self, goals, prefix): return torch.cat([goals.float() * 2 / (self.A - 1) - 1, prefix], -1)

    def reward(self, goal, a):
        v = a[:, self.left]
        if self.kind == 'xor': v = v ^ a[:, self.right]
        elif self.kind == 'modsum': v = (v + a[:, self.right]) % self.A
        return (v == goal).all(-1).float()

    def obs_seq(self, goal, a):
        """The observations real_episode produced for these actions: prefix t holds (a+1)/A of the first t actions."""
        B, H = a.shape; out = [];prefix = torch.zeros(B, H, device=a.device)
        out.append(self.obs(goal, prefix))
        for t in range(H):
            prefix = prefix.clone(); prefix[:, t] = (a[:, t].float() + 1) / self.A; out.append(self.obs(goal, prefix))
        return torch.stack(out, 1)

    def truth(self, goal): return None

    def describe(self, goal): return 'goal=' + ''.join(str(int(x)) for x in goal)


class KKTask(Task):
    """Knights and knaves, H inhabitants, unique solution (kk.py). Action t = role of inhabitant t (1 knight).
    R = 1 only if every role is right. goal = index of the puzzle (train pool, then a separate test pool)."""

    def __init__(self, H, device, pool, test, seed):
        self.H = H; self.A = 2; self.K = 1; self.kind = 'kk'; self.dev = device; self.space = 2 ** H
        rng = random.Random(1000003 * seed + H); rt = random.Random(7777 + H)
        puzzles = [kk.make(rng, H) for _ in range(pool)] + [kk.make(rt, H) for _ in range(test)]
        self.n_train = pool; self.n_test = test
        slot = 3 * H + 9; kinds = ['is', 'both', 'either', 'if', 'same', 'different']
        enc = torch.zeros(len(puzzles), 2 * H, slot); sol = torch.zeros(len(puzzles), H, dtype=torch.long)
        for p, (_, sts, s) in enumerate(puzzles):
            sol[p] = torch.tensor([int(v) for v in s])
            for j, (spk, (kind, x)) in enumerate(sts):
                e = enc[p, j]; e[0] = 1; e[1 + spk] = 1; e[1 + H + kinds.index(kind)] = 1; o = 7 + H
                if kind == 'is': e[o + x[0]] = 1; e[o + H] = float(x[1])
                elif kind in ('same', 'different'): e[o + x[0]] = 1; e[o + H + 1 + x[1]] = 1
                else: e[o + x[0]] = 1; e[o + H] = float(x[1]); e[o + H + 1 + x[2]] = 1; e[o + 2 * H + 1] = float(x[3])
        self.enc = (enc.flatten(1) * 2 - 1).to(device); self.sol = sol.to(device); self.O = self.enc.shape[1] + H
        self.statements = [len(p[1]) for p in puzzles]

    def goals(self, b, g, test=False):
        lo, n = (self.n_train, self.n_test) if test else (0, self.n_train)
        return torch.randint(0, n, (b, 1), device=self.dev, generator=g) + lo

    def obs(self, goals, prefix): return torch.cat([self.enc[goals[:, 0]], prefix], -1)

    def reward(self, goal, a): return (a == self.sol[goal[:, 0]]).all(-1).float()

    def truth(self, goal): return self.sol[goal[:, 0]]

    def describe(self, goal):
        i = int(goal[0]); return f'puzzle={i} statements={self.statements[i]} roles=' + ''.join(str(int(x)) for x in self.sol[i])


class CifarTask(Task):
    """H CIFAR-10 images per episode (binary files in DATA). Action t = class of image t; R = 1 only if all H are
    right. goal = H image indices (training images, or test images for evaluation)."""

    def __init__(self, H, device, data):
        def read(names):
            xs, ys = [], []
            for n in names:
                raw = torch.frombuffer(bytearray(Path(data, n).read_bytes()), dtype=torch.uint8).view(-1, 3073)
                ys.append(raw[:, 0].long()); xs.append(raw[:, 1:])
            return torch.cat(xs), torch.cat(ys)
        xtr, ytr = read([f'data_batch_{i}.bin' for i in range(1, 6)]); xte, yte = read(['test_batch.bin'])
        self.X = torch.cat([xtr, xte]).to(device); self.Y = torch.cat([ytr, yte]).to(device); self.n_train = len(xtr)
        self.n_test = len(xte); self.H = H; self.A = 10; self.K = H; self.kind = 'cifar'; self.dev = device
        self.img = H * 3072; self.O = self.img + H; self.space = 10 ** H

    def goals(self, b, g, test=False):
        lo, n = (self.n_train, self.n_test) if test else (0, self.n_train)
        return torch.randint(0, n, (b, self.H), device=self.dev, generator=g) + lo

    def obs(self, goals, prefix): return torch.cat([self.X[goals].flatten(1).float() / 127.5 - 1, prefix], -1)

    def reward(self, goal, a): return (a == self.Y[goal]).all(-1).float()

    def truth(self, goal): return self.Y[goal]

    def describe(self, goal): return 'labels=' + ''.join(str(int(x)) for x in self.Y[goal])


class ImageEncoder(nn.Module):
    """Image tasks only: a small CNN per image, then the author's Linear+LayerNorm+SiLU over [features, prefix]."""

    def __init__(self, T, width, feat=128):
        super().__init__(); self.T = T
        self.cnn = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1), nn.SiLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.SiLU(),
                                 nn.Conv2d(64, 128, 3, 2, 1), nn.SiLU(), nn.Conv2d(128, feat, 3, 2, 1), nn.SiLU(),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.out = nn.Sequential(nn.Linear(T.H * feat + T.H, width), nn.LayerNorm(width), nn.SiLU())

    def forward(self, o):
        f = self.cnn(o[:, :self.T.img].reshape(-1, 3, 32, 32)).reshape(len(o), -1)
        return self.out(torch.cat([f, o[:, self.T.img:]], -1))


# ---------------------------------------------------------------------------------------- author's model
class RSSM(nn.Module):
    def __init__(self,T,c):
        super().__init__();self.H=T.H;self.A=T.A;self.W=c.width;self.G=c.groups;self.C=c.classes;self.Z=self.G*self.C;self.O=T.O;self.openloop=c.openloop_weight;self.pos_weight=min(16.,max(1.,(T.space-1)/2)) if c.balance_reward else 1.
        self.enc=ImageEncoder(T,c.width) if getattr(T,'img',0) else nn.Sequential(nn.Linear(self.O,c.width),nn.LayerNorm(c.width),nn.SiLU())
        self.gru=nn.GRUCell(self.Z+self.A+self.H+1,c.width)
        self.pr=nn.Sequential(nn.Linear(c.width,c.width),nn.SiLU(),nn.Linear(c.width,self.Z))
        self.po=nn.Sequential(nn.Linear(2*c.width,c.width),nn.SiLU(),nn.Linear(c.width,self.Z))
        self.dec=nn.Sequential(nn.Linear(c.width+self.Z,c.width),nn.SiLU(),nn.Linear(c.width,self.O))
        self.rew=nn.Sequential(nn.Linear(c.width+self.Z,c.width),nn.SiLU(),nn.Linear(c.width,1))
        self.rew[-1].bias.data.fill_(-2)
    def dist(self,x):return x.reshape(-1,self.G,self.C).log_softmax(-1)
    def draw(self,l,g,soft=False,mode=False):
        p=l.exp()
        if soft:return p.flatten(1)
        k=p.argmax(-1) if mode else torch.multinomial(p.reshape(-1,self.C),1,generator=g).reshape(-1,self.G)
        z=F.one_hot(k,self.C).float();return (z+p-p.detach()).flatten(1)
    def post(self,h,o,g,mode=False):
        l=self.dist(self.po(torch.cat([h,self.enc(o)],-1)));return self.draw(l,g,mode=mode),l
    def initial(self,o,g,mode=False):
        h=o.new_zeros((len(o),self.W));z,l=self.post(h,o,g,mode);return torch.cat([h,z],-1),l
    def prior(self,s,a,t,g=None,soft=False):
        h,z=s.split([self.W,self.Z],-1);h=self.gru(torch.cat([z,F.one_hot(a,self.A).float(),F.one_hot(t,self.H+1).float()],-1),h)
        l=self.dist(self.pr(h));return torch.cat([h,self.draw(l,g,soft=soft)],-1),l
    def raw_reward(self,s):return self.rew(s).squeeze(-1)
    def reward(self,s):return self.raw_reward(s)-math.log(self.pos_weight)
    def reward_loss(self,s,r):return F.binary_cross_entropy_with_logits(self.raw_reward(s),r,pos_weight=r.new_tensor(self.pos_weight))
    def wm_loss(self,obs,a,r,g):
        s,ql=self.initial(obs[:,0],g);s0=s;recs=[F.mse_loss(self.dec(s),obs[:,0])];kls=[]
        for t in range(self.H):
            prior,pl=self.prior(s,a[:,t],torch.full_like(a[:,t],t),g,soft=True);h=prior[:,:self.W]
            z,ql=self.post(h,obs[:,t+1],g);s=torch.cat([h,z],-1)
            kd=(ql.detach().exp()*(ql.detach()-pl)).sum((-1,-2));kr=(ql.exp()*(ql-pl.detach())).sum((-1,-2));kls.append(.5*kd.clamp_min(.25).mean()+.1*kr.clamp_min(.25).mean())
            recs.append(F.mse_loss(self.dec(s),obs[:,t+1]))
        rl=self.reward_loss(s,r);rec=torch.stack(recs).mean();kl=torch.stack(kls).mean()
        loss=rl+rec+kl
        if self.openloop:
            sp=s0;rp=[]
            for t in range(self.H):
                sp,_=self.prior(sp,a[:,t],torch.full_like(a[:,t],t),g,soft=True);rp.append(F.mse_loss(self.dec(sp),obs[:,t+1]))
            loss=loss+self.openloop*(self.reward_loss(sp,r)+torch.stack(rp).mean())
        return loss,(rl.detach(),rec.detach(),kl.detach())

class Agent(nn.Module):
    def __init__(self,wm,c):
        super().__init__();self.H=wm.H;d=wm.W+wm.Z+wm.H+1
        def net(out):return nn.Sequential(nn.Linear(d,c.width),nn.LayerNorm(c.width),nn.SiLU(),nn.Linear(c.width,c.width),nn.SiLU(),nn.Linear(c.width,out))
        self.actor=net(wm.A);self.critic=net(1)
    def input(self,s,t):return torch.cat([s,F.one_hot(t,self.H+1).float()],-1)
    def logits(self,s,t):return self.actor(self.input(s,t))
    def value(self,s,t):return self.critic(self.input(s,t)).squeeze(-1).sigmoid()

def sample(l,g):return torch.multinomial(l.softmax(-1).reshape(-1,l.shape[-1]),1,generator=g).reshape(l.shape[:-1])

@torch.no_grad()
def real_episode(T,wm,ag,goal,g,greedy=False):
    b=len(goal);prefix=torch.zeros(b,T.H,device=goal.device);obs=[T.obs(goal,prefix)];s,_=wm.initial(obs[0],g,mode=greedy);ss=[];aa=[]
    for t in range(T.H):
        tt=torch.full((b,),t,device=goal.device,dtype=torch.long);l=ag.logits(s,tt);a=l.argmax(-1) if greedy else sample(l,g);ss.append(s);aa.append(a);prefix[:,t]=(a.float()+1)/T.A;obs.append(T.obs(goal,prefix));p,_=wm.prior(s,a,tt,g,soft=True);h=p[:,:wm.W];z,_=wm.post(h,obs[-1],g,mode=greedy);s=torch.cat([h,z],-1)
    a=torch.stack(aa,1);return torch.stack(ss,1),a,T.reward(goal,a),torch.stack(obs,1)

@torch.no_grad()
def imagine(T,wm,ag,initial,g):
    s,_=wm.initial(initial,g);ss=[];aa=[]
    for t in range(T.H):
        tt=torch.full((len(s),),t,device=s.device,dtype=torch.long);a=sample(ag.logits(s,tt),g);ss.append(s);aa.append(a);s,_=wm.prior(s,a,tt,g)
    return torch.stack(ss,1),torch.stack(aa,1),wm.reward(s).sigmoid()

@torch.no_grad()
def model_credit(wm,ag,states,method,draws,g):
    B,H,D=states.shape;dev=states.device;A=wm.A
    if method=='terminal':return states.new_zeros(B,H,A)
    N=B*H*draws*(A-1)
    st=states[:,:,None,None,:].expand(B,H,draws,A-1,D).reshape(N,D)
    start=torch.arange(H,device=dev)[None,:,None,None].expand(B,H,draws,A-1).reshape(N)
    alt=torch.arange(1,A,device=dev)[None,None,None,:].expand(B,H,draws,A-1).reshape(N)
    forced=torch.stack([torch.zeros_like(alt),alt],-1).reshape(-1);t0=start[:,None].expand(N,2).reshape(-1);s0=st[:,None,:].expand(N,2,D).reshape(-1,D)
    def roll(fixed=None):
        s,_=wm.prior(s0,forced,t0,soft=True);actions=[]
        for j in range(1,H):
            t=(t0+j).clamp_max(H);alive=t0+j<H
            if fixed is None:a=sample(ag.logits(s,t),g)
            else:a=fixed[:,j-1,None].expand(N,2).reshape(-1)
            actions.append(a.reshape(N,2));p,_=wm.prior(s,a,t,soft=True);s=torch.where(alive[:,None],p,s)
        return wm.reward(s).sigmoid().reshape(N,2),torch.stack(actions,-1) if actions else None
    refpred,refs=roll()
    if method=='q':
        pred,_=roll();pred=(pred+refpred)/2
    else:
        p=torch.rand((N,1),device=dev,generator=g) if method=='shapley' else .5
        mask=torch.rand((N,H-1),device=dev,generator=g)<p;fixed=torch.where(mask,refs[:,1],refs[:,0]);pred,_=roll(fixed)
    h=(pred[:,1]-pred[:,0]).reshape(B,H,draws,A-1).mean(2)
    return torch.cat([torch.zeros_like(h[...,:1]),h],-1)

class Calibrator:
    def __init__(self,H,device):self.cross=torch.zeros(H,device=device);self.sq=torch.zeros(H,device=device)
    def weight(self,c):return (self.cross/(self.sq+1e-6)).clamp(0,c.cv_max) if c.adaptive else torch.full_like(self.sq,c.cv_weight)
    @torch.no_grad()
    def update(self,g0,cv):
        self.cross.mul_(.95).add_((g0*cv).sum(-1).mean(0),alpha=.05);self.sq.mul_(.95).add_(cv.square().sum(-1).mean(0),alpha=.05)

def actor_loss(ag,s,a,r,h,cal,c,active):
    B,H,D=s.shape;t=torch.arange(H,device=s.device)[None,:].expand(B,H).reshape(-1);z=s.reshape(B*H,D);l=ag.logits(z,t).reshape(B,H,-1);v=ag.value(z,t).reshape(B,H);p=l.softmax(-1);lp=l.log_softmax(-1);lp_a=lp.gather(-1,a[...,None]).squeeze(-1)
    h=h-(p.detach()*h).sum(-1,keepdim=True);ha=h.gather(-1,a[...,None]).squeeze(-1)
    with torch.no_grad():
        adv=r[:,None]-v;score=F.one_hot(a,p.shape[-1]).float()-p;g0=score*adv[...,None];cv=score*ha[...,None]-p*h;w=cal.weight(c) if active else torch.zeros(H,device=s.device);g=g0-w[None,:,None]*cv
        den=g0.var(0,unbiased=False).sum();ratio=torch.where(den>1e-10,g.var(0,unbiased=False).sum()/den,torch.ones_like(den))
    loss=-(lp_a*(adv-w*ha).detach()+w*(p*h).sum(-1)).mean();vl=F.binary_cross_entropy(v,r[:,None].expand_as(v));ent=-(p*lp).sum(-1).mean()
    if active:cal.update(g0,cv)
    return loss-c.entropy*ent,vl,float(ratio),float(w.mean()),float(ent.detach()),float(g.var(0,unbiased=False).sum()),float(den)

def grad_test():
    p=torch.tensor([.31,.69],dtype=torch.float64);q=torch.tensor([.82,.21],dtype=torch.float64);h=torch.tensor([8.,-3.],dtype=torch.float64);score=torch.eye(2,dtype=p.dtype)-p
    base=(p[:,None]*score*q[:,None]).sum(0);got=(p[:,None]*score*(q-h)[:,None]).sum(0)+(p[:,None]*score*h[:,None]).sum(0)
    assert torch.allclose(base,got,atol=1e-12)
    import itertools
    v=torch.tensor([.1,.2,.3,.7,.1,.4,.8,.9]);phi=torch.zeros(3)
    for perm in itertools.permutations(range(3)):
        m=0
        for i in perm:
            n=m|(1<<i);phi[i]+=(v[n]-v[m])/6;m=n
    assert torch.allclose(phi.sum(),v[-1]-v[0])

@torch.no_grad()
def evaluate(T,wm,ag,b,seed,device):
    g=torch.Generator(device=device).manual_seed(seed);success=[]
    for n in range(0,b,512):
        goal=T.goals(min(512,b-n),g,test=True);_,_,r,_=real_episode(T,wm,ag,goal,g,True);success.append(r)
    return float(torch.cat(success).mean())

@torch.no_grad()
def wm_diagnostic(T,wm,ag,b,seed,device):
    g=torch.Generator(device=device).manual_seed(seed);goals=T.goals(b,g);_,a,_,o=real_episode(T,wm,ag,goals,g);r={}
    for key,program in [('on_policy',a),('random',torch.randint(T.A,(b,T.H),device=device,generator=g))]:
        s,_=wm.initial(o[:,0],g);s=s.clone()
        for t in range(T.H):s,_=wm.prior(s,program[:,t],torch.full((b,),t,device=device,dtype=torch.long),soft=True)
        q=wm.reward(s).sigmoid();y=T.reward(goals,program);m=(q-y).abs();pos=y.bool();neg=~pos
        r[key]=dict(mae=float(m.mean()),brier=float((q-y).square().mean()),prevalence=float(y.mean()),positive_mae=float(m[pos].mean()) if pos.any() else None,negative_mae=float(m[neg].mean()) if neg.any() else None)
    return r

def frozen_diagnostic(c,T,wm,ag,device,seed):
    rg=torch.Generator(device=device).manual_seed(seed+8010);cg=torch.Generator(device=device).manual_seed(seed+9020)
    params=tuple(ag.actor.parameters());base=[];cs=[];names=('q','q2','banzhaf','shapley')
    def grad(x):return torch.cat([v.flatten() for v in torch.autograd.grad(x,params,retain_graph=True)]).detach().cpu().double().numpy()
    for _ in range(c.diagnostic_batches):
        g=T.goals(c.diagnostic_batch,rg);s,a,r,_=real_episode(T,wm,ag,g,rg);B,H,D=s.shape;t=torch.arange(H,device=device)[None,:].expand(B,H).reshape(-1);z=s.reshape(B*H,D);l=ag.logits(z,t).reshape(B,H,-1);p=l.softmax(-1);lp=l.log_softmax(-1).gather(-1,a[...,None]).squeeze(-1);v=ag.value(z,t).reshape(B,H).detach();adv=r[:,None]-v
        base.append(grad((lp*adv).mean()));cor=[]
        for name in names:
            h=model_credit(wm,ag,s,'q' if name=='q2' else name,c.cv_draws,cg);h=h-(p.detach()*h).sum(-1,keepdim=True);ha=h.gather(-1,a[...,None]).squeeze(-1);cor.append(grad((lp*ha-(p*h).sum(-1)).mean()))
        cs.append(cor)
    b=np.asarray(base);C=np.asarray(cs);cut=len(b)//2
    def center(v):return v-v.mean(0,keepdims=True)
    bt=center(b[:cut]);ct=center(C[:cut]);be=center(b[cut:]);ce=center(C[cut:]);A=np.einsum('bip,bjp->ij',ct,ct)/len(bt);B=np.einsum('bp,bip->i',bt,ct)/len(bt);den=np.square(be).sum()/len(be);out={}
    for key,ids in [('q',[0]),('banzhaf',[2]),('shapley',[3]),('q_plus_q',[0,1]),('q_plus_shapley',[0,3])]:
        cov=A[np.ix_(ids,ids)];ridge=max(1e-12,1e-3*np.trace(cov)/len(ids));coef=np.linalg.solve(cov+ridge*np.eye(len(ids)),B[ids]);adjust=be-np.einsum('bip,i->bp',ce[:,ids],coef);var=np.square(adjust).sum()/len(be);out[key]=dict(weights=coef.tolist(),ratio=float(var/max(den,1e-30)))
    return dict(batches=c.diagnostic_batches,batch_size=c.diagnostic_batch,calibration_batches=cut,base_trace=float(den),methods=out)

# ------------------------------------------------------------------------------------- author's pair code
@torch.no_grad()
def predict_programs(wm,s0,a):
    B,M,H=a.shape;s=s0[:,None].expand(B,M,-1).reshape(B*M,-1);flat=a.reshape(B*M,H)
    for t in range(H):s,_=wm.prior(s,flat[:,t],torch.full((B*M,),t,device=a.device,dtype=torch.long),soft=True)
    return wm.reward(s).sigmoid().reshape(B,M)

@torch.no_grad()
def pair_credit(wm,s0,a,r,kind,perms,g,oracle=None):
    N,H=a.shape;assert N%2==0;B=N//2;A,Z=a[:B],a[B:];ra,rb=r[:B],r[B:];diff=ra-rb;dev=a.device
    if kind=='uniform':return diff[:,None].expand(-1,H)/H,None
    if kind=='changed_uniform':
        changed=A!=Z;return diff[:,None]*changed/changed.sum(-1,keepdim=True).clamp_min(1),None
    if kind=='shapley':rank=torch.rand(B,perms,H,device=dev,generator=g).argsort(-1).argsort(-1)
    elif kind=='order':
        seq=torch.arange(H,device=dev);rank=torch.stack([seq if j%2==0 else H-1-seq for j in range(perms)])[None].expand(B,-1,-1)
    else:raise ValueError(kind)
    m=rank[:,:,None,:]<torch.arange(1,H,device=dev)[None,None,:,None];hyb=torch.where(m,A[:,None,None,:],Z[:,None,None,:]);programs=hyb.reshape(B,-1,H)
    pred=predict_programs(wm,s0[:B],programs).reshape(B,perms,H-1)
    def extract(v):
        v=torch.where((hyb==A[:,None,None,:]).all(-1),ra[:,None,None],v);v=torch.where((hyb==Z[:,None,None,:]).all(-1),rb[:,None,None],v)
        vals=torch.cat([rb[:,None,None].expand(-1,perms,1),v,ra[:,None,None].expand(-1,perms,1)],-1)
        return vals.diff(dim=-1).gather(-1,rank).mean(1)
    phi=extract(pred);true=None
    if oracle is not None:
        T,goals=oracle;truth=T.reward(goals[:B,None,:].expand(-1,programs.shape[1],-1).reshape(-1,T.K),programs.reshape(-1,H)).reshape_as(pred);true=extract(truth)
    return phi,true

@torch.no_grad()
def imagine_pair(T,wm,ag,initial,g):
    B=len(initial)//2;s,_=wm.initial(initial[:B],g);s=torch.cat([s,s],0);ss=[];aa=[]
    for t in range(T.H):
        tt=torch.full((len(s),),t,device=s.device,dtype=torch.long);a=sample(ag.logits(s,tt),g);ss.append(s);aa.append(a);s,_=wm.prior(s,a,tt,g,soft=True)
    return torch.stack(ss,1),torch.stack(aa,1),wm.reward(s).sigmoid()

def paired_loss(ag,s,a,r,phi,c):
    N,H,D=s.shape;B=N//2;t=torch.arange(H,device=s.device)[None].expand(N,H).reshape(-1);z=s.reshape(N*H,D);l=ag.logits(z,t).reshape(N,H,-1);v=ag.value(z,t).reshape(N,H);lp=l.log_softmax(-1);p=lp.exp();la=lp.gather(-1,a[...,None]).squeeze(-1)
    diff=r[:B]-r[B:];delta=H*phi-diff[:,None];delta=torch.cat([delta,-delta],0);adv=r[:,None]-v+c.credit_mix*delta
    ent=-(lp*p).sum(-1).mean();pg=-(la*adv.detach()).mean();vl=F.binary_cross_entropy(v,r[:,None].expand_as(v));return pg+vl-c.entropy*ent,float(ent.detach()),float(delta.abs().mean())

@torch.no_grad()
def exact_oracle(T,go,a):
    B=len(a)//2;H=T.H;dev=a.device;idx=torch.arange(2**H,device=dev);bit=torch.arange(H,device=dev);m=((idx[:,None]>>bit)&1).bool();size=m.sum(-1);w=torch.empty((len(m),H),device=dev)
    for i in range(H):
        for k in range(H+1):
            sel=size==k;v=m[sel,i];pos=1/(H*math.comb(H-1,k-1)) if k else 0.;neg=-1/(H*math.comb(H-1,k)) if k<H else 0.;w[sel,i]=torch.where(v,pos,neg)
    out=torch.zeros(B,H,device=dev)
    for k in range(0,len(m),128):
        mm=m[k:k+128];hy=torch.where(mm[None],a[:B,None],a[B:,None]);r=T.reward(go[:B,None].expand(-1,len(mm),-1).reshape(-1,T.K),hy.reshape(-1,H)).reshape(B,-1);out+=r@w[k:k+128]
    return out

@torch.no_grad()
def diag(c,T,wm,ag,dev,seed):
    g=torch.Generator(device=dev).manual_seed(seed+50001);b=max(32,c.wm_eval//2);go=T.goals(b,g);go=torch.cat([go,go],0);s,a,r,_=real_episode(T,wm,ag,go,g);out={};ref=exact_oracle(T,go,a) if T.H<=10 else None
    diff=r[:b]-r[b:];changed=a[:b]!=a[b:];uniform=diff[:,None].expand(-1,T.H)/T.H;dummy_uniform=diff[:,None]*changed/changed.sum(-1,keepdim=True).clamp_min(1)
    estimates={'uniform':uniform,'changed_uniform':dummy_uniform}
    for k in ('order','shapley'):
        ph,tru=pair_credit(wm,s[:,0],a,r,k,max(c.pair_perms,16),g,oracle=(T,go));active=tru.abs()>1e-6;out[k]=dict(own_credit_mae=float((ph-tru).abs().mean()),nonzero_fraction=float(active.float().mean()),own_sign_accuracy=float((ph.sign()[active]==tru.sign()[active]).float().mean()) if active.any() else None,efficiency_error=float((ph.sum(-1)-diff).abs().max()),oracle_credit_abs=float(tru.abs().mean()));estimates[k]=ph
        if k=='shapley':estimates['oracle_mc']=tru
    if ref is not None:
        assert torch.allclose(ref.sum(-1),diff,atol=2e-5)
        nz=ref.abs()>1e-6;zero=diff.abs()<1e-6;zsel=zero[:,None]&nz
        out['exact_reference']=dict(pairs=b,nonzero_fraction=float(nz.float().mean()),equal_endpoint_nonzero_pairs=int((zero&nz.any(-1)).sum()),equal_endpoint_pairs=int(zero.sum()),methods={})
        for k,ph in estimates.items():
            out['exact_reference']['methods'][k]=dict(mae=float((ph-ref).abs().mean()),sign_accuracy=float((ph.sign()[nz]==ref.sign()[nz]).float().mean()) if nz.any() else None,equal_endpoint_mae=float((ph-ref).abs()[zero].mean()) if zero.any() else None,equal_endpoint_sign_accuracy=float((ph.sign()[zsel]==ref.sign()[zsel]).float().mean()) if zsel.any() else None)
    return out


# ------------------------------------------------------------------------------------------ extra logging
def fmt(x):
    return '-' if x is None else f'{x:.3f}'


@torch.no_grad()
def report(c, T, wm, ag, dev, seed, step):
    """Evaluation-only diagnostics (true rewards of hybrids are used here, never in training); printed and kept."""
    w = wm_diagnostic(T, wm, ag, c.wm_eval, seed + 17013 + step, dev)
    if T.H < 2:  # one action: no hybrids, no credit game
        print(f'  wm  on_policy mae={fmt(w["on_policy"]["mae"])} pos_mae={fmt(w["on_policy"]["positive_mae"])} '
              f'neg_mae={fmt(w["on_policy"]["negative_mae"])} prev={fmt(w["on_policy"]["prevalence"])}', flush=True)
        return dict(wm=w)
    d = diag(c, T, wm, ag, dev, seed + step)
    ex = d.get('exact_reference')
    line = (f'  wm  on_policy mae={fmt(w["on_policy"]["mae"])} pos_mae={fmt(w["on_policy"]["positive_mae"])} '
            f'neg_mae={fmt(w["on_policy"]["negative_mae"])} prev={fmt(w["on_policy"]["prevalence"])} | random '
            f'pos_mae={fmt(w["random"]["positive_mae"])} neg_mae={fmt(w["random"]["negative_mae"])} '
            f'prev={fmt(w["random"]["prevalence"])}')
    print(line, flush=True)
    s = '  credit sign acc vs MC-oracle: order=' + fmt(d['order']['own_sign_accuracy']) + ' shapley=' + fmt(d['shapley']['own_sign_accuracy'])
    if ex:
        s += ' | vs exact (' + str(ex['pairs']) + ' pairs, equal-R nonzero ' + str(ex['equal_endpoint_nonzero_pairs']) + '): '
        s += ' '.join(f'{k}={fmt(v["sign_accuracy"])}/{fmt(v["equal_endpoint_sign_accuracy"])}' for k, v in ex['methods'].items())
    print(s, flush=True)
    if c.show:
        g = torch.Generator(device=dev).manual_seed(seed + 31 * step); n = max(2, c.show)
        go = T.goals(n, g, test=True); go = torch.cat([go, go], 0)
        _, ga, gr, _ = real_episode(T, wm, ag, go[:n], g, True)
        st, a, r, _ = real_episode(T, wm, ag, go, g)
        pred = predict_programs(wm, st[:, 0], a[:, None, :])[:, 0]
        phi, tru = pair_credit(wm, st[:, 0], a, r, 'shapley', 16, g, oracle=(T, go))
        tr = T.truth(go)
        for i in range(c.show):
            def seq(x): return ''.join(str(int(v)) for v in x)
            print(f'  traj {T.describe(go[i])} greedy={seq(ga[i])} R={int(gr[i])} | pair A={seq(a[i])} '
                  f'B={seq(a[i + n])} R={int(r[i])}/{int(r[i + n])} wm={pred[i]:.2f}/{pred[i + n]:.2f} '
                  f'phi=[{" ".join(f"{v:+.2f}" for v in phi[i])}] true=[{" ".join(f"{v:+.2f}" for v in tru[i])}]'
                  + ('' if tr is None else f' truth={seq(tr[i])}'), flush=True)
    return dict(credit=d, wm=w)


def params(m): return sum(p.numel() for p in m.parameters())


# ------------------------------------------------------------------------------------------ training loops
def train(c,T,seed,method,device):
    H=T.H;torch.manual_seed(seed);wm=RSSM(T,c).to(device);ag=Agent(wm,c).to(device);wo=torch.optim.Adam(wm.parameters(),lr=c.wm_lr);ao=torch.optim.Adam(ag.parameters(),lr=c.lr)
    print(f'params wm={params(wm)} actor={params(ag.actor)} critic={params(ag.critic)}',flush=True)
    rg=torch.Generator(device=device).manual_seed(seed+100);ig=torch.Generator(device=device).manual_seed(seed+200);cg=torch.Generator(device=device).manual_seed(seed+300);wg=torch.Generator(device=device).manual_seed(seed+400);np_rng=np.random.default_rng(seed+500)
    calr=Calibrator(H,device);cali=Calibrator(H,device);replay=[];history=[];stats=[];diagnostics={};name=f'{T.kind}_a{T.A}_h{H}_{method}_s{seed}';begin=time.monotonic();queries=0
    for step in range(1,c.steps+1):
        goal=T.goals(c.batch,rg);s,a,r,o=real_episode(T,wm,ag,goal,rg);active=method!='terminal' and step>=c.cv_start
        row=[float(r.mean()),0.,1.,0.,1.,0.,0.,0.,0.,0.,0.]
        if step>=c.warmup:
            si,ai,ri=imagine(T,wm,ag,o[:c.imag_batch,0],ig)
            hr=model_credit(wm,ag,s,method,c.cv_draws,cg) if active and c.real_weight else s.new_zeros(c.batch,H,T.A)
            hi=model_credit(wm,ag,si,method,c.cv_draws,cg) if active and c.imag_weight else si.new_zeros(len(si),H,T.A)
            if active:queries+=4*c.cv_draws*(T.A-1)*H*H*((c.batch if c.real_weight else 0)+(len(si) if c.imag_weight else 0))
            ar,vr,rr,wr,e,nr,dr=actor_loss(ag,s,a,r,hr,calr,c,active and bool(c.real_weight));av,vv,ir,wi,_,ni,di=actor_loss(ag,si,ai,ri,hi,cali,c,active and bool(c.imag_weight))
            loss=c.real_weight*(ar+vr)+c.imag_weight*(av+vv);ao.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(ag.parameters(),10);ao.step()
            row[1:]=[float(ri.mean()),rr,wr,ir,wi,e,nr,dr,ni,di]
        if len(replay)>=c.replay_batches:replay.pop(0)
        replay.append((goal,a,r))
        for _ in range(c.wm_updates):
            gg,aa,rr=replay[int(np_rng.integers(len(replay)))];wl,parts=wm.wm_loss(T.obs_seq(gg,aa),aa,rr,wg);wo.zero_grad(set_to_none=True);wl.backward();nn.utils.clip_grad_norm_(wm.parameters(),10);wo.step()
        stats.append(row+[float(x) for x in parts])
        if step%c.eval_every==0 or step==c.steps:
            z=np.asarray(stats).mean(0);stats=[];acc=evaluate(T,wm,ag,c.test,73921,device);record=dict(step=step,accuracy=acc,sampled=z[0],imagined=z[1],real_logit_variance_ratio=z[7]/max(z[8],1e-12),real_cv_weight=z[3],imag_logit_variance_ratio=z[9]/max(z[10],1e-12),imag_cv_weight=z[5],entropy=z[6],wm_bce=z[11],wm_rec=z[12],wm_kl=z[13],real_episodes=step*c.batch,real_actions=step*c.batch*H,cv_padded_prior_evals=queries,seconds=time.monotonic()-begin)
            print(f'{name:24s} {step:5d}/{c.steps} acc={acc:6.1%} sample={z[0]:6.1%} imag={z[1]:6.1%} varR={record["real_logit_variance_ratio"]:.3f} wR={z[3]:.2f} varI={record["imag_logit_variance_ratio"]:.3f} wI={z[5]:.2f} ent={z[6]:.3f} BCE={z[11]:.3f} rec={z[12]:.4f} kl={z[13]:.3f} {record["seconds"]:.1f}s',flush=True)
            record['report']=report(c,T,wm,ag,device,seed,step);history.append(record)
        if method=='terminal' and step in c.diagnostic_at and step!=c.steps and c.diagnostic_batches>=4:
            diagnostics[str(step)]=frozen_diagnostic(c,T,wm,ag,device,seed+step);print(name,step,'frozen gradient variance ratios',{k:round(v['ratio'],4) for k,v in diagnostics[str(step)]['methods'].items()},flush=True)
    hold=evaluate(T,wm,ag,c.holdout,90071,device)
    diagnostic=frozen_diagnostic(c,T,wm,ag,device,seed) if method=='terminal' and c.diagnostic_batches>=4 else None
    if diagnostic:print(name,"frozen gradient variance ratios",{k:round(v["ratio"],4) for k,v in diagnostic["methods"].items()},flush=True)
    wd=wm_diagnostic(T,wm,ag,c.wm_eval,seed+17013,device) if c.wm_eval else None
    print(f'{name} holdout={hold:.4f} seconds={time.monotonic()-begin:.0f}',flush=True)
    return dict(horizon=H,seed=seed,method=method,holdout=hold,history=history,diagnostic=diagnostic,intermediate_diagnostics=diagnostics,wm_diagnostic=wd)

def train_pair(c,T,seed,kind,dev):
    H=T.H;torch.manual_seed(seed);wm=RSSM(T,c).to(dev);ag=Agent(wm,c).to(dev);wo=torch.optim.Adam(wm.parameters(),lr=c.wm_lr);ao=torch.optim.Adam(ag.parameters(),lr=c.lr)
    print(f'params wm={params(wm)} actor={params(ag.actor)} critic={params(ag.critic)}',flush=True)
    rg=torch.Generator(device=dev).manual_seed(seed+100);ig=torch.Generator(device=dev).manual_seed(seed+200);cg=torch.Generator(device=dev).manual_seed(seed+300);wg=torch.Generator(device=dev).manual_seed(seed+400);nr=np.random.default_rng(seed+500)
    name=f'{T.kind}_a{T.A}_h{H}_{kind}_s{seed}';begin=time.monotonic();replay=[];history=[];stats=[];queries=0
    for step in range(1,c.steps+1):
        go=T.goals(c.batch//2,rg);go=torch.cat([go,go],0);s,a,r,o=real_episode(T,wm,ag,go,rg);row=[float(r.mean()),0.,0.,0.,0.]
        if step>=c.warmup:
            ib=c.imag_batch//2;initial=torch.cat([o[:ib,0],o[c.batch//2:c.batch//2+ib,0]],0);si,ai,ri=imagine_pair(T,wm,ag,initial,ig);mode=kind if step>=c.cv_start else 'uniform'
            ph,_=pair_credit(wm,s[:,0],a,r,mode,c.pair_perms,cg);pi,_=pair_credit(wm,si[:,0],ai,ri,mode,c.pair_perms,cg)
            if mode in ('order','shapley'):queries+=(c.batch+c.imag_batch)//2*c.pair_perms*(H-1)*H
            lr,e,dr=paired_loss(ag,s,a,r,ph,c);li,_,di=paired_loss(ag,si,ai,ri,pi,c);loss=c.real_weight*lr+c.imag_weight*li;ao.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(ag.parameters(),10);ao.step();row[1:]=[float(ri.mean()),dr,di,e]
        if len(replay)>=c.replay_batches:replay.pop(0)
        replay.append((go,a,r))
        for _ in range(c.wm_updates):
            gg,aa,rr=replay[int(nr.integers(len(replay)))];wl,parts=wm.wm_loss(T.obs_seq(gg,aa),aa,rr,wg);wo.zero_grad(set_to_none=True);wl.backward();nn.utils.clip_grad_norm_(wm.parameters(),10);wo.step()
        stats.append(row+[float(x) for x in parts])
        if step%c.eval_every==0 or step==c.steps:
            z=np.asarray(stats).mean(0);stats=[];acc=evaluate(T,wm,ag,c.test,73921,dev);record=dict(step=step,accuracy=acc,sampled=z[0],imagined=z[1],real_credit_change=z[2],imag_credit_change=z[3],entropy=z[4],wm_bce=z[5],wm_rec=z[6],wm_kl=z[7],real_episodes=step*c.batch,real_actions=step*c.batch*H,wm_extra_prior_evals=queries,seconds=time.monotonic()-begin)
            print(f'{name:24s} {step:5d}/{c.steps} acc={acc:6.1%} sample={z[0]:6.1%} imag={z[1]:6.1%} creditR={z[2]:.3f} creditI={z[3]:.3f} ent={z[4]:.3f} BCE={z[5]:.3f} rec={z[6]:.4f} kl={z[7]:.3f} {record["seconds"]:.1f}s',flush=True)
            record['report']=report(c,T,wm,ag,dev,seed,step);history.append(record)
    hold=evaluate(T,wm,ag,c.holdout,90071,dev);d=diag(c,T,wm,ag,dev,seed);wd=wm_diagnostic(T,wm,ag,c.wm_eval,seed+17013,dev) if c.wm_eval else None
    print(name,'credit diagnostic',json.dumps(d),flush=True)
    print(f'{name} holdout={hold:.4f} seconds={time.monotonic()-begin:.0f}',flush=True)
    return dict(horizon=H,seed=seed,method=kind,holdout=hold,history=history,credit_diagnostic=d,wm_diagnostic=wd)

def self_tests(c,dev):
    grad_test()
    T=Task(4,'modsum',dev,3);wm=RSSM(T,c).to(dev);g=torch.Generator(device=dev).manual_seed(7);go=T.goals(2,g);go=torch.cat([go,go]);a=torch.tensor([[0,1,1,2],[0,2,0,1],[0,0,1,2],[2,2,0,1]],device=dev);r=torch.tensor([1.,0.,0.,1.],device=dev);s,_=wm.initial(T.obs(go,torch.zeros(4,4,device=dev)),g)
    for k in ('order','shapley'):
        ph,_=pair_credit(wm,s,a,r,k,8,g);assert torch.allclose(ph.sum(-1),r[:2]-r[2:],atol=1e-6);assert torch.allclose(ph[a[:2]==a[2:]],torch.zeros_like(ph[a[:2]==a[2:]]),atol=1e-6)


# ------------------------------------------------------------------------------------------------- main
def parse_value(field, text):
    d = field.default
    if isinstance(d, bool): return text.lower() in ('1', 'true', 'yes')
    if isinstance(d, tuple): return tuple(int(x) for x in text.split(',') if x)
    return type(d)(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--family', choices=['cv', 'pair'], required=True)
    ap.add_argument('--method', required=True, help='cv: terminal|q|banzhaf|shapley; pair: uniform|changed_uniform|order|shapley')
    ap.add_argument('--task', default='modsum', choices=['modsum', 'xor', 'kk', 'cifar'])
    ap.add_argument('--H', type=int, required=True, help='modsum/xor: horizon; kk: inhabitants; cifar: images')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--data', default='', help='cifar: folder of the binary CIFAR-10 files')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--set', nargs='*', default=[], help='Config overrides key=value')
    ap.add_argument('--threads', type=int, default=0, help='torch.set_num_threads (the author used 1 on the CPU); 0 = keep')
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    by_name = {f.name: f for f in fields(Config)}; over = {}
    for kv in args.set:
        k, v = kv.split('=', 1); over[k] = parse_value(by_name[k], v)
    c = Config(**over)
    dev = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    assert c.batch % 2 == 0 and c.imag_batch % 2 == 0 and c.imag_batch <= c.batch
    self_tests(c, dev)
    t0 = time.monotonic()
    if args.task == 'kk': T = KKTask(args.H, dev, c.kk_pool, c.kk_test, args.seed)
    elif args.task == 'cifar': T = CifarTask(args.H, dev, args.data)
    else: T = Task(args.H, args.task, dev, c.actions, c.constraints_cap)
    print(f'Self-tests OK | {dev} task={T.kind} H={T.H} A={T.A} K={T.K} O={T.O} outcomes={T.space} '
          f'(task built in {time.monotonic() - t0:.1f}s) family={args.family} method={args.method} seed={args.seed}',
          flush=True)
    print('config ' + json.dumps(asdict(c)), flush=True)
    run = (train if args.family == 'cv' else train_pair)(c, T, args.seed, args.method, dev)
    run.update(task=T.kind, family=args.family, config=asdict(c))
    print('@@RESULT ' + json.dumps(run), flush=True)


if __name__ == '__main__':
    main()
