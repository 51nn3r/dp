"""Dreamer-style RSSM + terminal reward + action-dependent control variates.
Standalone, PyTorch/NumPy. Edit CONFIG and run. No oracle intermediate labels.
Not official DreamerV3: full-horizon imagination, MC critic, real+imag actor loss.
The real-gradient correction is unbiased conditional on a frozen WM/policy/critic,
with independent model draws; the imagined gradient targets the model objective.
Adaptive coefficients use previous batches only; no policy gradient through h.
Task: delayed modular-sum/XOR constraints on action pairs, with irrelevant positions.
"""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import csv, json, math, time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

@dataclass
class Config:
    horizons: tuple = (8, 12, 16)
    seeds: tuple = (0, 1, 2, 3, 4)
    methods: tuple = ('terminal', 'q', 'banzhaf', 'shapley')
    steps: int = 6000
    batch: int = 96
    imag_batch: int = 48
    width: int = 96
    groups: int = 8
    classes: int = 8
    replay_batches: int = 128
    wm_updates: int = 1
    openloop_weight: float = 0.5  # auxiliary full prior rollout on real actions
    balance_reward: bool = True  # weighted BCE, corrected logits at inference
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
    task: str = 'modsum'  # also xor (power-of-two actions), matching (unary)
    device: str = 'auto'
    threads: int = 2
    diagnostic_at: tuple = (500, 1500, 3000)  # terminal baseline only
    wm_eval: int = 512  # open-loop reward test; evaluation only
    diagnostic_batches: int = 64  # half for fit, half for independent evaluation
    diagnostic_batch: int = 32
    save: bool = True
    output: str = 'dreamer_cv_runs'
CONFIG = Config()

class Task:
    def __init__(self,H,kind,device,actions=2,cap=0):
        self.H=H; self.K=min(H//2-1,cap) if cap else H//2-1; self.A=actions; self.kind=kind; self.dev=device
        assert self.K>0 and actions>=2
        if kind=='xor':assert actions&(actions-1)==0
        self.left=torch.arange(self.K,device=device)
        self.right=self.left+H//2
    def goals(self,b,g):return torch.randint(0,self.A,(b,self.K),device=self.dev,generator=g)
    def obs(self,goals,prefix):return torch.cat([goals.float()*2/(self.A-1)-1,prefix],-1)
    def reward(self,goal,a):
        v=a[:,self.left]
        if self.kind=='xor': v=v^a[:,self.right]
        elif self.kind=='modsum':v=(v+a[:,self.right])%self.A
        return (v==goal).all(-1).float()

class RSSM(nn.Module):
    def __init__(self,T,c):
        super().__init__();self.H=T.H;self.A=T.A;self.W=c.width;self.G=c.groups;self.C=c.classes;self.Z=self.G*self.C;self.O=T.K+T.H;self.openloop=c.openloop_weight;self.pos_weight=min(16.,max(1.,(T.A**T.K-1)/2)) if c.balance_reward else 1.
        self.enc=nn.Sequential(nn.Linear(self.O,c.width),nn.LayerNorm(c.width),nn.SiLU())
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
            # Balanced categorical KL, free nats 0.25 per whole state.
            kd=(ql.detach().exp()*(ql.detach()-pl)).sum((-1,-2));kr=(ql.exp()*(ql-pl.detach())).sum((-1,-2));kls.append(.5*kd.clamp_min(.25).mean()+.1*kr.clamp_min(.25).mean())
            recs.append(F.mse_loss(self.dec(s),obs[:,t+1]))
        rl=self.reward_loss(s,r);rec=torch.stack(recs).mean();kl=torch.stack(kls).mean()
        loss=rl+rec+kl
        if self.openloop:
            # Train predictions from prior alone on observed actions, never labels
            # from invented trajectories. Soft prior matches the CV rollout.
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
    """For every prefix, build independent model suffixes forced at action 0/1.
    Then evaluate two fresh conditional suffixes (Q, averages all four) or Shapley/Banzhaf hybrids.
    Each mode uses the same number of prior evaluations. Shared reference
    trajectories are NOT sampled real actions. h=[0, E marginal(1 vs 0)].
    Shapley for the focal action in the pairwise suffix-replacement game: p~U(0,1), future inclusion iid Bernoulli(p), exactly the
    Shapley distribution over coalitions (uniform subset size, uniform subset).
    Banzhaf: p=.5. Terminal runs skip unused model computations.
    Prior mean probabilities are used in CV only, not RSSM training/imagination.
    """
    B,H,D=states.shape;dev=states.device;A=wm.A
    if method=='terminal':return states.new_zeros(B,H,A)
    # Compare each nonzero action to anchor 0, with independent reference
    # continuations for each pair. The anchor need not be a good action.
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
    # Approximate variance-optimal coefficient for the local logit gradient.
    # Previous-batch moments only; exact unbiasedness does not depend on fit.
    def __init__(self,H,device):self.cross=torch.zeros(H,device=device);self.sq=torch.zeros(H,device=device)
    def weight(self,c):return (self.cross/(self.sq+1e-6)).clamp(0,c.cv_max) if c.adaptive else torch.full_like(self.sq,c.cv_weight)
    @torch.no_grad()
    def update(self,g0,cv):
        self.cross.mul_(.95).add_((g0*cv).sum(-1).mean(0),alpha=.05);self.sq.mul_(.95).add_(cv.square().sum(-1).mean(0),alpha=.05)

def actor_loss(ag,s,a,r,h,cal,c,active):
    B,H,D=s.shape;t=torch.arange(H,device=s.device)[None,:].expand(B,H).reshape(-1);z=s.reshape(B*H,D);l=ag.logits(z,t).reshape(B,H,-1);v=ag.value(z,t).reshape(B,H);p=l.softmax(-1);lp=l.log_softmax(-1);lp_a=lp.gather(-1,a[...,None]).squeeze(-1)
    # h centered by a detached policy expectation for numerical stability.
    h=h-(p.detach()*h).sum(-1,keepdim=True);ha=h.gather(-1,a[...,None]).squeeze(-1)
    with torch.no_grad():
        adv=r[:,None]-v;score=F.one_hot(a,p.shape[-1]).float()-p;g0=score*adv[...,None];cv=score*ha[...,None]-p*h;w=cal.weight(c) if active else torch.zeros(H,device=s.device);g=g0-w[None,:,None]*cv
        # unbiased correction for this local gradient; diagnostics across samples
        # are not parameter-gradient variance or fixed-state conditional variance.
        den=g0.var(0,unbiased=False).sum();ratio=torch.where(den>1e-10,g.var(0,unbiased=False).sum()/den,torch.ones_like(den))
    loss=-(lp_a*(adv-w*ha).detach()+w*(p*h).sum(-1)).mean();vl=F.binary_cross_entropy(v,r[:,None].expand_as(v));ent=-(p*lp).sum(-1).mean()
    if active:cal.update(g0,cv)
    return loss-c.entropy*ent,vl,float(ratio),float(w.mean()),float(ent.detach()),float(g.var(0,unbiased=False).sum()),float(den)

def grad_test():
    # Exact expected gradient with deliberately wrong action-dependent h.
    p=torch.tensor([.31,.69],dtype=torch.float64);q=torch.tensor([.82,.21],dtype=torch.float64);h=torch.tensor([8.,-3.],dtype=torch.float64);score=torch.eye(2,dtype=p.dtype)-p
    base=(p[:,None]*score*q[:,None]).sum(0);got=(p[:,None]*score*(q-h)[:,None]).sum(0)+(p[:,None]*score*h[:,None]).sum(0)
    assert torch.allclose(base,got,atol=1e-12)
    # Exact Shapley weights and efficiency for arbitrary 3-player game.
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
        goal=T.goals(min(512,b-n),g);_,_,r,_=real_episode(T,wm,ag,goal,g,True);success.append(r)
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
    """Independent calibration/holdout batches, same real rollouts for every method.
    Compare trace of parameter-gradient covariance. No fitting on holdout.
    q2 is an independent Q estimate, enabling a same-budget q+q2 vs q+Shapley.
    Real samples here are evaluation only, never used to update the policy/WM.
    """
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

def train(c,H,seed,method,device):
    torch.manual_seed(seed);T=Task(H,c.task,device,c.actions,c.constraints_cap);wm=RSSM(T,c).to(device);ag=Agent(wm,c).to(device);wo=torch.optim.Adam(wm.parameters(),lr=c.wm_lr);ao=torch.optim.Adam(ag.parameters(),lr=c.lr)
    # Independent RNGs ensure CV/evaluation cannot perturb the real task stream.
    rg=torch.Generator(device=device).manual_seed(seed+100);ig=torch.Generator(device=device).manual_seed(seed+200);cg=torch.Generator(device=device).manual_seed(seed+300);wg=torch.Generator(device=device).manual_seed(seed+400);np_rng=np.random.default_rng(seed+500)
    calr=Calibrator(H,device);cali=Calibrator(H,device);replay=[];history=[];stats=[];diagnostics={};root=Path(c.output);root.mkdir(parents=True,exist_ok=True);name=f'{c.task}_a{T.A}_h{H}_{method}_s{seed}';begin=time.monotonic();queries=0
    for step in range(1,c.steps+1):
        goal=T.goals(c.batch,rg);s,a,r,o=real_episode(T,wm,ag,goal,rg);active=method!='terminal' and step>=c.cv_start
        row=[float(r.mean()),0.,1.,0.,1.,0.,0.,0.,0.,0.,0.]
        # Actor update before WM update avoids fitting h on its own sampled action.
        if step>=c.warmup:
            si,ai,ri=imagine(T,wm,ag,o[:c.imag_batch,0],ig)
            hr=model_credit(wm,ag,s,method,c.cv_draws,cg) if active and c.real_weight else s.new_zeros(c.batch,H,T.A)
            hi=model_credit(wm,ag,si,method,c.cv_draws,cg) if active and c.imag_weight else si.new_zeros(len(si),H,T.A)
            if active:queries+=4*c.cv_draws*(T.A-1)*H*H*((c.batch if c.real_weight else 0)+(len(si) if c.imag_weight else 0))
            ar,vr,rr,wr,e,nr,dr=actor_loss(ag,s,a,r,hr,calr,c,active and bool(c.real_weight));av,vv,ir,wi,_,ni,di=actor_loss(ag,si,ai,ri,hi,cali,c,active and bool(c.imag_weight))
            loss=c.real_weight*(ar+vr)+c.imag_weight*(av+vv);ao.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(ag.parameters(),10);ao.step()
            row[1:]=[float(ri.mean()),rr,wr,ir,wi,e,nr,dr,ni,di]
        if len(replay)>=c.replay_batches:replay.pop(0)
        replay.append((o.cpu(),a.cpu(),r.cpu()))
        for _ in range(c.wm_updates):
            oo,aa,rr=replay[int(np_rng.integers(len(replay)))];wl,parts=wm.wm_loss(oo.to(device),aa.to(device),rr.to(device),wg);wo.zero_grad(set_to_none=True);wl.backward();nn.utils.clip_grad_norm_(wm.parameters(),10);wo.step()
        stats.append(row+[float(x) for x in parts]);
        if step%c.eval_every==0 or step==c.steps:
            z=np.asarray(stats).mean(0);stats=[];acc=evaluate(T,wm,ag,c.test,73921,device);record=dict(step=step,accuracy=acc,sampled=z[0],imagined=z[1],real_logit_variance_ratio=z[7]/max(z[8],1e-12),real_cv_weight=z[3],imag_logit_variance_ratio=z[9]/max(z[10],1e-12),imag_cv_weight=z[5],entropy=z[6],wm_bce=z[11],wm_rec=z[12],wm_kl=z[13],real_episodes=step*c.batch,real_actions=step*c.batch*H,cv_padded_prior_evals=queries,seconds=time.monotonic()-begin);history.append(record)
            print(f'{name:24s} {step:5d}/{c.steps} acc={acc:6.1%} sample={z[0]:6.1%} imag={z[1]:6.1%} varR={record["real_logit_variance_ratio"]:.3f} wR={z[3]:.2f} varI={record["imag_logit_variance_ratio"]:.3f} wI={z[5]:.2f} BCE={z[11]:.3f} {record["seconds"]:.1f}s',flush=True)
            with (root/f'{name}.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=record);w.writeheader();w.writerows(history)
        if method=='terminal' and step in c.diagnostic_at and step!=c.steps and c.diagnostic_batches>=4:
            diagnostics[str(step)]=frozen_diagnostic(c,T,wm,ag,device,seed+step);print(name,step,'frozen gradient variance ratios',{k:round(v['ratio'],4) for k,v in diagnostics[str(step)]['methods'].items()},flush=True)
    hold=evaluate(T,wm,ag,c.holdout,90071,device)
    if c.save:torch.save(dict(config=asdict(c),H=H,wm=wm.state_dict(),agent=ag.state_dict()),root/f'{name}.pt')
    diagnostic=frozen_diagnostic(c,T,wm,ag,device,seed) if method=='terminal' and c.diagnostic_batches>=4 else None
    if diagnostic:print(name,"frozen gradient variance ratios",{k:round(v["ratio"],4) for k,v in diagnostic["methods"].items()},flush=True)
    wd=wm_diagnostic(T,wm,ag,c.wm_eval,seed+17013,device) if c.wm_eval else None
    return dict(horizon=H,seed=seed,method=method,holdout=hold,history=history,diagnostic=diagnostic,intermediate_diagnostics=diagnostics,wm_diagnostic=wd)

def main(c=CONFIG):
    grad_test();torch.set_num_threads(c.threads);device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if c.device=='auto' else c.device);print('Self-tests OK |',device,asdict(c),flush=True);assert c.imag_batch<=c.batch;rows=[]
    root=Path(c.output);root.mkdir(parents=True,exist_ok=True)
    for H in c.horizons:
        for seed in c.seeds:
            for m in c.methods:
                rows.append(train(c,H,seed,m,device));(root/'results.json').write_text(json.dumps(dict(config=asdict(c),runs=rows),indent=2))
    return rows
if __name__=='__main__':main()
