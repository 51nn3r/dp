"""Six-way reward/credit ablation, standalone, Python 3 + NumPy + PyTorch.

This is the controlled three-operation adjacent-pair arithmetic environment of
shapley_model_control_variate.py, NOT a full Dreamer/FIFO agent. Three independent
open-loop policy heads, one actor, two independent real programs per expression.
No correct-program labels, no mod10, no intermediate reward. A learned recurrent
world model reconstructs intermediate numeric memory and predicts terminal reward
via BCE on its binary code. Only the two sampled endpoint programs are executed
in the training environment. Six hybrid programs are evaluated by WM alone.

Reward modes (d = absolute integer answer error, fixed scale S, Huber delta=1):
  exact: R=1[d=0], code=R
  huber: R=1[d=0]-Huber(d)/S, cost code=2*Huber(d) (integer)
  mse:   R=1[d=0]-d**2/S**2, cost code=d**2
  Huber and MSE add an exact-match bit with weight --exact-bonus (default 1).
Expected reward=sum(weight_i * sigmoid(logit_i)); no bit independence assumption needed. In particular MSE uses bits of squared error, NOT square
of expected error. No true answer is passed to the actor or WM.

Shapley estimator: C_Ai=(R_A-q_A)-(R_B-q_B)+phi_i, C_Bi=-C_Ai.
Terminal estimator: C_Ai=R_A-R_B, C_Bi=-C_Ai (same two real programs).
For independent action heads, detached WM fixed before sampling, both have the
same expected unregularized policy gradient (up to shared constant scaling).
Not guaranteed for autoregressive policies, clipping/Adam, or arbitrary Dreamer.

Run: python shapley_reward_bump.py --device auto --steps 1000 --seeds 0 1 2
Single: --rewards huber --credits shapley. Output JSON and CSV per run.
"""
import argparse
import csv
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

WIDTHS = (9, 6, 3)
BITS = torch.tensor(list(itertools.product([0, 1], repeat=3)), dtype=torch.bool)
PROGRAMS = torch.tensor(list(itertools.product(*(range(k) for k in WIDTHS))))
# |expression| and |program output| <= 9**4, for 4 leaves, no modulo.
MAX_ERR = 2 * 9**4
MAX_BITS = (MAX_ERR**2).bit_length() + 1
REWARDS = ('exact', 'huber', 'mse')
CREDITS = ('terminal', 'shapley')


def make_data(n, rng, device):
    def gen(k):
        if not k:
            d = int(rng.integers(10))
            return [d+1], [d], d
        j = int(rng.integers(k))
        x, a, v = gen(j)
        y, b, w = gen(k-1-j)
        op = int(rng.integers(3))
        return [14]+x+[11+op]+y+[15], a+b, (v+w,v-w,v*w)[op]
    t, x, y = zip(*(gen(3) for _ in range(n)))
    return tuple(torch.tensor(q, device=device) for q in (t,x,y))


def execute(x, actions, trace=False):
    v = x
    states = [F.pad(v,(0,4-v.shape[-1]))] if trace else None
    for t in range(3):
        a = actions[...,t]
        i, op = a//3, a%3
        u = v.gather(-1,i[...,None]).squeeze(-1)
        w = v.gather(-1,(i+1)[...,None]).squeeze(-1)
        z = torch.where(op==0,u+w,torch.where(op==1,u-w,u*w))
        idx = torch.arange(v.shape[-1]-1,device=v.device).expand(*v.shape[:-1],-1)
        v = torch.where(idx==i[...,None],z[...,None],v.gather(-1,idx+(idx>i[...,None]).long()))
        if trace:
            states.append(F.pad(v,(0,4-v.shape[-1])))
    return (v.squeeze(-1),torch.stack(states,dim=-2)) if trace else v.squeeze(-1)


class RewardCode:
    def __init__(self, mode, scale, device, bonus=1.):
        self.mode = mode
        self.cost_bits = {'exact':0, 'huber':(2*MAX_ERR-1).bit_length(), 'mse':MAX_BITS-1}[mode]
        self.nbits = self.cost_bits+1
        self.factor = {'exact':1., 'huber':-1/(2*scale), 'mse':-1/(scale**2)}[mode]
        self.shift = torch.arange(self.nbits,device=device,dtype=torch.long)
        self.powers = (1 << self.shift).float()
        self.weights = self.powers*self.factor
        self.weights[-1] = 1. if mode=='exact' else bonus

    def encode(self, error):
        d = error.abs().long()
        if self.mode == 'exact':
            return (d==0).long()
        flag = (d==0).long() << self.cost_bits
        if self.mode == 'huber':
            return torch.where(d>0, 2*d-1, 0) | flag
        return d.square() | flag

    def bits(self, code):
        return ((code[...,None] >> self.shift)&1).float()

    def real(self, code):
        return (self.bits(code)*self.weights).sum(-1)

    def predict(self, logits):
        # Expectation is linear; independent Bernoulli bits are NOT required.
        p = logits[...,:self.nbits].float().sigmoid()
        return (p*self.weights).sum(-1)

    def loss(self, logits, code):
        return F.binary_cross_entropy_with_logits(logits[...,:self.nbits].float(), self.bits(code))


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(13*16,128),nn.LayerNorm(128),nn.GELU(),
                                 nn.Linear(128,128),nn.GELU(),nn.Linear(128,sum(WIDTHS)))

    def forward(self,t):
        return self.net(F.one_hot(t,16).float().flatten(1)).split(WIDTHS,-1)


def symlog(x):
    return x.sign()*torch.log1p(x.abs().float())/8


class World(nn.Module):
    def __init__(self, mode):
        super().__init__()
        d = 128
        self.enc = nn.Sequential(nn.Linear(13*16+4,d),nn.LayerNorm(d),nn.GELU(),nn.Linear(d,d))
        self.act = nn.Embedding(18,32)
        self.trans = nn.GRUCell(32,d)
        self.state = nn.Linear(d,4)
        self.reward = nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,MAX_BITS))
        # Fixed conservative prior for rare high bits, not estimated from test data.
        # Different code ranges merit different priors; parameters otherwise identical.
        with torch.no_grad():
            i = torch.arange(MAX_BITS).float()
            if mode == 'exact':
                b = -torch.ones_like(i)*2
            else:
                threshold = 5 if mode == 'huber' else 9
                b = -1.0 - 1.5*(i-threshold).clamp_min(0)
            bonus_idx = {'exact':0, 'huber':(2*MAX_ERR-1).bit_length(), 'mse':MAX_BITS-1}[mode]
            b[bonus_idx] = -2.0
            self.reward[-1].bias.copy_(b)

    def forward(self,t,x,a):
        B,K,_ = a.shape
        z = self.enc(torch.cat([F.one_hot(t,16).float().flatten(1),symlog(x)],-1))
        z = z[:,None,:].expand(-1,K,-1).reshape(B*K,-1)
        obs = []
        for i,off in enumerate((0,9,15)):
            z = self.trans(self.act(a[:,:,i].reshape(-1)+off),z)
            obs.append(self.state(z).reshape(B,K,4))
        return self.reward(z).reshape(B,K,MAX_BITS),torch.stack(obs,2)


def sample(logits,k,g):
    return torch.stack([torch.multinomial(l.detach().softmax(-1),k,replacement=True,generator=g) for l in logits],-1)


def cube(a):
    # coalition 000 = A, 111 = B. Player = temporal action index.
    return torch.where(BITS.to(a.device)[None],a[:,1,None,:],a[:,0,None,:])


def shapley(q):
    phi = []
    for i in range(3):
        bit = 1 << (2-i)
        phi.append(sum((q[:,s|bit]-q[:,s])/(3*math.comb(2,s.bit_count()))
                       for s in range(8) if not s&bit))
    b = torch.stack(phi,-1)
    return torch.stack([-b,b],1)


def credit(r,q,mode,beta=1.):
    d = (r-r.flip(1))[...,None]
    if mode=='terminal' or beta==0:
        return d.expand(-1,-1,3)
    ep = q[:,[0,7]]
    # Add a zero-mean model-based correction to paired REINFORCE.
    return d + beta*(shapley(q)-(ep-ep.flip(1))[...,None])


def pg_loss(logits,a,c):
    lp = torch.stack([l.log_softmax(-1).gather(1,a[...,i]) for i,l in enumerate(logits)],-1)
    return -(lp*c.detach()).mean()


@torch.no_grad()
def evaluate(actor,data,rc):
    t,x,y = data
    a = torch.stack([l.argmax(-1) for l in actor(t)],-1)
    e = (execute(x[:,None],a[:,None])[:,0]-y).abs()
    return {'accuracy':float((e==0).float().mean()),'mae':float(e.float().mean()),
            'rmse':float(e.float().square().mean().sqrt()),'reward':float(rc.real(rc.encode(e)).mean())}


@torch.no_grad()
def wm_diagnostic(wm,rc,device,n=512):
    # Offline held-out simulator diagnostic, NOT used in learning or query budget.
    t,x,y = make_data(n,np.random.default_rng(74471),device)
    g = torch.Generator(device=device).manual_seed(85001)
    a = torch.stack([torch.randint(k,(n,2),generator=g,device=device) for k in WIDTHS],-1)
    ac = cube(a)
    e = (execute(x[:,None].expand(-1,8,-1),ac)-y[:,None]).abs()
    codes = rc.encode(e)
    r = rc.real(codes)
    l,_ = wm(t,x,ac)
    q = rc.predict(l)
    ph,phq = shapley(r)[:,1],shapley(q)[:,1]
    # Relative MSE vs constant-mean prediction and normalized Shapley MAE.
    den = r.var(unbiased=False).clamp_min(1e-12)
    scale = r.abs().mean().clamp_min(1e-6)
    return dict(wm_cf_rmse=float((q-r).square().mean().sqrt()),
                wm_cf_relative_mse=float((q-r).square().mean()/den),
                wm_cf_phi_mae=float((ph-phq).abs().mean()),
                wm_cf_phi_relative_mae=float((ph-phq).abs().mean()/scale),
                wm_cf_bit_accuracy=float(((l[...,:rc.nbits]>=0)==rc.bits(codes).bool()).float().mean()))


def train(mode,kind,seed,args,device,root):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    g=torch.Generator(device=device).manual_seed(seed+1000)
    actor=Actor().to(device); wm=World(mode).to(device)
    opt=torch.optim.AdamW(actor.parameters(),lr=args.lr)
    wo=torch.optim.AdamW(wm.parameters(),lr=args.lr)
    rc=RewardCode(mode,args.reward_scale,device,args.exact_bonus)
    test=make_data(args.n_test,np.random.default_rng(4242),device)
    hold=make_data(args.n_holdout,np.random.default_rng(85152),device)
    hist=[]; acc=[]; st=time.monotonic(); rms2=1.
    prefix=f'{mode}_{kind}_seed{seed}'
    for u in range(1,args.steps+1):
        t,x,y=make_data(args.batch,rng,device)
        logits=actor(t); a=sample(logits,2,g)
        pred,states=execute(x[:,None].expand(-1,2,-1),a,True)
        code=rc.encode(pred-y[:,None]); r=rc.real(code)
        with torch.no_grad():
            # Both modes pay the same WM compute. Model is evaluated BEFORE
            # fitting on the current sampled pair (important for unbiasedness).
            q=rc.predict(wm(t,x,cube(a))[0])
            c=credit(r,q,kind,args.cv_weight)
            norm=max(1.,math.sqrt(rms2)) if args.normalize else 1.
            cn=c/norm
            # Scale for next update depends only on past rewards, not the next sample.
            rms2=.99*rms2+.01*float((r-r.flip(1)).square().mean())
        loss=pg_loss(logits,a,cn)
        ent=torch.stack([-(l.softmax(-1)*l.log_softmax(-1)).sum(-1).mean() for l in logits]).mean()
        opt.zero_grad(set_to_none=True); (loss-args.ent*ent).backward()
        nn.utils.clip_grad_norm_(actor.parameters(),1);opt.step()
        l,s=wm(t,x,a)
        bce=rc.loss(l,code); state_loss=F.mse_loss(s,symlog(states[:,:,1:]))
        wl=bce+state_loss
        wo.zero_grad(set_to_none=True);wl.backward();nn.utils.clip_grad_norm_(wm.parameters(),1);wo.step()
        with torch.no_grad():
            acc.append([float((pred==y[:,None]).float().mean()),float(r.mean()),float(bce),float(state_loss),
                        float((q[:,[0,7]]-r).square().mean()),float(cn.square().mean()),float(ent)])
        if u%args.every==0 or u==args.steps:
            m=np.mean(acc,axis=0); acc=[]
            row=dict(step=u,**evaluate(actor,test,rc),sample_accuracy=m[0],sample_reward=m[1],wm_bce=m[2],wm_state_mse=m[3],
                     wm_reward_rmse=float(np.sqrt(m[4])),credit_second_moment=m[5],entropy=m[6],norm=norm,
                     real_queries=u*args.batch*2,wm_queries=u*args.batch*8,seconds=time.monotonic()-st,
                     peak_vram_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None)
            hist.append(row)
            print(f'{prefix:24s} [{u:5d}/{args.steps}] acc={row["accuracy"]:7.2%} sample={m[0]:6.2%} MAE={row["mae"]:8.2f} R={row["reward"]:10.3g} BCE={m[2]:.4f} state={m[3]:.4f} WMerr={row["wm_reward_rmse"]:.3g} C2={m[5]:.3g} ent={m[6]:.3f} scale={norm:.3g} {row["seconds"]:.1f}s',flush=True)
            with (root/f'{prefix}.csv').open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=row.keys());writer.writeheader();writer.writerows(hist)
    out=dict(reward=mode,credit=kind,seed=seed,history=hist,holdout=evaluate(actor,hold,rc),wm_diagnostic=wm_diagnostic(wm,rc,device))
    if args.save:
        torch.save(dict(actor=actor.state_dict(),wm=wm.state_dict(),config=vars(args),reward=mode,credit=kind,seed=seed),root/f'{prefix}.pt')
    return out


def self_test(device):
    e=torch.tensor([0,1,2,10,MAX_ERR],device=device)
    for mode in REWARDS:
        rc=RewardCode(mode,10,device); code=rc.encode(e)
        reconstructed=(rc.bits(code).long()*(1 << rc.shift)).sum(-1)
        assert torch.equal(reconstructed,code)
        hard_logits=rc.bits(code)*80-40
        assert torch.allclose(rc.predict(hard_logits),rc.real(code),atol=1e-6,rtol=1e-6)
        expected = {'exact':[1.,0.,0.,0.], 'huber':[1.,-.05,-.15,-.95], 'mse':[1.,-.01,-.04,-1.]}[mode]
        assert torch.allclose(rc.real(code)[:4], torch.tensor(expected,device=device),atol=1e-6)
        rc0=RewardCode(mode,10,device,bonus=0.)
        assert rc0.real(rc0.encode(e))[0].item() == (1. if mode=='exact' else 0.)
    q=torch.randn(32,8,device=device)
    assert torch.allclose(shapley(q)[:,1].sum(-1),q[:,7]-q[:,0],atol=1e-6)
    r=q[:,[0,7]]
    assert torch.equal(credit(r,q,'terminal'),credit(r,q,'shapley',0.))
    assert torch.allclose(credit(r,q,'shapley'),shapley(q),atol=1e-6)
    # Pair symmetry and exact enumeration for a deliberately wrong surrogate.
    # Smaller 2x2x2 independent policy, all 64 pairs; test raw gradient expectation.
    p=torch.tensor([[.3,.7],[.6,.4],[.2,.8]],dtype=torch.float64,device=device)
    prog=BITS.to(device).long()
    prob=p[torch.arange(3,device=device)[None],prog].prod(-1)
    i=torch.arange(8,device=device).repeat_interleave(8);j=torch.arange(8,device=device).repeat(8)
    a=torch.stack([prog[i],prog[j]],1);ac=cube(a)
    idx=(ac*torch.tensor([4,2,1],device=device)).sum(-1)
    rr=torch.tensor([0.,-2.,1.,3.,-4.,2.,-1.,5.],device=device,dtype=torch.float64)
    qq=torch.tensor([7.,3.,-2.,1.,4.,-1.,6.,0.],device=device,dtype=torch.float64)
    r=rr[idx[:,[0,7]]];q=qq[idx]
    score=F.one_hot(a,2).double()-p[None,None]
    weights=(prob[i]*prob[j])[:,None,None]
    def gradient(c): return (weights*(score*c[...,None]).mean(1)).sum(0)
    assert torch.allclose(gradient(credit(r,q,'terminal')),gradient(credit(r,q,'shapley')),atol=1e-12)
    # Environment arithmetic with known action sequence.
    assert execute(torch.tensor([[[2,3,4,5]]],device=device),torch.tensor([[[0,1,2]]],device=device)).item()==5
    print('Self-tests: reward bits, Shapley efficiency, wrong-WM gradient expectation, environment OK',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--steps',type=int,default=1000);p.add_argument('--batch',type=int,default=96)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);p.add_argument('--rewards',nargs='+',choices=REWARDS,default=list(REWARDS))
    p.add_argument('--credits',nargs='+',choices=CREDITS,default=list(CREDITS));p.add_argument('--device',default='auto')
    p.add_argument('--threads',type=int,default=1);p.add_argument('--every',type=int,default=250)
    p.add_argument('--n-test',type=int,default=1500);p.add_argument('--n-holdout',type=int,default=4000)
    p.add_argument('--exact-bonus',type=float,default=1.,help='extra reward at exact match for Huber/MSE; 0 restores the previous reward')
    p.add_argument('--reward-scale',type=float,default=10.);p.add_argument('--cv-weight',type=float,default=1.)
    p.add_argument('--lr',type=float,default=.001);p.add_argument('--ent',type=float,default=.015)
    p.add_argument('--no-normalize',action='store_false',dest='normalize');p.set_defaults(normalize=True)
    p.add_argument('--save',action='store_true');p.add_argument('--self-test-only',action='store_true')
    p.add_argument('--out',default='runs/shapley_reward_bump');a=p.parse_args()
    if min(a.steps,a.batch,a.every,a.n_test,a.n_holdout,a.threads)<1 or a.reward_scale<=0 or not math.isfinite(a.exact_bonus) or a.exact_bonus<0 or not 0<=a.cv_weight<=1:
        p.error('invalid positive sizes / reward scale or cv weight outside [0,1]')
    torch.set_num_threads(a.threads)
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    self_test(device)
    if a.self_test_only:return
    root=Path(a.out);root.mkdir(parents=True,exist_ok=True)
    out=[]; path=root/'results.json'
    print(f'Device={device} FP32 | 3 ops | 2 real programs/task | bit width={MAX_BITS} | bonus={a.exact_bonus} | {a.steps} steps | seeds={a.seeds}',flush=True)
    for seed in a.seeds:
        for mode in a.rewards:
            for kind in a.credits:
                if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
                out.append(train(mode,kind,seed,a,device,root))
                path.write_text(json.dumps(dict(config=vars(a),device=str(device),runs=out),indent=2),encoding='utf-8')
    print('HOLDOUT: exact accuracy, MAE, RMSE (mean over seeds)',flush=True)
    for mode in a.rewards:
        for kind in a.credits:
            q=[x['holdout'] for x in out if x['reward']==mode and x['credit']==kind]
            v=np.array([[x[k] for k in ('accuracy','mae','rmse')] for x in q]);m=v.mean(0);sd=v[:,0].std(ddof=1) if len(v)>1 else 0.
            print(f'{mode:6s} {kind:8s} {m[0]:7.2%} +/- {sd:6.2%} | MAE={m[1]:.3f} RMSE={m[2]:.3f}',flush=True)

if __name__=='__main__':main()
