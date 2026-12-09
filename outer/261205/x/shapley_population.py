"""Population RL with a shared learned world model and Shapley teacher.
Standalone PyTorch/NumPy. Same 3-op adjacent-pair arithmetic as reward_bump.
Independent actors, no oracle programs, no intermediate reward, no modulo.
This is a controlled open-loop prototype, NOT a full Dreamer/FIFO agent.
Modes: rl (no teacher), uniform (best-program teacher), shapley (signed
counterfactual credits with real endpoint correction). Winner selection makes
this a biased auxiliary self-imitation objective, NOT the previous unbiased CV.
Diversity is a bounded duplicate penalty only on unsuccessful real programs.
Run: python shapley_population.py --device cuda --steps 1000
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



def pairs_cube(a, winner):
    # [B,N,8,3], 000=own program, 111=winning program.
    return torch.where(BITS.to(a.device)[None,None],winner[:,None,None,:],a[:,:,None,:])


def signed_teacher(q,r,win_r,a,winner,kind,beta=1.):
    """Real improvement apportioned to different temporal actions.
    q is [B,N,8]; the game is defined by replacing own actions with winner's.
    Endpoints are calibrated by distributing the residual over changed actions.
    The interpolation with uniform is conservative, not an unbiased estimator.
    """
    changed=a!=winner[:,None,:]
    count=changed.sum(-1,keepdim=True).clamp_min(1)
    gap=(win_r[:,None]-r).clamp_min(0)
    valid=(gap>0)&changed.any(-1)
    uniform=gap[...,None]*changed/count
    if kind=='shapley':
        phi=shapley(q.reshape(-1,8))[:,1].reshape_as(a)*changed
        residual=gap-phi.sum(-1)
        calibrated=phi+residual[...,None]*changed/count
        c=(1-beta)*uniform+beta*calibrated
    else:
        c=uniform
    return c*valid[...,None],valid,changed


def diversity_penalty(a,success):
    # No penalty for success, or for agreement with a successful peer.
    # Similarity is fraction of matching action positions, not exact equality.
    n=a.shape[1]
    sim=(a[:,:,None,:]==a[:,None,:,:]).float().mean(-1)
    eligible=(~success[:,None,:]) & (~torch.eye(n,dtype=torch.bool,device=a.device)[None])
    return sim.masked_fill(~eligible,0).amax(-1)*(~success)


def logits_all(actors,t):
    ls=[actor(t) for actor in actors]
    return tuple(torch.stack([l[i] for l in ls],1) for i in range(3))


def sample_all(logits,g):
    return torch.stack([torch.multinomial(l.detach().softmax(-1).flatten(0,1),1,generator=g).reshape(l.shape[:2]) for l in logits],-1)


def logprob(logits,a):
    return torch.stack([l.log_softmax(-1).gather(-1,a[...,i,None]).squeeze(-1) for i,l in enumerate(logits)],-1)


@torch.no_grad()
def eval_population(actors,data,rc):
    t,x,y=data
    a=torch.stack([l.argmax(-1) for l in logits_all(actors,t)],-1)
    e=(execute(x[:,None].expand(-1,len(actors),-1),a)-y[:,None]).abs()
    ok=e==0
    return dict(per_actor_accuracy=ok.float().mean(0).tolist(),per_actor_mae=e.float().mean(0).tolist(),
                mean_accuracy=float(ok.float().mean()),oracle_accuracy=float(ok.any(1).float().mean()),
                mean_mae=float(e.float().mean()),oracle_mae=float(e.min(1).values.float().mean()),
                mean_reward=float(rc.real(rc.encode(e)).mean()))


def train(mode,kind,seed,args,device,root):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    g=torch.Generator(device=device).manual_seed(seed+1000)
    actors=nn.ModuleList([Actor() for _ in range(args.actors)]).to(device)
    wm=World(mode).to(device)
    opt=torch.optim.AdamW(actors.parameters(),lr=args.lr)
    wo=torch.optim.AdamW(wm.parameters(),lr=args.lr)
    rc=RewardCode(mode,args.reward_scale,device,args.exact_bonus)
    val=make_data(args.n_test,np.random.default_rng(4242),device)
    hold=make_data(args.n_holdout,np.random.default_rng(85152),device)
    prefix=f'{mode}_{kind}_seed{seed}'
    history=[];stats=[];rms2=1.;st=time.monotonic();n=args.actors
    winner_counts=torch.zeros(n,device=device)
    for u in range(1,args.steps+1):
        t,x,y=make_data(args.batch,rng,device)
        logits=logits_all(actors,t);a=sample_all(logits,g)
        pred,states=execute(x[:,None].expand(-1,n,-1),a,True)
        e=(pred-y[:,None]).abs();success=e==0
        code=rc.encode(e);r=rc.real(code)
        with torch.no_grad():
            # Random tie breaking: no systematic preference for actor 0.
            tie=(r==r.max(1,keepdim=True).values)
            wi=torch.rand(r.shape,device=device,generator=g).masked_fill(~tie,-1).argmax(1)
            winner_counts+=torch.bincount(wi,minlength=n)
            winner=a[torch.arange(args.batch,device=device),wi]
            wr=r.gather(1,wi[:,None]).squeeze(1)
            q=rc.predict(wm(t,x,pairs_cube(a,winner).reshape(args.batch,n*8,3))[0]).reshape(args.batch,n,8)
            # Other actors' average reward is independent of own action draw.
            baseline=(r.sum(1,keepdim=True)-r)/(n-1)
            adv=r-baseline-args.diversity*diversity_penalty(a,success)
            norm=max(1.,math.sqrt(rms2))
            rms2=.99*rms2+.01*float((r-baseline).square().mean())
            c,valid,changed=signed_teacher(q,r,wr,a,winner,kind,args.cv_weight)
            # Optional bounded teaching strength, preserves direction but not magnitude.
            c=(c/norm).clamp(-args.teacher_clip,args.teacher_clip)
        own_lp=logprob(logits,a)
        teacher_lp=logprob(logits,winner[:,None,:].expand_as(a))
        pg=-(own_lp*(adv/norm)[...,None]).sum(-1).mean()
        # Positive credit => imitate winner at this position; negative => retain own.
        # Do not train on ties, identical components or the winner itself.
        teach=-(c.clamp_min(0)*teacher_lp+(-c).clamp_min(0)*own_lp).sum(-1).mean()
        ent=torch.stack([-(l.softmax(-1)*l.log_softmax(-1)).sum(-1).mean() for l in logits]).mean()
        loss=pg+(args.teacher_weight if kind!='rl' else 0.)*teach-args.ent*ent
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(actors.parameters(),1);opt.step()
        # Only real programs train the shared WM. No oracle labels on hybrids.
        l,s=wm(t,x,a);bce=rc.loss(l,code);state_loss=F.mse_loss(s,symlog(states[:,:,1:]))
        wo.zero_grad(set_to_none=True);(bce+state_loss).backward();nn.utils.clip_grad_norm_(wm.parameters(),1);wo.step()
        with torch.no_grad():
            sim=(a[:,:,None,:]==a[:,None,:,:]).float().mean(-1)
            diff=(1-sim[:,~torch.eye(n,dtype=torch.bool,device=device)]).mean()
            stats.append([float(success.float().mean()),float(success.any(1).float().mean()),float(diff),float(bce),float(state_loss),float((q[:,:,0]-r).square().mean()),float(ent),float(valid.float().mean()),float((c<0).float().mean())])
        if u%args.every==0 or u==args.steps:
            m=np.mean(stats,0);stats=[];ev=eval_population(actors,val,rc)
            chosen=int(np.argmax(ev['per_actor_accuracy']))
            row=dict(step=u,**ev,selected_actor=chosen,selected_accuracy=ev['per_actor_accuracy'][chosen],sample_accuracy=m[0],sample_oracle=m[1],action_diversity=m[2],wm_bce=m[3],wm_state_mse=m[4],wm_reward_rmse=float(np.sqrt(m[5])),entropy=m[6],teacher_fraction=m[7],negative_credit_fraction=m[8],real_queries=u*args.batch*n,wm_queries=u*args.batch*n*8,seconds=time.monotonic()-st,winner_fraction=(winner_counts/winner_counts.sum()).tolist())
            history.append(row)
            print(f'{prefix:24s} [{u:4d}/{args.steps}] avg={ev["mean_accuracy"]:6.1%} best={row["selected_accuracy"]:6.1%} oracle={ev["oracle_accuracy"]:6.1%} actors={[round(v*100,1) for v in ev["per_actor_accuracy"]]} | sample={m[0]:5.1%}/{m[1]:5.1%} div={m[2]:5.1%} WM={m[3]:.3f}/{row["wm_reward_rmse"]:.3g} teach={m[7]:5.1%} neg={m[8]:5.1%} ent={m[6]:.3f} {row["seconds"]:.1f}s',flush=True)
            with (root/f'{prefix}.csv').open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=row.keys());w.writeheader();w.writerows(history)
    holdout=eval_population(actors,hold,rc);holdout['selected_actor']=chosen;holdout['selected_accuracy']=holdout['per_actor_accuracy'][chosen]
    if args.save:torch.save(dict(actors=actors.state_dict(),wm=wm.state_dict(),config=vars(args),selected_actor=chosen),root/f'{prefix}.pt')
    return dict(mode=mode,kind=kind,seed=seed,history=history,holdout=holdout)


def self_test(device):
    for mode in REWARDS:
        rc=RewardCode(mode,10,device); e=torch.tensor([0,1,2,MAX_ERR],device=device)
        code=rc.encode(e);assert torch.equal((rc.bits(code).long()*(1<<rc.shift)).sum(-1),code)
        assert torch.allclose(rc.predict(rc.bits(code)*80-40),rc.real(code),atol=1e-6)
    a=torch.tensor([[[0,0,0],[1,1,0],[0,0,0]]],device=device);w=a[:,0]
    r=torch.tensor([[1.,0.,1.]],device=device);wr=r[:,0]
    q=torch.randn(1,3,8,device=device)
    c,v,ch=signed_teacher(q,r,wr,a,w,'shapley')
    assert torch.allclose(c.sum(-1),wr[:,None]-r,atol=1e-6)
    assert (c[~ch]==0).all() and (c[~v]==0).all()
    d=diversity_penalty(a,torch.tensor([[True,False,True]],device=device));assert (d==0).all()
    d=diversity_penalty(a,torch.zeros_like(r,dtype=torch.bool));assert d[0,0]==1 and d[0,2]==1
    assert execute(torch.tensor([[[2,3,4,5]]],device=device),torch.tensor([[[0,1,2]]],device=device)).item()==5
    print('Self-tests: reward bits, signed credit conservation, ties, masks, diversity, environment OK',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--actors',type=int,default=4);p.add_argument('--steps',type=int,default=1000);p.add_argument('--batch',type=int,default=96)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);p.add_argument('--rewards',nargs='+',choices=REWARDS,default=['exact']);p.add_argument('--credits',nargs='+',choices=['rl','uniform','shapley'],default=['rl','uniform','shapley'])
    p.add_argument('--device',default='auto');p.add_argument('--threads',type=int,default=1);p.add_argument('--every',type=int,default=250);p.add_argument('--n-test',type=int,default=1500);p.add_argument('--n-holdout',type=int,default=4000)
    p.add_argument('--exact-bonus',type=float,default=1.);p.add_argument('--reward-scale',type=float,default=10.);p.add_argument('--cv-weight',type=float,default=.75);p.add_argument('--teacher-weight',type=float,default=.5);p.add_argument('--teacher-clip',type=float,default=2.);p.add_argument('--diversity',type=float,default=.05);p.add_argument('--lr',type=float,default=.001);p.add_argument('--ent',type=float,default=.015)
    p.add_argument('--out',default='runs/shapley_population');p.add_argument('--save',action='store_true');p.add_argument('--self-test-only',action='store_true');args=p.parse_args()
    if args.actors<2 or min(args.steps,args.batch,args.every,args.n_test,args.n_holdout,args.threads)<1 or args.reward_scale<=0 or not 0<=args.cv_weight<=1 or min(args.teacher_weight,args.teacher_clip,args.diversity,args.exact_bonus)<0:p.error('invalid settings')
    torch.set_num_threads(args.threads);device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    self_test(device)
    if args.self_test_only:return
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True);out=[]
    print(f'{device} | actors={args.actors} shared WM | {args.steps} updates | diversity={args.diversity} teacher={args.teacher_weight} shapley_mix={args.cv_weight}',flush=True)
    for seed in args.seeds:
        for mode in args.rewards:
            for kind in args.credits:
                out.append(train(mode,kind,seed,args,device,root))
                (root/'results.json').write_text(json.dumps(dict(config=vars(args),runs=out),indent=2),encoding='utf-8')
    for mode in args.rewards:
        for kind in args.credits:
            runs=[v['holdout'] for v in out if v['mode']==mode and v['kind']==kind]
            print(f'{mode:6s} {kind:8s} holdout | '+ ' '.join(f'{k}={np.mean([v[k] for v in runs]):.2%}' for k in ('mean_accuracy','selected_accuracy','oracle_accuracy')),flush=True)

if __name__=='__main__':main()
