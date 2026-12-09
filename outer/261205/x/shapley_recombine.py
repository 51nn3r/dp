"""Shapley-guided crossover of independently sampled programs.
Standalone PyTorch + NumPy. Adjacent arithmetic reduction, terminal exact reward.
No oracle intermediate actions. Real intermediate numeric states train a GRU WM.
Fixed-length independent policy heads, NOT Dreamer/RSSM.
Train modes: independent (fresh samples), random (uniform crossover), wm_best
(best predicted sampled hybrid), shapley (positive marginal credit crossover).
All methods have identical real and WM query budgets and identical self-imitation.
Oracle diagnostic is separate and never supplies labels to training.
Default: 5,7 operations, 5 seeds, 10000 updates. --ops 10 supported.
"""
import argparse, csv, itertools, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

MODES=('independent','random','wm_best','shapley')

def data(b,n,rng,device):
    def gen(k):
        if k==0:
            v=int(rng.integers(10));return [v+1],[v],v
        j=int(rng.integers(k));a,x,y=gen(j);c,z,w=gen(k-1-j);op=int(rng.integers(3))
        return [14]+a+[11+op]+c+[15],x+z,(y+w,y-w,y*w)[op]
    return tuple(torch.tensor(q,device=device) for q in zip(*(gen(n) for _ in range(b))))

def execute(x,a,trace=False):
    # x [B,1,L] or [B,K,L]; a [B,K,n]
    n=a.shape[-1];v=x.expand(*a.shape[:-1],n+1);states=[]
    for i in range(n):
        p,op=a[...,i]//3,a[...,i]%3
        l=v.gather(-1,p[...,None]).squeeze(-1);r=v.gather(-1,(p+1)[...,None]).squeeze(-1)
        z=torch.where(op==0,l+r,torch.where(op==1,l-r,l*r))
        idx=torch.arange(v.shape[-1]-1,device=v.device).expand(*v.shape[:-1],-1)
        v=torch.where(idx==p[...,None],z[...,None],v.gather(-1,idx+(idx>p[...,None]).long()))
        if trace:states.append(F.pad(v,(0,n+1-v.shape[-1])))
    return (v.squeeze(-1),torch.stack(states,-2)) if trace else v.squeeze(-1)

def feat(t):return F.one_hot(t,16).float().flatten(1)
def symlog(x):return x.sign()*torch.log1p(x.abs().float())/24

class Actor(nn.Module):
    def __init__(self,n,d):
        super().__init__();self.widths=tuple(3*k for k in range(n,0,-1));self.net=nn.Sequential(nn.Linear((4*n+1)*16,d),nn.LayerNorm(d),nn.GELU(),nn.Linear(d,d),nn.GELU(),nn.Linear(d,sum(self.widths)))
    def forward(self,t):return self.net(t).split(self.widths,-1)

class WM(nn.Module):
    def __init__(self,n,d):
        super().__init__();self.n=n;self.d=d;self.enc=nn.Sequential(nn.Linear((4*n+1)*16+n+1,d),nn.LayerNorm(d),nn.GELU(),nn.Linear(d,d));self.act=nn.Embedding(3*n*(n+1)//2,32);self.gru=nn.GRUCell(32,d);self.state=nn.Linear(d,n+1);self.reward=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,1));self.reward[-1].bias.data.fill_(-3.)
    def forward(self,t,x,a,states=False):
        b,k,n=a.shape;z=self.enc(torch.cat([t,symlog(x)],-1))[:,None].expand(-1,k,-1).reshape(b*k,-1);obs=[];off=0
        for i in range(n):
            z=self.gru(self.act(a[:,:,i].reshape(-1)+off),z);off+=3*(n-i)
            if states:obs.append(self.state(z).reshape(b,k,n+1))
        r=self.reward(z).reshape(b,k)
        return (r,torch.stack(obs,2)) if states else r

def all_logits(actors,f):
    ls=[a(f) for a in actors];return tuple(torch.stack(l,1) for l in zip(*ls))

def sample(ls,g):
    return torch.stack([torch.multinomial(l.detach().softmax(-1).flatten(0,1),1,generator=g).reshape(l.shape[:2]) for l in ls],-1)

def logp(ls,a):return torch.stack([l.log_softmax(-1).gather(-1,a[...,i,None]).squeeze(-1) for i,l in enumerate(ls)],-1).sum(-1)

def masks(b,k,n,p,g,device):
    # Shared random permutations per task/actor, evaluate internal coalitions only.
    rank=torch.rand((b,k,p,n),device=device,generator=g).argsort(-1).argsort(-1)
    m=rank.unsqueeze(-2)<torch.arange(1,n,device=device).view(1,1,1,n-1,1)
    return rank,m

def hybrids(a,w,m):return torch.where(m,w[:,:,None,None,:],a[:,:,None,None,:])

def credits(rank,q,ra,rw):
    # Real endpoints and predicted intermediate coalitions. Each path telescopes.
    p=rank.shape[-2];ends=torch.cat([ra[:,:,None,None].expand(-1,-1,p,-1),q,rw[:,:,None,None].expand(-1,-1,p,-1)],-1)
    return ends.diff(dim=-1).gather(-1,rank).mean(-2)

def choose(a,w,rank,m,q,ra,rw,kind,g):
    changed=a!=w;phi=credits(rank,q,ra,rw)*changed
    # Duplicate-action players are exact dummies even with approximate model.
    # Correct residual after masking so efficiency holds for changed actions.
    phi=phi+changed*((rw-ra-phi.sum(-1))/changed.sum(-1).clamp_min(1))[...,None]
    b,k,n=a.shape;flat=m.flatten(2,3);valid=((flat&changed[:,:,None]).any(-1)&((~flat)&changed[:,:,None]).any(-1))
    jitter=torch.rand(valid.shape,device=a.device,generator=g)*1e-7
    pick=(q.flatten(2)+jitter).masked_fill(~valid,-torch.inf).argmax(-1)
    best=flat.gather(2,pick[...,None,None].expand(-1,-1,1,n)).squeeze(2)
    random=torch.rand(a.shape,device=a.device,generator=g)<.5
    # If nontrivial crossover possible, avoid all-own/all-donor. Choose a random
    # changed position to flip for degenerate masks. Same repair for both modes.
    def repair(s):
        first=torch.rand(a.shape,device=a.device,generator=g).masked_fill(~changed,-1).argmax(-1)
        one=F.one_hot(first,n).bool()&changed
        none=~(s&changed).any(-1);all_=~((~s)&changed).any(-1)
        return torch.where(none[...,None],s|one,torch.where(all_[...,None],s&~one,s))
    if kind=='shapley':
        s=torch.where(phi.abs()>1e-8,phi>0,random);s=repair(s)
    elif kind=='wm_best':s=torch.where(valid.any(-1)[...,None],best,random);s=repair(s)
    else:s=repair(random)
    return torch.where(s,w,a),phi

@torch.no_grad()
def eval_actors(actors,ds):
    t,x,y=ds;ls=all_logits(actors,feat(t));a=torch.stack([l.argmax(-1) for l in ls],-1);ok=execute(x[:,None],a)==y[:,None]
    return float(ok.float().mean()),float(ok.any(-1).float().mean()),ok.float().mean(0).tolist()

@torch.no_grad()
def pred(wm,f,x,a,chunk):
    # Bound recurrent inference batch; no gradient in counterfactual planning.
    return torch.cat([wm(f,x,c).sigmoid() for c in a.split(chunk,1)],1)

def train(args,n,seed,kind,device,root):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);g=torch.Generator(device=device).manual_seed(seed+1000)
    actors=nn.ModuleList([Actor(n,args.width) for _ in range(args.actors)]).to(device);wm=WM(n,args.width).to(device)
    opt=torch.optim.AdamW(actors.parameters(),lr=args.lr);wo=torch.optim.AdamW(wm.parameters(),lr=args.lr)
    val=data(args.test,n,np.random.default_rng(20261),device);hold=data(args.holdout,n,np.random.default_rng(90517),device)
    hist=[];stats=[];st=time.monotonic();k=args.actors;prefix=f'n{n}_{kind}_s{seed}'
    # Small replay: current plus one uniformly sampled previous batch. CPU storage
    # prevents GPU memory increasing with training length.
    replay=[]
    for u in range(1,args.steps+1):
        t,x,y=data(args.batch,n,rng,device);f=feat(t);ls=all_logits(actors,f);a=sample(ls,g)
        with torch.no_grad():
            v,s=execute(x[:,None],a,True);r=(v==y[:,None]).float()
            # Select best *other* actor, ties randomized. No use of exact target
            # except terminal reward from executed programs.
            score=r[:,None,:]+torch.rand((args.batch,k,k),device=device,generator=g)*.01
            score=score.masked_fill(torch.eye(k,device=device,dtype=torch.bool)[None],-torch.inf)
            wi=score.argmax(-1);w=a.gather(1,wi[...,None].expand(-1,-1,n));rw=r.gather(1,wi)
            rank,m=masks(args.batch,k,n,args.perms,g,device)
            cube=hybrids(a,w,m).reshape(args.batch,-1,n);q=pred(wm,f,x,cube,args.wm_chunk).reshape(args.batch,k,args.perms,n-1)
            proposal,phi=choose(a,w,rank,m,q,r,rw,kind,g)
            if kind=='independent':proposal=sample(ls,g)
            # Every actor gets exactly one extra real trial, even in control.
            pv,ps=execute(x[:,None],proposal,True);pr=(pv==y[:,None]).float()
            both=torch.cat([a,proposal],1);br=torch.cat([r,pr],1);bs=torch.cat([s,ps],1)
            bi=(br+torch.rand(br.shape,device=device,generator=g)*.01).argmax(-1);best=both[torch.arange(args.batch,device=device),bi];best_r=br.max(-1).values
            teach_mask=(best_r[:,None]>r).float()
            # Individual actor REINFORCE only on policy-sampled originals. Other
            # actors' baseline independent of own draw; crossover is off-policy.
            adv=r-(r.sum(1,keepdim=True)-r)/(k-1)
            sim=(a[:,:,None]==a[:,None,:]).float().mean(-1);eligible=(r[:,None,:]==0)&(~torch.eye(k,dtype=torch.bool,device=device)[None]);div=sim.masked_fill(~eligible,0).amax(-1)*(1-r)
            adv=adv-args.diversity*div
        pg=-(logp(ls,a)*adv).mean();teacher=-(logp(ls,best[:,None].expand_as(a))*teach_mask).mean();ent=torch.stack([-(l.softmax(-1)*l.log_softmax(-1)).sum(-1).mean() for l in ls]).mean()
        loss=pg+args.teacher*teacher-args.ent*ent
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(actors.parameters(),1);opt.step()
        old=None
        if replay:old=replay[int(rng.integers(len(replay)))]
        if len(replay)>=args.replay:replay.pop(0)
        replay.append(tuple(v.detach().cpu() for v in (t,x,both,br,bs)))
        def wloss(f,x,a,r,s):
            z,obs=wm(f,x,a,True);return F.binary_cross_entropy_with_logits(z,r)+F.mse_loss(obs,symlog(s))
        wl=wloss(f,x,both,br,bs)
        if old is not None:
            ot,ox,oa,orr,os=[v.to(device) for v in old];wl=(wl+wloss(feat(ot),ox,oa,orr,os))/2
        wo.zero_grad(set_to_none=True);wl.backward();nn.utils.clip_grad_norm_(wm.parameters(),1);wo.step()
        with torch.no_grad():
            failed=(r==0)&(rw==0);novel=(proposal!=a).any(-1)&(proposal!=w).any(-1);rescue=(pr.bool()&failed&novel)
            stats.append([float(r.mean()),float(pr.mean()),float(rescue.sum()),float((failed&novel).sum()),float((pr.bool()&(~r.bool())).float().mean()),float(wl),float(best_r.mean()),float(teach_mask.mean())])
        if u%args.every==0 or u==args.steps:
            ar=np.array(stats);z=ar.mean(0);rate=ar[:,2].sum()/max(1,ar[:,3].sum());stats=[];avg,oracle,pa=eval_actors(actors,val)
            row=dict(step=u,accuracy=avg,oracle=oracle,actor_accuracy=pa,original=z[0],proposal=z[1],rescue_rate=rate,rescue_count=int(ar[:,2].sum()),rescue_opportunities=int(ar[:,3].sum()),improved=z[4],wm_loss=z[5],best_real=z[6],teacher_fraction=z[7],real_queries=u*args.batch*k*2,wm_queries=u*args.batch*k*args.perms*(n-1),seconds=time.monotonic()-st);hist.append(row)
            print(f'{prefix:22s} {u:5d}/{args.steps} acc={avg:6.1%} oracle={oracle:6.1%} sample={z[0]:5.1%} proposal={z[1]:5.1%} rescue={rate:5.2%} ({row["rescue_count"]}/{row["rescue_opportunities"]}) WM={z[5]:.3f} {row["seconds"]:.1f}s',flush=True)
            with (root/f'{prefix}.csv').open('w',newline='') as h:wr=csv.DictWriter(h,fieldnames=row);wr.writeheader();wr.writerows(hist)
    avg,oracle,pa=eval_actors(actors,hold);selected=int(np.argmax(hist[-1]['actor_accuracy']))
    if args.save:torch.save(dict(actors=actors.state_dict(),wm=wm.state_dict(),n=n,args=vars(args),selected=selected),root/f'{prefix}.pt')
    return dict(n=n,seed=seed,kind=kind,history=hist,holdout=dict(accuracy=avg,oracle=oracle,selected=pa[selected],per_actor=pa))

@torch.no_grad()
def diagnostic(n,batches,batch,p,device):
    # Oracle-only diagnostic: random endpoints, exact full cube to identify
    # recoverable failed pairs. No training and no reuse of examples.
    rng=np.random.default_rng(718);g=torch.Generator(device=device).manual_seed(751);counts={k:0 for k in ('failed','recoverable','unique_coalition','random','wm_best','shapley','exact_shapley','exact_shapley_unique')};cube_masks=torch.tensor(list(itertools.product([False,True],repeat=n)),device=device)
    # exact Shapley via weighted differences for each player
    weights=torch.zeros((2**n,n),device=device)
    for j in range(n):
        for s in range(2**n):
            size=s.bit_count();weights[s,j]=(1/(n*math.comb(n-1,size-1)) if s&(1<<(n-1-j)) else -1/(n*math.comb(n-1,size)))
    for _ in range(batches):
        t,x,y=data(batch,n,rng,device);a=torch.stack([torch.randint(3*i,(batch,1),device=device,generator=g) for i in range(n,0,-1)],-1);w=torch.stack([torch.randint(3*i,(batch,1),device=device,generator=g) for i in range(n,0,-1)],-1)
        q=(execute(x[:,None],torch.where(cube_masks[None],w,a))==y[:,None]).float();failed=(q[:,0]==0)&(q[:,-1]==0);recover=failed&q.any(-1);counts['failed']+=int(failed.sum());counts['recoverable']+=int(recover.sum())
        # Unique SUCCESSFUL PROGRAM (duplicate mask choices can map to same program).
        changed=(a!=w).squeeze(1);multiplicity=2**((~changed).sum(-1));unique=recover&(q.sum(-1)==multiplicity);counts['unique_coalition']+=int(unique.sum())
        fullphi=q@weights;z=torch.where((fullphi>1e-8)[:,None],w,a);ok=execute(x[:,None],z).squeeze(1)==y
        counts['exact_shapley']+=int((ok&recover).sum());counts['exact_shapley_unique']+=int((ok&unique).sum())
        rank,m=masks(batch,1,n,p,g,device);h=hybrids(a,w,m).reshape(batch,-1,n);sq=(execute(x[:,None],h)==y[:,None]).float().reshape(batch,1,p,n-1);ra=q[:,:1];rw=q[:,-1:]
        for kind in ('random','wm_best','shapley'):
            z,_=choose(a,w,rank,m,sq,ra,rw,kind,g);ok=execute(x[:,None],z).squeeze(1)==y;counts[kind]+=int((ok&recover).sum())
    print(f'oracle n={n} p={p}: {counts}',flush=True);return dict(n=n,perms=p,**counts)

def selftest(device):
    # Unique interior optimum: exact signs reconstruct coalition. Also verify
    # path marginal efficiency for sampled permutations with distinct actions.
    n=3;rank=torch.tensor([[[[0,1,2],[2,1,0]]]],device=device);q=torch.tensor([[[[.2,.9],[.1,.4]]]],device=device);ra=torch.tensor([[0.]],device=device);rw=torch.tensor([[1.]],device=device);assert torch.allclose(credits(rank,q,ra,rw).sum(-1),rw-ra)
    x=torch.tensor([[2,3,4,5]],device=device);a=torch.tensor([[[0,1,2]]],device=device);assert execute(x[:,None],a).item()==5
    print('Self-tests: execution and Shapley efficiency OK',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--ops',nargs='+',type=int,default=[5,7]);p.add_argument('--steps',type=int,default=10000);p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2,3,4]);p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES));p.add_argument('--actors',type=int,default=6);p.add_argument('--batch',type=int,default=64);p.add_argument('--width',type=int,default=128);p.add_argument('--perms',type=int,default=4);p.add_argument('--wm-chunk',type=int,default=64);p.add_argument('--replay',type=int,default=64);p.add_argument('--lr',type=float,default=.001);p.add_argument('--teacher',type=float,default=.5);p.add_argument('--diversity',type=float,default=.05);p.add_argument('--ent',type=float,default=.015);p.add_argument('--every',type=int,default=500);p.add_argument('--test',type=int,default=2000);p.add_argument('--holdout',type=int,default=10000);p.add_argument('--threads',type=int,default=1);p.add_argument('--device',default='auto');p.add_argument('--out',default='runs/shapley_recombine');p.add_argument('--save',action='store_true');p.add_argument('--diagnostic-only',action='store_true');p.add_argument('--diagnostic-batches',type=int,default=100);p.add_argument('--diagnostic-batch',type=int,default=256);args=p.parse_args()
    if any(n<2 or n>10 for n in args.ops) or args.actors<2 or min(args.steps,args.batch,args.width,args.perms,args.wm_chunk,args.replay,args.every,args.test,args.holdout,args.threads,args.diagnostic_batches,args.diagnostic_batch)<1:p.error('invalid settings')
    torch.set_num_threads(args.threads);device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device);root=Path(args.out);root.mkdir(parents=True,exist_ok=True);selftest(device);out=[]
    if args.diagnostic_only:
        out=[diagnostic(n,args.diagnostic_batches,args.diagnostic_batch,args.perms,device) for n in args.ops];(root/'diagnostic.json').write_text(json.dumps(out,indent=2));return
    for n in args.ops:
        for seed in args.seeds:
            for kind in args.modes:
                out.append(train(args,n,seed,kind,device,root));(root/'results.json').write_text(json.dumps(dict(config=vars(args),runs=out),indent=2))
if __name__=='__main__':main()
