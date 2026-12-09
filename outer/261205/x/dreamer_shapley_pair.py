"""Paired temporal Shapley credit in a Dreamer-style RSSM.
Put dreamer_shapley_cv.py next to this file (shared environment and RSSM).
Edit CONFIG; no argparse. Equal real budget across methods, no privileged labels.
Pair trajectories have the same goal, but actions are independently sampled.
Direct redistribution may bias actor gradient; unlike the CV variant it is NOT
claimed unbiased. Critic always predicts the unmodified terminal return.
"""
from dreamer_shapley_cv import *

@dataclass
class PairConfig(Config):
    methods: tuple = ('uniform','changed_uniform','order','shapley')
    horizons: tuple = (8,12,16)
    seeds: tuple = (0,1,2,3,4)
    steps: int = 8000
    batch: int = 96
    imag_batch: int = 48
    pair_perms: int = 4
    credit_mix: float = .5
    openloop_weight: float = 0.
    balance_reward: bool = False
    output: str = 'dreamer_pair_runs'
CONFIG=PairConfig()

@torch.no_grad()
def predict_programs(wm,s0,a):
    B,M,H=a.shape;s=s0[:,None].expand(B,M,-1).reshape(B*M,-1);flat=a.reshape(B*M,H)
    for t in range(H):s,_=wm.prior(s,flat[:,t],torch.full((B*M,),t,device=a.device,dtype=torch.long),soft=True)
    return wm.reward(s).sigmoid().reshape(B,M)

@torch.no_grad()
def pair_credit(wm,s0,a,r,kind,perms,g,oracle=None):
    """Players are positions of the sampled pair of action sequences.
    v(empty)=R_B, v(all)=R_A; hybrids use a common initial RSSM state.
    If oracle is (Task, goals), only for diagnostics, compute true hybrid values.
    Dummy positions remain exactly zero, even when endpoint model error is large.
    """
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
    # Common latent at time zero, conditionally independent action sampling.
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
        # Coefficient in exact Shapley sum: weight by subset size.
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

def train_pair(c,H,seed,kind,dev):
    torch.manual_seed(seed);T=Task(H,c.task,dev,c.actions,c.constraints_cap);wm=RSSM(T,c).to(dev);ag=Agent(wm,c).to(dev);wo=torch.optim.Adam(wm.parameters(),lr=c.wm_lr);ao=torch.optim.Adam(ag.parameters(),lr=c.lr)
    rg=torch.Generator(device=dev).manual_seed(seed+100);ig=torch.Generator(device=dev).manual_seed(seed+200);cg=torch.Generator(device=dev).manual_seed(seed+300);wg=torch.Generator(device=dev).manual_seed(seed+400);nr=np.random.default_rng(seed+500)
    root=Path(c.output);root.mkdir(exist_ok=True,parents=True);name=f'{c.task}_a{T.A}_h{H}_{kind}_s{seed}';begin=time.monotonic();replay=[];history=[];stats=[];queries=0
    for step in range(1,c.steps+1):
        go=T.goals(c.batch//2,rg);go=torch.cat([go,go],0);s,a,r,o=real_episode(T,wm,ag,go,rg);row=[float(r.mean()),0.,0.,0.,0.]
        if step>=c.warmup:
            # Select both members of the same goal pairs for imagination.
            ib=c.imag_batch//2;initial=torch.cat([o[:ib,0],o[c.batch//2:c.batch//2+ib,0]],0);si,ai,ri=imagine_pair(T,wm,ag,initial,ig);mode=kind if step>=c.cv_start else 'uniform'
            ph,_=pair_credit(wm,s[:,0],a,r,mode,c.pair_perms,cg);pi,_=pair_credit(wm,si[:,0],ai,ri,mode,c.pair_perms,cg)
            if mode in ('order','shapley'):queries+=(c.batch+c.imag_batch)//2*c.pair_perms*(H-1)*H
            lr,e,dr=paired_loss(ag,s,a,r,ph,c);li,_,di=paired_loss(ag,si,ai,ri,pi,c);loss=c.real_weight*lr+c.imag_weight*li;ao.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(ag.parameters(),10);ao.step();row[1:]=[float(ri.mean()),dr,di,e]
        if len(replay)>=c.replay_batches:replay.pop(0)
        replay.append((o.cpu(),a.cpu(),r.cpu()))
        for _ in range(c.wm_updates):
            oo,aa,rr=replay[int(nr.integers(len(replay)))];wl,parts=wm.wm_loss(oo.to(dev),aa.to(dev),rr.to(dev),wg);wo.zero_grad(set_to_none=True);wl.backward();nn.utils.clip_grad_norm_(wm.parameters(),10);wo.step()
        stats.append(row+[float(x) for x in parts]);
        if step%c.eval_every==0 or step==c.steps:
            z=np.asarray(stats).mean(0);stats=[];acc=evaluate(T,wm,ag,c.test,73921,dev);record=dict(step=step,accuracy=acc,sampled=z[0],imagined=z[1],real_credit_change=z[2],imag_credit_change=z[3],entropy=z[4],wm_bce=z[5],wm_rec=z[6],wm_kl=z[7],real_episodes=step*c.batch,real_actions=step*c.batch*H,wm_extra_prior_evals=queries,seconds=time.monotonic()-begin);history.append(record)
            print(f'{name:24s} {step:5d}/{c.steps} acc={acc:6.1%} sample={z[0]:6.1%} imag={z[1]:6.1%} creditR={z[2]:.3f} creditI={z[3]:.3f} BCE={z[5]:.3f} {record["seconds"]:.1f}s',flush=True)
            with (root/f'{name}.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=record);w.writeheader();w.writerows(history)
    hold=evaluate(T,wm,ag,c.holdout,90071,dev);d=diag(c,T,wm,ag,dev,seed);wd=wm_diagnostic(T,wm,ag,c.wm_eval,seed+17013,dev) if c.wm_eval else None
    if c.save:torch.save(dict(config=asdict(c),H=H,wm=wm.state_dict(),agent=ag.state_dict()),root/f'{name}.pt')
    print(name,'credit diagnostic',d,flush=True);return dict(horizon=H,seed=seed,method=kind,holdout=hold,history=history,credit_diagnostic=d,wm_diagnostic=wd)

def main(c=CONFIG):
    grad_test();assert c.batch%2==0 and c.imag_batch%2==0 and c.imag_batch<=c.batch;torch.set_num_threads(c.threads);dev=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if c.device=='auto' else c.device);print('Self-tests OK |',dev,asdict(c),flush=True);rows=[];root=Path(c.output);root.mkdir(parents=True,exist_ok=True)
    # Shapley efficiency and dummy properties for a deliberately inaccurate WM.
    T=Task(4,'modsum',dev,3);wm=RSSM(T,c).to(dev);g=torch.Generator(device=dev).manual_seed(7);go=T.goals(2,g);go=torch.cat([go,go]);a=torch.tensor([[0,1,1,2],[0,2,0,1],[0,0,1,2],[2,2,0,1]],device=dev);r=torch.tensor([1.,0.,0.,1.],device=dev);s,_=wm.initial(T.obs(go,torch.zeros(4,4,device=dev)),g)
    for k in ('order','shapley'):
        ph,_=pair_credit(wm,s,a,r,k,8,g);assert torch.allclose(ph.sum(-1),r[:2]-r[2:],atol=1e-6);assert torch.allclose(ph[a[:2]==a[2:]],torch.zeros_like(ph[a[:2]==a[2:]]),atol=1e-6)
    for H in c.horizons:
        for seed in c.seeds:
            for k in c.methods:
                rows.append(train_pair(c,H,seed,k,dev));(root/'results.json').write_text(json.dumps(dict(config=asdict(c),runs=rows),indent=2))
    return rows
if __name__=='__main__':main()
