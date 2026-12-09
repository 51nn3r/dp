"""Exact gradient variance diagnostic for a genuinely autoregressive policy.
Requires shapley_recombine.py in the same directory and its 3-op WM checkpoint.
No training of the diagnostic policy; oracle values only for evaluation.
Action-dependent control variate h(s,a) can be any fixed function:
 g_t = score(a)*(R-b(s)-h(s,a)) + sum_j grad pi(j|s)*h(s,j).
Compare conventional conditional predicted Q, leave-one-out credit, and
Shapley credit averaged over independent pairs of model continuations.
Exact enumeration is for validation, not a practical Dreamer implementation.
"""
import argparse,itertools,json,math
from pathlib import Path
import numpy as np
import torch
from shapley_recombine import WM,Actor,data,feat,execute


def softmax(x):
    z=np.exp(x-x.max());return z/z.sum()

def one_task(r,q,base,rng,conditional_strength,calibration_draws=16,baseline="oracle"):
    widths=(9,6,3);programs=np.array(list(itertools.product(*[range(w) for w in widths])));p=np.ones(len(programs));nodes=[]
    for t,w in enumerate(widths):
        for prefix in itertools.product(*[range(k) for k in widths[:t]]):
            idx=np.flatnonzero((programs[:,:t]==prefix).all(-1));reach=p[idx[0]]
            # Previous factors are constant over continuations of a prefix.
            reach=p[idx[0]];pa=softmax(base[t]+conditional_strength*rng.normal(size=w));p[idx]*=pa[programs[idx,t]];nodes.append((t,idx,reach,pa))
    assert np.isclose(p.sum(),1.)
    names=('terminal','q','loo','shapley');mse={k:0. for k in names};bias={k:0. for k in names}
    # A and b are the quadratic terms for Var(g0 - C @ lambda).
    # Calibration uses only sampled real trajectories (plus model h).
    A=np.zeros((3,3));B=np.zeros(3);Ah=np.zeros_like(A);Bh=np.zeros_like(B)
    draw=np.bincount(rng.choice(len(p),size=calibration_draws,p=p),minlength=len(p))/calibration_draws
    for t,idx,reach,pa in nodes:
        a=programs[idx,t];prob=p[idx]/reach;v=r[idx];m=q[idx];n=3-t;ss=programs[idx,t:];dims=widths[t:];stride=np.array([math.prod(dims[j+1:]) for j in range(n)])
        # q(A_S,B_-S) lookup; both suffix draws from same conditional policy.
        aa=ss[:,None,:];bb=ss[None,:,:];phi=np.zeros((len(idx),len(idx)))
        for sub in itertools.product([False,True],repeat=n-1):
            mask=np.array((False,)+sub);lo=np.where(mask,aa,bb)@stride;mask[0]=True;hi=np.where(mask,aa,bb)@stride;phi+=(m[hi]-m[lo])/(n*math.comb(n-1,sum(sub)))
        loo=m[:,None]-m[(np.where(np.array([False]+[True]*(n-1)),aa,bb)@stride)]
        h_all={'terminal':np.zeros(len(idx)),'q':m,'loo':loo@prob,'shapley':phi@prob}
        score=np.eye(len(pa))[a]-pa;vbar=prob@(v if baseline=="oracle" else m);true=(prob[:,None]*score*(v-vbar)[:,None]).sum(0);cs=[]
        for k,hh in h_all.items():
            h=np.bincount(a,weights=prob*hh,minlength=len(pa))/pa;h-=pa@h
            # derivative of sum pi*h, h is stop-gradient
            c=score*h[a,None]-(pa*h)[None,:]
            if k!='terminal':cs.append(c)
            g=score*(v-vbar)[:,None]-c
            got=(prob[:,None]*g).sum(0);bias[k]=max(bias[k],float(np.max(np.abs(got-true))))
            # Unconditional gradient MSE includes probability of visiting this prefix.
            mse[k]+=reach*(prob@np.square(g).sum(-1))-reach**2*np.square(true).sum()
        C=np.stack(cs,-1);g0=score*(v-vbar)[:,None]
        cc=np.einsum('nki,nkj->nij',C,C);cg=np.einsum('nki,nk->ni',C,g0)
        A+=np.einsum('n,nij->ij',p[idx],cc);B+=p[idx]@cg
        Ah+=np.einsum('n,nij->ij',draw[idx],cc);Bh+=draw[idx]@cg
    return mse,bias,(A,B,Ah,Bh)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True);p.add_argument('--tasks',type=int,default=128);p.add_argument('--out',default='sequential_cv.json');p.add_argument('--seed',type=int,default=18);p.add_argument('--baseline',choices=['oracle','model'],default='oracle');p.add_argument('--calibration-draws',type=int,default=16);args=p.parse_args();torch.set_num_threads(1);rng=np.random.default_rng(args.seed);ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False);assert ck['n']==3
    d=ck['args']['width'];wm=WM(3,d);wm.load_state_dict(ck['wm']);wm.eval();actor=Actor(3,d);actor.load_state_dict({k[2:]:v for k,v in ck['actors'].items() if k.startswith('0.')});actor.eval();t,x,y=data(args.tasks,3,rng,torch.device('cpu'));programs=torch.tensor(list(itertools.product(range(9),range(6),range(3))));aa=programs[None].expand(args.tasks,-1,-1)
    with torch.no_grad():rr=(execute(x[:,None],aa)==y[:,None]).numpy().astype(float);qq=wm(feat(t),x,aa).sigmoid().numpy();ls=[z.numpy() for z in actor(feat(t))]
    result=[]
    for regime in ('random','trained_plus_autoregressive_noise'):
        for wm_kind in ('oracle','learned','oracle_plus_future_noise'):
            vals=[];errs=[];mom=[]
            # Fixed same policy draws across WM conditions.
            g=np.random.default_rng(54321)
            for i in range(args.tasks):
                base=[g.normal(size=w) if regime=='random' else z[i]*.5 for w,z in zip((9,6,3),ls)];seed=int(g.integers(2**31));q=rr[i] if wm_kind=='oracle' else qq[i] if wm_kind=='learned' else rr[i]+.5*np.random.default_rng(seed+1).normal(size=3)[programs[:,-1].numpy()]
                m,b,c=one_task(rr[i],q,base,np.random.default_rng(seed),1.0,args.calibration_draws,args.baseline);vals.append(m);errs.append(b);mom.append(c)
            mean={k:float(np.mean([m[k] for m in vals])) for k in vals[0]};bias=max(max(b.values()) for b in errs);row=dict(regime=regime,model=wm_kind,mse=mean,ratio={k:v/mean['terminal'] for k,v in mean.items()},max_bias=bias);result.append(row);print(row,flush=True)
            cut=args.tasks//2
            if cut>0:
                ah=np.mean([c[2] for c in mom[:cut]],0);bh=np.mean([c[3] for c in mom[:cut]],0)
                aa=np.mean([c[0] for c in mom[cut:]],0);bb=np.mean([c[1] for c in mom[cut:]],0);baseline_mse=float(np.mean([m['terminal'] for m in vals[cut:]]))
                fit={}
                for name,ids in [('q',[0]),('loo',[1]),('shapley',[2]),('q_loo',[0,1]),('q_loo_shapley',[0,1,2])]:
                    # Small ridge for unstable calibration covariance.
                    cov=ah[np.ix_(ids,ids)];ridge=max(1e-8,1e-3*np.trace(cov)/len(ids));coef=np.zeros(3);coef[ids]=np.linalg.solve(cov+ridge*np.eye(len(ids)),bh[ids]);vmse=baseline_mse-2*coef@bb+coef@aa@coef
                    fit[name]=dict(weights=coef.tolist(),heldout_ratio=float(vmse/baseline_mse))
                row['calibrated']=dict(calibration_tasks=cut,holdout_tasks=args.tasks-cut,draws_per_calibration_task=args.calibration_draws,methods=fit)
                print('calibrated heldout ratios:',{k:round(v['heldout_ratio'],4) for k,v in fit.items()},flush=True)
    Path(args.out).write_text(json.dumps(dict(tasks=args.tasks,baseline=args.baseline,wm_reward_mae=float(np.abs(qq-rr).mean()),rows=result),indent=2))
if __name__=='__main__':main()
