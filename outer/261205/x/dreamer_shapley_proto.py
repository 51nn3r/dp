"""Small Dreamer-style FIFO experiment. Terminal feedback only, no parser or demos.
Two reward heads: real outcome and Shapley potential. Direct real actor-critic,
self-imitation from own successful episodes and latent imagination are concurrent.
This is a deterministic latent world model, not the canonical stochastic RSSM.
"""
from __future__ import annotations
import argparse, json, math, random, time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

PAD=0; PLUS=11; MINUS=12; MUL=13; LP=14; RP=15; MOV=16; SUBMIT=17; ARROW=18; OVER=19; ADDR=20


def gen_expr(n, rng, mod=False):
    if n==0:
        d=rng.randrange(10); return [d+1],d
    k=rng.randrange(n)
    l,a=gen_expr(k,rng,mod); r,b=gen_expr(n-1-k,rng,mod)
    op=rng.randrange(3); v=(a+b,a-b,a*b)[op]
    return [LP]+l+[PLUS+op]+r+[RP],v%10 if mod else v


def tasks(B,n,rng,dev,mod=False):
    x,y=zip(*(gen_expr(n,rng,mod) for _ in range(B)))
    return torch.tensor(x,device=dev),torch.tensor(y,device=dev)


def table(dev,mod):
    x=[]; y=[]
    for op in range(3):
        for a in range(10):
            for b in range(10):
                x.append([LP,a+1,PLUS+op,b+1,RP]); v=(a+b,a-b,a*b)[op]; y.append(v%10 if mod else v)
    return torch.tensor(x,device=dev),torch.tensor(y,device=dev)


class Env:
    def __init__(self,a,dev):
        self.a=a; self.dev=dev; self.C=a.cells; self.K=4; self.M=self.C+self.K
        self.cap=10**a.digits-1; self.W=a.digits+1+4
        self.T=2*max(a.ops_max,*a.test_ops)+a.extra_steps
        self.L=math.ceil((4*max(a.ops_max,*a.test_ops)+1)/self.W)
        self.S=self.L+self.M+self.T; self.V=ADDR+self.M
        self.powers=torch.tensor([10**i for i in range(a.digits-1,-1,-1)],device=dev)
        actions=[(op,i,j) for op in range(3) for i in range(self.C) for j in range(self.C)]
        actions += [(3,self.C+q,c) for q in range(self.K) for c in range(self.C)]
        actions += [(4,i,0) for i in range(self.M)]
        self.actions=torch.tensor(actions,device=dev); self.A=len(actions)
        self.op,self.src,self.dst=self.actions.unbind(1)
        self.slot=torch.arange(self.C,device=dev); self.fslot=torch.arange(self.K,device=dev)
        self.is_submit=self.op==4

    def numbers(self,v,valid):
        """Right-aligned decimal text, no leading zeros, blank for unoccupied slots."""
        q=v.abs(); d=(q[...,None]//self.powers)%10
        keep=(q[...,None]>=self.powers) | (self.powers==1)
        out=torch.cat([torch.zeros_like(q[...,None]),torch.where(keep,d+1,0)],-1)
        sign_index=self.a.digits-keep.sum(-1)
        out.scatter_(-1,sign_index[...,None],torch.where(v<0,MINUS,PAD)[...,None])
        return out*valid[...,None]

    def init(self,x):
        B,l=x.shape; n=(l-1)//4
        # All operands are visible in their textual order, no AST annotations.
        isdigit=(x>=1)&(x<=10)
        vals=(x[isdigit].reshape(B,n+1)-1)
        c=torch.zeros(B,self.C,dtype=torch.long,device=self.dev); c[:,:n+1]=vals
        occ=(self.slot[None,:]<n+1).expand(B,-1).clone()
        allowed=(self.slot[None,:]<min(self.C,n+1+self.a.scratch)).expand(B,-1)
        q=torch.zeros(B,self.K,dtype=torch.long,device=self.dev); qlen=torch.zeros(B,dtype=torch.long,device=self.dev)
        task=F.pad(x,(0,self.L*self.W-l)).reshape(B,self.L,self.W)
        hist=torch.zeros(B,self.T,self.W,dtype=torch.long,device=self.dev)
        return dict(c=c,occ=occ,allowed=allowed,q=q,qlen=qlen,task=task,hist=hist,n=n,
                    limit=torch.full((B,),2*n+self.a.extra_steps,device=self.dev,dtype=torch.long))

    def observe(self,s):
        vals=torch.cat([s['c'],s['q']],1)
        valid=torch.cat([s['occ'],self.fslot[None,:]<s['qlen'][:,None]],1)
        fields=F.pad(self.numbers(vals,valid),(4,0))
        return torch.cat([s['task'],fields,s['hist']],1).to(torch.uint8)

    def meta(self,s,t):
        # Only known structural state, not arithmetic values; also used in imagination.
        return torch.cat([s['occ'].long(),s['allowed'].long(),s['qlen'][:,None],
                          torch.full_like(s['qlen'][:,None],t),s['limit'][:,None]],1)

    def mask(self,m):
        c=m[:,:self.C].bool(); allowed=m[:,self.C:2*self.C].bool(); q=m[:,-3]; t=m[:,-2]; limit=m[:,-1]
        v=torch.cat([c,self.fslot[None,:]<q[:,None]],1)
        ar=(self.op<3)[None,:]&v[:,self.src]&c[:,self.dst]
        mov=(self.op==3)[None,:]&v[:,self.src]&allowed[:,self.dst]
        sub=self.is_submit[None,:]&v[:,self.src]
        return (ar|mov|sub)&((t[:,None]<limit[:,None]-1)|self.is_submit[None,:])

    def advance_meta(self,m,act):
        op,i,j=self.actions[act].unbind(1); m=m.clone()
        dst=m[:,:self.C].gather(1,j[:,None]).squeeze(1)
        m[:,:self.C].scatter_(1,j[:,None],torch.where(op==3,1,dst)[:,None])
        m[:,-3]=(m[:,-3]+(op<3).long()).clamp(max=self.K); m[:,-2]+=1
        return m

    def step(self,s,act,alive,t,y):
        B=len(act); op,i,j=self.actions[act].unbind(1)
        vals=torch.cat([s['c'],s['q']],1)
        av=vals.gather(1,i[:,None]).squeeze(1); bv=s['c'].gather(1,j[:,None]).squeeze(1)
        # Reject unrepresentable arithmetic instead of wrapping or saturating.
        safe=av.abs()<=self.cap//bv.abs().clamp_min(1)
        prod=torch.where(safe,av,0)*bv
        v=torch.where(op==0,av+bv,torch.where(op==1,av-bv,prod))
        if self.a.mod10: v=v.remainder(10)
        ar=(op<3)&alive; over=ar&(((op==2)&~safe)|(v.abs()>self.cap))
        push=ar&~over; mov=(op==3)&alive; sub=(op==4)&alive
        full=s['qlen']==self.K; q=s['q']
        shifted=torch.cat([q[:,1:],v[:,None]],1)
        filled=q.scatter(1,s['qlen'].clamp(max=self.K-1)[:,None],v[:,None])
        s['q']=torch.where(push[:,None],torch.where(full[:,None],shifted,filled),q)
        s['qlen']=(s['qlen']+push.long()).clamp(max=self.K)
        old=s['c'].gather(1,j[:,None]).squeeze(1)
        s['c']=s['c'].scatter(1,j[:,None],torch.where(mov,av,old)[:,None])
        old=s['occ'].gather(1,j[:,None]).squeeze(1)
        s['occ']=s['occ'].scatter(1,j[:,None],(old|mov)[:,None])
        # Text history: operation, source, second operand/destination, arrow, result.
        text=torch.zeros(B,self.W,dtype=torch.long,device=self.dev)
        codes=torch.tensor([PLUS,MINUS,MUL,MOV,SUBMIT],device=self.dev)
        text[:,0]=codes[op]; text[:,1]=ADDR+i; text[:,2]=torch.where(op==4,PAD,ADDR+j); text[:,3]=ARROW
        text[:,4:]=self.numbers(torch.where(op<3,v,av),~over)
        text[:,4]=torch.where(over,OVER,text[:,4]); s['hist'][:,t]=text*alive[:,None]
        done=sub|over; exact=sub&(av==y)
        # Graded terminal reward only; no operation or FIFO penalties.
        reward=torch.where(sub, 2./(1.+(av-y).abs().float())-1., torch.where(over, -1., 0.))
        return reward,done,exact,over,av


class ConditionalHead(nn.Module):
    """One conditional categorical distribution for every nontrivial legal prefix.

    Masks come from the environment's complete-action mask. A branch with a
    forced choice contributes log(1)=0, without wasting policy capacity.
    """
    def __init__(self, hidden, widths, actions, stage):
        super().__init__()
        width=widths[stage]; self.width=width
        groups={}
        for action in actions:
            groups.setdefault(action[:stage],set()).add(action[stage])
        prefixes=[p for p, choices in groups.items() if len(choices)>1]
        lookup={p:i for i,p in enumerate(prefixes)}
        self.groups=len(prefixes)
        sentinel=self.groups*width
        indices=[lookup[a[:stage]]*width+a[stage] if a[:stage] in lookup else sentinel for a in actions]
        self.register_buffer('indices',torch.tensor(indices,dtype=torch.long),persistent=False)
        self.register_buffer('prefixes',torch.tensor(prefixes,dtype=torch.long).reshape(self.groups,stage),persistent=False)
        self.context=nn.ModuleList(nn.Embedding(w,hidden) for w in widths[:stage])
        self.out=nn.Linear(hidden,width)

    def forward(self,h,valid):
        B=len(h); G=self.groups; W=self.width
        if not G: return h.new_zeros(valid.shape)
        context=h[:,None,:]
        for j,emb in enumerate(self.context):
            context=context+emb(self.prefixes[:,j])[None,:,:]
        logits=self.out(F.gelu(context))
        idx=self.indices[None,:].expand(B,-1)
        counts=h.new_zeros(B,G*W+1).scatter_add_(1,idx,valid.to(h.dtype))
        legal=counts[:,:-1].reshape(B,G,W)>0
        # All-invalid prefixes have zero probability in an earlier head.
        lp=F.log_softmax(logits.masked_fill(~legal,-1e9),dim=-1).flatten(1)
        return F.pad(lp,(0,1)).gather(1,idx)


class FourHeadActor(nn.Module):
    """p(op|s) p(arg1|s,op) p(arg2|s,op,arg1) p(dst|s,op,arg1,arg2)."""
    def __init__(self,e,a,D):
        super().__init__(); H=2*a.d
        self.trunk=nn.Sequential(nn.Linear(D,H),nn.LayerNorm(H),nn.GELU())
        # arg1: cell or FIFO address; arg2: cell or NONE;
        # dst: cell, FIFO push, or terminal answer. The environment is unchanged.
        self.widths=(5,e.M,e.C+1,e.C+2)
        actions=[]
        for op,i,j in e.actions.tolist():
            if op<3: actions.append((op,i,j,e.C))
            elif op==3: actions.append((op,i,e.C,j))
            else: actions.append((op,i,e.C,e.C+1))
        self.register_buffer('tuples',torch.tensor(actions,dtype=torch.long),persistent=False)
        self.heads=nn.ModuleList(ConditionalHead(H,self.widths,actions,k) for k in range(4))

    def forward(self,feat,valid):
        h=self.trunk(feat)
        lp=sum(head(h,valid) for head in self.heads)
        return lp.masked_fill(~valid,-1e9)



class World(nn.Module):
    def __init__(self,e,a):
        super().__init__(); self.e=e; self.k=a.latents; self.d=a.d; D=self.k*self.d
        self.emb=nn.Embedding(e.V,8,padding_idx=0)
        self.field=nn.Linear(e.W*8,a.d)
        self.enc=nn.Sequential(nn.Linear(e.S*a.d,2*D),nn.LayerNorm(2*D),nn.GELU(),nn.Linear(2*D,D),nn.LayerNorm(D))
        self.action=nn.Embedding(e.A,a.d)
        self.tr=nn.Sequential(nn.Linear(D+a.d,2*D),nn.LayerNorm(2*D),nn.GELU(),nn.Linear(2*D,D),nn.LayerNorm(D))
        self.dec=nn.Sequential(nn.Linear(D,2*D),nn.GELU(),nn.Linear(2*D,e.S*e.W*e.V))
        self.reward=nn.Sequential(nn.Linear(D+a.d,D),nn.GELU(),nn.Linear(D,2))
        self.potential=nn.Sequential(nn.Linear(D,D),nn.GELU(),nn.Linear(D,1),nn.Tanh())
    def fields(self,o):return self.field(self.emb(o.long()).flatten(-2))
    def encode_fields(self,h):return self.enc(h.flatten(1)).reshape(-1,self.k,self.d)
    def encode(self,o):return self.encode_fields(self.fields(o))
    def decode(self,z):return self.dec(z.flatten(1)).reshape(-1,self.e.S,self.e.W,self.e.V)
    def transition(self,z,a):return self.tr(torch.cat([z.flatten(1),self.action(a)],1)).reshape_as(z)
    def outcome(self,z,a):return self.reward(torch.cat([z.flatten(1),self.action(a)],1))
    def phi(self,z,m):return self.potential(z.flatten(1)).squeeze(-1)*(m[:,-2]>0)

class Agent(nn.Module):
    def __init__(self,e,a):
        super().__init__(); self.e=e; self.wm=World(e,a); D=a.latents*a.d+2*e.C+3
        self.actor=FourHeadActor(e,a,D)
        self.critic=nn.Sequential(nn.Linear(D,2*a.d),nn.GELU(),nn.Linear(2*a.d,1))
    def feat(self,z,m):
        mf=m.float().clone(); mf[:,-3]/=self.e.K; mf[:,-2:]/=self.e.T
        return torch.cat([z.flatten(1),mf],1)
    def policy(self,z,m):return self.actor(self.feat(z,m),self.e.mask(m))
    def value(self,z,m):return self.critic(self.feat(z,m)).squeeze(-1)

@torch.no_grad()
def collect(S,e,x,y,greedy=False):
    s=e.init(x); alive=torch.ones(len(x),device=x.device,dtype=torch.bool); solved=torch.zeros_like(alive); traj=[]
    for t in range(int(s['limit'][0])):
        o=e.observe(s); m=e.meta(s,t); z=S.wm.encode(o); lp=S.policy(z,m); p=lp.softmax(-1)
        if greedy: act=lp.argmax(-1)
        else:
            valid=e.mask(m); p=(1-e.a.explore)*p+e.a.explore*valid/valid.sum(-1,keepdim=True); act=torch.multinomial(p,1).squeeze(1)
        r,done,ok,over,_=e.step(s,act,alive,t,y); solved|=ok
        traj.append(dict(o=o,m=m,a=act,r=r,done=done,ok=ok,over=over,alive=alive.clone(),nxt=e.observe(s)))
        alive=alive&~done
        if not alive.any():break
    return traj,solved

def resample_operands(x, y, variants):
    """Environment-only task generation: keep expression text structure, replace digits.
    Correct answers are used exclusively by the terminal reward evaluator.
    No parse tree or reference action is exposed to the agent.
    """
    if variants==1:return x[:,None],y[:,None]
    B,L=x.shape; xx=x[:,None,:].expand(B,variants,L).clone(); mask=(xx>=1)&(xx<=10)
    fresh=torch.randint(1,11,xx.shape,device=x.device); xx[:,1:]=torch.where(mask[:,1:],fresh[:,1:],xx[:,1:])
    chars={i+1:str(i) for i in range(10)};chars.update({PLUS:'+',MINUS:'-',MUL:'*',LP:'(',RP:')'})
    # The input is generated exclusively from the closed arithmetic vocabulary.
    yy=[eval(''.join(chars[int(t)] for t in row),{'__builtins__':{}},{}) for row in xx[:,1:].reshape(-1,L).tolist()]
    return xx,torch.cat([y[:,None],torch.tensor(yy,device=x.device).reshape(B,variants-1)],1)

@torch.no_grad()
def search_successes(S,e,x,y):
    """Policy-guided exploratory paths, with actual terminal branch queries.
    Optional shared actions across independent operand substitutions. This
    biases search toward reusable programs, not a particular arithmetic rule.
    Every terminal query and nonterminal environment transition is counted.
    """
    a=e.a; B=len(x); G=a.search_group; V=a.search_variants
    xx,yy=resample_operands(x,y,V); x=xx[:,None].expand(B,G,V,-1).reshape(B*G*V,-1); y=yy[:,None].expand(B,G,V).reshape(-1)
    s=e.init(x); N=B*G; dev=x.device; live=torch.ones(N,dtype=torch.bool,device=dev); found=torch.full((N,),int(s['limit'][0]),device=dev,dtype=torch.long)
    best_act=torch.zeros_like(found); path=[]; queries=0; transitions=0; first_submit=e.A-e.M
    reps=torch.arange(N,device=dev)*V
    for t in range(int(s['limit'][0])):
        o=e.observe(s);m=e.meta(s,t); valid=e.mask(m); term=valid[:,first_submit:]
        # Every candidate SUBMIT is evaluated as a separate terminal branch.
        values=torch.cat([s['c'],s['q']],1); rewards=2./(1.+(values-y[:,None]).abs().float())-1.
        queries+=int((term&live.repeat_interleave(V)[:,None]).sum()); successes=((rewards==1)&term).reshape(N,V,e.M).all(1)&live[:,None]
        ok=successes.any(-1); found[ok]=t; best_act[ok]=first_submit+successes[ok].long().argmax(-1)
        z=S.wm.encode(o[reps]); lp=S.policy(z,m[reps]); non=valid[reps]&~e.is_submit[None,:]; feasible=non.any(-1); non=torch.where(feasible[:,None],non,valid[reps])
        p=lp.masked_fill(~non,-1e9).softmax(-1); p=(1-a.search_explore)*p+a.search_explore*non/non.sum(-1,keepdim=True)
        act=torch.multinomial(p,1).squeeze(1); active=live&~ok&feasible; transitions+=int(active.sum())*V
        path.append(dict(o=o,m=m,a=act,alive=active.clone()))
        _,done,_,over,_=e.step(s,act.repeat_interleave(V),active.repeat_interleave(V),t,y); live=active&~done.reshape(N,V).any(1)
        if not live.any():break
    depths=found.reshape(B,G); depth,which=depths.min(1); keep=depth<len(path)
    ids=(torch.arange(B,device=dev)*G+which)[keep]; depth=depth[keep]
    if not len(ids):return None,queries,transitions,0
    result={k:[] for k in ('o','m','a')}; vi=torch.arange(V,device=dev)
    for t,p in enumerate(path):
        use=depth>=t; ii=ids[use]; aa=torch.where(depth[use]==t,best_act[ii],p['a'][ii]); rows=(ii[:,None]*V+vi).flatten()
        for k in ('o','m'):result[k].append(p[k][rows])
        result['a'].append(aa.repeat_interleave(V))
    return {k:torch.cat(v) for k,v in result.items()},queries,transitions,len(ids)

@torch.no_grad()
def provenance(traj,e):
    # Actual writes, including writes of the same value and FIFO movement.
    o=traj[0]['o']; last=torch.full(o.shape[:2],-1,device=o.device,dtype=torch.long); result=[]
    for t,p in enumerate(traj):
        result.append(last.clone()); op,i,j=e.actions[p['a']].unbind(1); live=p['alive']; rows=torch.arange(len(op),device=o.device)
        mov=(op==3)&live; last[rows[mov],e.L+j[mov]]=t
        push=(op<3)&live&~p['over']; full=push&(p['m'][:,-3]==e.K); q=last[:,e.L+e.C:e.L+e.M]; q[full]=torch.cat([q[full,1:],torch.full_like(q[full,:1],t)],1)
        partial=push&~full; q[rows[partial],p['m'][partial,-3]]=t
        last[live,e.L+e.M+t]=t
    return torch.stack(result)

def attribution(S,o,m,act,mode):
    # Shapley of log probability of chosen action; signed scores used only
    # as magnitudes for transport, not as evidence of positive/negative reward.
    w=S.wm; h=w.fields(o).detach().requires_grad_(True); z=w.encode_fields(h)
    zd=z.detach().requires_grad_(True); score=S.policy(zd,m).gather(1,act[:,None]).sum(); g=torch.autograd.grad(score,zd)[0].detach()
    with torch.no_grad():
        if mode=='shapley':
            B,K,D=zd.shape; phi=zd.new_zeros(B,K)
            for k in range(S.e.a.perms):
                perm=torch.randperm(K,device=o.device); rank=perm.argsort(); mask=rank[None,:]<torch.arange(K+1,device=o.device)[:,None]
                zz=(zd[None]*mask[:,None,:,None]).reshape(-1,K,D)
                lp=S.policy(zz,m.repeat(K+1,1)).gather(1,act.repeat(K+1)[:,None]).reshape(K+1,B)
                phi[:,perm]+=(lp[1:]-lp[:-1]).T
            tok=phi.abs()/S.e.a.perms
        else:tok=(g*zd).sum(-1).abs()
        tok=tok/tok.sum(-1,keepdim=True).clamp_min(1e-8); delta=h.detach()-w.fields(torch.zeros_like(o))
    field=h.new_zeros(h.shape[:2]); K=z.shape[1]
    for i in range(K):
        v=torch.zeros_like(g); v[:,i]=g[:,i]; grad=torch.autograd.grad(z,h,v,retain_graph=i<K-1)[0]
        sal=(grad*delta).abs().sum(-1); field+=tok[:,i,None]*sal/sal.sum(-1,keepdim=True).clamp_min(1e-8)
    return field.detach()

def redistribution(S,traj):
    a=S.e.a; live=torch.stack([p['alive'] for p in traj]); R=torch.stack([p['r'] for p in traj]); T,B=R.shape
    c=R.clone(); selected=torch.zeros(B,device=R.device,dtype=torch.bool)
    if a.credit!='terminal' and a.credit_episodes:
        # Sample trajectories uniformly; no oracle about intermediate actions.
        ids=torch.randperm(B,device=R.device)[:a.credit_episodes]; selected[ids]=True
        writers=provenance(traj,S.e)[:,ids]; use=live[:,ids]&(writers>=0).any(-1); t,b=use.nonzero(as_tuple=True)
        edges=R.new_zeros(T,len(ids),T)
        if len(t):
            o=torch.stack([p['o'][ids] for p in traj])[t,b]; m=torch.stack([p['m'][ids] for p in traj])[t,b]; act=torch.stack([p['a'][ids] for p in traj])[t,b]
            field=attribution(S,o,m,act,a.credit); row=field.new_zeros(len(t),T+1).scatter_add_(1,writers[t,b]+1,field); edges[t,b]=row[:,1:]
            cc=c[:,ids].clone()
            for i in range(T-1,0,-1):
                share=a.credit_rate*cc[i,:,None]*edges[i,:,:i]; cc[i]-=share.sum(-1); cc[:i]+=share.T
            c[:,ids]=cc
    assert torch.allclose(c.sum(0),R.sum(0),atol=2e-6)
    # Potential target is accumulated distributed credit before this action.
    # Final endpoint is forced to zero in reward shaping, not fitted to R.
    cum=c.cumsum(0)-c
    return c,cum,selected[None,:].expand_as(live)&live

class Replay:
    def __init__(self,cap,dev):self.cap=cap;self.dev=dev;self.data=None;self.pos=0;self.size=0
    def add(self,r):
        n=min(len(r['a']),self.cap); ix=(torch.arange(n,device=self.dev)+self.pos)%self.cap
        if self.data is None:self.data={k:torch.empty((self.cap,*v.shape[1:]),dtype=v.dtype,device=self.dev) for k,v in r.items()}
        for k,v in r.items():self.data[k][ix]=v[-n:]
        self.pos=(self.pos+n)%self.cap;self.size=min(self.cap,self.size+n)
    def sample(self,n):
        ix=torch.randint(self.size,(n,),device=self.dev);return {k:v[ix] for k,v in self.data.items()}

def flatten(traj,solved,c,cum,pm):
    live=torch.stack([p['alive'] for p in traj]); out={k:torch.stack([p[k] for p in traj])[live] for k in ('o','m','a','r','done','ok','over','nxt')}
    ret=torch.stack([p['r'] for p in traj]).flip(0).cumsum(0).flip(0)
    out.update(ret=ret[live],potential=cum[live],pm=pm[live],success=solved[None,:].expand_as(live)[live],credit=c[live]);return out

def rec_loss(w,z,o):
    y=o.long(); logits=w.decode(z); ce=F.cross_entropy(logits.flatten(0,-2),y.flatten(),reduction='none').reshape_as(y); weights=torch.where(y!=0,1.,.1);return (ce*weights).sum()/weights.sum()

def entropy(lp):
    lp=lp.log_softmax(-1); return -(lp.exp()*lp).sum(-1)

@torch.no_grad()
def imagine(S,e,r):
    a=e.a; z=S.wm.encode(r['o']); m=r['m']; live=torch.ones(len(z),device=z.device); path=[]
    for _ in range(a.horizon):
        lp=S.policy(z,m); act=torch.multinomial(lp.softmax(-1),1).squeeze(1); out=S.wm.outcome(z,act); sub=e.is_submit[act]; ar=e.op[act]<3
        p_over=out[:,1].sigmoid()*ar; cont=(~sub).float()*(1-p_over); rew=sub.float()*out[:,0].tanh()-p_over
        zn=S.wm.transition(z,act); mn=e.advance_meta(m,act); mn[:,-2]=torch.minimum(mn[:,-2],mn[:,-1]-1)
        if a.credit!='terminal':rew=rew+cont*S.wm.phi(zn,mn)-S.wm.phi(z,m)
        path.append((z,m,act,rew,cont,live));live=live*cont; z,m=zn,mn
    ret=S.value(z,m); returns=[]
    for z,m,act,rew,cont,live in reversed(path):ret=rew+cont*ret;returns.append(ret)
    return tuple(torch.cat([p[i] for p in path]) for i in (0,1,2,5))+(torch.cat(returns[::-1]),)

def train_step(S,e,r,wmr,good,opt,u):
    a=e.a; w=S.wm; z=w.encode(r['o']); lp=S.policy(z,r['m']); val=S.value(z,r['m']); ent=entropy(lp)
    # Real actor uses bare policy log-probabilities despite the exploration
    # mixture. This is the tested heuristic, not an unbiased on-policy gradient.
    # Same potential snapshot for the whole collected episode. With gamma=1
    # shaped return telescopes to original return minus current potential.
    with torch.no_grad(): ret=r['ret']-(w.phi(z,r['m']) if a.credit!='terminal' else 0); adv=ret-val
    loss=-(lp.gather(1,r['a'][:,None]).squeeze(1)*adv).mean()-a.ent*ent.mean()+.5*F.mse_loss(val,ret)
    # Self-imitation is an auxiliary off-policy objective from own successful
    # trajectories, not a demonstration, and is shared by all credit modes.
    if good.size and a.sil:
        g=good.sample(a.wm_batch); zg=w.encode(g['o']); lg=S.policy(zg,g['m']); loss=loss-a.sil*lg.gather(1,g['a'][:,None]).mean()
    zw=w.encode(wmr['o']); zp=w.transition(zw,wmr['a']);
    with torch.no_grad():zn=w.encode(wmr['nxt'])
    obs=rec_loss(w,zw,wmr['o']); pred=rec_loss(w,zp,wmr['nxt']); dyn=F.mse_loss(zp,zn)
    out=w.outcome(zw,wmr['a']); terminal=wmr['done']; ar=e.op[wmr['a']]<3
    rew=((out[:,0].tanh()-wmr['r']).square()*terminal).sum()/terminal.sum().clamp_min(1)
    ov=(F.binary_cross_entropy_with_logits(out[:,1],wmr['over'].float(),reduction='none')*ar).sum()/ar.sum().clamp_min(1)
    pot=((w.phi(zw,wmr['m'])-wmr['potential']).square()*wmr['pm']).sum()/wmr['pm'].sum().clamp_min(1)
    loss=loss+a.wm_weight*(obs+pred+dyn+rew+.25*ov+pot)
    if u>=a.imag_start and a.imag_weight:
        zi,mi,ai,weight,ri=imagine(S,e,wmr); li=S.policy(zi,mi); vi=S.value(zi,mi); den=weight.sum().clamp_min(1)
        loss=loss+a.imag_weight*(weight*(-li.gather(1,ai[:,None]).squeeze(1)*(ri-vi.detach())+.5*(vi-ri).square()-a.ent*entropy(li))).sum()/den
    opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(S.parameters(),1.);opt.step()
    return [float(v.detach()) for v in (obs,pred,dyn,rew,pot,ent.mean())]

@torch.no_grad()
def evaluate(S,e,x,y):return torch.cat([collect(S,e,x[i:i+128],y[i:i+128],True)[1] for i in range(0,len(y),128)])

def run(a):
    torch.manual_seed(a.seed); rng=random.Random(a.seed); vrng=random.Random(12345); dev=torch.device(a.device if a.device!='auto' else ('cuda' if torch.cuda.is_available() else 'cpu'))
    if dev.type=='cpu':torch.set_num_threads(a.threads)
    e=Env(a,dev); S=Agent(e,a).to(dev); opt=torch.optim.AdamW(S.parameters(),lr=a.lr); tx,ty=table(dev,False); tests={n:tasks(a.n_test,n,vrng,dev) for n in a.test_ops}; active=1;streak=0;start=time.monotonic()
    replay=Replay(a.replay_size,dev);good={n:Replay(a.replay_size,dev) for n in range(1,a.ops_max+1)};root=Path(a.out)/f'{a.credit}_seed{a.seed}_{time.time_ns()}';root.mkdir(parents=True,exist_ok=True);(root/'config.json').write_text(json.dumps(vars(a),indent=2)); history=[]; counts=[]; metrics=[]; search_q=search_t=search_ok=search_n=real_t=0
    print(f'PROTO {dev} credit={a.credit} params={sum(p.numel() for p in S.parameters()):,} | {root}',flush=True)
    for u in range(1,a.updates+1):
        n=active if rng.random()<a.current_prob else rng.randint(1,active);x,y=tasks(a.batch//a.group,n,rng,dev);x=x.repeat_interleave(a.group,0);y=y.repeat_interleave(a.group,0)
        traj,solved=collect(S,e,x,y);c,cum,pm=redistribution(S,traj);r=flatten(traj,solved,c,cum,pm);replay.add(r);real_t+=len(r['a'])
        if r['success'].any() and (n==1 or a.search_variants==1 or not a.search_group):good[n].add({k:r[k][r['success']] for k in ('o','m','a')})
        if a.search_group and u%a.search_every==0:
            sr,q,t,k=search_successes(S,e,x[::a.group],y[::a.group]);search_q+=q;search_t+=t;search_ok+=k;search_n+=len(x)//a.group
            if sr is not None:good[n].add(sr)
        met=train_step(S,e,r,replay.sample(a.wm_batch),good[n],opt,u);counts.append(float(solved.float().mean()));metrics.append(met)
        if u%a.every and u!=a.updates:continue
        tb=evaluate(S,e,tx,ty);val={n:100*float(evaluate(S,e,*p).float().mean()) for n,p in tests.items()}; table_count=int(tb.sum());v=[sum(x)/len(x) for x in zip(*metrics)];sample=100*sum(counts)/len(counts);counts=[];metrics=[]
        passed=table_count==300 and all(val[n]>=a.promote_acc for n in range(1,active+1));streak=streak+1 if passed else 0;promote=streak>=2 and active<a.ops_max
        elapsed=time.monotonic()-start;row=dict(step=u,active=active,table=table_count,val=val,sample=sample,wm=v,seconds=elapsed,good=good[n].size,search_queries=search_q,search_transitions=search_t,search_success=search_ok,search_tasks=search_n,real_transitions=real_t);history.append(row)
        print(f'[{u:5d}/{a.updates}] A={active} sample={sample:5.1f} table={table_count:3d}/300 val[{" ".join(f"{q:5.1f}" for q in val.values())}] WM={v[0]:.3f}/{v[1]:.3f}/{v[2]:.3f}/{v[3]:.3f} Phi={v[4]:.3f} ent={v[5]:.2f} good={good[n].size} search={search_ok}/{search_n} queries={search_q} {elapsed:.1f}s'+(f' next={active+1}' if promote else ''),flush=True)
        (root/'metrics.json').write_text(json.dumps(history,indent=2));torch.save(dict(model=S.state_dict(),config=vars(a),step=u,active=active),root/'last.pt')
        if promote:active+=1;streak=0

    # Fresh test set not used for curriculum or checkpoint selection.
    rng_hold=random.Random(938421)
    hold={n:100*float(evaluate(S,e,*tasks(2000,n,rng_hold,dev)).float().mean()) for n in a.test_ops}
    (root/'holdout.json').write_text(json.dumps(hold,indent=2));print('Fresh holdout (2000 per length):',hold,flush=True)

def parser():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--device',default='auto');p.add_argument('--eval-only',default=None,help='Evaluate a saved checkpoint on fresh tasks and exit');p.add_argument('--out',default='runs/dreamer_shapley_proto');p.add_argument('--credit',choices=['terminal','jacobian','shapley'],default='shapley');p.add_argument('--test-ops',type=lambda x:tuple(map(int,x.split(','))),default=(1,2,3));
    for k,v in dict(seed=0,updates=1000,every=100,batch=96,group=8,ops_max=2,cells=5,scratch=1,digits=4,extra_steps=2,d=32,latents=4,wm_batch=64,replay_size=8192,imag_start=200,horizon=4,credit_episodes=4,perms=2,n_test=200,threads=2,search_group=48,search_every=2,search_variants=4).items():p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    for k,v in dict(lr=.001,explore=.15,ent=.015,sil=1.5,wm_weight=.25,imag_weight=.15,credit_rate=.85,current_prob=.85,promote_acc=99.,search_explore=.65).items():p.add_argument('--'+k.replace('_','-'),type=float,default=v)
    p.set_defaults(mod10=False);return p

if __name__=='__main__':
    a=parser().parse_args()
    if a.eval_only:
        dev=torch.device(a.device if a.device!='auto' else ('cuda' if torch.cuda.is_available() else 'cpu'))
        if dev.type=='cpu':torch.set_num_threads(a.threads)
        ck=torch.load(a.eval_only,map_location=dev,weights_only=True); cfg=argparse.Namespace(**ck['config']); e=Env(cfg,dev); S=Agent(e,cfg).to(dev); S.load_state_dict(ck['model']); S.eval()
        rng=random.Random(938421); print('Checkpoint step:',ck['step']); print('Fresh holdout:',{n:100*float(evaluate(S,e,*tasks(2000,n,rng,dev)).float().mean()) for n in cfg.test_ops}); raise SystemExit(0)
    assert a.cells>=max(a.ops_max,*a.test_ops)+1 and a.group>0 and a.batch>0 and a.batch%a.group==0
    assert 1<=a.digits<=17 and 9**(max(a.ops_max,*a.test_ops)+1)<10**a.digits
    assert a.ops_max>=1 and all(i in a.test_ops for i in range(1,a.ops_max+1))
    assert a.search_group>=0 and a.search_variants>=1 and a.search_every>=1 and a.credit_episodes>=0 and a.perms>=1
    assert a.replay_size>=1 and a.wm_batch>=1 and a.updates>=1 and a.every>=1 and a.n_test>=1 and a.horizon>=1
    assert 0<=a.credit_rate<=1 and 0<=a.explore<1 and 0<=a.search_explore<=1
    run(a)
