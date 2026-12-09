"""Text cells + exact arithmetic + FIFO(4) + latent Dreamer (PyTorch >= 2.3).
Run: python cell_dreamer_fifo_multistep.py --device cuda
Residual transition and discounted open-loop multi-step loss.
--wm-horizon 5 --gamma-z 0.9 --multi-weight 1; --transition direct for original transition.
Four autoregressive policy heads: op, arg1, arg2, destination.
Deferred, outcome-dependent operation cost: all intermediate rewards are zero.
--step-cost (failed episode), --success-step-cost, --cost-cap; --gamma defaults to 1.
Pure imagination policy: --real-weight 0. Real-only control: --imag-weight 0.
All training rewards are environment feedback; no expert demonstrations or labels in observations.
"""
from __future__ import annotations
import argparse, csv, json, math, random, time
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


def episode_reward(a, success, operations):
    """Terminal return for an actual outcome (success is 0 or 1)."""
    success = success.float()
    count = operations.float()
    cost_ok = (count*a.success_step_cost).clamp(max=a.cost_cap)
    cost_bad = (count*a.step_cost).clamp(max=a.cost_cap)
    return success*(1.-cost_ok) - (1.-success)*cost_bad


def expected_terminal_reward(a, success_probability, overflow_probability, submit, t):
    """Expected immediate reward and continuation in the imagined environment.
    t counts all prior nonterminal actions. Overflow also costs its attempted operation.
    The world model predicts success conditional on SUBMIT and overflow on arithmetic.
    """
    submit_reward = episode_reward(a, success_probability, t)
    overflow_reward = episode_reward(a, torch.zeros_like(success_probability), t+1)
    reward = torch.where(submit, submit_reward, overflow_probability*overflow_reward)
    cont = (~submit).float()*(1.-overflow_probability)
    return reward, cont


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
        # No cost before termination. The full episode's operation count is known here.
        operations=torch.full_like(y,t)+over.long()
        reward=torch.where(done,episode_reward(self.a,exact,operations),torch.zeros_like(y,dtype=torch.float32))
        return reward,done,exact,over,av


def block(d,h):
    return nn.TransformerEncoderLayer(d,h,4*d,dropout=0.,activation='gelu',batch_first=True,norm_first=True)


class World(nn.Module):
    def __init__(self,e,a):
        super().__init__(); d=a.d; self.e=e; self.d=d; self.k=a.latents
        self.emb=nn.Embedding(e.V,16,padding_idx=PAD)
        self.field=nn.Linear(e.W*16,d); self.pos=nn.Parameter(torch.randn(1,e.S,d)*.15)
        self.lat=nn.Parameter(torch.randn(1,self.k,d)*.15)
        self.enc=nn.Sequential(*[block(d,a.heads) for _ in range(2)])
        self.norm=nn.LayerNorm(d)
        self.query=nn.Parameter(torch.randn(1,e.S,d)*.15)
        self.decatt=nn.MultiheadAttention(d,a.heads,batch_first=True)
        self.dec=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.GELU(),nn.Linear(d,e.W*e.V))
        self.action=nn.Embedding(e.A,d)
        self.tr=nn.Sequential(*[block(d,a.heads) for _ in range(2)])
        self.tnorm=nn.LayerNorm(d)
        self.transition_mode=a.transition
        if self.transition_mode=='residual':
            # Keep initialization of all shared parameters identical to the direct baseline.
            with torch.random.fork_rng(devices=[]):
                self.diff=nn.Linear(d,d)
                nn.init.normal_(self.diff.weight,std=.01)
                nn.init.zeros_(self.diff.bias)
        self.outcome=nn.Sequential(nn.Linear(self.k*d+d,d),nn.GELU(),nn.Linear(d,2))

    def encode(self,o):
        h=self.field(self.emb(o.long()).flatten(-2))+self.pos
        return self.norm(self.enc(torch.cat([h,self.lat.expand(len(o),-1,-1)],1))[:,-self.k:])

    def decode(self,z):
        q=self.query.expand(len(z),-1,-1)
        h=q+self.decatt(q,z,z,need_weights=False)[0]
        return self.dec(h).reshape(len(z),self.e.S,self.e.W,self.e.V)

    def transition(self,z,a):
        u=self.action(a); h=self.tr(torch.cat([z,u[:,None]],1))
        h=self.tnorm(h[:,:self.k])
        if self.transition_mode=='residual':
            return z+self.diff(h)  # No discount or normalization of accumulated state.
        return h

    def reward_logits(self,z,a):
        return self.outcome(torch.cat([z.flatten(1),self.action(a)],1))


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


class Agent(nn.Module):
    def __init__(self,e,a):
        super().__init__(); self.e=e; self.wm=World(e,a)
        # Actor and critic read encoded task, cells, FIFO and history, plus known structural metadata.
        D=a.d*a.latents+2*e.C+3
        self.actor=FourHeadActor(e,a,D)
        self.critic=nn.Sequential(nn.Linear(D,2*a.d),nn.LayerNorm(2*a.d),nn.GELU(),nn.Linear(2*a.d,1))
    def feat(self,z,m):
        mf=m.float().clone(); mf[:,-3]/=self.e.K; mf[:,-2:]/=self.e.T
        return torch.cat([z.flatten(1),mf],1)
    def policy(self,z,m):
        valid=self.e.mask(m); logits=self.actor(self.feat(z,m),valid)
        p=logits.softmax(-1); eps=self.e.a.explore
        mix=(1-eps)*p+eps*valid.float()/valid.sum(-1,keepdim=True)
        return logits,mix
    def value(self,z,m): return self.critic(self.feat(z,m)).squeeze(-1)


@torch.no_grad()
def collect(S,e,x,y,greedy=False,trace=False):
    s=e.init(x); B=len(x); alive=torch.ones(B,device=x.device,dtype=torch.bool)
    solved=torch.zeros_like(alive); overflows=torch.zeros_like(alive); answer=torch.zeros_like(y)
    traj=[]; n=s['n']; T=2*n+e.a.extra_steps
    for t in range(T):
        o=e.observe(s); m=e.meta(s,t); z=S.wm.encode(o)
        lo,p=S.policy(z,m); act=lo.argmax(-1) if greedy else torch.multinomial(p,1).squeeze(1)
        r,done,ok,over,v=e.step(s,act,alive,t,y)
        solved|=ok; overflows|=over; answer=torch.where(done&~over,v,answer)
        if not greedy or trace:
            traj.append(dict(o=o,m=m,z=z,a=act,r=r,done=done,ok=ok,over=over,alive=alive.clone(),nxt=e.observe(s)))
        alive=alive&~done
        if not bool(alive.any()): break
    return traj,solved,overflows,answer


def flatten(traj,gamma):
    alive=torch.cat([t['alive'] for t in traj]); keys=['o','m','z','a','r','done','ok','over','nxt']
    out={k:torch.cat([t[k] for t in traj])[alive] for k in keys}
    ret=torch.zeros_like(traj[0]['r']); rr=[]
    for t in reversed(traj):
        ret=t['r']+gamma*(~t['done']).float()*ret
        rr.append(ret)
    out['return']=torch.cat(rr[::-1])[alive]
    # Time-major flattening: link transitions of the same episode only.
    live=alive.reshape(len(traj),-1)
    ids=torch.full(live.shape,-1,device=alive.device,dtype=torch.long)
    ids[live]=torch.arange(len(out['a']),device=alive.device)
    nxt=torch.full_like(ids,-1)
    nxt[:-1]=ids[1:]
    out['next_idx']=torch.where(out['done'], -1, nxt[live])
    return out


def sample_replay(replay,B,horizon=1):
    # Recent episodes; sample within each independently, including some terminal transitions.
    parts=[]; each=max(1,B//len(replay))
    for r in replay:
        ix=torch.randint(len(r['a']),(each,),device=r['a'].device)
        ends=r['done'].nonzero(as_tuple=True)[0]
        if len(ends):
            k=max(1,each//3); ix[:k]=ends[torch.randint(len(ends),(k,),device=ix.device)]
        part={k:r[k][ix] for k in ('o','m','a','ok','over','nxt')}
        if horizon>1:
            chain=[ix]; valid=[torch.ones_like(ix,dtype=torch.bool)]
            for _ in range(1,horizon):
                j=r['next_idx'][chain[-1]]
                keep=valid[-1] & (j>=0)
                chain.append(j.clamp_min(0)); valid.append(keep)
            inds=torch.stack(chain,1)
            part['seq_a']=r['a'][inds]
            part['seq_nxt']=r['nxt'][inds]
            part['seq_valid']=torch.stack(valid,1)
        parts.append(part)
    return {k:torch.cat([p[k] for p in parts]) for k in parts[0]}


def rec_loss(logits,o):
    y=o.long(); ce=F.cross_entropy(logits.flatten(0,-2),y.flatten(),reduction='none').reshape_as(y)
    w=torch.where(y!=PAD,1.,.15)
    return (ce*w).sum()/w.sum().clamp_min(1)


def multistep_loss(w,r,gamma):
    """Open-loop rollout on recorded actions; real observations are targets only.
    Auxiliary gradients update transition parameters, not encoder parameters.
    Normalize by number of starts, excluding transitions after termination.
    """
    with torch.no_grad():
        z=w.encode(r['o'])
    B=len(z); active=torch.arange(B,device=z.device)
    loss=z.new_zeros(()); errors=[]; counts=[]
    H=r['seq_a'].shape[1]
    for k in range(H):
        keep=r['seq_valid'][active,k]
        active=active[keep]; z=z[keep]
        if not len(active):
            missing=H-1-len(errors)
            errors.extend([None]*missing); counts.extend([0]*missing)
            break
        z=w.transition(z,r['seq_a'][active,k])
        if k==0:  # Existing one-step loss covers this term.
            continue
        with torch.no_grad():
            target=w.encode(r['seq_nxt'][active,k])
        err=(z-target).square().flatten(1).mean(1)
        loss=loss+gamma**k*err.sum()/B
        errors.append(float(err.mean().detach())); counts.append(len(active))
    return loss,errors,counts


def wm_update(S,e,r,opt):
    w=S.wm; z=w.encode(r['o']); zp=w.transition(z,r['a'])
    with torch.no_grad(): zn=w.encode(r['nxt'])
    rec=rec_loss(w.decode(z),r['o']); pred=rec_loss(w.decode(zp),r['nxt']); tr=F.mse_loss(zp,zn)
    lo=w.reward_logits(z,r['a']); sub=e.is_submit[r['a']]; ar=e.op[r['a']]<3
    bce=F.binary_cross_entropy_with_logits(lo[:,0],r['ok'].float(),reduction='none')
    rew=(bce*sub).sum()/sub.sum().clamp_min(1)
    ov=F.binary_cross_entropy_with_logits(lo[:,1],r['over'].float(),reduction='none')
    ov=(ov*ar).sum()/ar.sum().clamp_min(1)
    loss=rec+pred+tr+rew+.25*ov
    multi=tr.new_zeros(()); errors=[]; counts=[]
    if e.a.multi_weight>0 and e.a.gamma_z>0 and e.a.wm_horizon>1:
        multi,errors,counts=multistep_loss(w,r,e.a.gamma_z)
        loss=loss+e.a.multi_weight*multi
    opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(w.parameters(),1.); opt.step()
    return [float(v.detach()) for v in (rec,pred,tr,rew,ov,multi)],errors,counts


@torch.no_grad()
def imagine(S,e,r):
    a=e.a; ix=torch.randint(len(r['a']),(a.starts,),device=r['a'].device)
    z=S.wm.encode(r['o'][ix]); m=r['m'][ix].clone(); weight=torch.ones(len(z),device=z.device)
    path=[]
    for _ in range(a.horizon):
        _,p=S.policy(z,m); ac=torch.multinomial(p,1).squeeze(1); sub=e.is_submit[ac]; ar=e.op[ac]<3
        pr=S.wm.reward_logits(z,ac).sigmoid()
        overflow_prob=torch.where(ar,pr[:,1],torch.zeros_like(pr[:,1]))
        reward,cont=expected_terminal_reward(a,pr[:,0],overflow_prob,sub,m[:,-2])
        path.append((z,m,ac,reward,cont,weight))
        z=S.wm.transition(z,ac); m=e.advance_meta(m,ac); weight=weight*cont
    ret=S.value(z,m); rr=[]
    for z,m,ac,reward,cont,weight in reversed(path):
        ret=reward+a.gamma*cont*ret; rr.append(ret)
    return dict(z=torch.cat([p[0] for p in path]),m=torch.cat([p[1] for p in path]),a=torch.cat([p[2] for p in path]),
                weight=torch.cat([p[5] for p in path]),**{'return':torch.cat(rr[::-1])})


def ac_loss(S,r):
    w=r.get('weight',torch.ones_like(r['return'])); den=w.sum().clamp_min(1)
    lo,p=S.policy(r['z'],r['m']); logp=p.clamp_min(1e-12).log()
    base=lo.softmax(-1); ent=-(base*F.log_softmax(lo,-1)).sum(-1)
    val=S.value(r['z'],r['m']); adv=r['return']-val.detach()
    pg=-(w*(logp.gather(1,r['a'][:,None]).squeeze(1)*adv+S.e.a.ent*ent)).sum()/den
    critic=(w*(val-r['return']).square()).sum()/den
    return pg,critic,float((w*ent).sum().detach()/den),float((w*r['return']).sum().detach()/den)


def ac_update(S,e,r,replay_sample,opt,step):
    a=e.a; loss=0.; info=[0.,0.,0.,0.]
    if a.real_weight:
        pg,vc,ent,ret=ac_loss(S,r); loss=loss+a.real_weight*(pg+.5*vc); info[:2]=[ent,ret]
    if a.imag_weight and step>=a.imag_start:
        im=imagine(S,e,replay_sample); pg,vc,ent,ret=ac_loss(S,im); loss=loss+a.imag_weight*(pg+.5*vc); info[2:]=[ent,ret]
    if torch.is_tensor(loss):
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(list(S.actor.parameters())+list(S.critic.parameters()),1.); opt.step()
    return info


def evaluate(S,e,x,y):
    ok=[]
    for i in range(0,len(y),e.a.eval_batch):
        _,r,_,_=collect(S,e,x[i:i+e.a.eval_batch],y[i:i+e.a.eval_batch],True); ok.append(r)
    return torch.cat(ok)


def render_action(e,act):
    op,i,j=e.actions[act].tolist(); name=lambda i:f'C{i}' if i<e.C else f'F{i-e.C}'
    if op<3:return f'{["ADD","SUB","MUL"][op]} {name(i)} {name(j)}'
    if op==3:return f'MOV {name(i)} {name(j)}'
    return f'SUBMIT {name(i)}'


def example_trace(S,e,x,y):
    traj,ok,over,ans=collect(S,e,x[:1],y[:1],True,True)
    chars={i+1:str(i) for i in range(10)}; chars.update({PLUS:'+',MINUS:'-',MUL:'*',LP:'(',RP:')',OVER:'OVERFLOW'})
    fmt=lambda seq:''.join(chars.get(int(v),'') for v in seq.tolist())
    acts=[]
    for i,t in enumerate(traj):
        if bool(t['alive'][0]):
            result=fmt(t['nxt'][0,e.L+e.M+i,4:])
            acts.append(render_action(e,int(t['a'][0]))+' -> '+result)
    return fmt(x[0])+': '+' ; '.join(acts)+f' => {int(ans[0])} (target {int(y[0])}, ok={int(ok[0])})'


def run(a):
    torch.manual_seed(a.seed); rng=random.Random(a.seed); vrng=random.Random(12345)
    dev=torch.device(a.device if a.device!='auto' else ('cuda' if torch.cuda.is_available() else 'cpu'))
    if dev.type=='cpu': torch.set_num_threads(min(4,torch.get_num_threads()))
    else:
        torch.set_float32_matmul_precision('high'); torch.cuda.reset_peak_memory_stats(dev)
    e=Env(a,dev); S=Agent(e,a).to(dev)
    optw=torch.optim.AdamW(S.wm.parameters(),lr=a.wm_lr,weight_decay=.01)
    opta=torch.optim.AdamW(list(S.actor.parameters())+list(S.critic.parameters()),lr=a.lr,weight_decay=.01)
    tests={n:tasks(a.n_test,n,vrng,dev,a.mod10) for n in sorted(set(a.test_ops)|set(range(1,a.ops_max+1)))}
    tx,ty=table(dev,a.mod10); active=1; streak=0; replay=[]; begin=time.monotonic()
    root=Path(a.out)/f'seed{a.seed}_{time.time_ns()}'; root.mkdir(parents=True,exist_ok=True)
    (root/'config.json').write_text(json.dumps(vars(a),indent=2)); npar=lambda m:sum(p.numel() for p in m.parameters())
    print('WM=real reconstruction / predicted reconstruction / latent MSE / reward BCE; ent=real / imagined policy entropy (before exploration); act%=ADD SUB MUL MOV SUBMIT; F0 is oldest.',flush=True)
    print(f'REWARD: terminal only | success cost={a.success_step_cost:g} failure cost={a.step_cost:g} cap={a.cost_cap:g} gamma={a.gamma:g} | no FIFO penalty',flush=True)
    print(f'WM rollout: transition={a.transition} | H={a.wm_horizon} gamma_z={a.gamma_z:g} weight={a.multi_weight:g} | auxiliary gradients: transition only',flush=True)
    print(f'FIFO DREAMER 4 HEADS MULTISTEP | {dev} FP32 | mod10={a.mod10} | cells={e.C} FIFO={e.K} | actions={e.A} heads={S.actor.widths} | params WM={npar(S.wm):,} actor={npar(S.actor):,} critic={npar(S.critic):,} | real={a.real_weight} imag={a.imag_weight}\n{root}',flush=True)
    sums=torch.zeros(12,device=dev); ms_sum=[0.]*(a.wm_horizon-1); ms_count=[0]*(a.wm_horizon-1); action_counts=torch.zeros(5,device=dev); rows=[]; best=-1.; seen=0
    with (root/'metrics.jsonl').open('w',encoding='utf8') as log:
        for u in range(1,a.updates+1):
            n=rng.randint(1,active); x,y=tasks(a.batch,n,rng,dev,a.mod10)
            traj,ok,over,ans=collect(S,e,x,y); r=flatten(traj,a.gamma)
            # Keep compact token observations in replay, not stale latent states.
            replay.append({k:r[k] for k in ('o','m','a','done','ok','over','nxt','next_idx')}); replay=replay[-a.replay:]
            rs=sample_replay(replay,a.wm_batch,a.wm_horizon if a.multi_weight>0 and a.gamma_z>0 else 1)
            # Real policy uses the same encoder latents as data collection, before WM changes.
            ac=ac_update(S,e,r,rs,opta,u); wm,ms_err,ms_n=wm_update(S,e,rs,optw)
            for j,(err,count) in enumerate(zip(ms_err,ms_n)):
                if count: ms_sum[j]+=err*count; ms_count[j]+=count
            v=[ok.float().mean(),over.float().mean(),len(r['a'])/len(y),*wm[:4],*ac,wm[5]]
            sums+=torch.stack([torch.as_tensor(q,device=dev) for q in v]); seen+=1
            action_counts+=torch.bincount(e.op[r['a']],minlength=5)
            if u%a.every and u!=a.updates:continue
            v=(sums/seen).tolist(); sums.zero_(); seen=0
            ms={k+2:(ms_sum[k]/c if c else None) for k,c in enumerate(ms_count)}
            ms_counts={k+2:c for k,c in enumerate(ms_count)}
            ms_sum=[0.]*(a.wm_horizon-1); ms_count=[0]*(a.wm_horizon-1)
            ms_text='/'.join(f'{v:.3f}' if v is not None else '--' for v in ms.values()) or '--' 
            tb=evaluate(S,e,tx,ty); table_count=int(tb.sum()); perop=[100*float(q.float().mean()) for q in tb.split(100)]
            sizes=list(tests) if (a.eval_all or u==a.updates) else [n for n in tests if n<=min(active+1,a.ops_max)]
            val={n:100*float(evaluate(S,e,*tests[n]).float().mean()) for n in sizes}
            mastered=table_count==300 and all(val[n]>=100*a.promote_acc for n in range(1,active+1))
            streak=streak+1 if mastered else 0; promote=streak>=2 and active<a.ops_max and u<a.updates
            elapsed=time.monotonic()-begin; vram=torch.cuda.max_memory_allocated(dev)/2**20 if dev.type=='cuda' else 0
            trace=example_trace(S,e,tx[127:128],ty[127:128]); vv=' '.join(f'{val[n]:5.1f}' if n in val else '   --' for n in a.test_ops)
            acts=(100*action_counts/action_counts.sum()).tolist(); action_counts.zero_()
            seen_acc=sum(val[n] for n in range(1,active+1))/active
            id_acc=sum(val[n] for n in range(1,a.ops_max+1))/a.ops_max if all(n in val for n in range(1,a.ops_max+1)) else None
            ood=[v for n,v in val.items() if n>a.ops_max]; ood_acc=sum(ood)/len(ood) if ood else None
            rec=dict(step=u,active=active,sample=100*v[0],overflow=100*v[1],steps=v[2],table=table_count,per_op=perop,val=val,rec=v[3],pred_rec=v[4],transition=v[5],reward_bce=v[6],multi_loss=v[11],multi_mse=ms,multi_counts=ms_counts,real_ent=v[7],real_return=v[8],imag_ent=v[9],imag_return=v[10],actions_pct=acts,seen_acc=seen_acc,id_acc=id_acc,ood_acc=ood_acc,trace=trace,vram_mib=vram,seconds=elapsed)
            rows.append(rec); log.write(json.dumps(rec)+'\n'); log.flush()
            print(f'[{u:5d}/{a.updates}] A={active} | sample={100*v[0]:5.1f}% table={table_count:3d}/300 [+{perop[0]:5.1f} -{perop[1]:5.1f} *{perop[2]:5.1f}] | val[{vv}] seen={seen_acc:5.1f}% | steps={v[2]:4.1f} over={100*v[1]:4.1f}% | WM={v[3]:.3f}/{v[4]:.3f}/{v[5]:.3f}/{v[6]:.3f} | MS={v[11]:.3f}[{ms_text}] | ent={v[7]:.2f}/{v[9]:.2f} ret={v[8]:.3f}/{v[10]:.3f} | act%[{" ".join(f"{q:.0f}" for q in acts)}] | {vram:.0f}M {elapsed:.1f}s'+(f' | next={active+1}' if promote else ''),flush=True)
            score=sum(val[n] for n in range(1,active+1))/active+100*active
            ck=dict(model=S.state_dict(),config=vars(a),step=u,active=active)
            torch.save(ck,root/'last.pt')
            if score>best: best=score; torch.save(ck,root/'best.pt')
            if promote: active+=1; streak=0
            with (root/'metrics.csv').open('w',newline='',encoding='utf8') as f:
                fields=['step','active','sample','table','seen_acc','id_acc','ood_acc','steps','overflow','rec','pred_rec','transition','reward_bce','multi_loss','multi_mse','multi_counts','real_ent','imag_ent','real_return','imag_return','vram_mib','seconds']+[f'ops{n}' for n in a.test_ops]+['trace']
                writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); writer.writeheader()
                for rr in rows:writer.writerow(dict(rr,**{f'ops{n}':rr['val'].get(n) for n in a.test_ops}))
    print('Last trace:',trace,'\nDONE:',root,flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='auto'); p.add_argument('--out',default='runs/cell_dreamer_fifo_multistep'); p.add_argument('--seed',type=int,default=0)
    for name,val in [('updates',25000),('every',250),('batch',64),('eval-batch',128),('n-test',200),('ops-max',6),('cells',12),('scratch',2),('digits',12),('extra-steps',2),('d',64),('heads',4),('latents',8),('wm-batch',64),('replay',4),('starts',64),('horizon',5),('imag-start',250)]:p.add_argument('--'+name,type=int,default=val)
    for name,val in [('lr',3e-4),('wm-lr',3e-4),('real-weight',1.),('imag-weight',1.),('gamma',1.),('ent',.025),('explore',.1),('step-cost',.01),('success-step-cost',.002),('cost-cap',.25),('promote-acc',.99)]:p.add_argument('--'+name,type=float,default=val)
    p.add_argument('--test-ops',type=lambda x:tuple(map(int,x.split(','))),default=tuple(range(1,11)))
    p.add_argument('--wm-horizon',type=int,default=5); p.add_argument('--gamma-z',type=float,default=.9)
    p.add_argument('--multi-weight',type=float,default=1.); p.add_argument('--transition',choices=('direct','residual'),default='residual')
    p.add_argument('--mod10',action='store_true'); p.add_argument('--eval-all',action='store_true')
    return p


if __name__=='__main__':
    a=parser().parse_args()
    assert a.cells>=max(a.ops_max,*a.test_ops)+1 and a.cells>=2 and a.scratch>=1
    assert 1<=a.digits<=17 and a.extra_steps>=0 and a.d%a.heads==0 and a.ops_max>=1 and min(a.test_ops)>=1
    assert a.mod10 or 9**(max(a.ops_max,*a.test_ops)+1)<10**a.digits, 'Increase --digits to represent task targets'
    assert a.real_weight>=0 and a.imag_weight>=0 and a.real_weight+a.imag_weight>0 and 0<=a.explore<1
    assert 0<=a.step_cost and 0<=a.success_step_cost and 0<=a.cost_cap<1 and 0<a.gamma<=1
    assert a.batch>0 and a.wm_batch>=a.replay and a.replay>0 and a.horizon>0 and a.starts>0 and a.every>0 and a.updates>0
    assert a.wm_horizon>=1 and 0<=a.gamma_z<=1 and a.multi_weight>=0
    run(a)
