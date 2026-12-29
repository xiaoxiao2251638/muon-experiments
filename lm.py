"""Paired character LM study. CPU only. python lm.py"""
from pathlib import Path
import torch as t, csv, time, json, math, statistics
from torch import nn
from torch.nn import functional as F
t.set_num_threads(2)
text=Path('input.txt').read_text(encoding='utf8')
abc=sorted(set(text))
assert (len(text),len(abc))==(1115394,65)
a=t.tensor([abc.index(c) for c in text])
train,val,test=a[:int(len(a)*.9)],a[int(len(a)*.9):int(len(a)*.95)],a[int(len(a)*.95):]
T=48
def windows(x,idx):
    s=x[idx[:,None]+t.arange(T+1)]
    return s[:,:-1],s[:,1:]
def sample(x):
    return windows(x,t.linspace(0,len(x)-T-1,240).long())
V,H=sample(val),sample(test)
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv=nn.Linear(48,144,bias=False)
        self.o=nn.Linear(48,48,bias=False)
        self.ff=nn.Sequential(nn.Linear(48,96,bias=False),nn.GELU(),nn.Linear(96,48,bias=False))
    def forward(self,x):
        z=self.qkv(F.layer_norm(x,(48,))).reshape(-1,T,3,3,16)
        q,k,v=z.transpose(1,3).unbind(2)
        h=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.o(h.transpose(1,2).reshape(-1,T,48))
        return x+self.ff(F.layer_norm(x,(48,)))
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.w=nn.Embedding(65,48)
        self.pos=nn.Embedding(T,48)
        self.body=nn.Sequential(Block(),Block())
        self.out=nn.Linear(48,65,bias=False)
    def forward(self,x,y):
        h=self.body(self.w(x)+self.pos.weight)
        z=self.out(F.layer_norm(h,(48,)))
        return F.cross_entropy(z.reshape(-1,65),y.reshape(-1))

def ns(m,k):
    z=m/(m.norm()+1e-7)
    if m.size(0)>m.size(1): z=z.T
    for _ in range(k):
        a=z@z.T
        z=3.4445*z+(-4.775*a+2.0315*(a@a))@z
    return z if z.shape==m.shape else z.T
def cv(x):
    y=x.norm(dim=1)
    return (y.std(correction=0)/y.mean()).item()
@t.no_grad()
def step(buf,kind,k,lr,diagnose):
    vals=[]
    for p,(m,v) in buf.items():
        m.lerp_(p.grad,.1)
        x=m
        if kind=='Muon2':
            v.lerp_(p.grad.square(),.05)
            x=m/(v.sqrt()+1e-8)
        z=ns(x,k)
        y=z
        if kind=='NorMuon':
            v.lerp_(z.square().mean(1,keepdim=True),.05)
            y=z/(v.sqrt()+1e-8)
            y=y*(z.norm()/y.norm().clamp_min(1e-12))
        if diagnose:
            s=t.linalg.svdvals(x)
            vals.append([cv(z),cv(y),(s.square().sum()/s[0].square()).item(),
                         (s[-1]/s[0]).item()])
        p.mul_(1-lr*.01).add_(y,alpha=-lr*max(1,p.shape[0]/p.shape[1])**.5)
    return vals
def run(kind,k,lr,seed,tune):
    t.manual_seed(seed)
    model=Net()
    body=list(model.body.parameters())
    groups=[dict(params=list(model.w.parameters())+list(model.pos.parameters())+list(model.out.parameters()),lr=.002)]
    buf={}
    if kind=='AdamW': groups.append(dict(params=body,lr=lr))
    else:
        for p in body:
            v=t.zeros_like(p) if kind=='Muon2' else t.zeros_like(p[:,:1]) if kind=='NorMuon' else None
            buf[p]=(t.zeros_like(p),v)
    aux=t.optim.AdamW(groups,betas=(.9,.95),weight_decay=.01)
    indices=t.randint(len(train)-T,(600,12),generator=t.Generator().manual_seed(seed+1000))
    rows=[]; diag=[]; duration=0
    for j in range(601):
        if j==600 or (not tune and j%50==0):
            with t.no_grad():
                loss=model(*V).item()
                rows.append([kind,k,lr,seed,j,loss])
        if j==600: break
        start=time.perf_counter()
        model.zero_grad(set_to_none=True)
        model(*windows(train,indices[j])).backward()
        record=not tune and (j+1)%50==0
        vals=step(buf,kind,k,lr,record)
        aux.step()
        dt=time.perf_counter()-start
        if (j+1)%50: duration+=dt
        for layer,v in enumerate(vals): diag.append([kind,k,seed,j+1,layer]+v)
    if tune: return loss
    with t.no_grad(): score=model(*H).item()
    return rows,diag,[kind,k,lr,seed,loss,score,math.exp(score),duration]
def save(name,head,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(head.split());w.writerows(rows)

if __name__=='__main__':
    print(t.__version__,len(train),len(val),len(test),sum(p.numel() for p in Net().parameters()),flush=True)
    configs=[('AdamW',0),('Muon',5),('NorMuon',5),('Muon2',5),('Muon',3),('Muon2',3)]
    tune=[];selected={};runs=[];ds=[];logs=[]
    for name,k in configs[:4]:
        grid=[.001,.002,.003,.005,.008] if k==0 else [.003,.006,.01,.02,.04]
        trials=[]
        for lr in grid:
            result=run(name,k,lr,101,True)
            trials.append(result);tune.append([name,k,lr,result])
            save('search','method k lr validation',tune)
        selected[name]=grid[trials.index(min(trials))]
        print(name,trials,selected[name],flush=True)
    for seed in [11,29,47,61,83]:
        for name,k in configs:
            r,d,s=run(name,k,selected[name],seed,False)
            logs+=r;ds+=d;runs.append(s)
            save('results','method k lr seed validation test ppl seconds588',runs)
            save('curves','method k lr seed step val',logs)
            save('diag','method k seed step layer before_cv after_cv stable_rank singular_ratio',ds)
            print(s,flush=True)
