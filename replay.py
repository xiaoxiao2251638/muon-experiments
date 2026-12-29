"""Matched momentum diagnostics without changing optimizer updates."""
import lm, torch as t, pandas as pd
source=lm.step
items=[]
def one(x):
    x=x.double()
    u,s,v=t.linalg.svd(x,full_matrices=False)
    p=(u*(s>s[0]*max(x.shape)*t.finfo(t.float32).eps))@v
    z=lm.ns(x,5)
    return [(s.square().sum()/s[0].square()).item(),((p*z).sum()/p.norm()/z.norm()).item()]
@t.no_grad()
def inspect(buf,kind,k,lr,record):
    out=source(buf,kind,k,lr,record)
    if record:
        for ix,(m,v) in enumerate(buf.values()):
            b=m/(v.sqrt()+1e-8)
            items.append([seed,ix]+one(m)+one(b))
    return out
lm.step=inspect
r=pd.read_csv('results.csv')
for seed in [11,29,47,61,83]:
    logs,diag,s=lm.run('Muon2',5,.02,seed,False)
    baseline=r.query("method=='Muon2' and k==5 and seed==@seed").test.iloc[0]
    print(seed, s[5]-baseline,flush=True)
    assert abs(s[5]-baseline)<1e-6
d=pd.DataFrame(items,columns='seed layer rank0 cos0 rank1 cos1'.split())
d['step']=50*(d.index%96//8+1)
d.to_csv('replay.csv',index=False)
print(d.mean(),d.groupby('seed').mean(),(d.cos1>d.cos0).sum())
