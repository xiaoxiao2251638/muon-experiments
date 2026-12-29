import pandas as pd, numpy as np
r,d,c,m=[pd.read_csv(k+'.csv') for k in ['results','diag','curves','matrix']]
assert len(r)==30 and len(d)==2400 and len(c)==390 and len(m)==1728
print(r.groupby(['method','k']).agg({'validation':'mean','test':['mean','std'],'ppl':'mean','seconds588':'median'}).round(5))
print(d.groupby(['method','k'])[['before_cv','after_cv','stable_rank','singular_ratio']].mean().round(6))
# Section 5.4 uses the first logged point on each mean validation curve.
curves = c.pivot_table(index='step',columns=['method','k'],values='val').sort_index()
print(curves.round(4))
goal = curves.loc[600, ('AdamW', 0)]
print('AdamW mean validation cross entropy at 600 steps', goal)
for name in ('Muon', 'NorMuon'):
    y = curves[(name, 5)]
    print(name, 'first logged value at or below target', y[y <= goal].head(1))
gap = curves['AdamW', 0] - curves['Muon', 5]
print('Validation gap, AdamW minus Muon', gap.round(6).to_dict())
u=r.pivot(index='seed',columns=['method','k'],values='test')
print(u.round(5))
for a,b in [(('NorMuon',5),('Muon',5)),(('Muon2',5),('Muon',5)),(('Muon',3),('Muon',5)),(('Muon2',3),('Muon2',5)),(('Muon2',3),('Muon',3))]:
    z=u[a]-u[b]
    print(a,b,z.mean(),z.std(),(z<0).sum())
print(d[d.method=='NorMuon'].groupby(d.layer%4)[['before_cv','after_cv']].mean())
print(m.query("m==32 and n==32 and spectrum=='log' and kappa==10000 and k in [5,8,10,16]").round(6).to_string(index=False))
print(m.query("kappa==10000 and k==5 and method=='PE'")[['m','n','spectrum','rel','worst']])

# Values used in Sections 5.2.2 and 5.3. Changing the number of iterations
# changes the number of products per step for each method.
print('\nTable 8 | relative Frobenius error, size 32, kappa = 10000')
sample = m.query('m==32 and n==32 and kappa==10000')
for label, subset in [('5 rounds', sample[sample.k==5]),
                      ('30 products', sample[sample.products==30])]:
    print(label)
    print(subset.pivot(index='spectrum', columns='method',
                       values='rel')[['NS3','Jordan','PE']].round(4))

print('\nFig. 5(c) | worst error at five steps, log spectrum')
print(m.query("m==32 and n==32 and spectrum=='log' and kappa==1000000 and k==5")
       [['method','rel','worst']].round(4).to_string(index=False))

import ast
from pathlib import Path
# Read the literal constants only. Importing spectrum.py would overwrite matrix.csv.
tree = ast.parse(Path('spectrum.py').read_text(encoding='utf-8-sig'))
coef = next(t.value.args[0] for t in tree.body if isinstance(t, ast.Assign)
            and getattr(t.targets[0],'id',None)=='pe')
pe = np.array(ast.literal_eval(coef))
pe[:-1] /= 1.01 ** np.array([1,3,5])
for method in ['Jordan','PE']:
    scale = 1.01 if method=='PE' else 1.
    s = np.array([1., 1.e-4])
    x = s / (4 * np.linalg.norm(s) * scale + 1.e-7)
    for j in range(10):
        a,b,g = pe[min(j,7)] if method=='PE' else (3.4445,-4.775,2.0315)
        x = x * (a + x*x*(b + g*x*x))
    print(method,'two-level gains after 10 rounds',x)
    row = sample[(sample.spectrum=='two') & (sample.method==method) & (sample.k==10)]
    assert np.isclose(np.sqrt(np.mean((1-x)**2)), row.rel.iloc[0], rtol=0, atol=1.e-8)

print('\nTable 9 | paired differences in test cross entropy')
for first,second in [(('Muon',5),('AdamW',0)),(('NorMuon',5),('Muon',5)),
                     (('Muon',3),('Muon',5)),(('Muon2',3),('Muon2',5))]:
    dif = u[first] - u[second]
    print(first,'minus',second,'mean',dif.mean(),'SD',dif.std(),'negative',(dif<0).sum())
med = r.groupby(['method','k']).seconds588.median()
print('Muon 5 versus AdamW, time difference (%)',100*(med['Muon',5]/med['AdamW',0]-1))
for name in ['Muon','Muon2']:
    print(name,'5 to 3, time saved (%)',100*(1-med[name,3]/med[name,5]))
paired = pd.read_csv('replay.csv')
assert len(paired)==480 and not paired.duplicated(['seed','step','layer']).any()
print('\nMatched Muon2 diagnostics (480 pairs, 5 runs)')
print(paired[['rank0','rank1','cos0','cos1']].mean().round(6))
print(paired.groupby('seed')[['rank0','rank1','cos0','cos1']].mean().round(6))

