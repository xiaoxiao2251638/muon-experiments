"""Run with Python and NumPy. PE coefficients from Amsel et al. arXiv:2505.16932v5, App. A."""
import numpy as np, csv, time
rng=np.random.default_rng(20261222)
pe=np.array([[8.28721201814563,-23.595886519098837,17.300387312530933],
[4.107059111542203,-2.9478499167379106,.5448431082926601],
[3.9486908534822946,-2.908902115962949,.5518191394370137],
[3.3184196573706015,-2.488488024314874,.51004894012372],
[2.300652019954817,-1.6689039845747493,.4188073119525673],
[1.891301407787398,-1.2679958271945868,.37680408948524835],
[1.8750014808534479,-1.2500016453999487,.3750001645474248],
[1.875,-1.25,.375]])
pe[:-1]/=1.01**np.array([1,3,5])
def orth(m,d):
    return np.linalg.qr(rng.normal(size=(m,d)))[0]
def calc(a,k,mode):
    x=a/(np.linalg.norm(a)*(1.01 if mode=='PE' else 1)+1e-7)
    if a.shape[0]>a.shape[1]: x=x.T
    for j in range(k):
        h=x@x.T
        if mode=='NS3':
            x=1.5*x-.5*(h@x)
        else:
            b,c,d=pe[min(j,7)] if mode=='PE' else (3.4445,-4.775,2.0315)
            x=b*x+(c*h+d*(h@h))@x
    return x if x.shape==a.shape else x.T
with open('matrix.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow('m n spectrum kappa method k products rel worst orth cos micros'.split())
    for m,n in [(32,32),(32,64),(64,32)]:
        r=min(m,n)
        u,v=orth(m,r),orth(n,r)
        for spec in ['log','two']:
            for cond in [10,100,1000,10000,100000,1000000]:
                s=np.geomspace(1,1/cond,r) if spec=='log' else np.repeat([1.,1/cond],r//2)
                a=(u*s)@v.T
                l,_,h=np.linalg.svd(a,full_matrices=False)
                p=l@h
                for mode in ['NS3','Jordan','PE']:
                    for k in range(1,17):
                        y=calc(a,k,mode)
                        tm=[]
                        for _ in range(9):
                            z=time.perf_counter_ns();calc(a,k,mode)
                            tm.append((time.perf_counter_ns()-z)/1000)
                        gram=y.T@y if m>=n else y@y.T
                        w.writerow([m,n,spec,cond,mode,k,(2 if mode=='NS3' else 3)*k,
                          np.linalg.norm(y-p)/np.sqrt(r),np.linalg.norm(y-p,2),
                          np.linalg.norm(gram-np.eye(r))/np.sqrt(r),
                          (p*y).sum()/(np.linalg.norm(y)*np.sqrt(r)),np.median(tm)])
