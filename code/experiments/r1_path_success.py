"""Expected route success on fixed BFS trees, stationary fades, correlated vs independent (i.i.d. Monte Carlo over the stationary law)."""
import sys, numpy as np
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from collections import deque
from sim.config import Config
from sim.network import build_grid
from sim.channel import Channel
def one(g,dens,seed,S=20000):
    cfg=Config(seed=seed,grid_rows=g,grid_cols=g,placement_jitter=0.1,channel_model='scene',tree_density_ha=dens,radio_wind_fading=True,wind_kmh=40.0,fade_spatial_corr=True)
    ch=Channel(cfg,build_grid(cfg)); ch.step(); adj=ch.adjacency()
    sink=0; par={sink:None}; q=deque([sink])
    while q:
        u=q.popleft()
        for v in adj[u]:
            if v not in par: par[v]=u; q.append(v)
    idx={k:i for i,k in enumerate(ch._fset)}
    rng=np.random.default_rng(seed)
    Z=rng.standard_normal((S,ch._W.shape[1])); Xc=(Z@ch._W.T)*ch._fsig
    Xi=rng.standard_normal((S,len(ch._fsig)))*ch._fsig
    Pc=np.interp(ch._fmean+Xc,ch._snr_grid,ch._prr_grid); Pi=np.interp(ch._fmean+Xi,ch._snr_grid,ch._prr_grid)
    rc=[];ri=[];viol=0
    for v in par:
        if v==sink: continue
        e=[];c=v
        while par[c] is not None: e.append(frozenset((c,par[c]))); c=par[c]
        f=[idx[l] for l in e if l in idx]; base=0.98**len(e)
        a=base*np.prod(Pc[:,f],axis=1).mean() if f else base
        b=base*np.prod(Pi[:,f],axis=1).mean() if f else base
        rc.append(a); ri.append(b)
    return np.mean(rc)*100,np.mean(ri)*100
for g,dens in ((6,300.0),(6,600.0),(8,300.0),(8,600.0)):
    r=np.array([one(g,dens,s) for s in range(10)])
    print(g,dens,'corr',r[:,0].mean().round(2),'ind',r[:,1].mean().round(2),'diff',(r[:,0]-r[:,1]).mean().round(2),'min diff',(r[:,0]-r[:,1]).min().round(2),flush=True)
