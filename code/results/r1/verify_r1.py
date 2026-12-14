"""R1 checks: per-link marginal, variance, autocorrelation unchanged; cross-link correlation matches theory."""
import sys, math, json, numpy as np
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from sim.config import Config
from sim.network import build_grid
from sim.channel import Channel
from scipy import stats
def make(corr, seed=3, dens=600.0):
    cfg=Config(seed=seed,grid_rows=6,grid_cols=6,placement_jitter=0.1,channel_model='scene',tree_density_ha=dens,
               radio_wind_fading=True,wind_kmh=40.0,fade_spatial_corr=corr)
    ch=Channel(cfg,build_grid(cfg)); ch.step(); return ch,cfg
def record(ch,T,burn=600):
    for _ in range(burn): ch.step()
    X=np.empty((T,len(ch._fkeys)))
    for t in range(T): ch.step(); X[t]=ch._fx
    return X
res={}
for corr in (False,True):
    ch,cfg=make(corr); X=record(ch,60000); sig=ch._fsig; rho=math.exp(-cfg.dt/cfg.fade_tau_s)
    Z=X/sig
    m=Z.mean(0); v=Z.var(0)
    def ac(L): return np.array([np.corrcoef(Z[:-L,i],Z[L:,i])[0,1] for i in range(Z.shape[1])])
    a1,a20=ac(1),ac(20)
    sk=stats.skew(Z,axis=0); ku=stats.kurtosis(Z,axis=0)
    res[corr]=dict(links=int(Z.shape[1]),mean_absmax=float(np.abs(m).max()),var_mean=float(v.mean()),var_min=float(v.min()),var_max=float(v.max()),
                   ac1_mean=float(a1.mean()),ac1_theory=rho,ac20_mean=float(a20.mean()),ac20_theory=rho**20,
                   skew_absmax=float(np.abs(sk).max()),exkurt_absmax=float(np.abs(ku).max()))
    if corr:
        W=ch._W; Th=W@W.T; C=np.corrcoef(Z.T)
        iu=np.triu_indices(len(Th),1); th=Th[iu]; em=C[iu]
        pos=th>0
        res['cross']=dict(pairs=int(len(th)),pairs_shared=int(pos.sum()),theory_mean_shared=float(th[pos].mean()),
            mae_shared=float(np.abs(em[pos]-th[pos]).mean()),max_err_shared=float(np.abs(em[pos]-th[pos]).max()),
            r_theory_emp=float(np.corrcoef(th[pos],em[pos])[0,1]),mean_abs_unshared=float(np.abs(em[~pos]).mean()),
            frac_shared=float(pos.mean()))
        np.save('./cross_th.npy',th); np.save('./cross_emp.npy',em)
    else:
        C=np.corrcoef(Z.T); iu=np.triu_indices(C.shape[0],1); res['indep_cross_absmean']=float(np.abs(C[iu]).mean())
print(json.dumps(res,indent=1))
json.dump(res,open('./verify_r1.json','w'),indent=1)
