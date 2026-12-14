"""Pre-specified analysis of the 8x8 correlated vs independent fading comparison over seeds 0-59.
Usage: python3 analyze_g8_60.py <r1_g8.csv (seeds 0-19, correlated)> <g8full.csv (seeds 0-19, independent)>
                                <g8_seeds20_59.csv> <out.json>"""
import sys, csv, json
from collections import defaultdict
import numpy as np
from scipy import stats
from scipy.stats import binomtest

def load(fn):
    with open(fn) as f:
        return list(csv.DictReader(f))

def build(old_cor, old_ind, new):
    D = {}  # (seed, canopy, theta, routing) -> {'correlated': row, 'independent': row}
    for r in old_cor:
        D.setdefault((int(r['seed']), r['canopy'], r['theta'], r['routing']), {})['correlated'] = r
    for r in old_ind:
        if r['wind'] != 'w40_fire+radio':
            continue
        k = (int(r['seed']), r['canopy'], r['theta'], r['routing'])
        if k in D:
            D[k]['independent'] = r
    for r in new:
        D.setdefault((int(r['seed']), r['canopy'], r['theta'], r['routing']), {})[r['fading']] = r
    assert all(len(v) == 2 for v in D.values()), 'unpaired runs'
    return D

def paired(D, routing, seeds, field='delivery', canopies=('sparse', 'medium', 'dense')):
    cl = defaultdict(list)
    for (s, c, th, r), v in D.items():
        if r == routing and s in seeds and c in canopies:
            cl[(s, c)].append(float(v['correlated'][field]) - float(v['independent'][field]))
    return np.array([np.mean(x) for x in cl.values()]), sum(len(x) for x in cl.values())

def summarize(d, rng, n_perm=20000):
    n = len(d); m = d.mean(); sd = d.std(ddof=1); h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    perm = np.abs((rng.choice([-1, 1], (n_perm, n)) * d).mean(1)); p = (1 + (perm >= abs(m) - 1e-12).sum()) / (n_perm + 1)
    return dict(n_clusters=n, mean=round(float(m), 3), lo=round(float(m - h), 3), hi=round(float(m + h), 3),
                dz=round(float(m / sd), 3) if sd > 0 else None, p=float(p),
                p_t=float(stats.ttest_1samp(d, 0).pvalue))

def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1, run)
    return adj

def counts(D, seeds, rng, canopies=('sparse', 'medium', 'dense')):
    pairs = [(float(v['correlated']['false_pos']), float(v['independent']['false_pos']), (s, c))
             for (s, c, th, r), v in D.items() if r == 'bfs' and s in seeds and c in canopies]
    a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs]); A, B = int(a.sum()), int(b.sum())
    res = dict(runs=len(pairs), correlated=A, independent=B)
    if A + B == 0:
        return res
    bt = binomtest(A, A + B, 0.5); lo, hi = bt.proportion_ci(method='exact')
    res.update(rate_ratio=round(A / B, 2) if B else None,
               exact_lo=round(lo / (1 - lo), 2), exact_hi=round(hi / (1 - hi), 2) if hi < 1 else None, p_exact=float(bt.pvalue))
    C = defaultdict(lambda: [0.0, 0.0])
    for x, y, c in pairs:
        C[c][0] += x; C[c][1] += y
    arr = np.array(list(C.values())); bs = []
    for _ in range(20000):
        s_ = arr[rng.integers(0, len(arr), len(arr))]
        if s_[:, 1].sum() > 0:
            bs.append(s_[:, 0].sum() / s_[:, 1].sum())
    if bs:
        res.update(boot_lo=round(float(np.percentile(bs, 2.5)), 2), boot_hi=round(float(np.percentile(bs, 97.5)), 2))
    else:
        res.update(boot_lo=None, boot_hi=None)
    dd = arr[:, 0] - arr[:, 1]; perm = np.abs((rng.choice([-1, 1], (20000, len(dd))) * dd).sum(1))
    res['p_perm'] = float((1 + (perm >= abs(dd.sum())).sum()) / 20001)
    n10 = int(((a > 0) & (b == 0)).sum()); n01 = int(((a == 0) & (b > 0)).sum())
    res.update(only_cor=n10, only_ind=n01, p_mcnemar=float(binomtest(n10, n10 + n01, 0.5).pvalue) if n10 + n01 else 1.0)
    res.update(dispersion_cor=round(float(a.var(ddof=1) / a.mean()), 2) if a.mean() > 0 else None,
               dispersion_ind=round(float(b.var(ddof=1) / b.mean()), 2) if b.mean() > 0 else None,
               per_run_diff=round(float((a - b).mean()), 3))
    return res

if __name__ == '__main__':
    oc, oi, nw, out = sys.argv[1:5]
    rng = np.random.default_rng(2026)
    D = build(load(oc), load(oi), load(nw))
    sets = {'all_0_59': set(range(60)), 'old_0_19': set(range(20)), 'new_20_59': set(range(20, 60))}
    R = {}
    for name, S in sets.items():
        R[name] = {}
        for rt in ('etx', 'bfs'):
            d, nruns = paired(D, rt, S); x = summarize(d, rng); x['n_runs'] = nruns; R[name][rt] = x
            R[name][rt + '_by_canopy'] = {c: summarize(paired(D, rt, S, canopies=(c,))[0], rng) for c in ('sparse', 'medium', 'dense')}
        adj = holm(np.array([R[name]['etx']['p'], R[name]['bfs']['p']]))
        R[name]['etx']['p_holm'], R[name]['bfs']['p_holm'] = float(adj[0]), float(adj[1])
        # ETX gain difference-in-differences
        cl = defaultdict(list)
        for (s, c, th, r), v in D.items():
            if s in S and r == 'etx':
                vb = D[(s, c, th, 'bfs')]
                g_c = float(v['correlated']['delivery']) - float(vb['correlated']['delivery'])
                g_i = float(v['independent']['delivery']) - float(vb['independent']['delivery'])
                cl[(s, c)].append(g_c - g_i)
        R[name]['did'] = summarize(np.array([np.mean(x) for x in cl.values()]), rng)
        R[name]['fp'] = counts(D, S, rng)
        R[name]['fp_by_canopy'] = {c: counts(D, S, rng, canopies=(c,)) for c in ('sparse', 'medium', 'dense')}
        # identical routing check
        R[name]['routes_identical'] = bool(all(v['correlated']['mean_hops'] == v['independent']['mean_hops'] and
                                               v['correlated']['orphan_frac'] == v['independent']['orphan_frac']
                                               for (s, c, th, r), v in D.items() if s in S))
        # cell means
        R[name]['means'] = {f'{c}_{rt}_{f}': round(float(np.mean([float(v[f]['delivery']) for (s, cc, th, r), v in D.items()
                                                                     if s in S and cc == c and r == rt])), 2)
                             for c in ('sparse', 'medium', 'dense') for rt in ('bfs', 'etx') for f in ('independent', 'correlated')}
    json.dump(R, open(out, 'w'), indent=1)
    for name in sets:
        print(name, 'ETX', R[name]['etx'], '\n   BFS', R[name]['bfs'], '\n   DiD', R[name]['did'], '\n   FP', R[name]['fp'],
              '\n   routes identical', R[name]['routes_identical'])
