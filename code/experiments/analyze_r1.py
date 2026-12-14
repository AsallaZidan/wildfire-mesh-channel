"""Analysis of R1: correlated vs independent fading, paired on (grid, theta, seed, canopy, wind).
Usage: python3 analyze_r1.py <r1_dir> <study_raw.csv> <etx.csv> <g8full.csv>"""
import sys, os, csv, json
import numpy as np

def load(fn):
    with open(fn) as f:
        return list(csv.DictReader(f))

def key(r):
    return (r['grid'], r['theta'], r['seed'], r['canopy'], r['wind'])

def stats(d, rng, n_perm=5000):
    d = np.asarray(d, float); n = len(d); m = d.mean(); sd = d.std(ddof=1)
    from scipy import stats as st
    h = st.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    signs = rng.choice([-1, 1], size=(n_perm, n))
    perm = np.abs((signs * d).mean(1))
    p = (1 + (perm >= abs(m) - 1e-12).sum()) / (n_perm + 1)
    return dict(mean=round(m, 2), lo=round(m - h, 2), hi=round(m + h, 2), p=float(p), n=n)

def holm(ps):
    idx = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(idx):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1, run)
    return adj

if __name__ == '__main__':
    r1dir, study, etxf, g8f = sys.argv[1:5]
    rng = np.random.default_rng(2026)
    corr = load(os.path.join(r1dir, 'r1_main.csv'))
    ind_b = {key(r): r for r in load(study)}
    ind_e = {key(r): r for r in load(etxf) if r['routing'] == 'etx'}
    cb = {key(r): r for r in corr if r['routing'] == 'bfs'}
    ce = {key(r): r for r in corr if r['routing'] == 'etx'}
    out = []
    groups = [(g, c, w) for g in ('all', '4x4', '6x6') for c in ('sparse', 'medium', 'dense')
              for w in ('w20_fire+radio', 'w40_fire+radio')]
    for g, c, w in groups:
        ks = [k for k in cb if k[3] == c and k[4] == w and (g == 'all' or k[0] == g)]
        DIb = np.array([float(ind_b[k]['delivery']) for k in ks]); DCb = np.array([float(cb[k]['delivery']) for k in ks])
        DIe = np.array([float(ind_e[k]['delivery']) for k in ks]); DCe = np.array([float(ce[k]['delivery']) for k in ks])
        row = dict(grid=g, canopy=c, wind=w, n=len(ks),
                   ind_bfs=round(DIb.mean(), 2), cor_bfs=round(DCb.mean(), 2),
                   ind_etx=round(DIe.mean(), 2), cor_etx=round(DCe.mean(), 2),
                   d_bfs=stats(DCb - DIb, rng), d_etx=stats(DCe - DIe, rng),
                   gain_ind=stats(DIe - DIb, rng), gain_cor=stats(DCe - DCb, rng),
                   did=stats((DCe - DCb) - (DIe - DIb), rng),
                   orphan_ind=round(np.mean([float(ind_b[k]['orphan_frac']) for k in ks]), 3),
                   orphan_cor=round(np.mean([float(cb[k]['orphan_frac']) for k in ks]), 3),
                   fp_ind=round(np.mean([float(ind_b[k]['false_pos']) for k in ks]), 3),
                   fp_cor=round(np.mean([float(cb[k]['false_pos']) for k in ks]), 3),
                   links_equal=bool(all(ind_b[k]['links'] == cb[k]['links'] for k in ks)))
        out.append(row)
    fam = [r for r in out if r['grid'] == 'all']
    for name in ('d_bfs', 'd_etx', 'did'):
        adj = holm(np.array([r[name]['p'] for r in fam]))
        for r, a in zip(fam, adj): r[name]['p_holm'] = float(a)
    res = dict(main=out)
    g8p = os.path.join(r1dir, 'r1_g8.csv')
    if os.path.exists(g8p):
        g8c = load(g8p); g8i = load(g8f)
        ib = {key(r): r for r in g8i if r['routing'] == 'bfs' and r['wind'] == 'w40_fire+radio'}
        ie = {key(r): r for r in g8i if r['routing'] == 'etx' and r['wind'] == 'w40_fire+radio'}
        gb = {key(r): r for r in g8c if r['routing'] == 'bfs'}; ge = {key(r): r for r in g8c if r['routing'] == 'etx'}
        g8 = []
        for c in ('sparse', 'medium', 'dense'):
            ks = [k for k in gb if k[3] == c and k in ib and k in ie]
            f = lambda D, k: float(D[k]['delivery'])
            DIb = np.array([f(ib, k) for k in ks]); DCb = np.array([f(gb, k) for k in ks])
            DIe = np.array([f(ie, k) for k in ks]); DCe = np.array([f(ge, k) for k in ks])
            g8.append(dict(canopy=c, n=len(ks), ind_bfs=round(DIb.mean(), 2), cor_bfs=round(DCb.mean(), 2),
                           ind_etx=round(DIe.mean(), 2), cor_etx=round(DCe.mean(), 2),
                           d_bfs=stats(DCb - DIb, rng), d_etx=stats(DCe - DIe, rng),
                           gain_ind=stats(DIe - DIb, rng), gain_cor=stats(DCe - DCb, rng),
                           did=stats((DCe - DCb) - (DIe - DIb), rng)))
        res['g8'] = g8
    json.dump(res, open(os.path.join(r1dir, 'r1_stats.json'), 'w'), indent=1)
    for r in out:
        if r['grid'] == 'all':
            print(r['canopy'], r['wind'], 'BFS', r['ind_bfs'], '->', r['cor_bfs'], r['d_bfs'],
                  '| ETX', r['ind_etx'], '->', r['cor_etx'], r['d_etx'], '| DiD', r['did'], 'links_eq', r['links_equal'])
    for r in res.get('g8', []):
        print('8x8', r)
