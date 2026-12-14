"""False death declarations, correlated vs independent fading: rate ratios with exact conditional binomial CIs,
forest-level cluster bootstrap, forest-level sign-flip permutation, exact McNemar on run-level occurrence.
Usage: python3 analyze_r1_counts.py <r1_dir> <study_raw.csv> <g8full.csv>"""
import sys, os, csv
from collections import defaultdict
import numpy as np
from scipy.stats import binomtest

def load(fn):
    with open(fn) as f:
        return list(csv.DictReader(f))

def key(r):
    return (r['grid'], r['theta'], r['seed'], r['canopy'], r['wind'])

def analyze(name, pairs, rng):
    a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
    A, B = int(a.sum()), int(b.sum())
    bt = binomtest(A, A + B, 0.5); lo, hi = bt.proportion_ci(method='exact')
    C = defaultdict(lambda: [0.0, 0.0])
    for x, y, c in pairs:
        C[c][0] += x; C[c][1] += y
    arr = np.array(list(C.values())); bs = []
    for _ in range(20000):
        s = arr[rng.integers(0, len(arr), len(arr))]
        if s[:, 1].sum() > 0:
            bs.append(s[:, 0].sum() / s[:, 1].sum())
    d = arr[:, 0] - arr[:, 1]
    perm = np.abs((rng.choice([-1, 1], (20000, len(d))) * d).sum(1))
    pp = (1 + (perm >= abs(d.sum())).sum()) / 20001
    n10 = int(((a > 0) & (b == 0)).sum()); n01 = int(((a == 0) & (b > 0)).sum())
    mc = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    print(f"{name}: correlated {A}, independent {B}, rate ratio {A / max(B, 1):.2f}, exact CI "
          f"{lo / (1 - lo):.2f}-{hi / (1 - hi):.2f} (p={bt.pvalue:.4g}); cluster bootstrap CI "
          f"{np.percentile(bs, 2.5):.2f}-{np.percentile(bs, 97.5):.2f}; permutation p={pp:.4g}; "
          f"runs with FP only correlated/only independent {n10}/{n01} (McNemar p={mc:.4g}); clusters {len(arr)}")

if __name__ == '__main__':
    r1, study, g8f = sys.argv[1:4]
    rng = np.random.default_rng(9)
    c = load(os.path.join(r1, 'r1_main.csv')); ib = {key(r): r for r in load(study)}
    pairs = [(float(r['false_pos']), float(ib[key(r)]['false_pos']), (r['grid'], r['seed'], r['canopy']))
             for r in c if r['routing'] == 'bfs']
    analyze('main grids', pairs, rng)
    g = load(os.path.join(r1, 'r1_g8.csv'))
    gi = {(key(r), r['routing']): r for r in load(g8f)}
    pairs = [(float(r['false_pos']), float(gi[(key(r), 'bfs')]['false_pos']), (r['seed'], r['canopy']))
             for r in g if r['routing'] == 'bfs']
    analyze('8x8', pairs, rng)
    for can in ('medium', 'dense'):
        analyze('8x8 ' + can, [p for p in pairs if p[2][1] == can], rng)
