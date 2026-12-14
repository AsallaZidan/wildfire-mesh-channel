"""R1: spatially correlated fading (fade_spatial_corr=True) vs the independent model, with hop-count and ETX routing.
Same seeds as the main study; the independent-fading rows come from results/study_raw.csv (BFS) and the ETX study."""
import sys, os, csv, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from multiprocessing import Pool
import run_study as rs
def job(a):
    g, th, s, c, w, routing = a
    r = dict(rs.one((g, th, s, c, w, {'fade_spatial_corr': True, 'routing': routing})))
    r.update(routing=routing, fading='correlated'); return r
def save(rows, fn):
    with open(fn, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), 'results', 'r1')
    os.makedirs(out, exist_ok=True); t = time.time()
    A = [(g, th, s, c, w, r) for g in (4, 6) for th in (0, 90) for s in range(20) for c in ('sparse', 'medium', 'dense')
         for w in ('w20_fire+radio', 'w40_fire+radio') for r in ('bfs', 'etx')]
    with Pool(2) as p: save(p.map(job, A, chunksize=4), os.path.join(out, 'r1_main.csv'))
    print('main', len(A), round(time.time() - t), flush=True)
    B = [(8, th, s, c, 'w40_fire+radio', r) for th in (0, 90) for s in range(20) for c in ('sparse', 'medium', 'dense') for r in ('bfs', 'etx')]
    with Pool(2) as p: save(p.map(job, B, chunksize=2), os.path.join(out, 'r1_g8.csv'))
    print('g8', len(B), round(time.time() - t), flush=True)
