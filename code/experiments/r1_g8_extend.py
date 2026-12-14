"""8x8 extension: seeds 20-59, independent and correlated fading, hop-count and ETX, 40 km/h fire+radio.
Same configuration as r1_correlated.py (correlated) and the g8 ETX study (independent)."""
import sys, os, csv, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from multiprocessing import Pool
import run_study as rs

def job(a):
    th, s, c, routing, fading = a
    ov = {'routing': routing}
    if fading == 'correlated':
        ov['fade_spatial_corr'] = True
    r = dict(rs.one((8, th, s, c, 'w40_fire+radio', ov)))
    r.update(routing=routing, fading=fading); return r

if __name__ == '__main__':
    out = sys.argv[1]; t = time.time()
    A = [(th, s, c, r, f) for s in range(20, 60) for c in ('sparse', 'medium', 'dense') for th in (0, 90)
         for r in ('bfs', 'etx') for f in ('independent', 'correlated')]
    with Pool(2) as p:
        rows = p.map(job, A, chunksize=4)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('done', len(A), round(time.time() - t), flush=True)
