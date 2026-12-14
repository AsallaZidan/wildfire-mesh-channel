"""Live demo: run one simulation, compare forests, or draw a figure.

Run from the code/ folder:

  python demo.py run                                   one simulation (about 1 second)
  python demo.py run --canopy dense --wind w40_fire+radio --grid 4 --seed 1
  python demo.py compare                               open/sparse/medium/dense side by side
  python demo.py compare --wind w40_fire+radio --seeds 5
  python demo.py scene --canopy dense --seed 3         picture of the forest, nodes and links
  python demo.py plot rq1|rq2|prr|sens|ablation        article figures from the saved CSV files

Canopy: open, sparse, medium, dense.
Wind:   calm, w20_fire, w20_fire+radio, w40_fire, w40_fire+radio.
Add --show to open the figure in a window as well as saving it.
Figures are saved in code/figures_out/.
"""
import argparse, csv, math, os, sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
OUT = os.path.join(ROOT, "figures_out")
RES = os.path.join(ROOT, "results")
CANOPIES = ["open", "sparse", "medium", "dense"]
WINDS = ["calm", "w20_fire", "w20_fire+radio", "w40_fire", "w40_fire+radio"]
COLORS = {"open": "#4C72B0", "sparse": "#55A868", "medium": "#C9A227", "dense": "#C44E52"}


def mean_ci(xs):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, 0.0
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    from scipy import stats
    return m, stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)


def save(fig, name, show):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name + ".png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print("Saved figure:", path)
    if show:
        import matplotlib.pyplot as plt
        plt.show()


def read(name):
    with open(os.path.join(RES, name)) as f:
        return list(csv.DictReader(f))


# ---------- simulations ----------
def cmd_run(a):
    import run_study as rs
    r = rs.one((a.grid, a.theta, a.seed, a.canopy, a.wind))
    print(f"\nOne simulation: grid {a.grid}x{a.grid}, canopy {a.canopy}, wind {a.wind}, seed {a.seed}")
    print(f"  links       {r['links']}")
    print(f"  mean hops   {r['mean_hops']:.2f}")
    print(f"  delivery    {r['delivery']:.1f} %")
    print(f"  orphans     {r['orphan_frac']:.2f}")
    print(f"  false deaths {r['false_pos']}")


def cmd_compare(a):
    import run_study as rs
    from multiprocessing import Pool
    jobs = [(a.grid, a.theta, s, c, a.wind) for c in CANOPIES for s in range(a.seeds)]
    with Pool() as p:
        rows = p.map(rs.one, jobs)
    by = defaultdict(list)
    for r in rows:
        by[r["canopy"]].append(r)
    base = {r["seed"]: r["delivery"] for r in by["open"]}
    print(f"\nGrid {a.grid}x{a.grid}, wind {a.wind}, {a.seeds} seeds per canopy ({len(rows)} runs)")
    print(f"{'canopy':<8}{'links':>8}{'hops':>8}{'delivery %':>12}{'vs open':>10}")
    for c in CANOPIES:
        rs_ = by[c]
        L = sum(r["links"] for r in rs_) / len(rs_)
        H = sum(r["mean_hops"] for r in rs_) / len(rs_)
        D = sum(r["delivery"] for r in rs_) / len(rs_)
        d = sum(r["delivery"] - base[r["seed"]] for r in rs_) / len(rs_)
        print(f"{c:<8}{L:>8.1f}{H:>8.2f}{D:>12.1f}{d:>+10.1f}")
    print("Few seeds give rough numbers; the article uses 20 seeds and two grids.")


def cmd_scene(a):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from sim.config import Config
    from sim.engine import Engine
    canopies = CANOPIES if a.canopy == "all" else [a.canopy]
    fig, axes = plt.subplots(1, len(canopies), figsize=(5 * len(canopies), 5), squeeze=False)
    for ax, c in zip(axes[0], canopies):
        import run_study as rs
        cfg = Config(seed=a.seed, mode="ours", grid_rows=a.grid, grid_cols=a.grid, placement_jitter=0.1,
                     channel_model="scene", tree_density_ha=rs.CANOPY[c])
        e = Engine(cfg)
        pos = {nd.id: nd.pos for nd in e.nodes}
        trees = e.net.channel.trees
        for t in trees:
            ax.add_patch(Circle(t, cfg.crown_radius_m, color="#2F6B4F", alpha=0.25, lw=0))
            ax.plot(*t, ".", color="#6B4A2B", ms=3)
        n = 0
        for u, nb in e.net.neighbors.items():
            for v in nb:
                if u < v:
                    ax.plot(*zip(pos[u], pos[v]), color="#C8432B", lw=1)
                    n += 1
        for i, p in pos.items():
            ax.plot(*p, "s" if i == 0 else "o", color="#13241C", ms=8 if i == 0 else 6)
        ax.set_title(f"{c}: {len(trees)} trees, {n} links")
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{a.grid}x{a.grid} grid, seed {a.seed} (square = sink, red = links)")
    save(fig, f"scene_{a.canopy}_seed{a.seed}", a.show)


# ---------- figures from the saved results ----------
def plot_rq1(show):
    import matplotlib.pyplot as plt
    rows = [r for r in read("study_raw.csv") if r["wind"] == "calm"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, lab in [(axes[0], "links", "Links"), (axes[1], "mean_hops", "Mean hops")]:
        ms, cs = zip(*[mean_ci([float(r[key]) for r in rows if r["canopy"] == c]) for c in CANOPIES])
        ax.bar(CANOPIES, ms, yerr=cs, color=[COLORS[c] for c in CANOPIES], capsize=4)
        ax.set_ylabel(lab)
    fig.suptitle("RQ1: calm air, mean over 80 runs per canopy (95% CI)")
    save(fig, "rq1_links_hops", show)


def plot_rq2(show):
    import matplotlib.pyplot as plt
    import numpy as np
    rows = read("study_raw.csv")
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.2
    for k, c in enumerate(CANOPIES):
        ms, cs = zip(*[mean_ci([float(r["delivery"]) for r in rows if r["canopy"] == c and r["wind"] == wd])
                       for wd in WINDS])
        ax.bar(np.arange(len(WINDS)) + (k - 1.5) * w, ms, w, yerr=cs, capsize=3, color=COLORS[c], label=c)
    ax.set_xticks(range(len(WINDS)))
    ax.set_xticklabels(["calm", "20 km/h\nfire only", "20 km/h\n+radio", "40 km/h\nfire only", "40 km/h\n+radio"])
    ax.set_ylabel("Delivery (%)")
    ax.legend(title="canopy")
    ax.set_title("RQ2: delivery by canopy and wind (95% CI)")
    save(fig, "rq2_delivery_grid", show)


def plot_prr(show):
    import matplotlib.pyplot as plt
    import numpy as np
    from sim.config import Config
    from sim.channel import prr, snr_for_prr, weissberger_db
    cfg = Config()
    snr_R = snr_for_prr(cfg.prr_link_min, cfg.packet_bytes) + cfg.link_margin_db
    d = np.linspace(1, 30, 400)
    snr0 = snr_R - 10 * cfg.pl_exponent * np.log10(d / cfg.radio_range_m)
    fig, ax = plt.subplots(figsize=(8, 4))
    for lab, loss in [("open field", 0.0), ("4 m of foliage", weissberger_db(4.0)),
                      ("8 m of foliage", weissberger_db(8.0)), ("one trunk", cfg.trunk_loss_db),
                      ("8 m foliage + trunk", weissberger_db(8.0) + cfg.trunk_loss_db)]:
        ax.plot(d, prr(snr0 - loss, cfg.packet_bytes), label=f"{lab} ({float(loss):.1f} dB)")
    ax.axhline(cfg.prr_link_min, ls="--", color="gray")
    ax.axvline(cfg.radio_range_m, ls=":", color="gray")
    ax.set_xlabel("Link length (m)"); ax.set_ylabel("Packet reception ratio")
    ax.legend(); ax.set_title("PRR vs distance (dashed = 0.9 link threshold, dotted = 18 m)")
    save(fig, "prr_curves", show)


def plot_sens(show):
    import matplotlib.pyplot as plt
    rows = read("sens_raw.csv")
    by = defaultdict(dict)
    for r in rows:
        by[(r["variant"], r["grid"], r["theta"], r["seed"])][r["canopy"]] = float(r["delivery"])
    eff = defaultdict(list)
    for (v, *_), d in by.items():
        if "open" in d and "dense" in d:
            eff[v].append(d["dense"] - d["open"])
    names = sorted(eff, key=lambda v: (v != "baseline", v))
    ms, cs = zip(*[mean_ci(eff[v]) for v in names])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(names, ms, xerr=cs, color=["#A84C16" if v == "baseline" else "#5B6A62" for v in names], capsize=3)
    ax.axvline(0, color="black", lw=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("Dense minus open delivery (points), 40 km/h on fire and radio")
    ax.set_title("RQ3: the dense canopy is worse in every variant")
    for y, (m, c) in enumerate(zip(ms, cs)):
        print(f"  {names[y]:<11} {m:+.1f}  [{m - c:+.1f}, {m + c:+.1f}]")
    save(fig, "rq3_sensitivity", show)


def plot_ablation(show):
    import matplotlib.pyplot as plt
    import numpy as np
    rows = [r for r in read("abl_raw.csv") if r["canopy"] == "dense" and r["grid"] == "4x4"]
    order = [("neither", "neither"), ("no_crown", "trunks only"), ("no_trunk", "foliage only"), ("full", "both")]
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, wd in enumerate(["calm", "w40_fire+radio"]):
        ms = [mean_ci([float(r["delivery"]) for r in rows if r["variant"] == v and r["wind"] == wd])[0] for v, _ in order]
        ax.bar(np.arange(4) + (k - 0.5) * 0.4, ms, 0.4, label="calm" if k == 0 else "40 km/h + radio")
        for x, m in zip(np.arange(4) + (k - 0.5) * 0.4, ms):
            ax.text(x, m + 1, f"{m:.1f}", ha="center", fontsize=8)
    ax.set_xticks(range(4)); ax.set_xticklabels([lab for _, lab in order])
    ax.set_ylabel("Delivery (%)"); ax.legend()
    ax.set_title("Ablation, dense canopy, 4x4: trunks vs foliage")
    save(fig, "ablation", show)


PLOTS = {"rq1": plot_rq1, "rq2": plot_rq2, "prr": plot_prr, "sens": plot_sens, "ablation": plot_ablation}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "compare"):
        s = sub.add_parser(name)
        s.add_argument("--canopy", default="dense", choices=CANOPIES)
        s.add_argument("--wind", default="calm", choices=WINDS)
        s.add_argument("--grid", type=int, default=4)
        s.add_argument("--theta", type=int, default=0, choices=[0, 90])
        s.add_argument("--seed", type=int, default=1)
        s.add_argument("--seeds", type=int, default=5)
    s = sub.add_parser("scene")
    s.add_argument("--canopy", default="all", choices=CANOPIES + ["all"])
    s.add_argument("--grid", type=int, default=6)
    s.add_argument("--seed", type=int, default=3)
    s.add_argument("--show", action="store_true")
    s = sub.add_parser("plot")
    s.add_argument("which", choices=list(PLOTS))
    s.add_argument("--show", action="store_true")
    a = p.parse_args()
    if a.cmd != "plot" and a.cmd != "scene" or a.cmd == "plot" and not a.show or a.cmd == "scene" and not a.show:
        import matplotlib
        matplotlib.use("Agg")
    {"run": cmd_run, "compare": cmd_compare, "scene": cmd_scene,
     "plot": lambda a: PLOTS[a.which](a.show)}[a.cmd](a)


if __name__ == "__main__":
    main()
