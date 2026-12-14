# Pre-specified analysis for the 8x8 extension (written 2026-12-11T17:16:41+02:00, before any new run)

Design: 8x8 grid, 40 km/h fire+radio wind, canopies sparse/medium/dense, headings 0/90, routings hop-count (bfs) and ETX,
fading independent and spatially correlated, paired by (seed, canopy, heading, routing). Original seeds 0-19 kept as stored;
new seeds 20-59 run with the identical code and configuration (defaults unchanged). No seed excluded, no rerun.

Primary analysis (decided before seeing new results):
- Outcome: per-run delivery difference, correlated minus independent.
- Two comparisons: pooled over canopies and headings, all 60 seeds (n = 360 runs per routing): (P1) ETX, (P2) hop count.
- Unit of analysis: forest cluster (seed, canopy) averaging the two headings (n = 180 clusters per routing) as in the main analysis.
- Statistics: mean difference, t-based 95% CI, Cohen's d_z, sign-flip permutation p (20,000), Holm over P1-P2.
- Comparison with Corollary 2: expected difference >= 0; analytic magnitude +0.2 (medium) to +1.0 (dense) points on 8x8 hop-count trees.

Secondary (reported, not used for the primary conclusion):
- Confirmation set: new seeds 20-59 only, same statistics, separately from seeds 0-19.
- Per-canopy differences and the ETX gain (difference-in-differences).
- False death declarations (hop-count runs, all 60 seeds): rate ratio with exact conditional binomial CI, forest-level cluster bootstrap,
  forest-level sign-flip permutation, exact McNemar on run-level occurrence; same split 0-19 / 20-59; check of overdispersion
  (variance/mean of per-run counts) to judge the Poisson-based exact interval.
