# TopP&R and α-Precision/β-Recall on the (α, δ) grid

Answers reviewer gc5e's question 1 — "how do the kNN methods behave on your grid,
if they are applicable?" — with numbers, without touching the paper or the
existing pipeline. Everything lives in this folder plus `output/extra_metrics/`.
Nothing under `tailgen/` or `scripts/` is modified.

Cleanup: `rm -rf extra_metrics output/extra_metrics`, or drop the
`rebuttal/gc5e-extra-metrics` branch.

```
extra_metrics/
  topp_r.py              GPU TopP&R (projection, KDE, balloon h, bootstrap band)
  alpha_pr.py            IP_alpha, IR_beta (+ diagnostics)
  register.py            @register("toppr"), @register("apbr") into tailgen's METRICS
  sweep_grid_extra.py    imports register, then runs tailgen/experiments/sweep_grid.py
  run.sh                 families x scenarios x backbones + per-scenario merge
  plot_extra.py          one figure per family + CSVs + the rebuttal table
  tests/test_extra.py    the checks in section 4.3
```

Each module's docstring carries its own derivations and estimation choices; this
file is the map and the record of where the build departed from the plan.

## Notation

The paper's symbols are unchanged: α is the hallucination fraction, δ the
degradation level, `P_g = (1-α)P_δ + αQ`, and

    rho = d delta / d alpha |_M = -(dM/dalpha)/(dM/ddelta),
    rho-tilde = rho * ptp(alpha)/ptp(delta)          <- `signed_norm`, Figure 8's quantity

Both new papers use α for something else, so in code, CSVs and anything written
for the reviewer:

| Original | Meaning | Here |
|---|---|---|
| TopP&R's α | significance level of the bootstrap band (0.1) | γ, `sig_level` |
| Alaa's α | mass of the real "α-support" | `a` ∈ [0,1] |
| Alaa's β | mass of the synthetic "β-support" | `b` ∈ [0,1] |

The metrics keep their published names; only the level variables are renamed.

## How it attaches to the existing pipeline

`sweep_grid.py` reads `METRICS` from `tailgen.metrics.registry` at run time and
validates `--metrics` only after parsing, so importing `register` before the
script's `main()` makes `--metrics toppr apbr` legal with no line changing under
`tailgen/`. `sweep_grid_extra.py` is that import plus
`runpy.run_path(..., run_name="__main__")`.

`scripts/02_underdetermination.sh` is deliberately NOT used: its plotting steps
expect every metric to appear in `plot_underdetermination`'s `PRETTY_M` /
`LOWER_IS_BETTER` / `METRIC_ORDER`. `run.sh` reproduces only its sweep loop and
its backbone merge.

The exchange rates come from `plot_exchange_rate.exchange_rates`, called rather
than reimplemented, so every number is Figure 8's estimator by construction.

### Registered metrics and CSV keys

Columns become `{backbone}_{key}`.

| Entry | Plotted | Diagnostics (not plotted) |
|---|---|---|
| `toppr` | `topp`, `topr` | `topp_halluc_kept`, `topp_supp_q_frac`, `topp_h_fake`, `topp_c_fake` |
| `apbr` | `ip_alpha`, `ir_beta` | `p_a95`, `ipa_closed_form_gap`, `ipa_sign_violation`, `r_b1` |

All four plotted metrics are higher-is-better, but orientation does not matter
for ρ: the ratio is invariant to `M -> -M`.

## Why IP_α is covered by the paper's own propositions

With `F_r` the empirical CDF of the reference distances to the centre `c_r`,
`1{d <= r_a} = 1{F_r(d) <= a}`, so `\int_0^1 P_a da = mean_j (1 - F_r(d_j))`.
Wherever the generated set is at least as spread as the reference in every
quantile (`P_a <= a` for all a),

    IP_alpha = 2 * mean_j (1 - F_r(||Y_j - c_r||)),

which is Eq. 1 with the bounded per-sample score `A(z) = 2(1 - F_r(||z - c_r||))`.
So Prop. 1, Eq. 3 and the Prop. 2 TV ceiling apply to it verbatim. It is also the
statistic FD's mean term reads, squashed into [0,1]: both score a sample by its
distance to the reference centroid, but a far hallucination's contribution
saturates at the floor instead of growing quadratically. Prediction: same sign as
FD per scenario, smaller |ρ̃|; and ≈0 on the attribute scenarios, because the
scorer is radial and cannot see direction.

The metric itself is always computed from the integral, never the closed form —
see the deviations below.

## Deviations from the plan, and why

1. **Scenario set.** The plan said "glasses under elastic only"; every family's
   committed `exchange_rate.csv` in fact carries all five scenarios (glasses was
   added to the new families on 2026-11-09), so all five are swept for all four
   families. 60 sweeps, ~6600 cells, which is Figure 8 exactly.

2. **A GPU re-implementation was needed, as anticipated.** One `top_pr` package
   call is 9.2 s at n = 4000 and ~50 s at the sweep's n = 9500 (measured) —
   roughly 95 hours for the grid. `topp_r.py` runs a cell in ~0.14 s including
   β-Recall.

3. **The package is deterministic, so the comparison is an equality test, not a
   distributional one.** `compute_top_pr` calls `Fix_seed(42)`, which reseeds
   numpy *inside* the call and before the only draws it makes. The plan's
   "agree in distribution, 20 repeats, within 2 SE" is therefore replaced by
   something stronger: `tests/test_extra.py` replays the package's own numpy
   bootstrap stream and pins c_X, c_Y, TopP and TopR to **< 1e-12**. The 20-seed
   spread is still measured and reported, now as the size of the bootstrap noise
   that common random numbers keep out of the slopes (±0.01–0.03 on TopP).

4. **Tolerances reflect whose float32 is whose.** The package projects in
   float32 and takes KDE distances from sklearn's `euclidean_distances` (the
   float32 `|x|²+|y|²-2x·y` expansion); this module upcasts and works in float64.
   The test compares twice — once on its own projection, once fed the package's —
   and the residual on the second pass is 1e-8, which is sklearn's float32
   error, not this module's. With the same projected features the bandwidths
   agree bit for bit.

5. **`IR_β ≈ 1` at the origin is wrong, and was dropped as a check.** Two facts,
   both now asserted in the test:
   - `R_b` at b = 1 equals `prdc.compute_prdc(...)["coverage"]` *exactly*
     (0.9692631578947369 on ood-faces/DINOv2) — same balls, same k, same radii.
     So β-Recall is Coverage with a support restriction, and `r_b1` is logged as
     a free cross-check against the committed column.
   - IR_β is a **calibration** score: it penalises `R_b > b` as hard as
     `R_b < b`. At (0,0) the b-curve runs *above* the diagonal (R_0.5 = 0.675),
     so IR_β = 0.767 there, and degrading the generated set pushes the curve
     *down* toward the diagonal and *raises* IR_β to 0.832. A fresh draw from
     P_r is therefore not the best cell on the grid, and IR_β is expected to
     carry a **positive** ρ̃ along δ rather than ≈0.

6. **The closed-form check is now the actual implication.** The plan asked for
   `|IP - 2*mean(1-F_r(d))| < 1e-3` at δ ≥ the second level. The sign condition
   does not hold there: at δ = 0.5 the generated inliers are barely degraded and
   `max(P_a - a) = 9.6e-3`, giving a gap of -2.0e-2. From
   `\int|P-a| = (1/2 - \int P) + 2\int_{P>a}(P-a)`,

       gap = IP - closed_form = -4 \int_{P>a} (P_a - a) da,

   so the gap is **negative and bounded by 4·max(P_a - a)**. That is what the
   test checks, with `ipa_sign_violation` logged per cell so a nonzero gap reads
   as the caveat rather than as a bug. The gap falls to ~1e-4 as either failure
   grows, and is exactly 0 where the condition holds.

7. **`np.trapz`** is deprecated in this numpy but still present; kept for
   consistency with the rest of the repo.

## Run plan

```bash
./extra_metrics/tests/../tests/test_extra.py   # via python; run before any sweep
SMOKE=1 ./extra_metrics/run.sh                 # 3 alphas x 2 deltas, one cell set
./extra_metrics/run.sh                         # everything
```

Grid: the stage-02 defaults — α ∈ {0, 0.01, …, 0.1}, each family's registered δ
levels (11 for elastic and noise, 9 for blur and JPEG), N = 9500, k = 5.
Families are split across the two GPUs with `NO_PLOT=1` and `plot_extra.py` run
once afterwards, since the tables reduce all four.

## Outputs, under `output/extra_metrics/`

| File | What |
|---|---|
| `<family>/grid_<scenario>.csv` | the grid, backbones merged, stage-02 schema |
| `exchange_rate_extra_all_families.csv` | every ρ̃, + the paper's six for comparison |
| `exchange_rate_extra_<family>.png` | Figure 8's layout, new metrics' bars |
| `halluc_kept.csv` | TopP&R's kept-hallucination fraction per (α, cell) |
| `rebuttal_table.md` / `.tex` / `.csv` | the comment-sized table, DINOv2 |
| `SUMMARY.md` | the above, as read |

The figures use a palette disjoint from `plot_exchange_rate.PALETTE`, so the new
panels can sit beside the paper's without a bar being misread.
`--fidelity-only` draws TopP and IP_α alone. A metric that was *constant* over
the whole grid has no level set to take a slope along, so `exchange_rates` drops
it; those are reinstated as an explicit `constant` row and drawn as a flat tick
at zero rather than left as an empty slot.

## Reading the result

| Scenario | Paper's metrics | TopP | IP_α | TopR, IR_β |
|---|---|---|---|---|
| faces, scenes | ρ̃ < 0 (trade) | nearer 0 than Precision while hallucinations are filtered; Precision-like once kept | same sign as FD, smaller | see §5 above — not ≈0 for IR_β |
| bald, glasses | ρ̃ ≈ 0 | ≈ 0 | ≈ 0 (radial scorer + Prop. 2 ceiling) | ≈ 0 |
| shapes | ρ̃ > 0 | > 0 or ≈ 0 | > 0, smaller | — |

**Confirmation** means the regimes reappear with the new bars inside or nearer
zero than the standard ones, and `topp_halluc_kept` shows why mechanistically.
**A real surprise** would be a large negative ρ̃ for TopP or IP_α where every
standard metric sits near 0: Prop. 2 says a bounded mean scorer cannot escape the
extractor ceiling, so that would mean checking the implementation first.
