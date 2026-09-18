# Reproducing the paper

Every script is run from anywhere (they `cd` to the repo root themselves), is
**re-runnable** — a stage whose outputs are already on disk is skipped with a
line saying so — and **prints the artifacts it produced** as its last lines.
`FORCE=1` redoes a stage that would otherwise be skipped.

```bash
FORCE=1 ./scripts/02_underdetermination.sh     # redo it even though the grids exist
N=64 OUT=./output/model_zoo_smoke ./scripts/06_celeba_zoo.sh   # smoke test
```

## Setup

```bash
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Everything else is pulled from the HuggingFace Hub on first use and cached under
`$HF_HOME`: `korexyz/celeba-hq-256x256`, `huggan/AFHQ`,
`tglcourse/lsun_church_train`, `pcuenq/lsun-bedrooms`, `tpremoli/CelebA-attrs`,
plus the two released generators `google/ddpm-ema-celebahq-256` and
`CompVis/ldm-celebahq-256`. Nothing in the repo hardcodes a path outside it.

Stage 00 additionally fetches two things from outside the Hub, into `vendor/`
and `checkpoints/stylegan2/` (both gitignored, both re-fetched on demand):

- **NVlabs/stylegan3**, pinned to `c233a919`. This is not an optional
  convenience — a StyleGAN2 `.pkl` stores the network as code references into
  `torch_utils` and `training`, so unpickling *any* StyleGAN2 checkpoint needs
  this tree on `sys.path`, our own trained hands generators included. Stage 07
  also trains through its `train.py`. It is pinned because a change upstream to
  either module changes what our checkpoints deserialise into.
- **The CelebA-HQ 256x256 StyleGAN2 pickle** released by NVIDIA (283 MB).

## TWO MODES, and the difference matters

The results CSVs are committed. Because every stage skips work whose outputs are
already on disk, a fresh clone runs in one of two very different modes:

| | What it does | Cost | What it verifies |
|---|---|---|---|
| default | redraws the figures from the committed CSVs | minutes | the plotting code |
| `FORCE=1` | recomputes from images upward | GPU hours | the numbers |

So `./scripts/02_underdetermination.sh` on a clean clone will skip all fifteen
sweeps and redraw — which is the right default for checking a figure, and is
**not** a reproduction of the numbers. For that:

```bash
FORCE=1 ./scripts/01_caches.sh          # rebuild the features
FORCE=1 ./scripts/02_underdetermination.sh
```

## Metrics reported

Every stage that reports a metric reports the same set, in each of the three
feature spaces: **FD, MMD, precision, recall, density, coverage**, plus the
per-sample `A_knn` mean and its CVaR tails where the experiment has them.

`mmd` is CMMD's kernel two-sample statistic (Jayasumana et al., CVPR 2024),
generalised to all three spaces -- see the MMD section of the root README for
the bandwidth argument, and `tailgen/metrics/mmd.py` for the implementation. To
drop it from a run: `METRICS="fd prdc" ./scripts/02_underdetermination.sh`, or
`--no-mmd` on `score_zoo.py`.

## Where things land

Each stage writes to `output/<its own filename>/` and logs to
`logs/<its own filename>/`, both derived from the script name in `_lib.sh`, so
the mapping cannot drift:

```
scripts/02_underdetermination.sh  ->  output/02_underdetermination/   CSVs + PNGs
                                      logs/02_underdetermination/     per-phase logs
```

**`figures/` is never written by code.** It holds the figures as they appear in
the paper. A stage regenerates its figure into its own output directory; copy it
over by hand once you have looked at it:

```bash
cp output/02_underdetermination/exchange_rate_main.png figures/
```

`output/stale/` and `logs/stale/` hold the previous flat layout, moved rather
than deleted. Once every stage has been re-run and its figures checked against
`figures/`, they can go.

## Which script makes which result

| Paper artifact (inside that stage's output dir) | Script |
|---|---|
| `<scenario>_overview.png` | `02_underdetermination.sh` |
| `main_dinov2_2x6.png` (shape follows the metric list) | `02_underdetermination.sh` |
| `verticality_main.png` | `02_underdetermination.sh` |
| `exchange_rate_main.png` | `02_underdetermination.sh` |
| `ad_separability_main.png` | `03_ad_separability.sh` |
| `aggregation_2x2.png`, `aggregation_tau.png` | `04_aggregation.sh` |
| `ranking_table.csv` (**the paper's table**), `metrics.csv` | `06_celeba_zoo.sh` |
| `zoo_tails_dinov2_top25.png` (the inversion panel) | `06_celeba_zoo.sh` |
| `ad_ranking.tex`, `main_detect.tex` | `09_hands_ad_ranking.sh` |
| `degradation/*`, `preprocess/*` | `10_supporting_figures.sh` |

## Run order

Stages depend only on lower-numbered ones. The two chains are independent of
each other after stage 00, so they can run on different days.

```
00_prereqs.sh              NVlabs/stylegan3 + the CelebA-HQ StyleGAN2 pickle
│
├── BENCHMARK CHAIN (the synthetic (alpha, delta) grid)
│   01_caches.sh                 image -> feature, once.        GPU hours, 8.9 GB
│   02_underdetermination.sh     the grid + 4 figures.          ~15 min
│   03_ad_separability.sh        the detector battery.          minutes, CPU
│   04_aggregation.sh            mean vs tail 2x2.              minutes
│                                (04 needs 02: it JOINS the FD column)
│
├── CELEBA CHAIN (released checkpoints)
│   06_celeba_zoo.sh             the ranking inversion.            ~4.5 h
│
└── HANDS CHAIN (trained here)
    07_hands_train.sh            3 models on train5k.           ~49 h  (detach)
    08_hands_eval.sh             generate 10k each + score.     ~48 h  (detach)
    09_hands_ad_ranking.sh       the AD table.                  minutes, CPU

10_supporting_figures.sh   degradation strips + preprocessing traces. seconds
```

Stages 07 and 08 are long enough that they should be detached from your shell:

```bash
setsid -f nohup bash scripts/07_hands_train.sh > logs/07_hands_train.log 2>&1 < /dev/null
```

## Where the code lives

```
tailgen/                 ALL the Python
  data/ features/ metrics/   the library: datasets, extractors, metrics
  experiments/               the runnable scripts each stage calls
scripts/                 the stage runners (shell) -- the entry points
```

`tailgen/experiments/` deliberately has no `__init__.py`: those files are
scripts run by path (`python tailgen/experiments/sweep_grid.py`), not library
modules, and they import each other flatly. Everything under `tailgen/data`,
`tailgen/features` and `tailgen/metrics` is the importable library.

## Helpers (not entry points)

| File | Role |
|---|---|
| `_lib.sh` | `log` / `fail` / `have` / `skip` / `need` / `produced`, sourced by every stage |
| `_fanout.sh` | round-robins a job list over (GPU x slot) lanes; used by `01_caches.sh` |
| `_train_adm128.sh` | the `torchrun` invocation for the ADM; called by `07_hands_train.sh` |
| `tailgen/experiments/stylegan.py` | loading and sampling a StyleGAN2 pickle; one definition of what a seed means |

## Provided data

Two inputs ship with the experiments rather than being computed by them.

- `manual_annotations/hands128_adm/label225_{KEY,TEMPLATE}.csv` — the human
  annotation of 225 ADM samples (3 = not a hand, 2 = wrong finger count,
  1 = a perfect hand), assigned on a shuffled sheet so the ranking under test
  could not anchor them, plus the key that maps a sheet cell back to its sample
  row. Both are committed; stage 09 reads them.
- `data/hands128/` — the 11k Hands images, preprocessed once to 128px
  (hand-centred 1200px square window, Lanczos, no padding or stretch; see
  `data/hands128/README.md` for the full specification). Released alongside the
  code; not in git, because it is 161 MB of PNGs.

## Figures with no generator

Four committed figures were drawn by ad-hoc code that was not kept, so they do
not redraw. They are not inputs to anything — only the paper uses them.

- `figures/hands_{clean,hallucinated,poor_inlier}_2x2.png` and
  `figures/hands128_2x2_selection.csv` — hand-picked examples; the CSV records
  the selection and joins `label225_KEY.csv` on `cell`/`row`, so a generator
  could be written from it.
- `figures/degradation/{delta_examples,scenario_samples}.png`
