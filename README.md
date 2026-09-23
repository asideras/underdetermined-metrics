# Reproducing the paper

Every result comes from a numbered script in `scripts/`. Each one runs from
anywhere (they `cd` to the repo root themselves), skips a step whose output is
already on disk with a line saying so, and prints the files it produced as its
last lines. `FORCE=1` redoes a step that would otherwise be skipped.

No results ship with this code, so every number is computed from scratch on a
first run.

## Setup

```bash
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
./scripts/00_prereqs.sh
```

Datasets and released generators are pulled from the HuggingFace Hub on first
use and cached under `$HF_HOME`: `korexyz/celeba-hq-256x256`, `huggan/AFHQ`,
`tglcourse/lsun_church_train`, `pcuenq/lsun-bedrooms`, `tpremoli/CelebA-attrs`,
`google/ddpm-ema-celebahq-256` and `CompVis/ldm-celebahq-256`. Nothing hardcodes
a path outside the repo.

`00_prereqs.sh` fetches two things from outside the Hub into `vendor/` and
`checkpoints/stylegan2/`: **NVlabs/stylegan3** pinned to `c233a919`, needed on
`sys.path` to unpickle any StyleGAN2 checkpoint, and the **CelebA-HQ 256x256
StyleGAN2 pickle** released by NVIDIA (283 MB).

Two A6000s, CUDA 12.8 and Python 3.9.19 are what the reported numbers were
produced on.

## Run order

Stages depend only on lower-numbered ones, and the three chains are independent
after stage 00. There is no stage 03.

```
00_prereqs.sh              stylegan3 + the CelebA-HQ StyleGAN2 pickle    minutes
│
├── BENCHMARK CHAIN (the synthetic (alpha, delta) grid)
│   01_caches.sh                 image -> feature, once.        GPU hours, 8.9 GB
│   02_underdetermination.sh     the grid + 4 figures.                  ~15 min
│   04_aggregation.sh            mean vs tail 2x2.                      minutes
│                                (needs 02: it joins the FD column)
│   05_ceilings.sh               gap + drift ceilings.             ~5 min, CPU
│
├── CELEBA CHAIN (released checkpoints)
│   06_celeba_zoo.sh             the ranking inversion.                  ~4.5 h
│
└── HANDS CHAIN (trained here -- see "What cannot be reproduced")
    07_hands_train.sh            the 128px ADM on train5k.      ~33 h  (detach)
    08_hands_eval.sh             sample 10k + embed.            ~47 h  (detach)
    09_hands_ad_ranking.sh       the AD ranking table.             minutes, CPU

10_supporting_figures.sh   degradation strips + preprocessing traces.   seconds
```

Stages 07 and 08 are long enough to detach from the shell:

```bash
setsid -f nohup bash scripts/07_hands_train.sh > logs/07_hands_train.log 2>&1 < /dev/null
```

## Which script makes which result

Each stage writes to `output/<its own filename>/` and logs to
`logs/<its own filename>/`, both derived from the script name, so the mapping
from a result back to the command that made it cannot drift.

| Paper artifact | Script |
|---|---|
| `main_dinov2_2x6.png`, `<scenario>_overview.png` | `02_underdetermination.sh` |
| `verticality_main.png`, `exchange_rate_main.png` | `02_underdetermination.sh` |
| `aggregation_2x2.png`, `aggregation_tau.png` | `04_aggregation.sh` |
| `ceilings_summary.csv` (**the ceilings table**), `ceilings.csv` | `05_ceilings.sh` |
| `ranking_table.csv` (**the zoo table**), `scores_table.csv`, `metrics.csv` | `06_celeba_zoo.sh` |
| `zoo_tails_dinov2_top25.png` (the inversion panel) | `06_celeba_zoo.sh` |
| `ad_ranking_summary.csv` (**the AD table**), `ad_ranking.tex`, `main_detect.tex` | `09_hands_ad_ranking.sh` |
| `degradation/*`, `preprocess/*` | `10_supporting_figures.sh` |

The two `*_summary.csv` files hold the printed table cells at the paper's
rounding, so a table can be checked against the run cell by cell.

Figures are written into the producing stage's output directory. `figures/` in
the paper holds copies made by hand after looking at them; no script writes it.

## What cannot be reproduced

**The hands chain (stages 07-09) needs the dataset and the GPU time.** The code
is complete; these two are not in the repo:

- **The images.** 11k Hands (Afifi 2019), preprocessed once to 128 px PNGs with
  the whole hand in frame, 161 MB. Released alongside this code rather than in
  it, since it is the only copy: the originals and the preprocessing code were
  deleted after the build. Unpack it at `data/hands128/`, so that
  `data/hands128/train5k` (the 5000 images the ADM trains on) and
  `data/hands128/reference` (10000 real images, the evaluation reference) exist.
- **~80 GPU-hours.** Stage 07 trains the ADM from `train5k` (~33 h on two
  A6000s), stage 08 samples and embeds 10k images from it (~47 h), and stage 09
  then runs in minutes. With the images in place the three stages run as listed
  above and need nothing else.

**The hand annotations cannot be regenerated, and they are included here.**
Stage 09 reads them:

- `manual_annotations/hands128_adm/label225_{KEY,TEMPLATE}.csv` — 225 ADM
  samples labelled by hand (3 = not a hand, 2 = wrong finger count, 1 = a
  correct hand) on a shuffled sheet, so the ranking under test could not anchor
  the labels, plus the key mapping each sheet cell back to its sample row.
  `label225.png` is that sheet, the 225 samples as they were shown to the
  annotator.
- `manual_annotations/celeba/worst_samples_invisible - annotator {1,2,3}.csv` —
  three annotators' scores of the CelebA zoo's worst samples, with
  `annotator_stats.ipynb` computing their agreement.

Each was assigned once by hand and nothing in this repo reproduces them. They
are keyed to sample row numbers, and row `k` is seed `k`, so a rerun of stage 08
puts the same seed under the same label. The pixels are a different matter:
sampling is deterministic per seed but not batch-invariant, so a rerun with a
different batch size or device split gives visibly the same image rather than a
bit-identical one. Stage 08 therefore saves its images instead of regenerating
them, and those saved images are what was annotated.
